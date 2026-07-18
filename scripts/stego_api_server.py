"""Serve the official ZGLS EGS hide/extract codec over HTTP."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llama_server import LlamaServerModel
from stego_service import (
    HEADER_BITS,
    MAX_PAYLOAD_BYTES,
    SERVICE_VERSION,
    EgsParameters,
    OfficialZglsEngine,
    deterministic_secret,
    quality_metrics,
)

LOGGER = logging.getLogger("zgls_api")


class HideRequest(BaseModel):
    prompt: str = Field(min_length=1)
    secret: str = Field(min_length=1)
    complete_sent: bool = False
    threshold: float | None = None
    temperature: float | None = None
    temperature_alpha: float | None = None
    max_bpw: int | None = None
    max_new_tokens: int | None = None
    quality_max_words: int = 80


class RevealRequest(BaseModel):
    prompt: str = Field(min_length=1)
    stegotext: str = Field(min_length=1)
    stego_token_ids: list[int] | None = None
    context_seed: int | None = None
    effective_prompt_hash: str | None = None
    threshold: float | None = None
    temperature: float | None = None
    temperature_alpha: float | None = None
    max_bpw: int | None = None


class CapacityRequest(BaseModel):
    prompt: str = Field(min_length=1)
    payload_bits_candidates: list[int] = Field(default_factory=lambda: [32, 64, 128, 256])
    payload_seed: int = 42
    max_words: int = 80
    quality_max_words: int = 80
    quality_max_retries: int = 1
    complete_sent: bool = False
    threshold: float | None = None
    temperature: float | None = None
    temperature_alpha: float | None = None
    max_bpw: int | None = None
    max_new_tokens: int | None = None


def _params(request: Any, defaults: EgsParameters) -> EgsParameters:
    return EgsParameters(
        mode=defaults.mode,
        threshold=request.threshold if request.threshold is not None else defaults.threshold,
        temperature=request.temperature if request.temperature is not None else defaults.temperature,
        temperature_alpha=(
            request.temperature_alpha
            if request.temperature_alpha is not None
            else defaults.temperature_alpha
        ),
        max_bpw=request.max_bpw if request.max_bpw is not None else defaults.max_bpw,
        max_new_tokens=(
            request.max_new_tokens
            if getattr(request, "max_new_tokens", None) is not None
            else defaults.max_new_tokens
        ),
    )


def _accepted_quality(result: dict[str, Any], max_words: int) -> dict[str, Any]:
    metrics = quality_metrics(str(result["stegotext"]), max_words=max_words)
    result["quality_metrics"] = metrics
    result["quality_passed"] = bool(metrics["decode_ready"] and metrics["within_word_limit"])
    return result


def create_app(engine: OfficialZglsEngine, defaults: EgsParameters) -> FastAPI:
    app = FastAPI(title="Official ZGLS service", version=SERVICE_VERSION)

    @app.get("/health")
    def health() -> dict[str, Any]:
        operational = engine.model.health()
        return {
            "status": "ok" if operational else "unavailable",
            "operational": operational,
            "backend": "llama_server",
            "model": engine.model_name,
            "model_loaded": operational,
            "server_version": engine.version,
            "implementation": SERVICE_VERSION,
            "header_bits": HEADER_BITS,
            "max_payload_bytes": MAX_PAYLOAD_BYTES,
            "params_used": defaults.as_dict(),
        }

    @app.post("/hide")
    def hide(request: HideRequest) -> dict[str, Any]:
        try:
            result = engine.hide(
                request.prompt,
                request.secret,
                _params(request, defaults),
                complete_sent=request.complete_sent,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("hide failed")
            raise HTTPException(status_code=500, detail=f"hide failed: {exc}") from exc
        result = _accepted_quality(result, request.quality_max_words)
        if result["is_truncated"] or not result["quality_passed"]:
            raise HTTPException(
                status_code=422,
                detail={"reason": "quality_or_capacity_failure", "best_candidate": result},
            )
        return result

    @app.post("/reveal")
    def reveal(request: RevealRequest) -> dict[str, Any]:
        if request.effective_prompt_hash not in (None, engine.prompt_hash(request.prompt)):
            raise HTTPException(status_code=400, detail="effective prompt hash mismatch")
        try:
            result = engine.reveal(
                request.prompt,
                request.stegotext,
                request.stego_token_ids,
                _params(request, defaults),
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("reveal failed")
            raise HTTPException(status_code=500, detail=f"reveal failed: {exc}") from exc
        result["context_seed"] = request.context_seed
        return result

    @app.post("/capacity_probe")
    def capacity_probe(request: CapacityRequest) -> dict[str, Any]:
        params = _params(request, defaults)
        trials: list[dict[str, Any]] = []
        for payload_bits in sorted(set(request.payload_bits_candidates)):
            try:
                secret = deterministic_secret(payload_bits, request.payload_seed)
                hidden = _accepted_quality(
                    engine.hide(
                        request.prompt,
                        secret,
                        params,
                        complete_sent=request.complete_sent,
                    ),
                    request.quality_max_words,
                )
                revealed = engine.reveal(
                    request.prompt, hidden["stegotext"], hidden["stego_token_ids"], params
                )
                success = (
                    not hidden["is_truncated"]
                    and hidden["quality_passed"]
                    and revealed["decode_ok"]
                    and revealed["secret"] == secret
                )
                trials.append(
                    {
                        **hidden,
                        "success": success,
                        "decode_ok": revealed["decode_ok"],
                        "payload_bits": payload_bits,
                        "payload_bits_exact": payload_bits,
                        "header_bits": HEADER_BITS,
                        "total_used_bits": hidden["used_bits"],
                        "total_target_bits": hidden["target_bits"],
                        "word_count": hidden["quality_metrics"]["word_count"],
                    }
                )
            except Exception as exc:
                trials.append({"success": False, "payload_bits": payload_bits, "error": str(exc)})
        successes = [trial for trial in trials if trial.get("success")]
        best = max(successes, key=lambda row: int(row["payload_bits"]), default=None)
        return {"trials": trials, "best_success": best, "params_used": params.as_dict()}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--server-url", default="http://127.0.0.1:8082")
    parser.add_argument("--server-model", required=True)
    parser.add_argument("--server-version", required=True)
    parser.add_argument("--vocab-size", type=int, default=248320)
    parser.add_argument("--eos-token-id", type=int, default=248046)
    parser.add_argument("--n-probs", type=int, default=512)
    parser.add_argument("--egs-mode", choices=["block", "huffman"], default="huffman")
    parser.add_argument("--threshold", type=float, default=0.005)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--temperature-alpha", type=float, default=1.25)
    parser.add_argument("--max-bpw", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    import uvicorn

    args = parse_args()
    model = LlamaServerModel(
        args.server_url,
        vocab_size=args.vocab_size,
        eos_token_id=args.eos_token_id,
        n_probs=args.n_probs,
    )
    engine = OfficialZglsEngine(model, model_name=args.server_model, version=args.server_version)
    defaults = EgsParameters(
        mode=args.egs_mode,
        threshold=args.threshold,
        temperature=args.temperature,
        temperature_alpha=args.temperature_alpha,
        max_bpw=args.max_bpw,
        max_new_tokens=args.max_new_tokens,
    )
    uvicorn.run(create_app(engine, defaults), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
