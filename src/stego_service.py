"""Versioned HTTP-service core around the official ZGLS EGS codec."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from typing import Any

import torch
from bitstring import BitStream, ConstBitStream

import hide_extract
from llama_server import LlamaServerModel

HEADER_BITS = 16
MAX_PAYLOAD_BYTES = 2**HEADER_BITS - 1
SERVICE_VERSION = "zgls-http-v1"


def frame_secret(secret: str) -> ConstBitStream:
    payload = secret.encode("utf-8")
    if not payload:
        raise ValueError("secret must be non-empty")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(f"secret too large: {len(payload)} bytes (max={MAX_PAYLOAD_BYTES})")
    return ConstBitStream(uint=len(payload), length=HEADER_BITS) + ConstBitStream(bytes=payload)


def unframe_secret(bits: ConstBitStream) -> tuple[str, int]:
    stream = ConstBitStream(bits)
    stream.pos = 0
    if len(stream) < HEADER_BITS:
        raise ValueError(f"incomplete payload header: need {HEADER_BITS}, got {len(stream)}")
    payload_bytes = stream.peek(f"uint:{HEADER_BITS}")
    needed = HEADER_BITS + payload_bytes * 8
    if len(stream) < needed:
        raise ValueError(f"incomplete payload bits: need {needed}, got {len(stream)}")
    payload = stream[HEADER_BITS:needed].bytes
    try:
        return payload.decode("utf-8"), payload_bytes
    except UnicodeDecodeError as exc:
        raise ValueError("decoded payload is not valid UTF-8") from exc


def quality_metrics(text: str, *, max_words: int) -> dict[str, Any]:
    words = re.findall(r"\b[\w'-]+\b", text.lower(), flags=re.UNICODE)
    counts = {word: words.count(word) for word in set(words)}
    repeats = sum(max(0, count - 1) for count in counts.values())
    single_share = max(counts.values(), default=0) / max(1, len(words))
    bigrams = list(zip(words, words[1:]))
    bigram_counts = {pair: bigrams.count(pair) for pair in set(bigrams)}
    return {
        "word_count": len(words),
        "repetition_ratio": repeats / max(1, len(words)),
        "single_token_share": single_share,
        "max_bigram_repeat": max(bigram_counts.values(), default=0),
        "decode_ready": bool(text.strip()),
        "within_word_limit": len(words) <= max_words,
    }


@dataclass(frozen=True)
class EgsParameters:
    mode: str = "huffman"
    threshold: float = 0.005
    temperature: float = 1.0
    temperature_alpha: float = 1.25
    max_bpw: int = 2
    max_new_tokens: int = 256

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "threshold": self.threshold,
            "temperature": self.temperature,
            "temperature_alpha": self.temperature_alpha,
            "max_bpw": self.max_bpw,
            "max_new_tokens": self.max_new_tokens,
        }


class OfficialZglsEngine:
    """Own the remote model adapter and run official hide/extract functions."""

    def __init__(self, model: LlamaServerModel, *, model_name: str, version: str) -> None:
        self.model = model
        self.model_name = model_name
        self.version = version

    @staticmethod
    def context_seed(prompt: str, secret: str) -> int:
        digest = hashlib.sha256(f"{prompt}\0{secret}".encode()).digest()
        return int.from_bytes(digest[:4], "big")

    def effective_prompt(self, prompt: str) -> str:
        return self.model.apply_template(prompt)

    def prompt_hash(self, prompt: str) -> str:
        return hashlib.sha256(self.effective_prompt(prompt).encode()).hexdigest()

    def hide(
        self, prompt: str, secret: str, params: EgsParameters, *, complete_sent: bool = False
    ) -> dict[str, Any]:
        bits = frame_secret(secret)
        effective_prompt = self.effective_prompt(prompt)
        prompt_tokens = self.model.tokenize(effective_prompt, add_special=True)
        prompt_ids = torch.tensor([prompt_tokens], dtype=torch.long)
        out_ids, truncated, used_bits, ppl = hide_extract.hide_bits_with_prompt_ids_by_egs(
            self.model,
            prompt_ids,
            BitStream(bits),
            mode=params.mode,
            threshold=params.threshold,
            temperature=params.temperature,
            temperature_alpha=params.temperature_alpha,
            max_bpw=params.max_bpw,
            max_new_tokens=params.max_new_tokens,
            complete_sent=complete_sent,
        )
        stego_tokens = [int(item) for item in out_ids[0, len(prompt_tokens) :].tolist()]
        if stego_tokens and stego_tokens[-1] == self.model.config.eos_token_id:
            stego_tokens.pop()
        stegotext = self.model.detokenize(stego_tokens)
        return {
            "stegotext": stegotext,
            "stego_token_ids": stego_tokens,
            "context_seed": self.context_seed(prompt, secret),
            "effective_prompt_hash": hashlib.sha256(effective_prompt.encode()).hexdigest(),
            "used_bits": int(used_bits),
            "target_bits": len(bits),
            "bpw_estimate": len(bits) / max(1, len(stego_tokens)),
            "payload_bytes": len(secret.encode("utf-8")),
            "is_truncated": bool(truncated),
            "ppl": float(ppl),
            "mode": params.mode,
            "params_used": params.as_dict(),
        }

    def reveal(
        self, prompt: str, stegotext: str, stego_token_ids: list[int] | None, params: EgsParameters
    ) -> dict[str, Any]:
        effective_prompt = self.effective_prompt(prompt)
        prompt_tokens = self.model.tokenize(effective_prompt, add_special=True)
        stego_tokens = stego_token_ids or self.model.tokenize(stegotext, add_special=False)
        prompt_ids = torch.tensor([prompt_tokens], dtype=torch.long)
        hide_ids = torch.tensor([prompt_tokens + stego_tokens], dtype=torch.long)
        bits, path_ok = hide_extract.extract_bits_with_prompt_ids_by_egs(
            self.model,
            prompt_ids,
            hide_ids,
            mode=params.mode,
            threshold=params.threshold,
            temperature=params.temperature,
            temperature_alpha=params.temperature_alpha,
            max_bpw=params.max_bpw,
        )
        secret, payload_bytes = unframe_secret(bits)
        return {
            "secret": secret,
            "payload_bytes": payload_bytes,
            "decode_ok": True,
            "raw_bits_len": len(bits),
            "warnings": [] if path_ok else ["trailing completion left the extractor path"],
            "effective_prompt_hash": hashlib.sha256(effective_prompt.encode()).hexdigest(),
            "mode": params.mode,
            "params_used": params.as_dict(),
        }


def deterministic_secret(payload_bits: int, seed: int) -> str:
    if payload_bits <= 0 or payload_bits % 8:
        raise ValueError("payload bit candidates must be positive multiples of 8")
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    rng = random.Random(seed ^ payload_bits)
    return "".join(rng.choice(alphabet) for _ in range(payload_bits // 8))
