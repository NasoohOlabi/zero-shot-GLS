"""Minimal Hugging Face-like adapter for llama.cpp's native HTTP server."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import requests
import torch
from transformers import PretrainedConfig


class LlamaServerModel:
    """Expose tokenization, logits, and generation through a llama.cpp server."""

    def __init__(
        self,
        base_url: str,
        *,
        vocab_size: int,
        eos_token_id: int,
        n_probs: int = 512,
        timeout_seconds: int = 3600,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.vocab_size = vocab_size
        self.device = torch.device("cpu")
        self.config = PretrainedConfig(eos_token_id=eos_token_id, pad_token_id=eos_token_id)
        self.n_probs = n_probs
        self.timeout_seconds = timeout_seconds

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            f"{self.base_url}{endpoint}", json=payload, timeout=self.timeout_seconds
        )
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise RuntimeError(f"Unexpected llama-server response from {endpoint}")
        return result

    def health(self) -> bool:
        try:
            response = requests.get(f"{self.base_url}/health", timeout=10)
            return response.ok and response.json().get("status") == "ok"
        except (requests.RequestException, ValueError, AttributeError):
            return False

    def tokenize(self, text: str, *, add_special: bool) -> list[int]:
        result = self._post(
            "/tokenize", {"content": text, "add_special": add_special, "parse_special": True}
        )
        tokens = result.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(item, int) for item in tokens):
            raise RuntimeError("llama-server /tokenize omitted integer tokens")
        return tokens

    def detokenize(self, tokens: list[int]) -> str:
        result = self._post("/detokenize", {"tokens": tokens})
        content = result.get("content")
        if not isinstance(content, str):
            raise RuntimeError("llama-server /detokenize omitted content")
        return content

    def apply_template(self, prompt: str) -> str:
        result = self._post(
            "/apply-template",
            {
                "messages": [{"role": "user", "content": prompt}],
                "add_generation_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        formatted = result.get("prompt")
        if not isinstance(formatted, str) or not formatted:
            raise RuntimeError("llama-server /apply-template omitted prompt")
        return formatted

    @staticmethod
    def _top_probabilities(result: dict[str, Any]) -> list[dict[str, Any]]:
        rows = result.get("probs") or result.get("completion_probabilities")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
            raise RuntimeError("llama-server response omitted token probabilities")
        first = rows[0]
        top = first.get("top_logprobs") or first.get("top_probs")
        if not isinstance(top, list):
            raise RuntimeError("llama-server response omitted top probabilities")
        return [item for item in top if isinstance(item, dict)]

    def _completion(self, prompt: list[int], n_predict: int, *, n_probs: int) -> dict[str, Any]:
        return self._post(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": n_predict,
                "n_probs": n_probs,
                "min_keep": n_probs,
                "temperature": -1,
                "samplers": ["temperature"],
                "return_tokens": True,
                "cache_prompt": False,
                "seed": 42,
            },
        )

    def __call__(self, *, input_ids: torch.Tensor) -> Any:
        prompt = [int(item) for item in input_ids[0].tolist()]
        top = self._top_probabilities(self._completion(prompt, 1, n_probs=self.n_probs))
        logits = torch.full((self.vocab_size,), -math.inf, dtype=torch.float64)
        for item in top:
            token_id = item.get("id")
            value = item.get("logprob")
            if value is None and isinstance(item.get("prob"), (int, float)):
                value = math.log(max(float(item["prob"]), 1e-300))
            if isinstance(token_id, int) and isinstance(value, (int, float)):
                logits[token_id] = float(value)
        return SimpleNamespace(logits=logits.view(1, 1, -1))

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        max_new_tokens = int(kwargs.get("generation_config").max_new_tokens)
        prompt = [int(item) for item in input_ids[0].tolist()]
        result = self._completion(prompt, max_new_tokens, n_probs=0)
        tokens = result.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(item, int) for item in tokens):
            raise RuntimeError("llama-server completion omitted generated tokens")
        return torch.tensor([prompt + tokens], dtype=torch.long)
