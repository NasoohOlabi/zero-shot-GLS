from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import llama_server
from llama_server import LlamaServerModel


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.ok = True

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


def test_adapter_builds_sparse_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "probs": [
            {
                "top_logprobs": [
                    {"id": 2, "logprob": math.log(0.75)},
                    {"id": 4, "logprob": math.log(0.25)},
                ]
            }
        ]
    }
    monkeypatch.setattr(llama_server.requests, "post", lambda *args, **kwargs: FakeResponse(payload))
    model = LlamaServerModel("http://server", vocab_size=6, eos_token_id=5)
    logits = model(input_ids=torch.tensor([[1, 3]])).logits[0, -1]
    assert torch.softmax(logits, dim=-1)[2].item() == pytest.approx(0.75)
    assert torch.softmax(logits, dim=-1)[4].item() == pytest.approx(0.25)
    assert torch.isneginf(logits[0])


def test_top_probability_parser_accepts_legacy_name() -> None:
    result = {"completion_probabilities": [{"top_probs": [{"id": 1, "prob": 1.0}]}]}
    assert LlamaServerModel._top_probabilities(result) == [{"id": 1, "prob": 1.0}]


def test_apply_template_returns_formatted_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        llama_server.requests,
        "post",
        lambda *args, **kwargs: FakeResponse({"prompt": "<user>Hello</user><assistant>"}),
    )
    model = LlamaServerModel("http://server", vocab_size=6, eos_token_id=5)
    assert model.apply_template("Hello") == "<user>Hello</user><assistant>"
