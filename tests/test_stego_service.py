from __future__ import annotations

import sys
from pathlib import Path

import pytest
from bitstring import BitStream, ConstBitStream

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stego_service import deterministic_secret, frame_secret, quality_metrics, unframe_secret


def test_payload_frame_round_trip_utf8() -> None:
    framed = frame_secret("hello مرحبا")
    secret, payload_bytes = unframe_secret(framed)
    assert secret == "hello مرحبا"
    assert payload_bytes == len(secret.encode("utf-8"))


def test_unframe_ignores_input_cursor_position() -> None:
    framed = BitStream(frame_secret("hello"))
    framed.pos = len(framed)
    assert unframe_secret(framed) == ("hello", 5)


def test_unframe_rejects_incomplete_payload() -> None:
    framed = frame_secret("hello")
    with pytest.raises(ValueError, match="incomplete payload bits"):
        unframe_secret(ConstBitStream(framed[:-1]))


def test_deterministic_capacity_secret() -> None:
    assert deterministic_secret(64, 42) == deterministic_secret(64, 42)
    assert len(deterministic_secret(64, 42).encode("utf-8")) == 8
    with pytest.raises(ValueError):
        deterministic_secret(63, 42)


def test_quality_metrics_enforce_word_limit() -> None:
    report = quality_metrics("one two two three", max_words=3)
    assert report["word_count"] == 4
    assert report["within_word_limit"] is False
    assert report["repetition_ratio"] == pytest.approx(0.25)
