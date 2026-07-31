from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "evaluate"))

import zgls_api
from zgls_api import (
    CapacityTrialResult,
    HEADER_BITS,
    HideResult,
    RevealResult,
    SampleConfig,
    ZGLSClient,
    ZGLSConfig,
    best_capacity_success,
    bits_to_payload,
    bits_to_payload_bits,
    bootstrap_ci,
    bootstrap_kld_ci,
    bytes_to_base64,
    compute_metrics,
    kld_from_counts,
    payload_bits_to_bits,
    payload_to_bits,
    quality_pass,
    repetition_metrics,
)


def test_payload_roundtrip_utf8_without_header():
    bits = payload_to_bits("cafe")
    decoded, byte_len = bits_to_payload(bits, len(bits))
    assert decoded == "cafe"
    assert byte_len == len("cafe".encode("utf-8"))
    payload_bits, payload_len = bits_to_payload_bits(bits, len(bits))
    assert payload_len == 32
    assert len(payload_bits) == 32
    assert len(bits) == payload_len


@pytest.mark.parametrize("payload_len", [1, 11, 12, 13])
def test_payload_roundtrip_non_byte_aligned_bits_without_header(payload_len):
    payload = ("10" * payload_len)[:payload_len]
    bits = payload_bits_to_bits(payload)
    recovered, recovered_len = bits_to_payload_bits(bits, payload_len)
    assert recovered == payload
    assert recovered_len == payload_len
    assert len(bits) == payload_len
    assert HEADER_BITS == 0


def test_bootstrap_ci_is_deterministic():
    first = bootstrap_ci([1, 2, 3, 4], iters=100, seed=7)
    second = bootstrap_ci([1, 2, 3, 4], iters=100, seed=7)
    assert first == second
    assert first["count"] == 4
    assert first["mean"] == pytest.approx(2.5)


def test_kld_smoothing_avoids_infinity_for_disjoint_vocabularies():
    value = kld_from_counts({"a": 3}, {"b": 3}, alpha=1e-6)
    assert math.isfinite(value)
    assert value > 0


def test_bootstrap_kld_ci_is_deterministic():
    first = bootstrap_kld_ci(["red blue", "red"], ["green yellow"], iters=50, seed=11)
    second = bootstrap_kld_ci(["red blue", "red"], ["green yellow"], iters=50, seed=11)
    assert first == second
    assert first["kld_symmetric"] is not None
    assert first["ci_low"] is not None


def test_compute_metrics_counts_failures():
    metrics = compute_metrics(
        [
            {"success": True, "ppl": 2.0, "stegotext": "one two"},
            {"success": False, "error_category": "quality_gate_failed"},
        ],
        cover_texts=["one three"],
        bootstrap_iters=20,
        seed=1,
    )
    assert metrics.sample_count == 2
    assert metrics.success_count == 1
    assert metrics.failure_count == 1
    assert metrics.failure_rate == pytest.approx(0.5)


def test_quality_gate_rejects_prompt_and_control_artifacts():
    bad_text = "Your task is to output similar input.</OUTPUT><|im_end|>"
    metrics = repetition_metrics(bad_text)
    assert metrics["structural_artifact_count"] > 0
    assert metrics["prompt_echo_count"] > 0
    assert not quality_pass(
        metrics,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )


def test_quality_gate_rejects_mojibake_but_accepts_typography():
    mojibake = repetition_metrics("It is not about the money anymoreâ€”it is about being seen.")
    assert mojibake["mojibake_artifact_count"] > 0
    assert not quality_pass(
        mojibake,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    # Typographic punctuation is folded to ASCII before scoring instead of
    # being rejected as "non-ASCII".
    typography = repetition_metrics("It is not about the money anymore—it is about being seen.")
    assert typography["has_non_ascii"] == 0
    assert typography["replacement_char_count"] == 0
    assert quality_pass(
        typography,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    # Remaining non-ASCII stays visible as a diagnostic without gating.
    accented = repetition_metrics("We met at the café near the station and talked for an hour.")
    assert accented["has_non_ascii"] == 1
    assert quality_pass(
        accented,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )


def test_quality_gate_rejects_replacement_and_control_characters():
    broken = repetition_metrics("The ending was quiet and it stayed with me for a� while.")
    assert broken["replacement_char_count"] == 1
    assert not quality_pass(
        broken,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    # Ordinary layout whitespace is not encoding breakage.
    wrapped = repetition_metrics("The ending was quiet\nand it stayed with me for a while.")
    assert wrapped["replacement_char_count"] == 0
    assert quality_pass(
        wrapped,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )


def test_quality_gate_rejects_malformed_joins_and_repeated_bigrams():
    malformed = repetition_metrics(
        "The scene was fine., The scene was fine too."
    )
    assert malformed["malformed_punctuation_count"] > 0
    assert not quality_pass(
        malformed,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    joined = repetition_metrics(
        "It takes on a beautiful appearance FYThere is truly a strange join."
    )
    assert joined["malformed_punctuation_count"] > 0
    assert not quality_pass(
        joined,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    # Two or three repeats of a bigram are normal English and now pass; only
    # degenerate repetition is rejected.
    repeated_bigram = repetition_metrics(
        "You can watch it over and over and find more jokes over and over."
    )
    assert repeated_bigram["max_bigram_repeat"] == 3
    assert quality_pass(
        repeated_bigram,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    degenerate_bigram = repetition_metrics(
        "I watched it again and again and again and again and again yesterday."
    )
    assert degenerate_bigram["max_bigram_repeat"] > 3
    assert not quality_pass(
        degenerate_bigram,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )


def test_quality_gate_word_ceiling_is_configurable_for_capacity():
    # The default ceiling is now 60 words; 45-word comments are ordinary human
    # writing and must pass without an override.
    typical = repetition_metrics(" ".join(f"word{i}" for i in range(45)) + ".")
    assert typical["word_count"] == 45
    assert quality_pass(
        typical,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )

    text = " ".join(f"word{i}" for i in range(75)) + "."
    metrics = repetition_metrics(text)
    assert metrics["word_count"] == 75
    assert not quality_pass(
        metrics,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )
    assert quality_pass(
        metrics,
        max_words=90,
        max_repetition_ratio=0.65,
        max_single_token_share=0.35,
    )


# Hand-written comments in the register this gate is supposed to accept:
# contractions, typographic apostrophes and ellipses, em dashes, bigrams such as
# "of the" and "I think" repeating inside one comment, and lengths from ten to
# fifty-odd words. The audited benchmark run rejected 23.3% of 914 real human
# Reddit comments, which is what made the gate a measurement problem rather than
# a quality control; the recalibrated gate has to accept nearly all of these.
HUMAN_COMMENT_CORPUS = [
    "I tried this last winter and it worked fine, but you really do need to let it rest overnight or the texture comes out weird.",
    "Honestly the best part of the movie was the sound design, and the worst part of the movie was pretty much every line of dialogue.",
    "Not gonna lie, I clicked on this expecting a total disaster and came away kind of impressed.",
    "My landlord pulled the same thing last year… turns out he was legally required to give sixty days notice and just hoped nobody would bother checking.",
    "I think it really depends on the group. I think most people just want someone to tell them where to be and when.",
    "Ten years later and I still can’t get through the third act without crying like an idiot.",
    "That’s an awful lot of money for something you’re realistically going to use twice and then leave in a cupboard.",
    "The documentation is fine once you already know what you’re looking for, which is sort of the whole problem with it.",
    "We drove out there on a Saturday and the queue was already around the block — worth it for the bread, not for the coffee.",
    "Same, I gave up after the second season. The writing just fell off a cliff and nobody involved seemed to notice.",
    "You’re not wrong, but I’d push back a little on the idea that everyone has the time or the money to do that.",
    "My grandmother made this every Christmas and I have never once managed to get the pastry right. Something about her oven, maybe.",
    "It’s wild how quickly that turned around. Six months ago everyone in here was calling it dead and now it’s the default recommendation.",
    "Depends what you mean by cheap. Cheap as in under a hundred quid, or cheap as in you’ll be replacing it next year?",
    "I’ve been using it daily for about eight months now and the battery is the only thing I’d actually complain about.",
    "The trick is to salt the water way more than feels reasonable. Like, uncomfortably more. Everything else is just details.",
    "Honestly? I liked it. Not going to defend it as high art, but I had a good time and that counts for something.",
    "This is the third time this month the trains have been cancelled on that line and nobody at the company will give a straight answer.",
    "I work in this field and most of what gets posted about it is either ten years out of date or straight-up invented.",
    "Fair enough, though I’d argue the original still holds up better than people give it credit for.",
    "Buy once, cry once. I spent way too long buying cheap versions of the same tool before I finally learned that lesson.",
    "My cat does exactly this and the vet said it’s completely normal, which was reassuring right up until the bill arrived.",
    "There’s a decent chance you just got a bad unit. Mine has been flawless for two years, and I’m not exactly gentle with it.",
    "The pacing in the middle third is rough, I’ll give you that, but the ending pulled it back for me.",
    "People keep saying the book is better and they’re right, but the film does one or two things the book never managed.",
    "I moved here from a much bigger city and the thing that surprised me most was how early everything closes on a Sunday.",
    "Genuinely one of the best decisions I’ve made. Took about a year to feel normal again, but I’d do it all over.",
    "If it were that simple somebody would have done it already. Usually when something looks obvious there’s a boring regulatory reason it isn’t.",
    "Try turning off the automatic updates first. Nine times out of ten that’s what’s eating your bandwidth in the background.",
    "I don’t think that’s quite fair. The staff there are doing their best with a system that was clearly designed by someone who has never had to use it.",
    "Lived there for six years. It’s a great place to be twenty-five and a fairly miserable place to be thirty-five.",
    "This whole thread is a good reminder that most arguments online are two people using the same word to mean different things.",
    "Ordered on a Tuesday, arrived on a Friday, packaging was destroyed but the contents were fine. Would probably order again.",
    "My partner and I have had this exact argument about four times now and we still haven’t reached anything like a conclusion.",
    "Sure, but that assumes people are reading the terms, and I have never in my life met anyone who reads the terms.",
    "The soundtrack alone is worth the price. I still put it on when I’m working and I finished the game back in 2019.",
    "Weirdly enough the cheap one from the supermarket has outlasted both of the expensive ones I bought before it.",
    "I gave this a proper go for a month. Some of it stuck, most of it didn’t, and honestly that’s still a win.",
    "It’s not that the rules are bad, it’s that they’re enforced completely at random depending on who happens to be working.",
    "Every single time I think I’ve understood the timeline, someone posts a screenshot that makes me think I’ve understood nothing at all.",
    "Take the train if you can. The drive isn’t bad in theory but you will spend an hour of it staring at the same roundabout.",
    "She told me she’d call back within two working days and that was, checking my notes here, roughly five weeks ago.",
    "As someone who did this for a living for a decade: the answer is almost always more sleep and slightly less coffee.",
    "Honestly the thing nobody tells you is how much of the work is just waiting around for someone else to reply to an email.",
    "I’d hold off until after the sales. Prices on that model have dropped every January for the last three years running.",
    "Ha, this is exactly what happened to me last month.",
    "I keep meaning to cancel it… and then every month I don’t, and another payment quietly goes out.",
    "The recipe works — I’ve made it twice — but you have to halve the sugar unless you actively enjoy toothache.",
    "They kept calling it a “minor delay” while people slept on the floor of the terminal for two nights.",
    "I want to push back on the framing a little, because I think the comparison only works if you ignore the fact that one of these was built over fifteen years with public money and the other has existed for about eighteen months and still doesn’t have a working search box.",
]


def test_quality_gate_accepts_ordinary_human_comments():
    # Calibration, not regression: the gate is only useful if the rate at which
    # it rejects human writing is close to zero.
    assert len(HUMAN_COMMENT_CORPUS) >= 40
    rejected = [
        text
        for text in HUMAN_COMMENT_CORPUS
        if not quality_pass(
            repetition_metrics(text),
            max_repetition_ratio=0.65,
            max_single_token_share=0.35,
        )
    ]
    rejection_rate = len(rejected) / len(HUMAN_COMMENT_CORPUS)
    assert rejection_rate < 0.05, f"gate rejected {len(rejected)} human comments: {rejected}"


def test_quality_gate_calibration_regressions_stay_fixed():
    def passes(text: str) -> bool:
        return quality_pass(
            repetition_metrics(text),
            max_repetition_ratio=0.65,
            max_single_token_share=0.35,
        )

    # A typographic apostrophe was 30 of the non-ASCII codepoints in the audited
    # rejections, and a repeated "of the" was the single largest rejection cause.
    assert passes("I don’t think that’s the point anybody was actually making here.")
    assert passes("The end of the film undercuts the whole point of the book, which is a shame.")

    # Genuine breakage still fails.
    assert not passes("The ending was quiet and it stayed with me for a� while afterwards.")
    assert not passes(
        "<think>The user wants a movie comment.</think> The ending was quiet and it stayed with me."
    )


def make_capacity_trial(payload_bits: int, success: bool, word_count: int) -> CapacityTrialResult:
    return CapacityTrialResult(
        payload_bits=payload_bits,
        payload_bytes=math.ceil(payload_bits / 8),
        payload_bits_exact=payload_bits,
        header_bits=HEADER_BITS,
        total_target_bits=payload_bits,
        total_used_bits=payload_bits,
        used_bits=payload_bits,
        success=success,
        decode_ok=success,
        secret_matches=success,
        quality_passed=success,
        word_count=word_count,
        stegotext="ok.",
        stego_token_ids=[],
        context_seed=1,
        effective_prompt_hash="hash",
        is_truncated=False,
        ppl=1.0,
        quality_metrics={},
        failure_reason=None if success else "quality_gate_failed",
        warnings=[],
        mode="huffman",
        params_used={},
    )


def test_capacity_accounting_and_best_success():
    small = make_capacity_trial(8, True, 18)
    failed_large = make_capacity_trial(64, False, 39)
    medium = make_capacity_trial(24, True, 25)
    assert medium.header_bits == 0
    assert medium.total_target_bits == medium.payload_bits_exact
    assert best_capacity_success([small, failed_large, medium]) == medium


def test_generate_samples_reveal_uses_headerless_payload_length():
    client = ZGLSClient.__new__(ZGLSClient)
    client.cover_text = ["one two three four five six seven eight."]
    client.tokenizer = None
    reveal_payload_lengths: list[int | None] = []

    def hide(**kwargs):
        return HideResult(
            stegotext="A simple clean sentence with enough distinct words today.",
            stego_token_ids=[1, 2, 3],
            context_seed=123,
            effective_prompt_hash="hash",
            used_bits=8,
            target_bits=8,
            bpw_estimate=1.0,
            payload_bytes=1,
            payload_bits=8,
            header_bits=HEADER_BITS,
            total_target_bits=8,
            total_used_bits=8,
            is_truncated=False,
            ppl=1.0,
            quality_passed=True,
            quality_metrics={},
            mode="huffman",
            params_used={},
        )

    def reveal(**kwargs):
        reveal_payload_lengths.append(kwargs.get("payload_bits_len"))
        return RevealResult(
            secret="x",
            payload_bytes=1,
            payload_bits="01111000",
            payload_bits_len=kwargs.get("payload_bits_len"),
            decode_ok=True,
            raw_bits_len=8,
            warnings=[],
            context_seed=123,
            effective_prompt_hash="hash",
            mode="huffman",
            params_used={},
        )

    client.hide = hide
    client.reveal = reveal

    result = ZGLSClient.generate_samples(
        client,
        SampleConfig(
            prompts=["Write one sentence."],
            secrets=["x"],
            min_samples=1,
            max_samples=1,
            bootstrap_iters=1,
        ),
    )

    assert reveal_payload_lengths == [8]
    assert result.samples[0]["roundtrip_ok"]


def test_hide_raw_base64_payload_returns_exact_partial_remainder(monkeypatch):
    class TokenizerOutput:
        input_ids = torch.tensor([[10, 11]], dtype=torch.long)

    class FakeTokenizer:
        def __call__(self, text, return_tensors):
            assert text == "complete prompt"
            assert return_tensors == "pt"
            return TokenizerOutput()

        def decode(self, token_ids):
            assert token_ids == [99, 100]
            return "Partial stego text."

    class FakeModel:
        device = torch.device("cpu")

    def fake_hide_bits(**kwargs):
        assert kwargs["bits"].bin == "0100000101000010"
        prompt_ids = kwargs["prompt_ids"]
        suffix = torch.tensor([[99, 100]], dtype=torch.long)
        return torch.cat([prompt_ids, suffix], dim=1), True, 9, 1.0

    monkeypatch.setattr(zgls_api.hide_extract, "hide_bits_with_prompt_ids_by_egs", fake_hide_bits)

    client = ZGLSClient.__new__(ZGLSClient)
    client.cfg = ZGLSConfig(quality_max_retries=0)
    client.tokenizer = FakeTokenizer()
    client.model = FakeModel()

    result = ZGLSClient.hide(
        client,
        prompt="complete prompt",
        payload_base64=bytes_to_base64(b"AB"),
        max_new_tokens=2,
        allow_partial=True,
        enforce_quality=False,
    )

    assert result.stegotext == "Partial stego text."
    assert result.embedded_bits == 9
    assert not result.fully_embedded
    assert result.remaining_bits == "1000010"
    assert result.remaining_bits_len == 7
    assert result.remaining_payload_base64 is None
    assert result.payload_base64 == bytes_to_base64(b"AB")


def test_http_models_expose_benchmark_overrides():
    sys.path.append(str(ROOT / "scripts"))
    from stego_api_server import (
        CapacityProbeRequest,
        CapacityProbeResponse,
        HideRequest,
        HideResponse,
        RevealRequest,
    )

    hide_schema = (
        HideRequest.model_json_schema()
        if hasattr(HideRequest, "model_json_schema")
        else HideRequest.schema()
    )
    hide_response_schema = (
        HideResponse.model_json_schema()
        if hasattr(HideResponse, "model_json_schema")
        else HideResponse.schema()
    )
    reveal_schema = (
        RevealRequest.model_json_schema()
        if hasattr(RevealRequest, "model_json_schema")
        else RevealRequest.schema()
    )
    capacity_schema = (
        CapacityProbeRequest.model_json_schema()
        if hasattr(CapacityProbeRequest, "model_json_schema")
        else CapacityProbeRequest.schema()
    )
    capacity_response_schema = (
        CapacityProbeResponse.model_json_schema()
        if hasattr(CapacityProbeResponse, "model_json_schema")
        else CapacityProbeResponse.schema()
    )
    for field in (
        "secret",
        "payload_base64",
        "payload_bits",
        "allow_partial",
        "enforce_quality",
        "max_new_tokens",
        "quality_max_retries",
        "quality_max_words",
        "threshold",
        "temperature",
        "temperature_alpha",
        "max_bpw",
    ):
        assert field in hide_schema["properties"]
    for field in (
        "embedded_bits",
        "fully_embedded",
        "remaining_bits_len",
        "remaining_bits",
        "payload_base64",
        "remaining_payload_base64",
    ):
        assert field in hide_response_schema["properties"]
    for field in ("payload_bits_len", "threshold", "temperature", "temperature_alpha", "max_bpw"):
        assert field in reveal_schema["properties"]
    for field in (
        "prompt",
        "payload_bits",
        "max_words",
        "payload_bits_candidates",
        "initial_payload_bits",
        "payload_seed",
        "quality_max_retries",
        "threshold",
        "temperature",
        "temperature_alpha",
        "max_bpw",
    ):
        assert field in capacity_schema["properties"]
    for field in ("best_success", "trials", "params_used"):
        assert field in capacity_response_schema["properties"]


def test_ppl_loader_rejects_invalid_by_default(tmp_path):
    import ppl

    path = tmp_path / "ppl.csv"
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["ppl"])
        writer.writeheader()
        writer.writerow({"ppl": "3.0"})
        writer.writerow({"ppl": "bad"})

    with pytest.raises(ValueError):
        ppl.load_ppl_values(str(path), "ppl", drop_invalid=False)
    assert ppl.load_ppl_values(str(path), "ppl", drop_invalid=True) == [3.0]
