You are working in the deployed ZGLS service repo at D:\Master\code\stego\zero-shot-GLS on this ASUS GPU host. This is the live server that backs http://127.0.0.1:9000 (and LAN :9000 if bound to 0.0.0.0). Work only in this repo for gate changes. Sibling D:\Master\code\stego\stego-side-wing is the authoritative comparison/runner checkout — do not treat any old D:\Master\code\stego-side-wing or D:\Master\code\zero-shot\zero-shot-GLS path as live.

## Why

A 554-sample benchmark against this server reported a 45% failure rate for the ZGLS baseline. An audit of the results traced most of it to this repo's quality gate rejecting ordinary English, not to any encoding limitation. Evidence, from contrasting the 304 accepted against the 133 gate-rejected samples:

- `has_non_ascii == 0` rejected 28 samples. Every non-ASCII codepoint across all 133 rejections was a typographic apostrophe or ellipsis (U+2019 x30, U+2026 x8, U+201D, U+201C). There was no mojibake at all.
- `max_bigram_repeat <= 1` rejected 76 samples. It fails any comment where one word-bigram ("of the") appears twice.
- `max_words = 40` rejected 19.

Applying just those rules to 914 real human Reddit comments from the same run rejects 23.3% of them. A gate that rejects a quarter of human writing is measuring style, not defects.

## Scope — do exactly these, nothing else

The gate is `repetition_metrics` and `quality_pass` in `src/zgls_api.py` (around lines 484-548). Read them first.

### 1. Recalibrate thresholds

- **Non-ASCII:** stop rejecting on `has_non_ascii`. Before scoring, NFKC-normalize the text and fold typographic punctuation to ASCII: U+2018/U+2019 -> `'`, U+201C/U+201D -> `"`, U+2026 -> `...`, U+2013/U+2014 -> `-`, U+00A0 -> space. Then reject only on genuine breakage: add a `replacement_char_count` metric counting U+FFFD and Unicode category Cc control characters, and fail when it is > 0. Keep `has_non_ascii` in the returned metrics as a diagnostic, but remove it from `quality_pass`.
- **`max_bigram_repeat`:** change the `<= 1` condition to `<= 3`.
- **`max_words`:** default 40 -> 60.
- Leave `repetition_ratio`, `single_token_share`, `structural_artifact_count`, `prompt_echo_count`, `meta_artifact_count`, `malformed_punctuation_count`, `mojibake_artifact_count`, `unbalanced_quote_count`, `terminal_punctuation` and `min_words` exactly as they are. `unbalanced_quote_count` already counts only double quotes, which is correct -- counting single-quote parity would flag every contraction.

### 2. Make the naturalness verdict available without forcing a 422 (purely additive)

In the `/hide` handler, `is_truncated` and a failed quality gate currently both raise 422. Split them:

- A truncation / capacity failure stays a 422. That is a real "could not encode".
- Add an optional request field `strict_quality: bool = True`. When true, behaviour is exactly as today, so no existing caller changes. When false, a naturalness-only failure returns **200** with the stegotext plus `quality_metrics` and `quality_passed` in the body, letting the client decide.
- Always include `quality_metrics` and `quality_passed` in successful responses.

Do not change the EGS codec, sampling, or bit-packing in any way. Prompt and decode configuration only.

### 3. Report provenance from /health

Add to the `/health` response: the current git commit SHA of this repo, and the active gate thresholds (min_words, max_words, max_repetition_ratio, max_single_token_share, and the bigram limit). A benchmark run must be attributable to a specific build.

### 4. Calibration test

Add a test that runs `repetition_metrics` + `quality_pass` over a corpus of at least 40 ordinary human Reddit-style comments (write them yourself; include contractions, curly apostrophes, ellipses, and repeated bigrams like "of the") and asserts the rejection rate is below 5%. Also assert specific regressions stay fixed: a curly apostrophe passes, "of the" twice passes, a genuine U+FFFD fails, and a `<think>` block fails.

Run the repo's existing tests too and make sure you did not break them.

## Rules

- Keep every change in git. Commit each of the four items as its own commit with a message explaining *why*, citing the evidence above. Do not amend, do not force-push, do not push to any remote.
- There are pre-existing uncommitted changes to `src/llama_server.py` and some untracked `.ps1`/`.bat` launcher scripts. Leave them alone; do not stage or commit them.
- Do NOT restart the server or kill any running process. Someone else will redeploy and verify.
- If something in this spec conflicts with what the code actually does, follow the code and say so in your final message rather than guessing.

When done, report: the commit SHAs you created, the measured human-corpus rejection rate before and after, and anything you chose not to do.
