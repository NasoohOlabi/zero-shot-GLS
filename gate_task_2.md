Continue the ZGLS quality-gate work in D:\Master\code\stego\zero-shot-GLS. A previous session was cut off partway. Read `gate_task.md` first for the full background and evidence. Work only in this repo.

## State right now

`git status` shows uncommitted changes to `src/zgls_api.py`, `tests/test_metrics.py`, and `scripts/stego_api_server.py`. Those are item 1 of gate_task.md (threshold recalibration) and they look complete and correct. NOTHING has been committed yet. Leave `src/llama_server.py` and the untracked .ps1/.bat launcher scripts alone.

## What is left

### A. Item 2 of gate_task.md needs NO code change -- verify and confirm only

gate_task.md asked for a new `strict_quality` request field. The code already has this under a different name. Read `scripts/stego_api_server.py` around the `/hide` handler and `src/zgls_api.py` lines ~1020-1090. `HideRequest.enforce_quality` already exists, `HideResponse` already returns `quality_passed` and `quality_metrics`, and at `src/zgls_api.py:1074` the line `if decode_ready and not enforce_quality:` already returns 200 with the metrics instead of raising, while `is_truncated` at :1076 still raises.

Confirm that reading is right by actually looking at the code. Do NOT add a redundant `strict_quality` field. In your final report, state whether `enforce_quality=False` already gives: naturalness failure -> 200 with `quality_passed=false`, and truncation -> still an error. If it does not, describe exactly what it does instead.

### B. Add provenance to /health (item 3)

`ZGLSClient.health()` is at `src/zgls_api.py:872`. It already returns quality_min_words / quality_max_words / quality_max_retries. Add:

- `git_commit`: the current HEAD short SHA of this repo, and a `git_dirty` boolean for whether the working tree has uncommitted changes. Resolve it once at startup or lazily with a cached value -- do not shell out on every health call. If git is unavailable, return null rather than raising.
- The remaining active gate thresholds that are currently invisible: `quality_max_repetition_ratio`, `quality_max_single_token_share`, and the bigram limit (`DEFAULT_MAX_BIGRAM_REPEAT`).

Reason: a benchmark run must be attributable to a specific build and threshold set. Right now a result file cannot tell you which gate produced it.

### C. Calibration test (item 4)

Add to `tests/test_metrics.py` a test that runs `repetition_metrics` + `quality_pass` over a corpus of at least 40 ordinary human Reddit-style comments that you write yourself. Make them realistic: contractions, curly apostrophes, ellipses, em dashes, sentences that repeat a bigram like "of the" or "I think", a range of lengths from ~10 to ~55 words. Assert the rejection rate is below 5%.

Keep the existing targeted regression assertions passing too: curly apostrophe passes, "of the" twice passes, a genuine U+FFFD fails, a `<think>` block fails.

If some of your 40 comments legitimately fail the gate, do not silently rewrite them to pass -- first check whether the failure reveals a real remaining gate problem, and say so in your report.

### D. Commit

Commit as separate logical commits, each message explaining WHY with the evidence from gate_task.md:

1. `src/zgls_api.py` + `scripts/stego_api_server.py` threshold recalibration (non-ASCII -> replacement/control chars, bigram <=1 -> <=3, max_words 40 -> 60).
2. `tests/test_metrics.py` updates that go with it.
3. The /health provenance change.
4. The calibration test.

Do not amend, do not force-push, do not push to any remote. Do not restart the server or kill any process.

## Verify

Run the repo's test suite (find how it is invoked -- likely `python -m pytest tests/ -q`; check for a venv). All tests must pass. If a pre-existing test was already failing before your changes, say so rather than fixing unrelated things.

## Report

Finish with: the commit SHAs you created; the measured human-corpus rejection rate; your finding on A (does `enforce_quality` already do the job); and anything you chose not to do and why.
