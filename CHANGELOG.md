# Changelog

## Unreleased
- `--temperature VALUE` / `SHARDEVAL_TEMPERATURE` for model requests
  (default 0.0, flag overrides environment, finite non-negative values
  only, including `--llm-shard` calls). Invalid values fail before
  any request with exit 2.
- 6 new temperature regression tests.

## 0.15.3 — 2026-12-17
- The JSONL loader now rejects empty and whitespace-only task IDs with a
  line-specific error and exit 1 (no traceback), and trims surrounding
  whitespace before duplicate detection. Contributed in #28
  (HarshavardhanreddyR), closing #27.
- 3 new tests (85 total).

## 0.15.2 — 2026-12-17
- The JSONL loader now keeps the first task for each ID and warns on
  stderr when it skips a duplicate, matching the CSV importer.
  Contributed in #25 (kailashji24), closing #24.
- 1 new test (82 total).

## 0.15.1 — 2026-12-16
- `--max-drop` now rejects values outside [0, 1]: `nan`, `inf`, and
  fractions above 1 previously compared false against every drop, so
  the CI gate silently never fired (exit 0 on a 100% drop). Invalid
  values fail at argument parsing, before any model call.
- 2 new tests (81 total).

## 0.15.0 — 2026-12-16
- `--timeout SECONDS` / `SHARDEVAL_TIMEOUT` for model requests
  (default 120s, positive finite values only, invalid values fail
  before any request; applies to `--llm-shard` calls too).
  Contributed in #21 (Surgoz), closing #20.
- 2 new tests (79 total).

## 0.14.0 — 2026-12-16
- `not-regex` scorer: passes when a case-insensitive search finds no
  match, sharing pattern validation with `regex` across JSONL, CSV,
  and promptfoo `not-regex` asserts. Absence alone does not count as
  a premature commit. Contributed in #19 (Surgoz), closing #18.
- 4 new tests (77 total).

## 0.13.0 — 2026-12-16
- `not-contains` scorer: passes when the answer fragment is absent
  from the reply, with the same case-insensitive normalization as
  `contains`; empty or vacuous answers are rejected at load time.
  Works from JSONL and CSV, and promptfoo `not-contains` /
  `not-icontains` asserts now map onto it instead of being skipped.
  Absence alone does not count as a premature commit. Contributed
  in #17 (jarojarojaro-jaro), closing #16.
- 5 new tests (73 total).

## 0.12.0 — 2026-12-16
- `contains-all` hardening: blank or vacuous fragments (a trailing
  `|`, or `"."` which normalizes to empty) are rejected at load time
  instead of passing on no evidence — in JSONL, as skipped CSV rows,
  and as skipped promptfoo asserts (scalar/non-scalar values reported,
  not wrapped). The same check covers `contains-any`. A list `answer`
  without an explicit `scorer` now implies `contains-all`, and each
  report result row carries its `scorer`. Contributed in #9
  (Kadafimuamar).
- 7 new tests (68 total).

## 0.11.0 — 2026-12-16
- `regex` scorer: `answer` is one non-empty Python regular expression,
  searched case-insensitively against the original reply (whitespace
  and punctuation keep their regex meaning), including premature-commit
  detection. Malformed or empty patterns are rejected at load time in
  JSONL, reported as skipped rows in CSV, and reported as skipped
  asserts in promptfoo import (a later supported assert can still be
  used); promptfoo `regex` asserts now map onto it. Use trusted
  patterns only: Python's regex engine has no match timeout.
  Contributed in #13 (Surgoz), closing #12.
- 6 new tests (61 total).

## 0.10.0 — 2026-12-16
- `--version` flag prints the package version and exits 0 without
  loading tasks or needing a model. Contributed in #15
  (AndresBarriosProgramacion26), closing #14.
- 1 new test (55 total).

## 0.9.0 — 2026-12-16
- `--check` pre-flight flag: load a task file (JSONL, CSV, or
  promptfoo) through the normal import path, shard every task with
  the selected sharder, and print id, scorer, and shard count per
  task plus a total — before any model spend. Rule mode needs no
  model or API key; skipped import rows still go to stderr. Exit 2
  naming any task that shards to zero steps (or when no tasks load);
  `--json` emits the same report as JSON.
- 3 new tests (54 total).

## 0.8.0 — 2026-12-16
- `contains-any` scorer, symmetric to `contains-all`: `answer` as a
  JSON list or `|`-separated string, pass when at least one fragment
  appears case-insensitively — for tasks that accept any of several
  phrasings. Empty fragment lists are rejected at load time.
  promptfoo `contains-any` / `icontains-any` asserts now map onto it
  instead of being reported as unsupported (empty list values are
  reported as skipped); CSV rows accept it as a `scorer` value.
- 3 new tests (51 total).

## 0.7.0 — 2026-12-16
- CSV task import (`shardeval.csv_import`, `--from csv`, or a `.csv`
  input): `id,prompt,answer` columns required, optional `shards`
  (`|`-separated) and `scorer`; header names case-insensitive,
  spreadsheet BOM tolerated, stdlib `csv` only. Rows that can't
  become tasks — missing id/prompt/answer, duplicate id, unknown
  scorer, more fields than the header — are reported on stderr with
  line numbers, never silently dropped; unknown columns are
  reported once and ignored.
- 7 new tests (48 total), with a quoted-commas/missing-answer
  fixture.

## 0.6.0 — 2026-12-16
- `contains-all` scorer for multi-fact answers: `answer` as a JSON
  list or `|`-separated string, pass only when every fragment
  appears case-insensitively. Empty fragment lists and unknown
  scorers are rejected at load time instead of silently passing or
  falling back to `contains`. promptfoo `contains-all` /
  `icontains-all` asserts map onto it (empty list values are
  reported as skipped).
- 5 new tests (41 total).

## 0.5.0 — 2026-12-15
- promptfoo importer (`shardeval.promptfoo`, `--from promptfoo`, or a
  `.yaml`/`.yml`/`.json` input): prompt templates + `vars` render into
  task prompts, `equals`/`contains`/`icontains` asserts map to the
  exact/contains scorers, `defaultTest.assert` is honoured, several
  prompts expand cartesian-style. Unsupported asserts and
  unimportable tests are reported on stderr, never silently dropped.
  JSON configs need no dependency; YAML uses the optional
  `shardeval[promptfoo]` extra (PyYAML).
- 5 new tests (36 total), with YAML/JSON fixtures.

## 0.4.0 — 2026-12-15
- JUnit XML report (`--junit PATH`, `shardeval.junit`): one testcase
  per task for CI systems; a task fails when it passes FULL but fails
  SHARDED (both replies in the failure body, premature commit called
  out), and is skipped when the FULL baseline already fails. The
  testsuite name carries the FULL → SHARDED drop summary.
- `shardeval.__version__` synced with the package version (was stale
  at 0.2.0).
- 3 new tests (31 total).

## 0.3.0 — 2026-12-15
- Benchmark scorer/runner (`shardeval.benchmark_run`): executes a real
  model over the subset's FULL / CONCAT / SHARDED conditions with the
  same per-family scorer across conditions, using each record's own
  eval keys — math final answer, code `test` harness in a subprocess
  (LiveCodeBench rows: stdin/stdout on `public_test_cases`, stated in
  every result row), actions reference calls, data2text token-F1 and
  summary insight-coverage as labelled lexical proxies.
- Raw JSONL + raw-count summary under
  `benchmarks/results/<date>-<model>/`; FULL denominators count only
  tasks with a FULL form; demo/simulated models are refused so
  simulated output can never enter the table.
- 9 new offline tests with a fake model (28 total). Still no measured
  benchmark numbers; they require a real model run.

## 0.2.0 — 2026-12-15
- Benchmark harness readiness (`shardeval.benchmark`,
  `benchmarks/README.md`): fetch the Lost-in-Conversation task set
  from microsoft/lost_in_conversation (MIT) at a pinned commit with
  SHA-256 verification into a gitignored cache — no vendored data.
- Deterministic 40-task stratified subset (math 10, code 10,
  actions 8, data2text 6, summary 6; seed fixed in-repo), committed
  as `benchmarks/subset-manifest.json`.
- Mechanical FULL / CONCAT / SHARDED construction per task, with
  FULL honestly absent (30/40 in the subset) where the upstream
  record carries no fully-specified instruction.
- Honest reporting template with raw-count placeholders. No measured
  benchmark numbers yet; they require a real model run.

## 0.1.0 — 2026-12-15
- Paired FULL / CONCAT / SHARDED runner over BYO JSONL tasks.
- Rule-based and LLM sharding (validated, with fallback).
- Metrics: relative drop, aptitude, unreliability, premature-commit rate.
- CI gate (`--max-drop`, exit 2), JSON + Markdown reports.
- Offline demo mode with a clearly-labelled simulated model.
