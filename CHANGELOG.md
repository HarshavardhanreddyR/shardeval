# Changelog

## Unreleased
- `contains-all` hardening: blank or vacuous fragments (e.g. a
  trailing `|`, or `"."` which normalizes to empty) are rejected at
  load time instead of passing on no evidence, in both the JSONL
  loader and the promptfoo importer (scalar/non-scalar assert values
  are reported as skipped). A list `answer` without an explicit
  `scorer` implies `contains-all`. Each report result row now
  carries its `scorer`.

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
