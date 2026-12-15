# Changelog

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
