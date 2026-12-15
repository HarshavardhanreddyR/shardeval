# Benchmark harness (Lost-in-Conversation task set)

Status: **harness + scorer/runner ready, no measured results yet.** Nothing in this
directory is a model result. Numbers enter only through a real run
reported with the template below; the offline `--demo` numbers are
simulated and must never be quoted here.

## What is pinned

- Upstream: `microsoft/lost_in_conversation` (MIT, see NOTICE.md),
  `data/sharded_instructions_600.json` at commit
  `c865793fe34a929d316119b0451d01bd9183bcfd`,
  SHA-256 `6667a3ab2b013d51d7808ac913e24b2db843a0288da6a8c5cbddec89d6163f1e`.
  The file is ~30 MB and is **not vendored**; it is fetched into the
  gitignored `benchmarks/.cache/` and hash-verified before use.
- Subset: 40 tasks, deterministic (seed `shardeval-benchmark-v1`,
  hash-ranked per family): math 10, code 10, actions 8, data2text 6,
  summary 6. `subset-manifest.json` lists the exact task ids.
  Database tasks are excluded (scoring needs the Spider test DBs);
  translation is a separate upstream file with reference-based scoring.

## Prepare it

```bash
python -m shardeval.benchmark fetch     # download + SHA-256 verify
python -m shardeval.benchmark subset    # manifest + conditions JSONL
python -m shardeval.benchmark template  # honest reporting table
python -m shardeval.benchmark_run --model <id> --date <YYYY-MM-DD>  # real run
```

`subset` writes `benchmarks/subset-conditions.jsonl` (gitignored:
it contains upstream task text) with mechanically constructed
conditions per task, plus the record's own scoring keys under `eval`.

## Condition construction (mechanical, no hand-authoring)

- **SHARDED**: one reveal per user turn, in shard order. Summary
  shards are document references upstream; they are expanded to the
  referenced documents, with the query prepended to the first turn.
- **CONCAT**: the same reveals joined into one message (wording
  control). If CONCAT ≈ SHARDED, the effect is not the paper's
  effect and the report must say so.
- **FULL**: the record's own fully-specified instruction where it
  carries one. In the pinned subset that is 30/40 tasks: data2text
  records carry no fully-specified form, and LiveCodeBench code
  records carry no `prompt`. Those tasks report FULL as n/a with the
  smaller denominator shown — CONCAT is never renamed FULL.

## Run protocol (before any number is published)

1. At least 2 models from different providers, exact model ids and
   dates recorded, temperature 0, same system prompt, fresh session
   per run.
2. Same scorer across all three conditions, using the task's own
   eval keys (math final answer, code tests, actions reference
   calls, data2text references, summary insights). Note: the
   LiveCodeBench code rows in the subset carry `public_test_cases`
   but no `test` harness; their scorer must be stated explicitly.
3. Report raw counts (e.g. 31/40) per family and overall, the paired
   FULL→SHARDED drop on tasks that have a FULL form, and the
   premature-commit rate. No significance claims at n=40.
4. Commit raw JSONL under `benchmarks/results/<date>-<model>/`.
   Failures and null results stay in the table.
5. Mitigation A/Bs (recap-before-answer is the paper authors' own
   mitigation, `simulator_recap.py` upstream — credit it as such)
   only after the drop reproduces, same protocol.

The paper's −39% is their number on their tasks and models. Expect a
different number here, and publish whatever it is.
