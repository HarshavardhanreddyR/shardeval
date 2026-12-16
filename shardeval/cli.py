"""shardeval CLI: paired FULL/CONCAT/SHARDED run with a CI gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import LLMSharder, RuleSharder, load_tasks, run_eval
from .csv_import import load_csv
from .junit import report_to_junit
from .models import demo_model, openai_compatible
from .promptfoo import load_promptfoo

SAMPLE = Path(__file__).parent / "sample_tasks.jsonl"


def _load(path: str, source: str | None):
    """JSONL tasks, promptfoo config (--from promptfoo, or a
    .yaml/.yml/.json suffix), or CSV (--from csv, or a .csv suffix).
    Skipped import entries go to stderr."""
    if source == "csv" or Path(path).suffix.lower() == ".csv":
        tasks, skipped = load_csv(path)
        for entry in skipped:
            print(f"csv import: {entry}", file=sys.stderr)
        return tasks
    if source == "promptfoo" or Path(path).suffix.lower() in (
        ".yaml",
        ".yml",
        ".json",
    ):
        tasks, skipped = load_promptfoo(path)
        for entry in skipped:
            print(f"promptfoo import: {entry}", file=sys.stderr)
        return tasks
    return load_tasks(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="shardeval",
        description="Shard your single-turn evals into multi-turn "
        "conversations and measure the drop (arXiv:2505.06120).",
    )
    p.add_argument("tasks", nargs="?",
                   help="JSONL: id, prompt, answer[, shards]; a promptfoo "
                   "config (.yaml/.yml/.json, or --from promptfoo); or a "
                   "CSV file (.csv, or --from csv)")
    p.add_argument("--from", dest="source", choices=["promptfoo", "csv"],
                   help="input format (default: promptfoo for "
                   ".yaml/.yml/.json, csv for .csv, JSONL otherwise)")
    p.add_argument("--demo", action="store_true",
                   help="offline simulated model on bundled sample tasks")
    p.add_argument("--model", help="model name (or SHARDEVAL_MODEL)")
    p.add_argument("--base-url", help="OpenAI-compatible base URL")
    p.add_argument("--llm-shard", action="store_true",
                   help="shard with the model instead of sentence rules")
    p.add_argument("--max-drop", type=float, default=None,
                   help="CI gate: exit 2 if relative FULL->SHARDED drop exceeds this")
    p.add_argument("--json", action="store_true", help="emit JSON report")
    p.add_argument("--junit", metavar="PATH",
                   help="write JUnit XML report (one testcase per task; "
                   "failure = passed FULL, failed SHARDED)")
    args = p.parse_args(argv)

    if args.demo:
        tasks = _load(args.tasks, args.source) if args.tasks else load_tasks(SAMPLE)
        model, sharder = demo_model(), RuleSharder()
    else:
        if not args.tasks:
            p.error("tasks file required (or --demo)")
        tasks = _load(args.tasks, args.source)
        model = openai_compatible(args.model, args.base_url)
        sharder = LLMSharder(model) if args.llm_shard else RuleSharder()

    report = run_eval(tasks, model, sharder)
    if args.junit:
        Path(args.junit).write_text(report_to_junit(report))
        print(f"JUnit report written to {args.junit}", file=sys.stderr)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        if args.demo:
            print("DEMO MODE: simulated model, scripted to show the "
                  "failure mode. Numbers are illustrative, not measured "
                  "from a real model.\n")
        print(report.to_markdown())

    if args.max_drop is not None and report.drop > args.max_drop:
        print(f"GATE FAILED: drop {report.drop:.0%} > {args.max_drop:.0%}",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
