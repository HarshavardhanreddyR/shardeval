"""shardeval CLI: paired FULL/CONCAT/SHARDED run with a CI gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import LLMSharder, RuleSharder, load_tasks, run_eval
from .junit import report_to_junit
from .models import demo_model, openai_compatible

SAMPLE = Path(__file__).parent / "sample_tasks.jsonl"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="shardeval",
        description="Shard your single-turn evals into multi-turn "
        "conversations and measure the drop (arXiv:2505.06120).",
    )
    p.add_argument("tasks", nargs="?", help="JSONL: id, prompt, answer[, shards]")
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
        tasks = load_tasks(args.tasks or SAMPLE)
        model, sharder = demo_model(), RuleSharder()
    else:
        if not args.tasks:
            p.error("tasks file required (or --demo)")
        tasks = load_tasks(args.tasks)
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
