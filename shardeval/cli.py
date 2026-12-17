"""shardeval CLI: paired FULL/CONCAT/SHARDED run with a CI gate."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from . import __version__
from .core import (
    InvalidTaskIdError, LLMSharder, RuleSharder, load_tasks, run_eval,
)
from .csv_import import load_csv
from .junit import report_to_junit
from .models import DEFAULT_TIMEOUT, demo_model, openai_compatible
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


def check_tasks(tasks, sharder, as_json: bool = False) -> int:
    """Pre-flight: shard every task, report id/scorer/shard count.

    No model is called in rule mode, so a task file can be sanity-
    checked in CI before any API spend. Exit 2 if no tasks loaded
    or any task shards to zero non-empty steps.
    """
    rows = []
    empty = []
    for task in tasks:
        shards = [s for s in sharder.shard(task) if str(s).strip()]
        rows.append(
            {"id": task.id, "scorer": task.scorer, "shards": len(shards)}
        )
        if not shards:
            empty.append(task.id)
    ok = bool(rows) and not empty
    if as_json:
        print(json.dumps(
            {"ok": ok, "tasks": rows, "total": len(rows),
             "zero_shard_tasks": empty},
            indent=2,
        ))
    else:
        for row in rows:
            print(f"{row['id']}\t{row['scorer']}\t{row['shards']} shards")
        print(f"total: {len(rows)} tasks")
        if not rows:
            print("check failed: no tasks loaded", file=sys.stderr)
        for task_id in empty:
            print(f"check failed: task {task_id!r} shards to zero steps",
                  file=sys.stderr)
    return 0 if ok else 2


def _temperature(value: str) -> float:
    message = "expected a finite, non-negative temperature"
    try:
        temperature = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not math.isfinite(temperature) or temperature < 0:
        raise argparse.ArgumentTypeError(message)
    return temperature


def _validate_junit_path(path: Path) -> None:
    """Check the report destination without creating or truncating it."""
    if path.is_dir():
        raise IsADirectoryError("destination is a directory")
    if not path.parent.is_dir():
        raise FileNotFoundError("parent directory does not exist")
    if path.exists():
        if not path.is_file():
            raise OSError("destination is not a regular file")
        if not os.access(path, os.W_OK):
            raise PermissionError("destination is not writable")
    elif not os.access(path.parent, os.W_OK | os.X_OK):
        raise PermissionError("parent directory is not writable")


def _junit_error(path: str, exc: OSError) -> int:
    message = " ".join(str(exc).splitlines())
    print(f"shardeval: --junit {path!r}: {message}", file=sys.stderr)
    return 1


def _timeout(value: str) -> float:
    message = "expected a positive, finite number of seconds"
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError(message)
    return seconds


def _max_drop(value: str) -> float:
    # A relative drop lives in [0, 1]. Outside it the gate can never
    # fire (nan/inf/>1 compare false against every drop), so a typo
    # would silently turn the CI gate off instead of failing loudly.
    message = "expected a finite fraction between 0 and 1 (e.g. 0.2 for 20%)"
    try:
        fraction = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise argparse.ArgumentTypeError(message)
    return fraction


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="shardeval",
        description="Shard your single-turn evals into multi-turn "
        "conversations and measure the drop (arXiv:2505.06120).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("tasks", nargs="?",
                   help="JSONL: id, prompt, answer[, shards]; a promptfoo "
                   "config (.yaml/.yml/.json, or --from promptfoo); or a "
                   "CSV file (.csv, or --from csv)")
    p.add_argument("--from", dest="source", choices=["promptfoo", "csv"],
                   help="input format (default: promptfoo for "
                   ".yaml/.yml/.json, csv for .csv, JSONL otherwise)")
    p.add_argument("--demo", action="store_true",
                   help="offline simulated model on bundled sample tasks")
    p.add_argument("--check", action="store_true",
                   help="pre-flight only: load and shard tasks, print "
                   "id/scorer/shard count per task, exit 2 if any task "
                   "shards to zero steps (no model calls in rule mode)")
    p.add_argument("--model", help="model name (or SHARDEVAL_MODEL)")
    p.add_argument("--timeout", type=_timeout, metavar="SECONDS",
                   default=os.environ.get("SHARDEVAL_TIMEOUT", DEFAULT_TIMEOUT),
                   help="model request timeout (or SHARDEVAL_TIMEOUT, default 120s)")
    p.add_argument("--temperature", type=_temperature, metavar="VALUE",
                   default=os.environ.get("SHARDEVAL_TEMPERATURE", 0.0),
                   help="model temperature (or SHARDEVAL_TEMPERATURE, default 0.0)")
    p.add_argument("--base-url", help="OpenAI-compatible base URL")
    p.add_argument("--llm-shard", action="store_true",
                   help="shard with the model instead of sentence rules")
    p.add_argument("--max-drop", type=_max_drop, default=None, metavar="FRACTION",
                   help="CI gate: exit 2 if relative FULL->SHARDED drop "
                   "exceeds this fraction (0-1, e.g. 0.2)")
    p.add_argument("--json", action="store_true", help="emit JSON report")
    p.add_argument("--junit", metavar="PATH",
                   help="write JUnit XML report (one testcase per task; "
                   "failure = passed FULL, failed SHARDED)")
    args = p.parse_args(argv)
    try:
        return _run(args, p)
    except InvalidTaskIdError as exc:
        print(f"shardeval: {exc}", file=sys.stderr)
        return 1


def _run(args, p) -> int:
    if not args.tasks and not args.demo:
        p.error("tasks file required (or --demo)")

    if args.junit and not args.check:
        try:
            _validate_junit_path(Path(args.junit))
        except OSError as exc:
            return _junit_error(args.junit, exc)

    path = args.tasks or SAMPLE
    try:
        tasks = _load(args.tasks, args.source) if args.tasks else load_tasks(SAMPLE)
    except InvalidTaskIdError:
        raise
    except (ValueError, OSError) as exc:
        message = " ".join(str(exc).splitlines())
        if str(path) not in message:
            message = f"{path}: {message}"
        print(f"shardeval: {message}", file=sys.stderr)
        return 1

    if args.check:
        if args.llm_shard and not args.demo:
            model = openai_compatible(args.model, args.base_url, temperature=args.temperature, timeout=args.timeout)
            sharder = LLMSharder(model)
        else:
            sharder = RuleSharder()
        return check_tasks(tasks, sharder, as_json=args.json)

    if args.demo:
        model, sharder = demo_model(), RuleSharder()
    else:
        model = openai_compatible(args.model, args.base_url, temperature=args.temperature, timeout=args.timeout)
        sharder = LLMSharder(model) if args.llm_shard else RuleSharder()

    report = run_eval(tasks, model, sharder)
    if args.junit:
        try:
            Path(args.junit).write_text(report_to_junit(report))
        except OSError as exc:
            return _junit_error(args.junit, exc)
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
