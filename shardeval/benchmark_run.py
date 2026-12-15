"""Scorer/runner for the 40-task Lost-in-Conversation subset.

Executes a real model over the mechanically built FULL / CONCAT /
SHARDED conditions (see benchmark.py) and scores every condition with
the same per-family scorer, using each record's own eval keys:

- math: final numeric answer vs the record's ``answer`` (GSM8K-style
  ``#### n`` accepted on either side).
- code: extracted code block run in a subprocess (timeout, isolated
  interpreter) against the record's ``test`` harness where present.
  LiveCodeBench rows carry no ``test``; for those the scorer is
  explicitly stdin/stdout against ``public_test_cases`` -- stated in
  every result row, never silently substituted.
- actions: parsed function calls vs ``reference_answer`` (name +
  arguments, order-sensitive).
- data2text: max token-F1 against ``references``; pass at >= 0.5.
  This is a lexical proxy, labelled as such -- not a claim to
  reproduce the paper's scorer.
- summary: fraction of ``insights`` whose content tokens are covered
  by the reply; pass at >= 0.5. Also a lexical proxy, labelled.

No numbers exist until a real model runs. The offline demo/simulated
model is refused here so simulated output can never enter a results
table. Raw rows are written as JSONL; the summary renders raw counts
per family and overall, with FULL denominators reflecting only tasks
that have a FULL form.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .benchmark import PINNED_COMMIT, SUBSET_SEED

CONDITIONS = ("FULL", "CONCAT", "SHARDED")
_COMMIT_HINTS = ("the answer is", "final answer", "therefore", "so the")
_STOP = set(
    "a an the of to in is are was were be been and or for on with as at by "
    "it its this that these those from".split()
)


@dataclass
class Score:
    passed: bool
    value: float  # 0..1, family-specific (see module docstring)
    scorer: str
    detail: str = ""


@dataclass
class BenchmarkResult:
    task_id: str
    family: str
    condition: str
    passed: bool
    value: float
    scorer: str
    detail: str
    reply: str
    turns: int
    premature_commit: bool = False


# ------------------------------------------------------------------ helpers

def _tokens(text: str) -> list:
    return [t for t in re.findall(r"[a-z0-9]+", str(text).lower())
            if t not in _STOP]


def _token_f1(reply: str, reference: str) -> float:
    got, want = Counter(_tokens(reply)), Counter(_tokens(reference))
    if not got or not want:
        return 0.0
    overlap = sum((got & want).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(got.values())
    recall = overlap / sum(want.values())
    return 2 * precision * recall / (precision + recall)


def _final_number(text: str):
    text = str(text).replace(",", "").replace("$", "")
    marked = re.findall(r"####\s*(-?\d+(?:\.\d+)?)", text)
    nums = marked or re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


# ------------------------------------------------------------------ scorers

def score_math(reply: str, ev: dict) -> Score:
    want, got = _final_number(ev.get("answer", "")), _final_number(reply)
    ok = want is not None and got is not None and abs(got - want) < 1e-6
    return Score(ok, 1.0 if ok else 0.0, "math-final-number",
                 f"want={want} got={got}")


def _extract_code(reply: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", reply, re.S)
    return (blocks[-1] if blocks else reply).strip()


def _run_python(source: str, stdin: str = "", timeout: float = 10.0):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)], input=stdin,
                capture_output=True, text=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return None, "timeout"
    return proc, (proc.stderr or "").strip()[-300:]


def score_code(reply: str, ev: dict, timeout: float = 10.0) -> Score:
    code = _extract_code(reply)
    if ev.get("test"):
        proc, err = _run_python(f"{code}\n\n{ev['test']}\n", timeout=timeout)
        ok = proc is not None and proc.returncode == 0
        return Score(ok, 1.0 if ok else 0.0, "code-test-harness",
                     "" if ok else err)
    cases = ev.get("public_test_cases") or []
    if isinstance(cases, str):
        try:
            cases = json.loads(cases)
        except json.JSONDecodeError:
            cases = []
    if not cases:
        return Score(False, 0.0, "code-no-scorer",
                     "record carries neither test nor public_test_cases")
    passed = 0
    for case in cases:
        if not isinstance(case, dict):
            continue
        stdin = str(case.get("input", ""))
        want = str(case.get("output", "")).strip()
        proc, _ = _run_python(code, stdin=stdin, timeout=timeout)
        if proc is not None and proc.returncode == 0 \
                and proc.stdout.strip() == want:
            passed += 1
    value = passed / len(cases)
    return Score(passed == len(cases), value,
                 "code-public-stdin-stdout (LiveCodeBench rows: no "
                 "test harness upstream)",
                 f"{passed}/{len(cases)} public cases")


def _parse_calls(value) -> list:
    """Normalize reference/reply function calls to [(name, args-dict)]."""
    if isinstance(value, str):
        text = value.strip()
        try:
            value = json.loads(text[text.index("["):text.rindex("]") + 1])
        except (ValueError, json.JSONDecodeError):
            calls = []
            for name, argstr in re.findall(r"(\w+)\s*\(([^()]*)\)", text):
                args = {}
                for part in argstr.split(","):
                    if "=" in part:
                        k, v = part.split("=", 1)
                        try:
                            args[k.strip()] = ast.literal_eval(v.strip())
                        except (ValueError, SyntaxError):
                            args[k.strip()] = v.strip().strip("\"'")
                calls.append((name, args))
            return calls
    if isinstance(value, dict):
        value = [value]
    calls = []
    for item in value or []:
        if isinstance(item, str):
            calls.extend(_parse_calls(item))
        elif isinstance(item, dict):
            name = item.get("name") or item.get("function") or ""
            args = item.get("arguments", item.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            calls.append((str(name), args if isinstance(args, dict) else {}))
    return calls


def score_actions(reply: str, ev: dict) -> Score:
    want = _parse_calls(ev.get("reference_answer"))
    got = _parse_calls(reply)
    if not want:
        return Score(False, 0.0, "actions-reference-calls",
                     "no reference_answer to score against")
    matched = sum(1 for w, g in zip(want, got) if w == g)
    value = matched / len(want)
    return Score(got == want, value, "actions-reference-calls",
                 f"{matched}/{len(want)} calls match in order")


def score_data2text(reply: str, ev: dict) -> Score:
    refs = [str(r) for r in ev.get("references") or []]
    value = max((_token_f1(reply, r) for r in refs), default=0.0)
    return Score(value >= 0.5, round(value, 4),
                 "data2text-token-f1>=0.5 (lexical proxy)",
                 f"max token-F1 {value:.3f} over {len(refs)} references")


def score_summary(reply: str, ev: dict) -> Score:
    insights = ev.get("insights") or []
    if isinstance(insights, dict):
        insights = list(insights.values())
    texts = [str(i.get("insight", i)) if isinstance(i, dict) else str(i)
             for i in insights]
    if not texts:
        return Score(False, 0.0, "summary-insight-coverage",
                     "no insights to score against")
    reply_tokens = set(_tokens(reply))
    covered = 0
    for text in texts:
        toks = set(_tokens(text))
        if toks and len(toks & reply_tokens) / len(toks) >= 0.5:
            covered += 1
    value = covered / len(texts)
    return Score(value >= 0.5, round(value, 4),
                 "summary-insight-coverage>=0.5 (lexical proxy)",
                 f"{covered}/{len(texts)} insights covered")


SCORERS = {
    "math": score_math,
    "code": score_code,
    "actions": score_actions,
    "data2text": score_data2text,
    "summary": score_summary,
}


def score_reply(family: str, reply: str, ev: dict) -> Score:
    scorer = SCORERS.get(family)
    if scorer is None:
        return Score(False, 0.0, "unknown-family", f"family={family!r}")
    return scorer(reply, ev or {})


# ------------------------------------------------------------------- runner

def run_conditions(conditions: list, model) -> list:
    """Run one model over built conditions; same scorer per condition.

    FULL runs only where the record has a FULL form. SHARDED reveals
    one shard per turn in a fresh history; premature_commit flags a
    committed-looking reply before the last shard (heuristic, same
    hints as the core runner).
    """
    results = []
    for cond in conditions:
        family, ev = cond["family"], cond.get("eval") or {}
        for name in CONDITIONS:
            if name == "FULL" and not cond.get("full"):
                continue
            if name == "SHARDED":
                history, reply, premature = [], "", False
                shards = cond.get("sharded") or []
                for i, shard in enumerate(shards):
                    history.append({"role": "user", "content": shard})
                    reply = model(list(history))
                    history.append({"role": "assistant", "content": reply})
                    if i < len(shards) - 1 and any(
                            h in reply.lower() for h in _COMMIT_HINTS):
                        premature = True
                turns = len(shards)
            else:
                text = cond["full"] if name == "FULL" else cond["concat"]
                reply = model([{"role": "user", "content": text}])
                turns, premature = 1, False
            s = score_reply(family, reply, ev)
            results.append(BenchmarkResult(
                task_id=str(cond["task_id"]), family=family, condition=name,
                passed=s.passed, value=s.value, scorer=s.scorer,
                detail=s.detail, reply=reply, turns=turns,
                premature_commit=premature))
    return results


def render_summary(results: list, model: str, date: str) -> str:
    families = sorted({r.family for r in results})
    n_tasks = len({r.task_id for r in results})

    def cell(rows):
        return f"{sum(r.passed for r in rows)}/{len(rows)}" if rows else "n/a"

    lines = [
        f"## Benchmark results — {model} — {date}",
        "",
        f"Subset: {n_tasks} tasks from microsoft/lost_in_conversation at "
        f"`{PINNED_COMMIT[:12]}`, seed `{SUBSET_SEED}`. Temperature 0, "
        "same system prompt, fresh session per run, same scorer across "
        "conditions (per-family scorers in raw JSONL; data2text/summary "
        "are labelled lexical proxies; LiveCodeBench code rows are "
        "scored stdin/stdout on public cases, no test harness upstream). "
        "Raw counts; no significance claims at this n. The paper's -39% "
        "is the paper's number on their tasks, not this one.",
        "",
        "| Family | n | FULL | CONCAT | SHARDED |",
        "|---|---|---|---|---|",
    ]
    for family in families:
        rows = [r for r in results if r.family == family]
        n = len({r.task_id for r in rows})
        cells = [cell([r for r in rows if r.condition == c])
                 for c in CONDITIONS]
        lines.append(f"| {family} | {n} | " + " | ".join(cells) + " |")
    cells = [cell([r for r in results if r.condition == c])
             for c in CONDITIONS]
    lines.append(f"| **all** | **{n_tasks}** | " +
                 " | ".join(f"**{c}**" for c in cells) + " |")
    full_ids = {r.task_id for r in results if r.condition == "FULL"}
    paired_full = [r for r in results if r.condition == "FULL"]
    paired_sharded = [r for r in results
                      if r.condition == "SHARDED" and r.task_id in full_ids]
    sharded = [r for r in results if r.condition == "SHARDED"]
    premature = sum(r.premature_commit for r in sharded)
    lines += [
        "",
        f"Paired FULL->SHARDED (tasks with a FULL form): "
        f"{cell(paired_full)} vs {cell(paired_sharded)}. "
        f"Premature-commit rate (SHARDED): {premature}/{len(sharded)}. "
        "Failures and null results stay in the table.",
        "",
    ]
    return "\n".join(lines)


def write_results(results: list, out_dir, model: str, date: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w", encoding="utf-8") as fh:
        for r in results:
            fh.write(json.dumps(asdict(r)) + "\n")
    (out / "summary.md").write_text(
        render_summary(results, model, date), encoding="utf-8")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shardeval-benchmark-run",
        description="Run a real model over the benchmark subset "
                    "conditions and score all conditions alike. "
                    "Simulated/demo output is refused.")
    parser.add_argument("--conditions",
                        default="benchmarks/subset-conditions.jsonl")
    parser.add_argument("--model", required=True,
                        help="exact model id (recorded in the summary)")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--date", required=True, help="YYYY-MM-DD")
    parser.add_argument("--out-dir", default=None,
                        help="default benchmarks/results/<date>-<model>/")
    args = parser.parse_args(argv)
    if any(w in args.model.lower() for w in ("demo", "simulat", "fake")):
        parser.error("refusing simulated/demo model: benchmark numbers "
                     "require a real model run")
    from .models import openai_compatible

    conditions = [json.loads(line) for line in
                  Path(args.conditions).read_text(encoding="utf-8")
                  .splitlines() if line.strip()]
    model = openai_compatible(model=args.model, base_url=args.base_url)
    results = run_conditions(conditions, model)
    out_dir = args.out_dir or (
        f"benchmarks/results/{args.date}-"
        f"{re.sub(r'[^A-Za-z0-9_.-]+', '-', args.model)}")
    write_results(results, out_dir, args.model, args.date)
    print(render_summary(results, args.model, args.date))
    print(f"raw JSONL + summary -> {out_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
