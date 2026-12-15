"""Benchmark harness readiness for the Lost-in-Conversation task set.

This module makes the published benchmark protocol executable without
vendoring the upstream data or claiming any measured result:

- `fetch_benchmark` downloads `data/sharded_instructions_600.json` from
  microsoft/lost_in_conversation (MIT) at a pinned commit and verifies
  its SHA-256 before anything reads it. The file lands in a gitignored
  cache directory; see benchmarks/NOTICE.md for attribution.
- `stratified_subset` picks a deterministic 40-task subset (fixed seed,
  per-family quotas) so two runs of the protocol use identical tasks.
- `build_conditions` constructs FULL / CONCAT / SHARDED mechanically
  from the same record. Where a record carries no fully-specified
  instruction, FULL is None and labelled as such -- CONCAT is never
  silently renamed FULL.
- `report_template` renders the honest reporting table with raw-count
  placeholders. It contains no results; numbers only enter after a
  real model run fills them in.

Schema notes, verified against the pinned file (627 records):
shards are {"shard_id", "shard"}; summary shards carry empty text plus
"doc_idxs" into the record's documents; only some code records carry a
"prompt" (the HumanEval ones); data2text records carry no
fully-specified instruction at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

UPSTREAM_REPO = "microsoft/lost_in_conversation"
PINNED_COMMIT = "c865793fe34a929d316119b0451d01bd9183bcfd"
BENCHMARK_PATH = "data/sharded_instructions_600.json"
BENCHMARK_SHA256 = (
    "6667a3ab2b013d51d7808ac913e24b2db843a0288da6a8c5cbddec89d6163f1e"
)
BENCHMARK_URL = (
    f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/"
    f"{PINNED_COMMIT}/{BENCHMARK_PATH}"
)
DEFAULT_CACHE_DIR = Path("benchmarks/.cache")
SUBSET_SEED = "shardeval-benchmark-v1"
# database is excluded (scoring needs the Spider test DBs) and
# translation lives in a separate upstream file; see benchmarks/README.md.
DEFAULT_QUOTAS = {
    "math": 10,
    "code": 10,
    "actions": 8,
    "data2text": 6,
    "summary": 6,
}
# Keys that carry scoring material per family; copied into the exported
# conditions file so a scorer never has to re-join against the raw data.
EVAL_KEYS = {
    "math": ("answer",),
    "code": ("test", "public_test_cases", "metadata"),
    "actions": ("function", "reference_answer"),
    "data2text": ("references",),
    "summary": ("insights",),
    "database": ("reference_sql", "db_id"),
}


class BenchmarkError(RuntimeError):
    """Fetch, verification, or subset construction failed."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_benchmark(cache_dir=DEFAULT_CACHE_DIR, opener=None,
                    expected_sha256=BENCHMARK_SHA256) -> Path:
    """Download the pinned upstream file into cache_dir, hash-verified.

    A cache hit is reused only if its hash still matches. A download
    whose hash does not match is deleted, never left behind to be read
    by a later step. `opener(url) -> bytes` is injectable for tests.
    """
    cache_dir = Path(cache_dir)
    dest = cache_dir / "sharded_instructions_600.json"
    if dest.exists() and _sha256(dest.read_bytes()) == expected_sha256:
        return dest
    if opener is None:
        def opener(url):  # noqa: F811 - default network opener
            req = urllib.request.Request(
                url, headers={"User-Agent": "shardeval-benchmark-fetch"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
    data = opener(BENCHMARK_URL)
    digest = _sha256(data)
    if digest != expected_sha256:
        raise BenchmarkError(
            f"SHA-256 mismatch for {BENCHMARK_URL}: got {digest}, "
            f"expected {expected_sha256}. Refusing to use the file; "
            "the pinned commit or the expected hash needs updating."
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def load_records(path) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise BenchmarkError(f"{path}: expected a non-empty JSON list")
    return data


def _shard_texts(record: dict) -> list:
    """Reveal steps as text, expanding summary doc references."""
    shards = sorted(record.get("shards") or [],
                    key=lambda s: s.get("shard_id", 0))
    docs = {d.get("document_index"): d.get("document_text", "")
            for d in record.get("documents") or []}
    texts = []
    for shard in shards:
        text = (shard.get("shard") or "").strip()
        if not text and shard.get("doc_idxs"):
            text = "\n\n".join(
                docs[i].strip() for i in shard["doc_idxs"] if docs.get(i))
        if text:
            texts.append(text)
    return texts


def _full_instruction(record: dict):
    """(text, source_key) for the fully-specified form, or (None, None)."""
    family = record.get("task")
    raw = record.get("fully_specified_question")
    if isinstance(raw, str) and raw.strip():
        return raw.strip(), "fully_specified_question"
    if isinstance(raw, list):  # actions: list of message lists
        parts = []
        for item in raw:
            messages = item if isinstance(item, list) else [item]
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    parts.append(str(msg.get("content", "")).strip())
        text = "\n".join(p for p in parts if p)
        if text:
            return text, "fully_specified_question"
    for key in ("question", "prompt"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), key
    if family == "summary" and record.get("query"):
        docs = sorted(record.get("documents") or [],
                      key=lambda d: d.get("document_index", 0))
        body = "\n\n".join(d.get("document_text", "").strip()
                            for d in docs if d.get("document_text"))
        if body:
            return f"{record['query'].strip()}\n\n{body}", "query+documents"
    return None, None


def build_conditions(record: dict) -> dict:
    """Mechanically build FULL / CONCAT / SHARDED for one record.

    SHARDED is one reveal per user turn; CONCAT is the same reveals
    joined into one message (wording control); FULL is the record's own
    fully-specified instruction where it carries one, else None with
    full_source None so reports show the smaller FULL denominator.
    """
    family = record.get("task")
    sharded = _shard_texts(record)
    if family == "summary" and record.get("query") and sharded:
        # Summary shards are documents only; the query is the task.
        sharded = [f"{record['query'].strip()}\n\n{sharded[0]}"] + sharded[1:]
    full, full_source = _full_instruction(record)
    return {
        "task_id": record.get("task_id"),
        "family": family,
        "full": full,
        "full_source": full_source,
        "concat": "\n".join(sharded),
        "sharded": sharded,
        "eval": {k: record[k] for k in EVAL_KEYS.get(family, ())
                 if k in record},
    }


def stratified_subset(records: list, quotas=None, seed=SUBSET_SEED) -> list:
    """Deterministic per-family subset: hash-ranked, seed fixed in-repo.

    Eligibility is mechanical: at least two non-empty reveal steps.
    Ranking by sha256(seed:task_id) makes the pick reproducible across
    machines and Python versions, unlike random.sample.
    """
    quotas = dict(DEFAULT_QUOTAS if quotas is None else quotas)
    by_family = {}
    for record in records:
        family = record.get("task")
        if family not in quotas:
            continue
        if len(_shard_texts(record)) < 2:
            continue
        rank = hashlib.sha256(
            f"{seed}:{record.get('task_id')}".encode()).hexdigest()
        by_family.setdefault(family, []).append((rank, record))
    subset = []
    for family, quota in quotas.items():
        ranked = sorted(by_family.get(family, []), key=lambda pair: pair[0])
        if len(ranked) < quota:
            raise BenchmarkError(
                f"family {family}: need {quota} eligible tasks, "
                f"found {len(ranked)}")
        subset.extend(record for _, record in ranked[:quota])
    return subset


def subset_manifest(records: list) -> list:
    """Per-task manifest rows (no task text, safe to commit)."""
    rows = []
    for record in records:
        conditions = build_conditions(record)
        rows.append({
            "task_id": conditions["task_id"],
            "family": conditions["family"],
            "n_shards": len(conditions["sharded"]),
            "full_source": conditions["full_source"],
            "eval_keys": sorted(conditions["eval"].keys()),
        })
    return rows


def report_template(manifest: list, model="<model id>",
                    date="<YYYY-MM-DD>") -> str:
    """Honest reporting table with placeholders, never invented numbers."""
    families = {}
    for row in manifest:
        families.setdefault(row["family"], []).append(row)
    n = len(manifest)
    n_full = sum(1 for row in manifest if row["full_source"])
    lines = [
        f"## Benchmark results — {model} — {date}",
        "",
        f"Subset: {n} tasks from microsoft/lost_in_conversation at "
        f"`{PINNED_COMMIT[:12]}`, seed `{SUBSET_SEED}` "
        f"(FULL available for {n_full}/{n}; families without a "
        "fully-specified instruction report CONCAT as the control and "
        "say so). Temperature 0, same system prompt, fresh session per "
        "run. Raw counts, not just percentages; no significance claims "
        "at this n. The paper's -39% is the paper's number on their "
        "tasks, not this one.",
        "",
        "| Family | n | FULL | CONCAT | SHARDED |",
        "|---|---|---|---|---|",
    ]
    for family in sorted(families):
        rows = families[family]
        fam_full = sum(1 for r in rows if r["full_source"])
        full_cell = f"x/{fam_full}" if fam_full else "n/a (no FULL form)"
        lines.append(
            f"| {family} | {len(rows)} | {full_cell} | "
            f"x/{len(rows)} | x/{len(rows)} |")
    lines += [
        f"| **all** | **{n}** | **x/{n_full}** | **x/{n}** | **x/{n}** |",
        "",
        "Paired FULL->SHARDED drop: <x/x vs x/x, relative drop>. "
        "Premature-commit rate (SHARDED): <x/n>. "
        "Per-task win/loss table and raw JSONL: "
        "`benchmarks/results/<date>-<model>/`. Failures and null "
        "results stay in the table.",
        "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="shardeval-benchmark",
        description="Fetch and prepare the Lost-in-Conversation "
                    "benchmark subset (no model calls, no results).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_fetch = sub.add_parser("fetch", help="download + verify upstream data")
    p_fetch.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_subset = sub.add_parser(
        "subset", help="write manifest + conditions for the 40-task subset")
    p_subset.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p_subset.add_argument("--out-dir", default="benchmarks")
    p_template = sub.add_parser(
        "template", help="print the honest reporting template")
    p_template.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    args = parser.parse_args(argv)

    path = fetch_benchmark(args.cache_dir)
    if args.command == "fetch":
        print(f"verified {path} sha256={BENCHMARK_SHA256}")
        return 0
    records = load_records(path)
    subset = stratified_subset(records)
    manifest = subset_manifest(subset)
    if args.command == "template":
        print(report_template(manifest))
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "subset-manifest.json"
    manifest_path.write_text(json.dumps({
        "upstream": UPSTREAM_REPO,
        "pinned_commit": PINNED_COMMIT,
        "sha256": BENCHMARK_SHA256,
        "seed": SUBSET_SEED,
        "quotas": DEFAULT_QUOTAS,
        "tasks": manifest,
    }, indent=2) + "\n", encoding="utf-8")
    conditions_path = out_dir / "subset-conditions.jsonl"
    with conditions_path.open("w", encoding="utf-8") as fh:
        for record in subset:
            fh.write(json.dumps(build_conditions(record)) + "\n")
    n_full = sum(1 for row in manifest if row["full_source"])
    print(f"{len(manifest)} tasks ({n_full} with FULL form) -> "
          f"{manifest_path}, {conditions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
