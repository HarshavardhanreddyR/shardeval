"""Core paired FULL / CONCAT / SHARDED evaluation.

Method follows "LLMs Get Lost In Multi-Turn Conversation"
(arXiv:2505.06120): the same task is run (a) fully specified in one
turn (FULL), (b) with all shards concatenated into one turn (CONCAT
control), and (c) revealed shard-by-shard over multiple turns
(SHARDED). The FULL-vs-SHARDED gap isolates multi-turn degradation
from task difficulty; CONCAT controls for wording changes introduced
by sharding.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence

# A model adapter takes the conversation so far and returns the
# assistant's next message.
Message = dict  # {"role": "user"|"assistant", "content": str}
ModelFn = Callable[[list], str]


def _answer_fragments(answer) -> tuple:
    """Normalize a contains-all answer to a tuple of fragments.

    Accepts a list/tuple of fragments or a ``|``-separated string.
    An empty fragment list, or any fragment that normalizes to empty
    (blank, or punctuation the scorer strips such as ``"."``), is
    rejected: a scorer that passes on no evidence would silently
    inflate rates.
    """
    if isinstance(answer, (list, tuple)):
        raw = list(answer)
    else:
        raw = str(answer).split("|")
    fragments = tuple(str(f).strip() for f in raw)
    if not fragments or any(not _norm(f) for f in fragments):
        raise ValueError(
            "contains-all answer needs at least one non-empty fragment "
            "(list of fragments, or '|'-separated string)"
        )
    return fragments


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    # str for exact/contains; tuple of fragments for contains-all.
    answer: str | tuple
    shards: tuple = ()  # pre-sharded reveal steps; empty = auto-shard
    scorer: str = "contains"  # "exact" | "contains" | "contains-all"

    def __post_init__(self):
        scorer = str(self.scorer).strip().lower().replace("_", "-")
        # A list answer can only mean several required fragments.
        if isinstance(self.answer, (list, tuple)) and scorer == "contains":
            scorer = "contains-all"
        object.__setattr__(self, "scorer", scorer)
        if scorer == "contains-all":
            object.__setattr__(self, "answer", _answer_fragments(self.answer))
        elif not isinstance(self.answer, str):
            object.__setattr__(self, "answer", str(self.answer))

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        return cls(
            id=str(d["id"]),
            prompt=str(d["prompt"]),
            answer=d["answer"],
            shards=tuple(d.get("shards") or ()),
            scorer=str(d.get("scorer", "contains")),
        )


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            tasks.append(Task.from_dict(json.loads(line)))
    if not tasks:
        raise ValueError(f"no tasks in {path}")
    return tasks


# ---------------------------------------------------------------- sharding

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def rule_shard(prompt: str, max_shards: int = 6) -> list[str]:
    """Deterministic fallback sharder: one sentence per reveal.

    The final sentence (usually the actual question) is always its own
    last shard. Prefer the LLM sharder for real eval sets; this exists
    so the pipeline runs offline and in tests.
    """
    parts = [p.strip() for p in _SENTENCE.split(prompt.strip()) if p.strip()]
    if len(parts) <= 1:
        return [prompt.strip()]
    if len(parts) > max_shards:
        head, tail = parts[: max_shards - 1], parts[max_shards - 1 :]
        parts = head + [" ".join(tail)]
    return parts


class Sharder(Protocol):
    def shard(self, task: Task) -> list[str]: ...


@dataclass
class RuleSharder:
    max_shards: int = 6

    def shard(self, task: Task) -> list[str]:
        return list(task.shards) or rule_shard(task.prompt, self.max_shards)


SHARD_PROMPT = """Split the fully-specified task below into reveal steps for a \
multi-turn conversation, following arXiv:2505.06120. Each step reveals one \
piece of information, in an order a real user might dribble it out. Do not \
add, drop, or answer anything. The last step must contain the actual \
question/request. Reply with ONLY a JSON array of strings.

Task: {prompt}"""


@dataclass
class LLMSharder:
    """Shard with any chat model; validates and falls back to rules."""

    model: ModelFn
    max_shards: int = 8

    def shard(self, task: Task) -> list[str]:
        if task.shards:
            return list(task.shards)
        raw = self.model(
            [{"role": "user", "content": SHARD_PROMPT.format(prompt=task.prompt)}]
        )
        try:
            shards = json.loads(raw[raw.index("[") : raw.rindex("]") + 1])
            shards = [str(s).strip() for s in shards if str(s).strip()]
        except (ValueError, json.JSONDecodeError):
            shards = []
        if not (2 <= len(shards) <= self.max_shards):
            return rule_shard(task.prompt)
        return shards


# ------------------------------------------------------------------ scoring

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower()).strip(" .")


def score(task: Task, reply: str) -> bool:
    if task.scorer == "exact":
        return _norm(reply) == _norm(task.answer)
    if task.scorer == "contains-all":
        normed = _norm(reply)
        return all(_norm(f) in normed for f in _answer_fragments(task.answer))
    return _norm(task.answer) in _norm(reply)


# ------------------------------------------------------------------- runner

@dataclass
class RunResult:
    task_id: str
    condition: str  # FULL | CONCAT | SHARDED
    passed: bool
    reply: str
    turns: int
    premature_commit: bool = False
    scorer: str = "contains"


@dataclass
class Report:
    results: list = field(default_factory=list)

    def rate(self, condition: str) -> float:
        rows = [r for r in self.results if r.condition == condition]
        return sum(r.passed for r in rows) / len(rows) if rows else 0.0

    @property
    def drop(self) -> float:
        """Relative FULL->SHARDED drop, the paper's headline number."""
        full = self.rate("FULL")
        return (full - self.rate("SHARDED")) / full if full else 0.0

    @property
    def aptitude(self) -> float:
        """Best observed performance (paper: aptitude)."""
        return max(self.rate(c) for c in ("FULL", "CONCAT", "SHARDED"))

    @property
    def unreliability(self) -> float:
        """Aptitude minus SHARDED rate (paper: unreliability)."""
        return self.aptitude - self.rate("SHARDED")

    @property
    def premature_rate(self) -> float:
        rows = [r for r in self.results if r.condition == "SHARDED"]
        return (
            sum(r.premature_commit for r in rows) / len(rows) if rows else 0.0
        )

    def to_dict(self) -> dict:
        return {
            "full": round(self.rate("FULL"), 4),
            "concat": round(self.rate("CONCAT"), 4),
            "sharded": round(self.rate("SHARDED"), 4),
            "relative_drop": round(self.drop, 4),
            "aptitude": round(self.aptitude, 4),
            "unreliability": round(self.unreliability, 4),
            "premature_commit_rate": round(self.premature_rate, 4),
            "n_tasks": len({r.task_id for r in self.results}),
            "results": [vars(r) for r in self.results],
        }

    def to_markdown(self) -> str:
        d = self.to_dict()
        return (
            "| Condition | Pass rate |\n|---|---|\n"
            f"| FULL (single turn) | {d['full']:.0%} |\n"
            f"| CONCAT (control) | {d['concat']:.0%} |\n"
            f"| SHARDED (multi-turn) | {d['sharded']:.0%} |\n\n"
            f"**Relative drop FULL→SHARDED: {d['relative_drop']:.0%}** "
            f"over {d['n_tasks']} tasks. "
            f"Aptitude {d['aptitude']:.0%}, unreliability "
            f"{d['unreliability']:.0%}, premature-commit rate "
            f"{d['premature_commit_rate']:.0%}.\n"
        )


_COMMIT_HINTS = ("the answer is", "final answer", "therefore", "so the")


def _looks_committed(reply: str, task: Task) -> bool:
    low = reply.lower()
    if task.scorer == "contains-all":
        answered = score(task, reply)
    else:
        answered = _norm(task.answer) in _norm(reply)
    return answered or any(h in low for h in _COMMIT_HINTS)


def run_task(task: Task, shards: Sequence[str], model: ModelFn) -> list[RunResult]:
    out = []
    for condition, first in (
        ("FULL", task.prompt),
        ("CONCAT", " ".join(shards)),
    ):
        reply = model([{"role": "user", "content": first}])
        out.append(
            RunResult(task.id, condition, score(task, reply), reply, 1,
                      scorer=task.scorer)
        )

    history: list = []
    premature = False
    reply = ""
    for i, shard in enumerate(shards):
        history.append({"role": "user", "content": shard})
        reply = model(list(history))
        history.append({"role": "assistant", "content": reply})
        if i < len(shards) - 1 and _looks_committed(reply, task):
            premature = True
    out.append(
        RunResult(
            task.id, "SHARDED", score(task, reply), reply, len(shards),
            premature, scorer=task.scorer,
        )
    )
    return out


def run_eval(
    tasks: Sequence[Task], model: ModelFn, sharder: Sharder | None = None
) -> Report:
    sharder = sharder or RuleSharder()
    report = Report()
    for task in tasks:
        report.results.extend(run_task(task, sharder.shard(task), model))
    return report
