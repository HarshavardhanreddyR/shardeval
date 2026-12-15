import json
import tempfile
import unittest
from pathlib import Path

from shardeval.benchmark_run import (
    main,
    render_summary,
    run_conditions,
    score_reply,
    write_results,
)


def cond(family, ev, full="full text", task_id=None):
    return {
        "task_id": task_id or f"t-{family}",
        "family": family,
        "full": full,
        "full_source": "question" if full else None,
        "concat": "fact one\nfact two",
        "sharded": ["fact one", "fact two"],
        "eval": ev,
    }


class TestScorers(unittest.TestCase):
    def test_math_final_number(self):
        self.assertTrue(score_reply("math", "so #### 42", {"answer": "#### 42"}).passed)
        self.assertFalse(score_reply("math", "the answer is 41", {"answer": "#### 42"}).passed)

    def test_code_test_harness(self):
        ev = {"test": "assert add(2, 3) == 5"}
        self.assertTrue(score_reply(
            "code", "```python\ndef add(a, b):\n    return a + b\n```", ev).passed)
        self.assertFalse(score_reply(
            "code", "```python\ndef add(a, b):\n    return a - b\n```", ev).passed)

    def test_code_livecodebench_public_cases_stated(self):
        ev = {"public_test_cases": [{"input": "2 3\n", "output": "5"}]}
        s = score_reply("code", "a, b = map(int, input().split())\nprint(a + b)", ev)
        self.assertTrue(s.passed)
        self.assertIn("public-stdin-stdout", s.scorer)
        self.assertIn("no test harness", s.scorer)

    def test_actions_reference_calls(self):
        ev = {"reference_answer": [{"name": "book", "arguments": {"city": "Oslo"}}]}
        self.assertTrue(score_reply("actions", '[{"name": "book", "arguments": {"city": "Oslo"}}]', ev).passed)
        self.assertFalse(score_reply("actions", "book(city='Bergen')", ev).passed)

    def test_data2text_and_summary_proxies_labelled(self):
        s = score_reply("data2text", "the cat sat on the mat",
                        {"references": ["the cat sat on the mat"]})
        self.assertTrue(s.passed)
        self.assertIn("lexical proxy", s.scorer)
        s = score_reply("summary", "revenue grew while costs fell sharply",
                        {"insights": ["revenue grew", "costs fell"]})
        self.assertTrue(s.passed)
        self.assertIn("lexical proxy", s.scorer)


class TestRunner(unittest.TestCase):
    def test_fake_model_all_conditions_and_full_denominator(self):
        conditions = [
            cond("math", {"answer": "#### 4"}),
            cond("data2text", {"references": ["a red fox runs"]}, full=None),
        ]

        def fake(messages):
            users = [m["content"] for m in messages if m["role"] == "user"]
            if len(users) > 1 and len(users) < 2:
                return "the answer is 4"  # unreachable; keeps shape clear
            return "the answer is 4; a red fox runs"

        results = run_conditions(conditions, fake)
        # FULL only where a FULL form exists: 3 + 2 rows.
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r.passed for r in results))
        summary = render_summary(results, "fake-for-tests", "2026-12-15")
        self.assertIn("| math | 1 | 1/1 | 1/1 | 1/1 |", summary)
        self.assertIn("| data2text | 1 | n/a | 1/1 | 1/1 |", summary)
        self.assertIn("Paired FULL->SHARDED", summary)

    def test_premature_commit_flagged(self):
        conditions = [cond("math", {"answer": "#### 4"})]
        replies = iter(["the answer is 4", "the answer is 4",
                        "the answer is 4", "the answer is 4"])
        results = run_conditions(conditions, lambda m: next(replies))
        sharded = [r for r in results if r.condition == "SHARDED"][0]
        self.assertTrue(sharded.premature_commit)

    def test_write_results_jsonl_and_summary(self):
        results = run_conditions(
            [cond("math", {"answer": "#### 4"})],
            lambda m: "the answer is 4")
        with tempfile.TemporaryDirectory() as tmp:
            out = write_results(results, Path(tmp) / "r", "m", "2026-12-15")
            rows = [json.loads(line) for line in
                    (out / "results.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 3)
            self.assertIn("scorer", rows[0])
            self.assertIn("Benchmark results", (out / "summary.md").read_text())

    def test_demo_model_refused(self):
        with self.assertRaises(SystemExit):
            main(["--model", "demo", "--date", "2026-12-15"])


if __name__ == "__main__":
    unittest.main()
