import unittest

from shardeval.core import (
    LLMSharder,
    RuleSharder,
    Task,
    rule_shard,
    run_eval,
    score,
)
from shardeval.models import demo_model

TASK = Task(
    id="t1",
    prompt="A crate holds 12 boxes. There are 7 crates. How many boxes?",
    answer="84",
)


class TestSharding(unittest.TestCase):
    def test_rule_shard_one_sentence_each(self):
        self.assertEqual(len(rule_shard(TASK.prompt)), 3)

    def test_rule_shard_single_sentence(self):
        self.assertEqual(rule_shard("Just one?"), ["Just one?"])

    def test_presharded_wins(self):
        t = Task("t", "p", "a", shards=("x", "y"))
        self.assertEqual(RuleSharder().shard(t), ["x", "y"])

    def test_llm_sharder_parses_json(self):
        s = LLMSharder(lambda m: '["first fact", "the question?"]')
        self.assertEqual(s.shard(TASK), ["first fact", "the question?"])

    def test_llm_sharder_falls_back_on_garbage(self):
        s = LLMSharder(lambda m: "no json here")
        self.assertEqual(s.shard(TASK), rule_shard(TASK.prompt))


class TestScoring(unittest.TestCase):
    def test_contains(self):
        self.assertTrue(score(TASK, "The answer is 84 boxes."))

    def test_exact_normalizes(self):
        t = Task("t", "p", "84", scorer="exact")
        self.assertTrue(score(t, " 84. "))
        self.assertFalse(score(t, "84 boxes"))

    def test_contains_all_list_pass_and_partial_fail(self):
        t = Task("t", "p", ["Paris", "France"], scorer="contains-all")
        self.assertTrue(score(t, "The capital of FRANCE is paris."))
        self.assertFalse(score(t, "The capital is Paris."))

    def test_contains_all_pipe_string_and_list_answer_dict(self):
        pipe = Task.from_dict(
            {"id": "t", "prompt": "p", "answer": "Paris | France",
             "scorer": "contains-all"}
        )
        self.assertEqual(pipe.answer, ("Paris", "France"))
        listed = Task.from_dict(
            {"id": "t", "prompt": "p", "answer": ["Paris", "France"]}
        )
        self.assertEqual(listed.scorer, "contains-all")
        self.assertTrue(score(listed, "france, paris"))

    def test_contains_all_empty_fragments_rejected(self):
        for answer in ([], ["Paris", " "], "", "Paris|", ["."],
                       ["Paris", "."], ". | Paris"):
            with self.assertRaises(ValueError):
                Task("t", "p", answer, scorer="contains-all")

    def test_contains_all_report_carries_scorer(self):
        t = Task("t", "Name both.", ["Paris", "France"],
                 scorer="contains-all", shards=("Name", "both."))
        report = run_eval([t], lambda m: "Paris, France")
        self.assertEqual(report.rate("FULL"), 1.0)
        self.assertTrue(
            all(r["scorer"] == "contains-all"
                for r in report.to_dict()["results"])
        )


class TestRun(unittest.TestCase):
    def test_paired_conditions_and_drop(self):
        report = run_eval([TASK], demo_model())
        self.assertEqual(report.rate("FULL"), 1.0)
        self.assertEqual(report.rate("SHARDED"), 0.0)
        self.assertEqual(report.drop, 1.0)
        self.assertEqual(report.premature_rate, 1.0)
        d = report.to_dict()
        self.assertEqual(d["n_tasks"], 1)
        self.assertIn("Relative drop", report.to_markdown())

    def test_perfect_model_no_drop(self):
        report = run_eval([TASK], lambda m: "84")
        self.assertEqual(report.drop, 0.0)
        self.assertEqual(report.unreliability, 0.0)


if __name__ == "__main__":
    unittest.main()
