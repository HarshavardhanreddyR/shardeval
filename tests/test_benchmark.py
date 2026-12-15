import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from shardeval.benchmark import (
    BenchmarkError,
    build_conditions,
    fetch_benchmark,
    report_template,
    stratified_subset,
    subset_manifest,
)


def record(family, idx, **extra):
    base = {
        "task_id": f"sharded-{family}/{idx}",
        "task": family,
        "shards": [
            {"shard_id": 1, "shard": f"{family} fact one"},
            {"shard_id": 2, "shard": f"{family} fact two"},
        ],
    }
    base.update(extra)
    return base


def synthetic_records():
    records = []
    for i in range(12):
        records.append(record("math", i, question=f"math q{i}?",
                              answer="#### 4"))
        records.append(record("code", i, prompt=f"def f{i}(): ...",
                              test="assert True"))
        records.append(record(
            "actions", i,
            fully_specified_question=[[{"role": "user",
                                        "content": f"do thing {i}"}]],
            function=[], reference_answer=[]))
        records.append(record("data2text", i, references=["a sentence."]))
        records.append(record(
            "summary", i, query=f"summary q{i}?",
            documents=[{"document_index": 7, "document_text": "doc seven"},
                       {"document_index": 3, "document_text": "doc three"}],
            shards=[{"shard_id": 0, "shard": "", "doc_idxs": [7]},
                    {"shard_id": 1, "shard": "", "doc_idxs": [3]}],
            insights=[]))
    records.append(record("database", 0,
                          fully_specified_question="select ?",
                          reference_sql="SELECT 1", db_id="db"))
    return records


class TestBuildConditions(unittest.TestCase):
    def test_math_full_from_question(self):
        c = build_conditions(record("math", 1, question="q?", answer="#### 4"))
        self.assertEqual(c["full"], "q?")
        self.assertEqual(c["full_source"], "question")
        self.assertEqual(c["concat"], "math fact one\nmath fact two")
        self.assertEqual(len(c["sharded"]), 2)
        self.assertEqual(c["eval"], {"answer": "#### 4"})

    def test_actions_full_from_message_lists(self):
        c = build_conditions(synthetic_records()[2])
        self.assertEqual(c["full"], "do thing 0")
        self.assertEqual(c["full_source"], "fully_specified_question")

    def test_data2text_has_no_full_and_says_so(self):
        c = build_conditions(record("data2text", 1, references=["x."]))
        self.assertIsNone(c["full"])
        self.assertIsNone(c["full_source"])
        self.assertTrue(c["concat"])

    def test_code_without_prompt_has_no_full(self):
        c = build_conditions(record("code", 9, test="assert True"))
        self.assertIsNone(c["full"])

    def test_summary_expands_doc_refs_and_prepends_query(self):
        summary = [r for r in synthetic_records()
                   if r["task"] == "summary"][0]
        c = build_conditions(summary)
        self.assertEqual(c["sharded"][0], "summary q0?\n\ndoc seven")
        self.assertEqual(c["sharded"][1], "doc three")
        # FULL is query + documents in original document order.
        self.assertEqual(c["full"], "summary q0?\n\ndoc three\n\ndoc seven")
        self.assertEqual(c["full_source"], "query+documents")


class TestSubset(unittest.TestCase):
    def test_quotas_and_determinism(self):
        records = synthetic_records()
        first = [r["task_id"] for r in stratified_subset(records)]
        second = [r["task_id"]
                  for r in stratified_subset(list(reversed(records)))]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 40)
        manifest = subset_manifest(stratified_subset(records))
        families = {}
        for row in manifest:
            families[row["family"]] = families.get(row["family"], 0) + 1
        self.assertEqual(families, {"math": 10, "code": 10, "actions": 8,
                                    "data2text": 6, "summary": 6})
        # database never enters the subset.
        self.assertNotIn("database", families)

    def test_short_family_is_an_error_not_a_smaller_subset(self):
        with self.assertRaises(BenchmarkError):
            stratified_subset(synthetic_records()[:4])


class TestFetch(unittest.TestCase):
    def test_hash_mismatch_refused_and_nothing_left_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BenchmarkError):
                fetch_benchmark(tmp, opener=lambda url: b"not the data")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_verified_download_then_cache_reuse(self):
        payload = json.dumps([{"task_id": "x"}]).encode()
        digest = hashlib.sha256(payload).hexdigest()
        calls = []

        def opener(url):
            calls.append(url)
            return payload

        with tempfile.TemporaryDirectory() as tmp:
            path = fetch_benchmark(tmp, opener=opener,
                                   expected_sha256=digest)
            self.assertEqual(path.read_bytes(), payload)
            again = fetch_benchmark(tmp, opener=opener,
                                    expected_sha256=digest)
            self.assertEqual(again, path)
            self.assertEqual(len(calls), 1)  # second call hit the cache


class TestReportTemplate(unittest.TestCase):
    def test_placeholders_and_honest_denominators(self):
        manifest = subset_manifest(stratified_subset(synthetic_records()))
        text = report_template(manifest)
        self.assertIn("x/40", text)
        # data2text has no FULL form; the template must say so.
        self.assertIn("n/a (no FULL form)", text)
        self.assertIn("FULL available for 34/40", text)
        self.assertIn("no significance claims", text)


if __name__ == "__main__":
    unittest.main()
