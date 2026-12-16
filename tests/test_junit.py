import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from shardeval.cli import main
from shardeval.core import Report, RunResult
from shardeval.junit import report_to_junit


def _report(rows):
    report = Report()
    for task_id, condition, passed in rows:
        report.results.append(
            RunResult(task_id, condition, passed, f"reply-{condition}", 1)
        )
    return report


class JUnitTest(unittest.TestCase):
    def test_pass_and_drop_failure(self):
        xml = report_to_junit(
            _report(
                [
                    ("ok", "FULL", True),
                    ("ok", "SHARDED", True),
                    ("dropped", "FULL", True),
                    ("dropped", "SHARDED", False),
                    ("hopeless", "FULL", False),
                    ("hopeless", "SHARDED", False),
                ]
            )
        )
        root = ET.fromstring(xml)
        self.assertEqual(root.tag, "testsuites")
        self.assertEqual(root.attrib["tests"], "3")
        self.assertEqual(root.attrib["failures"], "1")
        self.assertEqual(root.attrib["skipped"], "1")
        suite = root.find("testsuite")
        self.assertIn("relative drop", suite.attrib["name"])
        cases = {c.attrib["name"]: c for c in suite.findall("testcase")}
        self.assertIsNone(cases["ok"].find("failure"))
        failure = cases["dropped"].find("failure")
        self.assertIsNotNone(failure)
        self.assertIn("multi-turn drop", failure.attrib["message"])
        self.assertIn("SHARDED reply", failure.text)
        # FULL baseline failed: skipped, not blamed on sharding.
        self.assertIsNotNone(cases["hopeless"].find("skipped"))
        self.assertIsNone(cases["hopeless"].find("failure"))

    def test_empty_report(self):
        root = ET.fromstring(report_to_junit(Report()))
        self.assertEqual(root.attrib["tests"], "0")
        self.assertEqual(root.attrib["failures"], "0")
        self.assertEqual(root.find("testsuite").findall("testcase"), [])

    def test_cli_demo_writes_junit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.xml"
            self.assertEqual(main(["--demo", "--junit", str(out)]), 0)
            root = ET.fromstring(out.read_text())
            self.assertGreater(int(root.attrib["tests"]), 0)


if __name__ == "__main__":
    unittest.main()
