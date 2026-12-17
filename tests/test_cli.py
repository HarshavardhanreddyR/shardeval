import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from shardeval import __version__
from shardeval.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()




class JsonlTaskIdTests(unittest.TestCase):
    def test_empty_and_whitespace_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            for task_id in ("", "  ", "\t", "\n"):
                with self.subTest(task_id=task_id):
                    path.write_text(
                        "\n" + json.dumps({
                            "id": task_id,
                            "prompt": "Q?",
                            "answer": "x",
                        }) + "\n",
                        encoding="utf-8",
                    )
                    code, out, err = run_cli(["--check", str(path)])
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn("line 2", err)
                    self.assertIn("task id", err)
                    self.assertNotIn("Traceback", err)

    def test_surrounding_whitespace_is_trimmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(
                json.dumps({
                    "id": " a ",
                    "prompt": "Q?",
                    "answer": "x",
                }) + "\n",
                encoding="utf-8",
            )
            code, out, err = run_cli(["--check", str(path), "--json"])
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertEqual(json.loads(out)["tasks"][0]["id"], "a")

    def test_duplicates_after_trimming(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps({
                        "id": task_id,
                        "prompt": "Q?",
                        "answer": "x",
                    })
                    for task_id in (" a ", "a", "b")
                ) + "\n",
                encoding="utf-8",
            )
            code, out, err = run_cli(["--check", str(path), "--json"])
            self.assertEqual(code, 0)
            report = json.loads(out)
            self.assertEqual(report["total"], 2)
            self.assertEqual(
                [task["id"] for task in report["tasks"]], ["a", "b"]
            )
            self.assertIn("line 2: duplicate id 'a'", err)



class JUnitPathTests(unittest.TestCase):
    def assert_invalid_path(self, path, problem):
        with mock.patch("shardeval.cli.run_eval") as evaluate:
            with mock.patch("shardeval.cli.openai_compatible") as model:
                code, out, err = run_cli([
                    str(FIXTURES / "tasks.csv"),
                    "--model", "test",
                    "--junit", str(path),
                ])

        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("--junit", err)
        self.assertIn(str(path), err)
        self.assertIn(problem, err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(len(err.strip().splitlines()), 1)
        evaluate.assert_not_called()
        model.assert_not_called()

    def test_missing_parent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing" / "report.xml"
            self.assert_invalid_path(path, "parent directory")
            self.assertFalse(path.parent.exists())

    def test_directory_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assert_invalid_path(Path(tmp), "directory")

    def test_unwritable_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.xml"
            path.write_text("existing report")
            with mock.patch("shardeval.cli.os.access", return_value=False):
                self.assert_invalid_path(path, "not writable")
            self.assertEqual(path.read_text(), "existing report")

    def test_valid_junit_report(self):
        import xml.etree.ElementTree as ET

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.xml"
            code, out, err = run_cli([
                "--demo", "--junit", str(path)
            ])
            self.assertEqual(code, 0)
            self.assertIn("JUnit report written", err)
            self.assertEqual(
                ET.parse(path).getroot().tag, "testsuites"
            )

    def test_validation_preserves_existing_report(self):
        from shardeval.cli import _validate_junit_path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.xml"
            path.write_text("existing report")
            _validate_junit_path(path)
            self.assertEqual(path.read_text(), "existing report")

    def test_final_write_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.xml"
            with mock.patch(
                "shardeval.cli.Path.write_text",
                side_effect=OSError("disk full"),
            ):
                code, out, err = run_cli([
                    "--demo", "--junit", str(path)
                ])

            self.assertEqual(code, 1)
            self.assertEqual(out, "")
            self.assertIn(str(path), err)
            self.assertIn("disk full", err)
            self.assertNotIn("Traceback", err)
            self.assertEqual(len(err.strip().splitlines()), 1)


class EmptyTaskFileTests(unittest.TestCase):
    def assert_clean_error(self, name, content, problem):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_text(content, encoding="utf-8")

            for flags in (
                [],
                ["--check"],
                ["--check", "--json"],
                ["--demo"],
            ):
                with self.subTest(flags=flags):
                    code, out, err = run_cli([str(path), *flags])
                    self.assertEqual(code, 1)
                    self.assertEqual(out, "")
                    self.assertIn(name, err)
                    self.assertIn(problem, err)
                    self.assertNotIn("Traceback", err)
                    self.assertEqual(len(err.strip().splitlines()), 1)

    def test_empty_jsonl(self):
        self.assert_clean_error(
            "empty.jsonl", "", "no tasks"
        )

    def test_header_only_csv(self):
        self.assert_clean_error(
            "empty.csv",
            "id,prompt,answer\n",
            "no importable CSV rows",
        )

    def test_empty_promptfoo(self):
        self.assert_clean_error(
            "empty.json",
            '{"tests": []}',
            "no tests list",
        )

    def test_valid_json_check_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "valid.jsonl"
            path.write_text(
                json.dumps({
                    "id": "a",
                    "prompt": "Q?",
                    "answer": "x",
                }) + "\n",
                encoding="utf-8",
            )

            code, out, err = run_cli(
                [str(path), "--check", "--json"]
            )
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            report = json.loads(out)
            self.assertTrue(report["ok"])
            self.assertEqual(report["total"], 1)
            self.assertEqual(report["tasks"][0]["id"], "a")


class VersionFlagTests(unittest.TestCase):
    def test_prints_package_version_and_exits_without_tasks_or_model(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {}, clear=True):
            with redirect_stdout(out), redirect_stderr(err):
                with self.assertRaises(SystemExit) as raised:
                    main(["--version"])
        self.assertEqual(raised.exception.code, 0)
        self.assertEqual(out.getvalue(), f"shardeval {__version__}\n")
        self.assertEqual(err.getvalue(), "")


class TimeoutTests(unittest.TestCase):
    args = [str(FIXTURES / "tasks.csv"), "--model", "test"]

    def test_request_timeout(self):
        for env, flags, expected in [
            ({}, [], 120),
            ({"SHARDEVAL_TIMEOUT": "75.5"}, [], 75.5),
            ({"SHARDEVAL_TIMEOUT": "bad"}, ["--timeout", "240.5"], 240.5),
            ({}, ["--check", "--llm-shard", "--timeout", "12"], 12),
        ]:
            with self.subTest(flags=flags, env=env), mock.patch.dict(os.environ, env, clear=True):
                with mock.patch("urllib.request.urlopen") as request:
                    request.return_value.__enter__.return_value.read.return_value = (
                        b'{"choices":[{"message":{"content":"[]"}}]}'
                    )
                    run_cli(self.args + flags)
                    self.assertTrue(request.called)
                    for call in request.call_args_list:
                        self.assertEqual(call.kwargs["timeout"], expected)

    def test_invalid_timeout_before_request(self):
        for value in ("0", "-1", "nan", "inf", "bad"):
            for env, flags in [({}, ["--timeout", value]), ({"SHARDEVAL_TIMEOUT": value}, [])]:
                with self.subTest(flags=flags, env=env), mock.patch.dict(os.environ, env, clear=True):
                    err = io.StringIO()
                    with mock.patch("urllib.request.urlopen") as request, redirect_stderr(err):
                        with self.assertRaises(SystemExit) as raised:
                            main(self.args + flags)
                        self.assertEqual(raised.exception.code, 2)
                        self.assertIn("--timeout", err.getvalue())
                        request.assert_not_called()




class TemperatureTests(unittest.TestCase):
    args = [str(FIXTURES / "tasks.csv"), "--model", "test"]

    def assert_request_temperature(self, env, flags, expected):
        with mock.patch.dict(os.environ, env, clear=True):
            with mock.patch("urllib.request.urlopen") as request:
                request.return_value.__enter__.return_value.read.return_value = (
                    b'{"choices":[{"message":{"content":"[]"}}]}'
                )
                code, _, _ = run_cli(self.args + flags)
                self.assertEqual(code, 0)
                self.assertTrue(request.called)

                for call in request.call_args_list:
                    body = json.loads(call.args[0].data)
                    self.assertEqual(body["temperature"], expected)

    def test_default_temperature(self):
        self.assert_request_temperature({}, [], 0.0)

    def test_environment_temperature(self):
        self.assert_request_temperature(
            {"SHARDEVAL_TEMPERATURE": "0.7"}, [], 0.7
        )

    def test_flag_temperature(self):
        for value in ("0", "0.5", "3.0"):
            with self.subTest(value=value):
                self.assert_request_temperature(
                    {}, ["--temperature", value], float(value)
                )

    def test_flag_overrides_environment(self):
        for value in ("0.7", "bad", "nan", "-1"):
            with self.subTest(value=value):
                self.assert_request_temperature(
                    {"SHARDEVAL_TEMPERATURE": value},
                    ["--temperature", "0"], 0.0
                )

    def test_llm_shard_temperature(self):
        for flags in (
            ["--llm-shard"],
            ["--check", "--llm-shard"],
        ):
            with self.subTest(flags=flags):
                self.assert_request_temperature(
                    {}, flags + ["--temperature", "0.8"], 0.8
                )

    def test_invalid_temperature_before_request(self):
        for value in ("-1", "nan", "inf", "-inf", "bad", ""):
            for env, flags in (
                ({}, [f"--temperature={value}"]),
                ({"SHARDEVAL_TEMPERATURE": value}, []),
            ):
                with self.subTest(env=env, flags=flags):
                    with mock.patch.dict(os.environ, env, clear=True):
                        err = io.StringIO()
                        with mock.patch("urllib.request.urlopen") as request:
                            with redirect_stderr(err):
                                with self.assertRaises(SystemExit) as raised:
                                    main(self.args + flags)

                        self.assertEqual(raised.exception.code, 2)
                        self.assertIn("--temperature", err.getvalue())
                        self.assertIn("finite, non-negative", err.getvalue())
                        self.assertNotIn("Traceback", err.getvalue())
                        request.assert_not_called()

class MaxDropTests(unittest.TestCase):
    # Demo drop is 100%, so any in-range threshold below 1 must fail
    # the gate and 1 must pass it.
    def test_gate_fires_and_passes_in_range(self):
        code, _, err = run_cli(["--demo", "--max-drop", "0.2"])
        self.assertEqual(code, 2)
        self.assertIn("GATE FAILED", err)
        code, _, err = run_cli(["--demo", "--max-drop", "1"])
        self.assertEqual(code, 0)
        self.assertNotIn("GATE FAILED", err)

    def test_out_of_range_max_drop_rejected(self):
        # nan/inf/>1 previously exited 0 on a 100% drop: the gate
        # compared false and silently never fired.
        for value in ("nan", "inf", "-inf", "1.5", "-0.1", "bad"):
            with self.subTest(value=value):
                err = io.StringIO()
                with redirect_stderr(err):
                    with self.assertRaises(SystemExit) as raised:
                        main(["--demo", "--max-drop", value])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("--max-drop", err.getvalue())


class CheckFlagTests(unittest.TestCase):
    def test_check_csv_fixture_without_model(self):
        # No API key / model configured: rule-mode check must not need one.
        with mock.patch.dict(os.environ, {}, clear=True):
            code, out, err = run_cli(["--check", str(FIXTURES / "tasks.csv")])
        self.assertEqual(code, 0)
        self.assertIn("refund-1\tcontains\t3 shards", out)
        self.assertIn("capital\tcontains\t1 shards", out)
        self.assertIn("total: 2 tasks", out)
        # Skipped rows still reported on stderr, not silently dropped.
        self.assertIn("csv import:", err)
        self.assertIn("line 4: missing answer", err)

    def test_check_jsonl_and_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(
                '{"id": "a", "prompt": "One fact. Another fact. '
                'What follows?", "answer": "x", "scorer": "exact"}\n'
                '{"id": "b", "prompt": "Single question?", '
                '"answer": "y"}\n'
            )
            code, out, _ = run_cli(["--check", "--json", str(path)])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertTrue(report["ok"])
        self.assertEqual(report["total"], 2)
        self.assertEqual(
            report["tasks"],
            [
                {"id": "a", "scorer": "exact", "shards": 3},
                {"id": "b", "scorer": "contains", "shards": 1},
            ],
        )
        self.assertEqual(report["zero_shard_tasks"], [])

    def test_check_jsonl_keeps_first_id_and_warns_on_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(
                '{"id": "a", "prompt": "First?", "answer": "x", "scorer": "exact"}\n'
                '\n'
                '{"id": "b", "prompt": "Second?", "answer": "y"}\n'
                '{"id": "a", "prompt": "Duplicate?", "answer": "z"}\n'
            )
            code, out, err = run_cli(["--check", "--json", str(path)])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["total"], 2)
        self.assertEqual([task["id"] for task in report["tasks"]], ["a", "b"])
        self.assertEqual(report["tasks"][0]["scorer"], "exact")
        self.assertIn("jsonl import: line 4: duplicate id 'a', row skipped", err)

    def test_check_zero_shard_task_exits_2_and_names_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(
                '{"id": "blank", "prompt": "   ", "answer": "x"}\n'
                '{"id": "fine", "prompt": "Real question?", '
                '"answer": "y"}\n'
            )
            code, out, err = run_cli(["--check", str(path)])
        self.assertEqual(code, 2)
        self.assertIn("blank", err)
        self.assertIn("zero steps", err)
        self.assertIn("total: 2 tasks", out)


if __name__ == "__main__":
    unittest.main()
