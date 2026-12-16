"""JUnit XML report for CI systems.

One testcase per task. A task fails when the SHARDED run fails a task
the FULL run passed -- that is the multi-turn drop, per task. A task
whose FULL baseline already fails is reported as skipped: the drop is
not attributable to sharding, and calling it a failure would blame
multi-turn degradation for a task the model cannot do at all.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from .core import Report


def report_to_junit(report: Report) -> str:
    by_task: dict[str, dict[str, object]] = {}
    for r in report.results:
        by_task.setdefault(r.task_id, {})[r.condition] = r

    d = report.to_dict()
    suite_name = (
        f"shardeval FULL {d['full']:.0%} -> SHARDED {d['sharded']:.0%} "
        f"(relative drop {d['relative_drop']:.0%}, {d['n_tasks']} tasks)"
    )

    failures = skipped = 0
    cases = []
    for task_id in sorted(by_task):
        rows = by_task[task_id]
        full, sharded = rows.get("FULL"), rows.get("SHARDED")
        case = ET.Element(
            "testcase", {"classname": "shardeval", "name": task_id}
        )
        if full is None or sharded is None:
            skipped += 1
            ET.SubElement(
                case, "skipped", {"message": "missing FULL or SHARDED run"}
            )
        elif not full.passed:
            skipped += 1
            ET.SubElement(
                case,
                "skipped",
                {"message": "FULL baseline failed; drop not attributable"},
            )
        elif not sharded.passed:
            failures += 1
            msg = "passed FULL, failed SHARDED (multi-turn drop)"
            if sharded.premature_commit:
                msg += "; premature commit before all shards arrived"
            failure = ET.SubElement(
                case, "failure", {"message": msg, "type": "sharded-drop"}
            )
            failure.text = (
                f"FULL reply: {full.reply}\n"
                f"SHARDED reply ({sharded.turns} turns): {sharded.reply}"
            )
        cases.append(case)

    suite = ET.Element(
        "testsuite",
        {
            "name": suite_name,
            "tests": str(len(cases)),
            "failures": str(failures),
            "errors": "0",
            "skipped": str(skipped),
        },
    )
    suite.extend(cases)
    root = ET.Element(
        "testsuites",
        {
            "tests": str(len(cases)),
            "failures": str(failures),
            "errors": "0",
            "skipped": str(skipped),
        },
    )
    root.append(suite)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
