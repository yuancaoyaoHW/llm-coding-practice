import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
sys.path.insert(0, str(APP_DIR))
from judge import run_submission  # noqa: E402


def summarize(value, limit=500):
    rendered = repr(value)
    if len(rendered) <= limit:
        return rendered
    return rendered[:limit] + f"... <truncated {len(rendered) - limit} chars>"


class ReferenceSolutionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problems = json.loads((ROOT / "data" / "problems.json").read_text(encoding="utf-8"))[
            "problems"
        ]

    def test_all_reference_solutions_pass_committed_cases(self):
        failures = []
        exercised = 0
        for index, problem in enumerate(self.problems, start=1):
            slug = problem["slug"]
            solution_path = ROOT / problem["solutionFile"]
            code = solution_path.read_text(encoding="utf-8")
            print(f"[{index}/{len(self.problems)}] {slug}", file=sys.stderr, flush=True)
            try:
                result = run_submission(code, problem["testCases"])
            except Exception as exc:
                failures.append(f"{slug}: {type(exc).__name__}: {exc}")
                exercised += 1
                continue
            exercised += 1

            if result.get("stderr"):
                failures.append(f"{slug}: runner stderr: {result['stderr'].strip()}")
                continue

            for case in result["results"]:
                if case["ok"]:
                    continue
                if "error" in case:
                    detail = case["error"].strip().splitlines()[-1]
                else:
                    actual = summarize(case.get("actual"))
                    expected = summarize(case.get("expected"))
                    detail = f"actual={actual} expected={expected}"
                failures.append(f"{slug}/{case['name']}: {detail}")

        self.assertEqual(len(self.problems), exercised)
        if failures:
            self.fail("Reference solution failures:\n" + "\n".join(failures))

    def test_problem_catalog_has_expected_reference_solution_count(self):
        problems = json.loads((ROOT / "data" / "problems.json").read_text(encoding="utf-8"))
        self.assertEqual(95, len(problems["problems"]))


if __name__ == "__main__":
    unittest.main()
