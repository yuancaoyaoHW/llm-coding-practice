import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
sys.path.insert(0, str(APP_DIR))
from judge import run_submission  # noqa: E402


class ReferenceSolutionsTest(unittest.TestCase):
    def test_rope_reference_solution_passes_committed_cases(self):
        problems = json.loads((ROOT / "data" / "problems.json").read_text(encoding="utf-8"))
        problem = next(item for item in problems["problems"] if item["slug"] == "rope")
        code = (ROOT / problem["solutionFile"]).read_text(encoding="utf-8")

        result = run_submission(code, problem["testCases"])

        failures = [case for case in result["results"] if not case["ok"]]
        self.assertEqual([], failures)


if __name__ == "__main__":
    unittest.main()
