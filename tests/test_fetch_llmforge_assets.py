import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import fetch_llmforge_assets


class FetchLlmforgeAssetsTest(unittest.TestCase):
    def test_main_writes_public_section_data(self):
        responses = {
            "/api/problems?page=1": {
                "totalPages": 1,
                "data": [
                    {
                        "id": "p1",
                        "title": "Weight Init",
                        "slug": "weight-init",
                        "difficulty": "easy",
                        "category": "basics",
                        "totalSubmissions": 12,
                        "acceptanceRate": 66.7,
                        "solutionCode": json.dumps({"python": "print('ok')"}),
                    }
                ],
            },
            "/api/problems/weight-init": {
                "testCases": [{"name": "case", "input": "1", "expectedOutput": "1"}]
            },
            "/api/interview/categories": [
                {"id": "c1", "name": "Architecture", "slug": "architecture"}
            ],
            "/api/interview/categories/architecture/questions": {
                "category": {"id": "c1", "name": "Architecture", "slug": "architecture"},
                "questions": [{"id": "q1", "title": "What is attention?"}],
            },
            "/api/learning-paths": {"data": [{"id": "l1", "title": "Agent Path"}]},
            "/api/papers": {"data": [{"id": "paper1", "title": "Paper"}]},
            "/api/posts": {"data": [{"id": "post1", "title": "Post"}]},
            "/api/posts/config": {"discussionMode": "REVIEW_REQUIRED"},
        }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(fetch_llmforge_assets, "ROOT", root), mock.patch.object(
                fetch_llmforge_assets, "DATA_DIR", root / "data"
            ), mock.patch.object(
                fetch_llmforge_assets, "SOLUTIONS_DIR", root / "solutions"
            ), mock.patch.object(
                fetch_llmforge_assets, "fetch_json", side_effect=lambda path: responses[path]
            ):
                fetch_llmforge_assets.main()

            data_dir = root / "data"
            self.assertEqual(read_json(data_dir / "problems.json")["count"], 1)
            problem = read_json(data_dir / "problems.json")["problems"][0]
            self.assertEqual(problem["totalSubmissions"], 12)
            self.assertEqual(problem["acceptanceRate"], 66.7)
            self.assertEqual(len(list((root / "solutions").glob("*.py"))), 1)
            self.assertEqual(read_json(data_dir / "interview.json")["questionCount"], 1)
            self.assertEqual(read_json(data_dir / "learning_paths.json")["count"], 1)
            self.assertEqual(read_json(data_dir / "papers.json")["count"], 1)
            self.assertEqual(read_json(data_dir / "posts.json")["count"], 1)
            self.assertEqual(
                read_json(data_dir / "post_config.json")["config"]["discussionMode"],
                "REVIEW_REQUIRED",
            )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
