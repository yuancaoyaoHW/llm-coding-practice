import http.client
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock


APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))
import server  # noqa: E402


class ServerApiTest(unittest.TestCase):
    def test_problem_detail_unwraps_legacy_python_starter_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir()
            solution_file = root / "solutions" / "causal-attention.py"
            solution_file.parent.mkdir()
            solution_file.write_text("def causal_attention(Q, K, V):\n    return V\n", encoding="utf-8")
            (data_dir / "problems.json").write_text(
                json.dumps(
                    {
                        "count": 1,
                        "problems": [
                            {
                                "title": "Causal Self-Attention",
                                "slug": "causal-attention",
                                "difficulty": "MEDIUM",
                                "category": "注意力机制",
                                "sourceUrl": "https://llmforge.cn/problems/causal-attention",
                                "starterCode": json.dumps(
                                    {"python": "import torch\n\ndef causal_attention(Q, K, V):\n    pass"}
                                ),
                                "solutionFile": "solutions/causal-attention.py",
                                "testCases": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.object(server, "ROOT", root), mock.patch.object(
                server, "DATA_FILE", data_dir / "problems.json"
            ):
                httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                try:
                    payload = get_json(httpd.server_address[1], "/api/problems/causal-attention")
                finally:
                    httpd.shutdown()
                    thread.join(timeout=2)
                    httpd.server_close()

            self.assertEqual(
                "import torch\n\ndef causal_attention(Q, K, V):\n    pass",
                payload["starterCode"],
            )

    def test_state_api_unwraps_legacy_python_problem_drafts(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "local_state.json"
            state_file.write_text(
                json.dumps(
                    {
                        "problemDrafts": {
                            "causal-attention": json.dumps(
                                {"python": "import torch\n\ndef causal_attention(Q, K, V):\n    pass"}
                            )
                        }
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.object(server, "STATE_FILE", state_file):
                state = server.load_state()

            self.assertEqual(
                "import torch\n\ndef causal_attention(Q, K, V):\n    pass",
                state["problemDrafts"]["causal-attention"],
            )

    def test_public_section_api_and_local_state_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            web_dir = root / "web"
            data_dir.mkdir()
            web_dir.mkdir()
            (web_dir / "index.html").write_text("<!doctype html><div id=\"app\"></div>", encoding="utf-8")
            (data_dir / "problems.json").write_text(
                json.dumps(
                    {
                        "count": 1,
                        "problems": [
                            {
                                "title": "Weight Init",
                                "slug": "weight-init",
                                "difficulty": "EASY",
                                "category": "基础层",
                                "sourceUrl": "https://llmforge.cn/problems/weight-init",
                                "testCases": [],
                                "totalSubmissions": 12,
                                "acceptanceRate": 66.7,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (data_dir / "interview.json").write_text(
                json.dumps({"count": 1, "questionCount": 1, "categories": []}),
                encoding="utf-8",
            )
            (data_dir / "learning_paths.json").write_text(
                json.dumps({"count": 1, "learningPaths": [{"id": "l1"}]}),
                encoding="utf-8",
            )
            (data_dir / "papers.json").write_text(
                json.dumps({"count": 1, "papers": [{"id": "p1"}]}), encoding="utf-8"
            )
            (data_dir / "posts.json").write_text(
                json.dumps({"count": 1, "posts": [{"id": "post1"}]}), encoding="utf-8"
            )
            (data_dir / "post_config.json").write_text(
                json.dumps({"config": {"discussionMode": "REVIEW_REQUIRED"}}),
                encoding="utf-8",
            )

            with mock.patch.object(server, "ROOT", root), mock.patch.object(
                server, "WEB_DIR", web_dir
            ), mock.patch.object(
                server, "DATA_FILE", data_dir / "problems.json"
            ), mock.patch.object(
                server, "STATE_FILE", data_dir / "local_state.json"
            ):
                httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
                thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                thread.start()
                try:
                    port = httpd.server_address[1]
                    self.assertEqual(get_json(port, "/api/interview")["questionCount"], 1)
                    self.assertEqual(get_json(port, "/api/learning-paths")["count"], 1)
                    self.assertEqual(get_json(port, "/api/papers")["count"], 1)
                    self.assertEqual(get_json(port, "/api/posts")["count"], 1)
                    problem_summary = get_json(port, "/api/problems")["problems"][0]
                    self.assertEqual(problem_summary["totalSubmissions"], 12)
                    self.assertEqual(problem_summary["acceptanceRate"], 66.7)
                    self.assertEqual(
                        get_json(port, "/api/posts/config")["config"]["discussionMode"],
                        "REVIEW_REQUIRED",
                    )

                    initial_state = get_json(port, "/api/state")
                    self.assertIn("problemDrafts", initial_state)
                    self.assertIn("recentRuns", initial_state)
                    self.assertEqual(initial_state["problemDrafts"], {})
                    self.assertEqual(initial_state["recentRuns"], {})

                    updated = post_json(
                        port,
                        "/api/state",
                        {
                            "session": {"email": "local@example.test"},
                            "favorites": ["weight-init"],
                            "problemDrafts": {"weight-init": "draft code"},
                            "recentRuns": {"weight-init": {"ok": True}},
                        },
                    )
                    self.assertEqual(updated["session"]["email"], "local@example.test")
                    state = get_json(port, "/api/state")
                    self.assertEqual(state["favorites"], ["weight-init"])
                    self.assertEqual(state["problemDrafts"]["weight-init"], "draft code")
                    self.assertTrue(state["recentRuns"]["weight-init"]["ok"])

                    status, payload = post_json(
                        port, "/api/run", {"slug": "missing", "code": "print('x')"}, with_status=True
                    )
                    self.assertEqual(status, 404)
                    self.assertEqual(payload["error"], "problem not found")

                    for spa_path in (
                        "/problems",
                        "/interview",
                        "/learning",
                        "/papers",
                        "/discuss",
                        "/login",
                        "/register",
                    ):
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        conn.request("GET", spa_path)
                        response = conn.getresponse()
                        html = response.read().decode("utf-8")
                        conn.close()
                        self.assertEqual(response.status, 200, spa_path)
                        self.assertIn('id="app"', html, spa_path)
                finally:
                    httpd.shutdown()
                    thread.join(timeout=2)
                    httpd.server_close()


def get_json(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path)
    response = conn.getresponse()
    body = response.read().decode("utf-8")
    conn.close()
    if response.status != 200:
        raise AssertionError(f"GET {path} returned {response.status}: {body}")
    return json.loads(body)


def post_json(port, path, payload, with_status=False):
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    response = conn.getresponse()
    text = response.read().decode("utf-8")
    conn.close()
    parsed = json.loads(text)
    if with_status:
        return response.status, parsed
    if response.status != 200:
        raise AssertionError(f"POST {path} returned {response.status}: {text}")
    return parsed


if __name__ == "__main__":
    unittest.main()
