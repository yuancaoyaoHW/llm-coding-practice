#!/usr/bin/env python3
import json
import mimetypes
import pathlib
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

from judge import run_submission


ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
DATA_FILE = ROOT / "data" / "problems.json"
STATE_FILE = ROOT / "data" / "local_state.json"
DATA_ENDPOINTS = {
    "/api/interview": "interview.json",
    "/api/learning-paths": "learning_paths.json",
    "/api/papers": "papers.json",
    "/api/posts": "posts.json",
    "/api/posts/config": "post_config.json",
}


def load_data():
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    problems = data.get("problems")
    if isinstance(problems, list):
        data = {
            **data,
            "problems": [normalize_problem_code_fields(item) for item in problems],
        }
    return data


def load_json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def default_state():
    return {
        "session": None,
        "favorites": [],
        "mastered": [],
        "likes": [],
        "bookmarks": [],
        "posts": [],
        "learningProgress": {},
        "problemDrafts": {},
        "recentRuns": {},
    }


def normalize_problem_draft(value):
    if not isinstance(value, str):
        return value
    trimmed = value.strip()
    if not trimmed.startswith("{"):
        return value
    parsed = json.loads(trimmed)
    if isinstance(parsed, dict) and isinstance(parsed.get("python"), str):
        return parsed["python"]
    return value


def normalize_state(state):
    drafts = state.get("problemDrafts")
    if not isinstance(drafts, dict):
        return state
    return {
        **state,
        "problemDrafts": {
            slug: normalize_problem_draft(draft) for slug, draft in drafts.items()
        },
    }


def normalize_problem_code_fields(problem):
    return {
        **problem,
        **{
            key: normalize_problem_draft(problem[key])
            for key in ("starterCode", "solutionCode")
            if key in problem
        },
    }


def load_state():
    if not STATE_FILE.exists():
        return default_state()
    return normalize_state(load_json_file(STATE_FILE))


def save_state(state):
    STATE_FILE.parent.mkdir(exist_ok=True)
    state = normalize_state(state)
    STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path in DATA_ENDPOINTS:
            self.send_json(200, load_json_file(ROOT / "data" / DATA_ENDPOINTS[path]))
            return

        if path == "/api/state":
            self.send_json(200, load_state())
            return

        if path == "/api/problems":
            data = load_data()
            self.send_json(
                200,
                {
                    "count": data["count"],
                    "problems": [
                        {
                            "title": item["title"],
                            "slug": item["slug"],
                            "difficulty": item["difficulty"],
                            "category": item["category"],
                            "sourceUrl": item["sourceUrl"],
                            "testCaseCount": len(item["testCases"]),
                            "totalSubmissions": item.get("totalSubmissions"),
                            "acceptanceRate": item.get("acceptanceRate"),
                        }
                        for item in data["problems"]
                    ],
                },
            )
            return

        if path.startswith("/api/problems/"):
            slug = path.rsplit("/", 1)[-1]
            problem = next((item for item in load_data()["problems"] if item["slug"] == slug), None)
            if problem is None:
                self.send_json(404, {"error": "problem not found"})
                return
            code = (ROOT / problem["solutionFile"]).read_text(encoding="utf-8")
            self.send_json(200, {**problem, "solutionCode": code})
            return

        file_path = WEB_DIR / ("index.html" if path == "/" else path.lstrip("/"))
        if not file_path.resolve().is_relative_to(WEB_DIR.resolve()):
            self.send_json(404, {"error": "not found"})
            return
        if not file_path.exists() and "." not in pathlib.Path(path).name:
            file_path = WEB_DIR / "index.html"
        if not file_path.exists():
            self.send_json(404, {"error": "not found"})
            return
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(file_path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path = unquote(urlparse(self.path).path)
        if path == "/api/state":
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                self.send_json(400, {"error": "state payload must be an object"})
                return
            state = {**load_state(), **payload}
            save_state(state)
            self.send_json(200, state)
            return

        if path != "/api/run":
            self.send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        slug = payload.get("slug")
        code = payload.get("code")
        problem = next((item for item in load_data()["problems"] if item["slug"] == slug), None)
        if problem is None:
            self.send_json(404, {"error": "problem not found"})
            return
        if not isinstance(code, str) or not code.strip():
            self.send_json(400, {"error": "code is required"})
            return
        result = run_submission(code, problem["testCases"])
        self.send_json(200, result)


def main():
    if not DATA_FILE.exists():
        raise SystemExit("missing data/problems.json; run scripts/fetch_llmforge_assets.py first")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"listening on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
