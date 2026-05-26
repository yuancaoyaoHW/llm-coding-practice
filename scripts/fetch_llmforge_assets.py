#!/usr/bin/env python3
import json
import pathlib
import urllib.request


ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SOLUTIONS_DIR = ROOT / "solutions"
BASE_URL = "https://llmforge.cn"


def fetch_json(path):
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def write_json(filename, payload):
    (DATA_DIR / filename).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def data_items(payload):
    if isinstance(payload, dict) and isinstance(payload.get("data"), list):
        return payload["data"]
    if isinstance(payload, list):
        return payload
    return []


def decode_solution_code(raw):
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw
    elif isinstance(raw, dict):
        parsed = raw
    else:
        return ""

    return parsed.get("python") or next(iter(parsed.values()), "")


def fetch_problems():
    page_one = fetch_json("/api/problems?page=1")
    total_pages = int(page_one["totalPages"])
    pages = [page_one] + [
        fetch_json(f"/api/problems?page={page}") for page in range(2, total_pages + 1)
    ]

    problems = []
    for item in [problem for page in pages for problem in page["data"]]:
        detail = fetch_json(f"/api/problems/{item['slug']}")
        solution_code = decode_solution_code(item.get("solutionCode"))
        solution_path = SOLUTIONS_DIR / f"{item['slug']}.py"
        solution_path.write_text(solution_code.rstrip() + "\n", encoding="utf-8")

        problems.append(
            {
                "id": item["id"],
                "title": item["title"],
                "slug": item["slug"],
                "difficulty": item["difficulty"],
                "category": item["category"],
                "totalSubmissions": item.get("totalSubmissions"),
                "acceptanceRate": item.get("acceptanceRate"),
                "description": item.get("description") or "",
                "explanation": item.get("explanation") or "",
                "starterCode": item.get("starterCode") or "",
                "solutionFile": str(solution_path.relative_to(ROOT)),
                "sourceUrl": f"{BASE_URL}/problems/{item['slug']}",
                "testCases": [
                    {
                        "name": case.get("name") or f"Case {index + 1}",
                        "desc": case.get("desc") or "",
                        "input": case.get("input") or "",
                        "expectedOutput": case.get("expectedOutput") or "",
                        "isPublic": bool(case.get("isPublic", True)),
                    }
                    for index, case in enumerate(detail.get("testCases") or [])
                ],
            }
        )

    return problems


def fetch_interview():
    categories = fetch_json("/api/interview/categories")
    sections = []

    for category in categories:
        slug = category["slug"]
        payload = fetch_json(f"/api/interview/categories/{slug}/questions")
        questions = data_items(payload.get("questions", [])) if isinstance(payload, dict) else []
        sections.append(
            {
                **category,
                "questions": questions,
                "questionCount": len(questions),
            }
        )

    return sections


def write_collection(filename, source_path, payload, key):
    items = data_items(payload)
    write_json(
        filename,
        {
            "source": f"{BASE_URL}{source_path}",
            "count": len(items),
            key: items,
        },
    )


def main():
    DATA_DIR.mkdir(exist_ok=True)
    SOLUTIONS_DIR.mkdir(exist_ok=True)

    problems = fetch_problems()
    interview = fetch_interview()
    learning_paths = fetch_json("/api/learning-paths")
    papers = fetch_json("/api/papers")
    posts = fetch_json("/api/posts")
    post_config = fetch_json("/api/posts/config")

    write_json(
        "problems.json",
        {
            "source": f"{BASE_URL}/problems",
            "count": len(problems),
            "problems": problems,
        },
    )
    write_json(
        "interview.json",
        {
            "source": f"{BASE_URL}/interview",
            "count": len(interview),
            "questionCount": sum(section["questionCount"] for section in interview),
            "categories": interview,
        },
    )
    write_collection(
        "learning_paths.json",
        "/api/learning-paths",
        learning_paths,
        "learningPaths",
    )
    write_collection("papers.json", "/api/papers", papers, "papers")
    write_collection("posts.json", "/api/posts", posts, "posts")
    write_json(
        "post_config.json",
        {
            "source": f"{BASE_URL}/api/posts/config",
            "config": post_config,
        },
    )
    print(f"wrote {len(problems)} problems")
    print(f"wrote {len(interview)} interview categories")
    print(f"wrote {len(data_items(learning_paths))} learning paths")
    print(f"wrote {len(data_items(papers))} papers")
    print(f"wrote {len(data_items(posts))} posts")


if __name__ == "__main__":
    main()
