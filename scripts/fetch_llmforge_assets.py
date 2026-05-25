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


def main():
    DATA_DIR.mkdir(exist_ok=True)
    SOLUTIONS_DIR.mkdir(exist_ok=True)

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

    (DATA_DIR / "problems.json").write_text(
        json.dumps(
            {
                "source": f"{BASE_URL}/problems",
                "count": len(problems),
                "problems": problems,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(problems)} problems")


if __name__ == "__main__":
    main()
