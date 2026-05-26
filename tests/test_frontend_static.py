import json
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "web" / "app.js"
INDEX_HTML = ROOT / "web" / "index.html"
PROBLEMS_JSON = ROOT / "data" / "problems.json"


class FrontendStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")
        cls.index_html = INDEX_HTML.read_text(encoding="utf-8")
        cls.problems = json.loads(PROBLEMS_JSON.read_text(encoding="utf-8"))

    def test_theme_click_handler_uses_dedicated_toggle_attribute(self):
        self.assertIn("data-theme-toggle", self.app_js)
        self.assertIn('closest("[data-theme-toggle]")', self.app_js)
        self.assertNotIn('closest("[data-theme]")', self.app_js)

    def test_run_tests_uses_starter_code_when_editor_state_is_empty(self):
        self.assertRegex(
            self.app_js,
            re.compile(
                r"async function runProblemTests\(slug\).*?"
                r"const detail = state\.problemDetails\[slug\];.*?"
                r"const code = state\.editorCode\[slug\] \?\? starterCode\(detail\);",
                re.S,
            ),
        )

    def test_problem_detail_uses_split_workspace_with_copy_before_editor(self):
        detail_template = re.search(
            r"function renderProblemDetail\(path\).*?return `(?P<template>.*?)`;\n}\n\nfunction renderRunResult",
            self.app_js,
            re.S,
        )
        self.assertIsNotNone(detail_template)
        template = detail_template.group("template")

        self.assertIn('class="problem-workspace"', template)
        self.assertIn('class="detail-copy"', template)
        self.assertIn('class="practice-bench"', template)
        self.assertLess(template.index('class="detail-copy"'), template.index('class="practice-bench"'))
        self.assertLess(template.index("题目描述"), template.index("data-code-editor"))

    def test_problem_detail_preserves_copy_and_practice_surface(self):
        detail_template = re.search(
            r"function renderProblemDetail\(path\).*?return `(?P<template>.*?)`;\n}\n\nfunction renderRunResult",
            self.app_js,
            re.S,
        )
        self.assertIsNotNone(detail_template)
        template = detail_template.group("template")

        self.assertIn('class="practice-bench"', template)
        self.assertIn('class="detail-copy"', template)
        self.assertIn("data-code-editor", template)
        self.assertLess(template.index("题目描述"), template.index("知识解析"))

    def test_problem_detail_renders_public_test_tabs_from_problem_data(self):
        weight_init = next(item for item in self.problems["problems"] if item["slug"] == "weight-init")
        self.assertEqual("torch.empty(256, 512)", weight_init["testCases"][0]["input"])
        self.assertEqual("mean: -0.00025", weight_init["testCases"][0]["expectedOutput"])
        self.assertEqual("std: 0.044202", weight_init["testCases"][1]["expectedOutput"])

        self.assertIn("publicTestCases", self.app_js)
        self.assertIn("data-public-case-tab", self.app_js)
        self.assertIn("data-public-case-panel", self.app_js)
        self.assertIn("data-public-case-input", self.app_js)
        self.assertIn("data-public-case-expected", self.app_js)
        self.assertIn("aria-selected", self.app_js)
        self.assertRegex(
            self.app_js,
            re.compile(r"const activeCaseIndex = state\.publicTestCases\[slug\] \?\? 0;"),
        )
        self.assertIn('const publicCaseButton = event.target.closest("[data-public-case-tab]");', self.app_js)

    def test_run_results_render_structured_case_feedback(self):
        self.assertIn('class="practice-output"', self.app_js)
        self.assertIn('class="run-case-card', self.app_js)
        self.assertIn('data-run-case-status', self.app_js)
        self.assertIn('data-run-actual', self.app_js)
        self.assertIn('data-run-expected', self.app_js)
        self.assertIn('data-run-stdout', self.app_js)
        self.assertIn('data-run-stderr', self.app_js)
        self.assertIn('data-run-traceback', self.app_js)
        self.assertNotIn('<pre class="run-output">${escapeHtml(renderRunResult(result))}</pre>', self.app_js)

    def test_problem_detail_persists_draft_and_recent_run_locally(self):
        self.assertIn("problemDrafts", self.app_js)
        self.assertIn("recentRuns", self.app_js)
        self.assertIn("state.localState?.problemDrafts?.[slug]", self.app_js)
        self.assertIn("saveProblemDraft", self.app_js)
        self.assertIn("saveRecentRun", self.app_js)
        self.assertIn("本地最近运行", self.app_js)
        self.assertNotIn("remote submission", self.app_js.lower())

    def test_problem_list_matches_dashboard_layout_without_submission_pass_chips(self):
        self.assertIn('class="problem-overview"', self.app_js)
        self.assertIn('class="difficulty-distribution"', self.app_js)
        self.assertIn('class="problem-card-meta"', self.app_js)
        self.assertIn("随机一题", self.app_js)
        self.assertNotIn('class="problem-stats"', self.app_js)
        self.assertNotIn("submissions", self.app_js)
        self.assertNotIn("% pass", self.app_js)

    def test_uses_markdown_it_and_katex_for_markdown_rendering(self):
        self.assertIn("markdown-it", self.index_html)
        self.assertIn("katex", self.index_html)
        self.assertIn("auto-render", self.index_html)
        self.assertIn("window.markdownit", self.app_js)
        self.assertIn("renderMathInElement", self.app_js)
        self.assertNotIn("function renderMarkdownInline", self.app_js)
        self.assertNotIn("function closeMarkdownList", self.app_js)

    def test_compact_markdown_delegates_to_markdown_it(self):
        script = """
const fs = require("fs");
const source = fs.readFileSync("web/app.js", "utf8");
global.document = {
  documentElement: { dataset: {} },
  getElementById: () => ({ innerHTML: "" }),
  addEventListener: () => {},
  querySelector: () => ({ focus: () => {}, setSelectionRange: () => {} }),
};
global.window = {
  location: { pathname: "/problems" },
  addEventListener: () => {},
  markdownit: () => ({ render: (value) => `<rendered>${value}</rendered>` }),
};
global.history = { pushState: () => {} };
global.localStorage = { getItem: () => null, setItem: () => {} };
global.fetch = () => new Promise(() => {});
global.renderMathInElement = () => {};
eval(source);
console.log(compactMarkdown("$x^2$"));
"""
        rendered = subprocess.check_output(["node", "-e", script], cwd=ROOT, text=True)
        self.assertIn("<rendered>$x^2$</rendered>", rendered)


if __name__ == "__main__":
    unittest.main()
