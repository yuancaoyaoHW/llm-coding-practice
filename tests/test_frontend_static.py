import json
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "web" / "app.js"
INDEX_HTML = ROOT / "web" / "index.html"
PACKAGE_JSON = ROOT / "package.json"
VITE_CONFIG = ROOT / "vite.config.js"
SRC_MAIN = ROOT / "src" / "main.jsx"
SRC_PAGES = ROOT / "src" / "pages.jsx"
PROBLEMS_JSON = ROOT / "data" / "problems.json"
README = ROOT / "README.md"


class FrontendStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")
        cls.index_html = INDEX_HTML.read_text(encoding="utf-8")
        cls.problems = json.loads(PROBLEMS_JSON.read_text(encoding="utf-8"))

    def test_react_vite_scaffold_declares_frontend_dependencies(self):
        self.assertTrue(PACKAGE_JSON.exists(), "package.json should define the React/Vite frontend")
        package = json.loads(PACKAGE_JSON.read_text(encoding="utf-8"))
        dependencies = package.get("dependencies", {})
        dev_dependencies = package.get("devDependencies", {})

        for name in ("@monaco-editor/react", "katex", "lucide-react", "markdown-it", "react", "react-dom"):
            self.assertIn(name, dependencies)
        for name in ("@vitejs/plugin-react", "vite"):
            self.assertIn(name, dev_dependencies)
        self.assertEqual("vite build", package.get("scripts", {}).get("build"))

    def test_vite_build_targets_committed_web_assets(self):
        self.assertTrue(VITE_CONFIG.exists(), "vite.config.js should build into web/")
        self.assertTrue(SRC_MAIN.exists(), "src/main.jsx should be the React entry")
        vite_config = VITE_CONFIG.read_text(encoding="utf-8")
        src_main = SRC_MAIN.read_text(encoding="utf-8")

        self.assertIn("outDir: 'web'", vite_config)
        self.assertIn("emptyOutDir: false", vite_config)
        self.assertIn("createRoot", src_main)
        self.assertIn("from 'react-dom/client'", src_main)
        self.assertRegex(self.index_html, r'<script type="module" crossorigin src="/assets/[^"]+\.js"></script>')
        self.assertNotIn('src="/app.js"', self.index_html)

    def test_react_pages_cover_legacy_routes_and_local_interactions(self):
        self.assertTrue(SRC_PAGES.exists(), "src/pages.jsx should contain migrated React pages")
        pages = SRC_PAGES.read_text(encoding="utf-8")
        main = SRC_MAIN.read_text(encoding="utf-8")

        for route in ("/problems", "/interview", "/learning", "/papers", "/discuss", "/login", "/register"):
            self.assertIn(route, pages)
        for component in ("ProblemsPage", "InterviewPage", "LearningPage", "PapersPage", "DiscussPage", "AuthPage"):
            self.assertIn(component, pages)
        for marker in (
            "data-problem-filters",
            "data-interview-category",
            "data-toggle-answer",
            "data-toggle-progress",
            "data-paper-category",
            "data-new-post-form",
            "data-auth-form",
        ):
            self.assertIn(marker, pages)
        self.assertIn("renderPage", main)
        self.assertNotIn("React/Vite frontend scaffold", main)

    def test_problem_detail_react_workspace_uses_monaco_and_structured_panels(self):
        pages = SRC_PAGES.read_text(encoding="utf-8")

        self.assertIn("ProblemDetailPage", pages)
        self.assertIn("@monaco-editor/react", pages)
        for marker in (
            "problem-workspace",
            "data-mobile-workspace-tab",
            "data-detail-tab",
            "data-load-solution",
            "data-run-tests",
            "data-public-case-tab",
            "data-run-case-status",
            "data-run-stdout",
            "data-run-stderr",
            "data-run-traceback",
            "recentRuns",
            "/api/run",
        ):
            self.assertIn(marker, pages)

    def test_readme_documents_react_vite_build_and_python_startup(self):
        readme = README.read_text(encoding="utf-8")

        for command in (
            "npm install",
            "npm run build",
            "npm test",
            "python3 app/server.py 8001",
            "python3 -m unittest discover -s tests",
            "python3 -m py_compile app/server.py app/judge.py scripts/fetch_llmforge_assets.py",
        ):
            self.assertIn(command, readme)
        self.assertIn("Vite 构建产物提交在 `web/`", readme)
        self.assertNotIn("node --check web/app.js", readme)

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
