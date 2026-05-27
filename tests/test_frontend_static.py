import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "web" / "index.html"
PACKAGE_JSON = ROOT / "package.json"
VITE_CONFIG = ROOT / "vite.config.js"
SRC_API = ROOT / "src" / "api.js"
SRC_MAIN = ROOT / "src" / "main.jsx"
SRC_PAGES = ROOT / "src" / "pages.jsx"
SRC_STYLES = ROOT / "src" / "styles.css"
PROBLEMS_JSON = ROOT / "data" / "problems.json"
README = ROOT / "README.md"


class FrontendStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index_html = INDEX_HTML.read_text(encoding="utf-8")
        cls.problems = json.loads(PROBLEMS_JSON.read_text(encoding="utf-8"))

    def test_react_static_tests_do_not_use_legacy_app_js_as_evidence(self):
        source = Path(__file__).read_text(encoding="utf-8")
        self.assertNotIn("APP" + "_JS", source)
        self.assertNotIn("web/" + "app.js", source)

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

    def test_react_api_layer_uses_existing_endpoints_and_state_keys(self):
        api = SRC_API.read_text(encoding="utf-8")
        for endpoint in (
            "/api/problems",
            "/api/state",
            "/api/interview",
            "/api/learning-paths",
            "/api/papers",
            "/api/posts",
            "/api/posts/config",
        ):
            self.assertIn(endpoint, api)
        for key in (
            "theme",
            "session",
            "favorites",
            "mastered",
            "likes",
            "bookmarks",
            "posts",
            "learningProgress",
            "problemDrafts",
            "recentRuns",
        ):
            self.assertIn(key, api)
        self.assertIn("throw new Error", api)
        self.assertNotIn("mock", api.lower())
        self.assertNotIn("fixture", api.lower())

    def test_react_pages_cover_routes_and_local_interactions(self):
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
            "onLocalStateChange",
        ):
            self.assertIn(marker, pages)
        self.assertIn("renderPage", main)
        self.assertNotIn("React/Vite frontend scaffold", main)

    def test_problem_detail_react_workspace_uses_monaco_and_structured_panels(self):
        pages = SRC_PAGES.read_text(encoding="utf-8")
        styles = SRC_STYLES.read_text(encoding="utf-8")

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
            "problemDrafts",
            "/api/run",
        ):
            self.assertIn(marker, pages)
        self.assertIn('@media (max-width: 860px)', styles)
        self.assertIn('data-active-workspace="editor"', styles)
        self.assertIn('grid-template-columns', styles)

    def test_react_list_routes_have_committed_layout_styles(self):
        styles = SRC_STYLES.read_text(encoding="utf-8")

        for selector in (
            ".site-header",
            ".brand",
            ".nav-links",
            ".page-shell",
            ".page-hero",
            ".progress-card",
            ".problem-toolbar",
            ".problem-grid",
            ".item-card",
            ".split-layout",
            ".list-panel",
            ".toolbar-band",
            ".auth-layout",
        ):
            self.assertIn(selector, styles)

    def test_react_pages_render_markdown_and_katex_in_react_path(self):
        pages = SRC_PAGES.read_text(encoding="utf-8")

        self.assertIn("MarkdownIt", pages)
        self.assertIn("renderMathInElement", pages)
        self.assertIn("MarkdownBlock", pages)
        self.assertIn("dangerouslySetInnerHTML", pages)
        self.assertNotIn("window.markdownit", pages)

    def test_problem_data_still_supplies_public_cases_for_react_workspace(self):
        weight_init = next(item for item in self.problems["problems"] if item["slug"] == "weight-init")
        self.assertEqual("torch.empty(256, 512)", weight_init["testCases"][0]["input"])
        self.assertEqual("mean: -0.00025", weight_init["testCases"][0]["expectedOutput"])
        self.assertEqual("std: 0.044202", weight_init["testCases"][1]["expectedOutput"])

    def test_readme_distinguishes_validation_evidence_levels(self):
        readme = README.read_text(encoding="utf-8")

        self.assertIn("`npm test` 是 Python unittest 的 npm 包装命令", readme)
        self.assertIn("`npm run test:e2e` 才运行 Playwright 浏览器测试", readme)
        self.assertIn("截图只能作为人工辅助证据", readme)
        self.assertIn("以提交的 Playwright 测试为准", readme)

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
        self.assertNotIn("node --check " + "web/" + "app.js", readme)


if __name__ == "__main__":
    unittest.main()
