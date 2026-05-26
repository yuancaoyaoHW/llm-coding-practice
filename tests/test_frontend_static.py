import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "web" / "app.js"
INDEX_HTML = ROOT / "web" / "index.html"


class FrontendStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")
        cls.index_html = INDEX_HTML.read_text(encoding="utf-8")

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
