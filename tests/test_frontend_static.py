import json
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "web" / "app.js"


class FrontendStaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_js = APP_JS.read_text(encoding="utf-8")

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

    def test_compact_markdown_renders_basic_markdown(self):
        sample = "**签名:** `PatchEmbedding(x)`\n- `x` — 图像张量\n\n```python\nimport torch\n```"
        script = f"""
const fs = require("fs");
const source = fs.readFileSync("web/app.js", "utf8");
global.document = {{
  documentElement: {{ dataset: {{}} }},
  getElementById: () => ({{ innerHTML: "" }}),
  addEventListener: () => {{}},
  querySelector: () => ({{ focus: () => {{}}, setSelectionRange: () => {{}} }}),
}};
global.window = {{ location: {{ pathname: "/problems" }}, addEventListener: () => {{}} }};
global.history = {{ pushState: () => {{}} }};
global.localStorage = {{ getItem: () => null, setItem: () => {{}} }};
global.fetch = () => new Promise(() => {{}});
eval(source);
console.log(compactMarkdown({json.dumps(sample)}));
"""
        rendered = subprocess.check_output(["node", "-e", script], cwd=ROOT, text=True)
        self.assertIn("<strong>签名:</strong>", rendered)
        self.assertIn("<code>PatchEmbedding(x)</code>", rendered)
        self.assertIn("<ul>", rendered)
        self.assertIn("<pre><code class=\"language-python\">import torch</code></pre>", rendered)
        self.assertNotIn("**签名:**", rendered)
        self.assertNotIn("```python", rendered)


if __name__ == "__main__":
    unittest.main()
