import re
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


if __name__ == "__main__":
    unittest.main()
