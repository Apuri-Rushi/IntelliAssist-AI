"""Phase 0 smoke tests: configuration safety and app startup.

Run with:  python -m unittest discover -s tests -v
"""

import os
import unittest
from pathlib import Path
from unittest import mock

from config.settings import PROJECT_ROOT, load_settings

FAKE_KEY = "test-key-should-never-appear-123"
MISSING_ENV = Path(PROJECT_ROOT, "tests", "does-not-exist.env")


class SettingsTests(unittest.TestCase):
    def test_key_is_not_exposed_in_repr(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY, "GEMINI_MODEL": "m"}, clear=True):
            s = load_settings(MISSING_ENV)
        self.assertTrue(s.is_configured)
        self.assertNotIn(FAKE_KEY, repr(s))
        self.assertNotIn(FAKE_KEY, str(s))
        self.assertEqual(s.require_api_key(), FAKE_KEY)

    def test_placeholders_count_as_unset(self):
        env = {"GEMINI_API_KEY": "your_api_key_here", "GEMINI_MODEL": "your_selected_model"}
        with mock.patch.dict(os.environ, env, clear=True):
            s = load_settings(MISSING_ENV)
        self.assertFalse(s.has_api_key)
        self.assertIsNone(s.gemini_model)
        with self.assertRaises(RuntimeError):
            s.require_api_key()

    def test_missing_values(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            s = load_settings(MISSING_ENV)
        self.assertFalse(s.is_configured)


class AppSmokeTest(unittest.TestCase):
    def test_app_renders_without_errors(self):
        from streamlit.testing.v1 import AppTest

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY, "GEMINI_MODEL": "m"}):
            at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        self.assertFalse(at.exception)
        self.assertIn("IntelliAssist AI", [t.value for t in at.title])
        text_elements = [*at.title, *at.subheader, *at.markdown, *at.caption,
                         *at.info, *at.success, *at.warning]
        rendered = " ".join(str(e.value) for e in text_elements)
        self.assertIn("Gemini API key: configured", rendered)
        self.assertNotIn(FAKE_KEY, rendered)


if __name__ == "__main__":
    unittest.main()
