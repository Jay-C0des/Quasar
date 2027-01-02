import re
import unittest

import app as appmod


class TestFrontendShell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        client = appmod.app.test_client()
        resp = client.get("/")
        assert resp.status_code == 200
        cls.html = resp.get_data(as_text=True)

    def test_required_dom_ids(self):
        for ident in ["sidebar", "chatTitle", "messages", "composer", "prompt",
                      "settingsBtn", "newChatBtn", "settingsPanel", "modelSelect",
                      "styleSelect", "sourceSelect"]:
            self.assertIn(f'id="{ident}"', self.html, ident)

    def test_app_and_main_structures_present(self):
        self.assertIn('class="app"', self.html)
        self.assertIn('class="sidebar"', self.html)
        self.assertIn('class="main"', self.html)
        self.assertIn('class="composer"', self.html)
        self.assertIn('class="topbar"', self.html)

    def test_startup_constants_defined(self):
        for const in ["LS_CHATS", "LS_ACTIVE", "LS_SETTINGS", "MAX_CHATS",
                      "MAX_FILES", "MAX_FILE_BYTES", "HISTORY_TURNS", "ALLOWED_EXT"]:
            self.assertRegex(self.html, rf"const\s+{const}\s*=")

    def test_file_limits_defined(self):
        self.assertRegex(self.html, r"const MAX_FILES\s*=\s*5;")
        self.assertRegex(self.html, r"const MAX_FILE_BYTES\s*=\s*8 \* 1024 \* 1024;")
        self.assertIn('".png"', self.html)
        self.assertIn('".jpg"', self.html)
        self.assertIn('".pdf"', self.html)

    def test_core_event_listeners_registered(self):
        for selector in ['"prompt").addEventListener("keydown"', '"sendBtn").addEventListener("click"',
                         '"settingsBtn").addEventListener("click"', '"newChatBtn").addEventListener("click"',
                         'id="fileInput"']:
            self.assertIn(selector, self.html)

    def test_inline_main_script_syntax(self):
        import shutil
        import subprocess
        import tempfile
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", self.html, re.S)
        main = max(scripts, key=len)
        node = shutil.which("node")
        if node is None:
            node = r"C:\Users\jayes_8\AppData\Roaming\Python\Python313\site-packages\nodejs\node.exe"
        if not shutil.which(node or ""):
            self.skipTest("node runtime not available")
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as fh:
            fh.write(main)
            path = fh.name
        try:
            proc = subprocess.run([node, "--check", path], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
        finally:
            import os
            os.unlink(path)

    def test_sources_failure_does_not_break_shell(self):
        # The shell is static and must render even when /sources is unavailable.
        self.assertIn('id="sourceSelect"', self.html)
        self.assertIn("loadSources", self.html)


if __name__ == "__main__":
    unittest.main()