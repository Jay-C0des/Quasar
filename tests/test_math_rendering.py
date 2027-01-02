import json
import socket
import threading
import time
import unittest
import urllib.request

try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except Exception:
    sync_playwright = None
    PLAYWRIGHT_AVAILABLE = False

import app as appmod


MATH_RESPONSE = """The key results are shown below.

**Formula:** $$g_{th} = \\alpha + \\frac{1}{2L}\\ln\\left(\\frac{1}{R_1R_2}\\right)$$

The logarithmic factor is \\ln\\left(\\frac{1}{R_1 R_2}\\right), and the gain term is \\frac{1}{2L}.

The root-mean-square radius is \\sqrt{x^2 + y^2}, while the summed series is \\sum_{i=1}^{n} i^2.

The mass-energy equivalence is E = mc^2.

The calibration ratio is \\frac{0.0613}{2 \\times 0.50}.

A malformed token \\frac{1{2} is left as plain text.

Broken delimited math: $\\frac{1{2}$

```latex
\\frac{1}{2L}
```

| Symbol | Value |
| --- | --- |
| E | mc^2 |

The source is (example.pdf, p. 4).

Source: example.pdf, p. 4.
"""


def free_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def wait_for_server(port):
    url = f"http://127.0.0.1:{port}/"
    for _ in range(100):
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"Flask server did not start on port {port}")


@unittest.skipUnless(PLAYWRIGHT_AVAILABLE, "playwright is not installed")
class TestKaTeXRendering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        cls.thread = threading.Thread(
            target=lambda: appmod.app.run(
                host="127.0.0.1",
                port=cls.port,
                debug=False,
                use_reloader=False,
            ),
            daemon=True,
        )
        cls.thread.start()
        wait_for_server(cls.port)

    def test_math_renders_with_markdown_code_table_and_citations(self):
        errors = []
        asset_issues = []

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.on("console", lambda msg: errors.append(f"{msg.type}: {msg.text}") if msg.type == "error" else None)
            page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))

            def on_response(response):
                if "/static/vendor/katex/" in response.url and response.status >= 400:
                    asset_issues.append((response.status, response.url))

            page.on("response", on_response)

            def handle_route(route):
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "response": MATH_RESPONSE,
                        "model": "gemini-3.8-flash",
                        "request_id": "math-test",
                        "sources": [],
                        "plan": None,
                    }),
                )

            page.route("**/ask*", handle_route)
            page.goto(f"http://127.0.0.1:{self.port}/", wait_until="networkidle")
            page.wait_for_timeout(500)

            page.fill("#prompt", "Show me the formulas")
            page.locator("#sendBtn").click()

            page.wait_for_function(
                "() => document.querySelectorAll('.msg.assistant .katex').length > 0",
                timeout=15000,
            )
            page.wait_for_function("""() => {
                const msgs = document.querySelectorAll('.msg.assistant');
                if (!msgs.length) return false;
                const last = msgs[msgs.length - 1];
                return !last.querySelector('.reveal-skip');
            }""", timeout=15000)
            page.wait_for_timeout(500)
            page.evaluate("async () => { await document.fonts.ready; return true; }")

            last = page.locator(".msg.assistant").last
            self.assertEqual(page.evaluate("() => typeof window.renderMathInElement"), "function")
            self.assertEqual(page.evaluate("() => typeof window.katex"), "object")
            self.assertEqual(asset_issues, [])
            self.assertGreaterEqual(last.locator(".katex").count(), 7)
            self.assertGreaterEqual(last.locator(".katex-display").count(), 1)
            self.assertEqual(page.locator(".math-fallback").count(), 0)
            self.assertEqual(errors, [])

            first_katex = last.locator(".katex").first
            visible = first_katex.evaluate(
                "el => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; }"
            )
            self.assertTrue(visible)
            sizes = last.locator(".katex").evaluate_all(
                "els => els.map(el => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; })"
            )
            self.assertTrue(all(sizes))

            # Code blocks must remain literal and must not be processed as math.
            self.assertGreaterEqual(last.locator("pre").count(), 1)
            self.assertGreaterEqual(last.locator("pre .code-copy").count(), 1)
            self.assertEqual(last.locator("pre .katex").count(), 0)
            self.assertIn("\\frac{1}{2L}", last.locator("pre code").first.inner_text())

            # Tables, citations, answer labels, and source metadata survive.
            self.assertGreaterEqual(last.locator("table").count(), 1)
            self.assertGreaterEqual(last.locator("table td .katex").count(), 1)
            self.assertGreaterEqual(last.locator(".citation").count(), 1)
            self.assertGreaterEqual(last.locator(".source-line").count(), 1)
            self.assertGreaterEqual(last.locator("strong", has_text="Formula").count(), 1)

            # The same LaTeX must not remain visible as raw commands in prose.
            text = last.inner_text()
            for raw in [
                "\\frac{0.0613}",
                "\\sqrt{x^2 + y^2}",
                "\\sum_{i=1}^{n}",
                "\\ln\\left",
                "g_{th} = \\alpha",
            ]:
                self.assertNotIn(raw, text)

            # A malformed expression must not abort rendering.
            self.assertIn("\\frac{1{2}", text)
            self.assertGreaterEqual(last.locator(".katex").count(), 7)

            browser.close()

    def test_katex_failure_shows_graceful_fallback(self):
        errors = []

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.on("pageerror", lambda exc: errors.append(f"pageerror: {exc}"))
            page.route("**/static/vendor/katex/**", lambda route: route.abort())

            def handle_route(route):
                route.fulfill(
                    status=200,
                    content_type="application/json",
                    body=json.dumps({
                        "response": MATH_RESPONSE,
                        "model": "gemini-3.8-flash",
                        "request_id": "math-fallback-test",
                        "sources": [],
                        "plan": None,
                    }),
                )

            page.route("**/ask*", handle_route)
            page.goto(f"http://127.0.0.1:{self.port}/", wait_until="networkidle")
            page.wait_for_timeout(500)

            page.fill("#prompt", "Show me the formulas")
            page.locator("#sendBtn").click()
            page.wait_for_function("() => document.querySelectorAll('.msg.assistant').length > 0", timeout=15000)
            page.wait_for_timeout(1500)

            self.assertGreaterEqual(page.locator(".math-fallback").count(), 1)
            text = page.locator(".msg.assistant").last.inner_text()
            self.assertIn("\\frac{0.0613}", text)
            self.assertEqual(errors, [])

            browser.close()

    def test_prepare_math_detection_and_safeguards(self):
        cases = [
            ("frac alone", "\\frac{1}{2L}", ["$$\\frac{1}{2L}$$"], []),
            ("formula label",
             "Formula: g_th = \\alpha + \\frac{1}{2L}\\ln\\left(\\frac{1}{R_1R_2}\\right)",
             ["$$g_{th} = \\alpha +", "\\ln\\left"], []),
            ("inline prose", "The formula \\frac{1}{2L} gives the result.",
             ["$\\frac{1}{2L}$", "gives the result"], []),
            ("inline code", "Use `\\frac{1}{2L}` here.", ["Use `\\frac{1}{2L}` here."], []),
            ("code fence", "Example:\n\n```latex\n\\frac{1}{2L}\n```\n\nAfter.",
             ["```latex\n\\frac{1}{2L}\n```", "After."], []),
            ("windows path", "Open C:\\Users\\jayes_8\\file.txt and run it.",
             ["C:\\Users\\jayes_8\\file.txt"], []),
            ("existing dollar", "The value is $x = \\frac{1}{2L}$ now.",
             ["$x = \\frac{1}{2L}$"], []),
            ("existing display", "$$\n\\frac{1}{2L}\n$$",
             ["$$\n\\frac{1}{2L}\n$$"], []),
            ("malformed", "Broken \\frac{1{2} here.", ["Broken \\frac{1{2} here."], []),
            ("table", "| E | mc^2 |", ["| E | $mc^2$ |"], []),
            ("E=mc2", "E = mc^2", ["$$E = mc^2$$"], []),
            ("legacy scripts", "Let x_1 and x^2 denote the values.",
             ["$x_1$", "$x^2$", "denote the values"], []),
            ("snake case", "Use snake_case and file_name for identifiers.",
             ["Use snake_case and file_name for identifiers."], []),
        ]

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{self.port}/", wait_until="networkidle")
            page.wait_for_timeout(300)

            def prepare(text):
                return page.evaluate("(value) => prepareMath(value)", text)

            for name, text, expected, forbidden in cases:
                out = prepare(text)
                for needle in expected:
                    self.assertIn(needle, out, f"{name}: {needle!r} not in {out!r}")
                for needle in forbidden:
                    self.assertNotIn(needle, out, f"{name}: {needle!r} in {out!r}")

            browser.close()

    def test_mermaid_still_renders(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(f"http://127.0.0.1:{self.port}/", wait_until="networkidle")
            page.wait_for_timeout(500)

            result = page.evaluate("""async () => {
                if (!window.mermaid) return 'skipped';
                const div = document.createElement('div');
                div.innerHTML = '<pre><code class="language-mermaid">graph LR\\n  A[Raw LaTeX] --> B[KaTeX]\\n</code></pre>';
                document.body.appendChild(div);
                await renderMermaid(div);
                return div.querySelectorAll('.mermaid svg').length;
            }""")

            if result == "skipped":
                browser.close()
                self.skipTest("mermaid CDN unavailable")

            self.assertEqual(result, 1)
            browser.close()


if __name__ == "__main__":
    unittest.main()