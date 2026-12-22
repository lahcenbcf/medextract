"""Photo exams read by Mistral OCR: markdown → plain text, and the reader
switch. No network: the OCR response and both readers are fakes."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.exam_chunks import VisionReadError, exam_read_action  # noqa: E402
from app.exam_mistral import (  # noqa: E402
    MISTRAL_FALLBACK_WARNING,
    MISTRAL_NOT_CONFIGURED_DETAIL,
    MistralNotConfigured,
    html_table_to_rows,
    mistral_markdown_to_text,
    mistral_pages_to_read,
    normalize_reader,
    read_exam_pages,
)


class TestMarkdownToText(unittest.TestCase):
    def test_headings_bold_and_escapes_removed(self):
        md = "# EMD 1 — Cardiologie\n\n**1\\.** Concernant l'*angor* :\n\nA\\. Proposition\n__B.__ Autre"
        out = mistral_markdown_to_text(md)
        self.assertEqual(
            out, "EMD 1 — Cardiologie\n\n1. Concernant l'angor :\n\nA. Proposition\nB. Autre"
        )

    def test_image_becomes_figure_line(self):
        out = mistral_markdown_to_text("12. Voici l'ECG ![img-0.jpeg](img-0.jpeg) ci-dessus")
        self.assertIn("\n[FIGURE : image img-0.jpeg]\n", out)
        self.assertTrue(out.startswith("12. Voici l'ECG"))

    def test_pipe_table_rows(self):
        md = "| Q | Réponse |\n|---|:---:|\n| 1 | ABD |\n| 2 | C |"
        self.assertEqual(mistral_markdown_to_text(md), "Q | Réponse\n1 | ABD\n2 | C")

    def test_html_table_placeholder_resolved(self):
        html = "<table><tr><th>Q</th><th>Rép</th></tr><tr><td>1</td><td>A<br>B</td></tr></table>"
        out = mistral_markdown_to_text("Corrigé type\n\n[tbl-0.html](tbl-0.html)", {"tbl-0.html": html})
        self.assertEqual(out, "Corrigé type\n\nQ | Rép\n1 | A B")

    def test_unknown_table_placeholder_kept(self):
        self.assertEqual(mistral_markdown_to_text("[tbl-9.html](tbl-9.html)"), "[tbl-9.html](tbl-9.html)")

    def test_html_table_to_rows_skips_empty_rows(self):
        self.assertEqual(html_table_to_rows("<table><tr><td></td></tr><tr><td>x</td></tr></table>"), "x")

    def test_hrule_dropped_option_letters_kept(self):
        out = mistral_markdown_to_text("3. Question\n---\nA) un\nB) deux")
        self.assertEqual(out, "3. Question\nA) un\nB) deux")


class TestPagesToRead(unittest.TestCase):
    def test_pages_in_order_and_empty_page_marked(self):
        raw = {
            "pages": [
                {"index": 1, "markdown": "   "},
                {"index": 0, "markdown": "## 1. Question\nA. oui"},
                {"index": 2, "markdown": "![img-1.jpeg](img-1.jpeg)\n2. Suite"},
            ]
        }
        out = mistral_pages_to_read(raw)
        self.assertEqual([p["n"] for p in out["pages"]], [1, 2, 3])
        self.assertEqual(out["pages"][0]["text"], "1. Question\nA. oui")
        self.assertEqual(out["pages"][1]["text"], "[PAGE 2 ILLISIBLE]")
        self.assertEqual(out["failedPages"], [2])
        self.assertEqual(out["pagesRead"], 2)
        self.assertTrue(any("Page 2 illisible" in w for w in out["warnings"]))
        self.assertTrue(any("figure" in w for w in out["warnings"]))

    def test_no_text_at_all_raises(self):
        with self.assertRaises(VisionReadError):
            mistral_pages_to_read({"pages": [{"index": 0, "markdown": ""}]})
        with self.assertRaises(VisionReadError):
            mistral_pages_to_read({"pages": []})


def _body(text):
    return {"method": "vision", "pages": [{"n": 1, "text": text}], "warnings": []}


class TestReaderSwitch(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_reader(" Mistral "), "mistral")
        self.assertEqual(normalize_reader(""), "sonnet")
        self.assertEqual(normalize_reader("gpt"), "sonnet")

    def test_read_action_mistral_needs_no_claude_key(self):
        self.assertEqual(exam_read_action("pdf", True, "", "", "mistral"), "mistral")
        self.assertEqual(exam_read_action("pdf", True, "", "", "sonnet"), "refuse")
        self.assertEqual(exam_read_action("pdf", False, "", "", "mistral"), "native")
        self.assertEqual(exam_read_action("pdf", True, "anthropic", "k"), "vision")

    def test_sonnet_default(self):
        calls = []
        out = read_exam_pages(
            None,
            mistral_configured=True,
            claude_available=True,
            mistral_read=lambda: calls.append("m") or _body("m"),
            sonnet_read=lambda: calls.append("s") or _body("s"),
        )
        self.assertEqual(calls, ["s"])
        self.assertEqual(out["reader"], "sonnet")

    def test_mistral_used(self):
        out = read_exam_pages(
            "mistral",
            mistral_configured=True,
            claude_available=False,
            mistral_read=lambda: _body("m"),
            sonnet_read=lambda: self.fail("sonnet must not run"),
        )
        self.assertEqual(out["reader"], "mistral")
        self.assertEqual(out["pages"][0]["text"], "m")

    def test_mistral_not_configured(self):
        with self.assertRaises(MistralNotConfigured) as ctx:
            read_exam_pages(
                "mistral",
                mistral_configured=False,
                claude_available=True,
                mistral_read=lambda: _body("m"),
                sonnet_read=lambda: _body("s"),
            )
        self.assertEqual(str(ctx.exception), MISTRAL_NOT_CONFIGURED_DETAIL)

    def test_fallback_to_sonnet_with_warning(self):
        def boom():
            raise RuntimeError("503")

        out = read_exam_pages(
            "mistral",
            mistral_configured=True,
            claude_available=True,
            mistral_read=boom,
            sonnet_read=lambda: _body("s"),
        )
        self.assertEqual(out["reader"], "sonnet")
        self.assertEqual(out["warnings"][0], MISTRAL_FALLBACK_WARNING)

    def test_no_fallback_without_claude(self):
        def boom():
            raise RuntimeError("503")

        with self.assertRaises(RuntimeError):
            read_exam_pages(
                "mistral",
                mistral_configured=True,
                claude_available=False,
                mistral_read=boom,
                sonnet_read=lambda: _body("s"),
            )


if __name__ == "__main__":
    unittest.main()
