"""Scanned exams: photos → PDF, and the vision transcription path of /exam/chunks.
No network: the page reader is a fake. Imaging tests skip cleanly when
PyMuPDF / Pillow are not installed."""

import io
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.exam_chunks import (  # noqa: E402
    SCANNED_PDF_DETAIL,
    TRANSCRIBE_SYSTEM_PROMPT,
    VisionReadError,
    build_scanned_exam_chunks,
    build_text_exam_chunks,
    exam_read_action,
    is_scanned_pdf,
    read_scanned_pages,
    scanned_pdf_action,
    transcribe_pages,
    vision_markup_warnings,
)

try:
    import fitz  # noqa: F401
    from PIL import Image

    HAVE_IMAGING = True
except Exception:  # pragma: no cover - depends on the environment
    HAVE_IMAGING = False


def _page_text(first_q: int, count: int) -> str:
    out = []
    for n in range(first_q, first_q + count):
        out.append(
            f"{n}. Concernant la question numéro {n} :\n"
            "A. Proposition alpha\nB. Proposition beta\nC. Proposition gamma\n"
            "D. Proposition delta\nE. Aucune réponse juste"
        )
    return "\n\n".join(out)


class TestScannedDecision(unittest.TestCase):
    def test_no_key_keeps_422(self):
        self.assertTrue(is_scanned_pdf(40, 3))
        self.assertEqual(scanned_pdf_action("anthropic", ""), "refuse")
        self.assertEqual(scanned_pdf_action("anthropic", "   "), "refuse")
        self.assertEqual(scanned_pdf_action("", "sk-x"), "refuse")
        self.assertEqual(scanned_pdf_action("openai", "sk-x"), "refuse")
        self.assertEqual(SCANNED_PDF_DETAIL, "PDF scanné : pas de texte lisible. OCR nécessaire.")

    def test_key_allows_vision(self):
        self.assertEqual(scanned_pdf_action("Anthropic", "sk-x"), "vision")

    def test_prompt_has_required_rules(self):
        p = TRANSCRIBE_SYSTEM_PROMPT
        for needle in ("[FIGURE :", "[ILLISIBLE]", " | ", "corrigé type", "manuscrite", "ne traduis"):
            self.assertIn(needle, p)


class TestVisionPath(unittest.TestCase):
    def test_order_kept_and_method_vision(self):
        pages = [_page_text(1, 3), _page_text(4, 3), _page_text(7, 3)]
        lock = threading.Lock()
        seen = []

        def reader(i):
            with lock:
                seen.append(i)
            return pages[i]

        out = build_scanned_exam_chunks(3, reader, max_questions=50)
        self.assertEqual(out["method"], "vision")
        self.assertEqual(out["pagesRead"], 3)
        self.assertEqual(out["questions"], 9)
        self.assertEqual(out["cutBy"], "rules")
        joined = "\n\n".join(out["chunks"])
        positions = [joined.index(f"{n}. Concernant la question numéro {n} ") for n in range(1, 10)]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(sorted(seen), [0, 1, 2])
        self.assertEqual(out["warnings"], [])

    def test_failed_page_retried_then_marked(self):
        calls = {}
        lock = threading.Lock()

        def reader(i):
            with lock:
                calls[i] = calls.get(i, 0) + 1
            if i == 1:
                raise RuntimeError("boom")
            return _page_text(1 + 3 * i, 3)

        out = build_scanned_exam_chunks(3, reader, max_questions=50)
        self.assertEqual(calls[1], 2)  # one retry
        self.assertEqual(calls[0], 1)
        self.assertEqual(out["pagesRead"], 2)
        self.assertEqual(out["failedPages"], [2])
        joined = "\n\n".join(out["chunks"])
        self.assertIn("[PAGE 2 ILLISIBLE]", joined)
        self.assertTrue(any("Page 2" in w for w in out["warnings"]))

    def test_retry_succeeds(self):
        state = {"n": 0}

        def reader(i):
            state["n"] += 1
            if state["n"] == 1:
                return "   "  # empty → treated as a failure
            return "texte"

        res = transcribe_pages(1, reader, max_workers=1)
        self.assertEqual(res["text"], "texte")
        self.assertEqual(res["failed"], [])

    def test_all_pages_failed(self):
        def reader(i):
            raise RuntimeError("down")

        with self.assertRaises(VisionReadError):
            build_scanned_exam_chunks(2, reader)

    def test_too_many_pages(self):
        with self.assertRaises(ValueError):
            build_scanned_exam_chunks(61, lambda i: "x")

    def test_figure_and_illegible_warnings(self):
        page = (
            _page_text(1, 3)
            + "\n[FIGURE : ECG 12 dérivations]\nLe patient [ILLISIBLE] depuis 3 jours.\n"
            + "[FIGURE : radiographie thoracique]"
        )
        out = build_scanned_exam_chunks(1, lambda i: page, max_questions=50)
        self.assertIn("2 figure(s) signalée(s) : à insérer à la relecture", out["warnings"])
        self.assertTrue(any(w.startswith("1 passage(s) illisible(s)") for w in out["warnings"]))
        self.assertEqual(vision_markup_warnings("rien"), [])

    def test_page_marker_not_counted_as_illegible_word(self):
        self.assertEqual(vision_markup_warnings("[PAGE 3 ILLISIBLE]"), [])


class TestReadOnly(unittest.TestCase):
    """POST /exam/read: decide, read pages, never cut."""

    def test_read_action(self):
        self.assertEqual(exam_read_action("docx", False, "", ""), "native")
        self.assertEqual(exam_read_action("pdf", False, "anthropic", "sk-x"), "native")
        self.assertEqual(exam_read_action("pdf", True, "anthropic", "sk-x"), "vision")
        self.assertEqual(exam_read_action("pdf", True, "anthropic", ""), "refuse")
        self.assertEqual(exam_read_action("pdf", True, "", "sk-x"), "refuse")

    def test_pages_in_order_without_cutting(self):
        pages = [_page_text(1, 2), "Le patient [ILLISIBLE].\n[FIGURE : ECG]"]
        out = read_scanned_pages(2, lambda i: pages[i])
        self.assertEqual([p["n"] for p in out["pages"]], [1, 2])
        self.assertEqual(out["pages"][0]["text"], pages[0])
        self.assertEqual(out["pagesRead"], 2)
        self.assertNotIn("chunks", out)
        self.assertTrue(any("illisible" in w for w in out["warnings"]))
        self.assertTrue(any("figure" in w for w in out["warnings"]))

    def test_failed_page_marker_kept_per_page(self):
        def reader(i):
            if i == 0:
                raise RuntimeError("boom")
            return "texte"

        out = read_scanned_pages(2, reader)
        self.assertEqual(out["pages"][0]["text"], "[PAGE 1 ILLISIBLE]")
        self.assertEqual(out["failedPages"], [1])

    def test_all_failed_and_too_many(self):
        with self.assertRaises(VisionReadError):
            read_scanned_pages(2, lambda i: "")
        with self.assertRaises(ValueError):
            read_scanned_pages(61, lambda i: "x")


class TestTextCutting(unittest.TestCase):
    """POST /exam/chunks with `text`: a checked transcription, cut as is."""

    def test_text_is_cut_like_native(self):
        txt = _page_text(1, 3) + "\n\n" + _page_text(4, 3)
        out = build_text_exam_chunks(txt, max_questions=3)
        self.assertEqual(out["method"], "text")
        self.assertEqual(out["questions"], 6)
        self.assertEqual(len(out["chunks"]), 2)
        self.assertEqual(out["cutBy"], "rules")
        self.assertEqual(out["warnings"], [])

    def test_markers_left_give_warnings(self):
        txt = _page_text(1, 3) + "\n[FIGURE : radio]\nLe [ILLISIBLE] patient"
        out = build_text_exam_chunks(txt, max_questions=10)
        self.assertTrue(out["warnings"][0].startswith("1 passage(s) illisible(s)"))

    def test_model_boundaries_used_on_text(self):
        txt = _page_text(1, 3)
        calls = []

        def boundary_fn(window):
            calls.append(window)
            return {"items": [
                {"start": 1, "kind": "question", "n": 1},
                {"start": 7, "kind": "question", "n": 2},
                {"start": 13, "kind": "question", "n": 3},
            ]}

        out = build_text_exam_chunks(txt, max_questions=10, boundary_fn=boundary_fn)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["cutBy"], "model")
        self.assertEqual(out["questions"], 3)

    def test_empty_text_refused(self):
        with self.assertRaises(ValueError):
            build_text_exam_chunks("  \n<!--loc:page=1-->\n ")


class TestImageToTextRequest(unittest.TestCase):
    def test_request_shape_modern_model(self):
        try:
            import anthropic  # noqa: F401
        except Exception:
            self.skipTest("anthropic not installed")
        from types import SimpleNamespace
        from unittest import mock

        from app.llm import provider_client as pc

        captured = {}
        final = SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking="…"), SimpleNamespace(type="text", text="1. Texte")],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=1500, output_tokens=200,
                                  cache_read_input_tokens=0, cache_creation_input_tokens=0),
        )

        class _Stream:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                return final

        class _Client:
            def __init__(self, api_key):
                self.messages = SimpleNamespace(stream=self._stream)

            def _stream(self, **kwargs):
                captured.update(kwargs)
                return _Stream()

        with mock.patch("anthropic.Anthropic", _Client):
            text, usage = pc.anthropic_image_to_text(
                "SYS", b"\xff\xd8jpeg", api_key="k", model="claude-sonnet-5-5", prompt="Page 1"
            )
        self.assertEqual(text, "1. Texte")
        self.assertEqual(usage["input_tokens"], 1500)
        self.assertEqual(usage["output_tokens"], 200)
        self.assertNotIn("temperature", captured)
        self.assertNotIn("tools", captured)
        self.assertEqual(captured["thinking"], {"type": "adaptive"})
        self.assertEqual(captured["output_config"], {"effort": "low"})
        self.assertEqual(captured["model"], "claude-sonnet-5-5")
        blocks = captured["messages"][0]["content"]
        self.assertEqual(blocks[0]["type"], "image")
        self.assertEqual(blocks[0]["source"]["media_type"], "image/jpeg")
        self.assertEqual(blocks[1], {"type": "text", "text": "Page 1"})


@unittest.skipUnless(HAVE_IMAGING, "PyMuPDF / Pillow not installed")
class TestImagesToPdf(unittest.TestCase):
    @staticmethod
    def _img(color, size, fmt="PNG", exif_orientation=None):
        im = Image.new("RGB", size, color)
        buf = io.BytesIO()
        if exif_orientation is not None:
            exif = Image.Exif()
            exif[0x0112] = exif_orientation
            im.save(buf, format=fmt, exif=exif)
        else:
            im.save(buf, format=fmt)
        return buf.getvalue()

    def test_page_count_order_and_size(self):
        from app.page_images import images_to_pdf

        files = [
            ("p1.png", self._img((255, 0, 0), (40, 60))),
            ("p2.jpg", self._img((0, 255, 0), (50, 30), "JPEG")),
            ("p3.webp", self._img((0, 0, 255), (20, 20), "WEBP")),
        ]
        pdf = images_to_pdf(files)
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            self.assertEqual(doc.page_count, 3)
            sizes = [(round(p.rect.width), round(p.rect.height)) for p in doc]
            self.assertEqual(sizes, [(40, 60), (50, 30), (20, 20)])
            # Order: dominant colour of each page.
            dominant = []
            for p in doc:
                pix = p.get_pixmap()
                r, g, b = pix.pixel(pix.width // 2, pix.height // 2)[:3]
                dominant.append(max(range(3), key=lambda k: (r, g, b)[k]))
            self.assertEqual(dominant, [0, 1, 2])

    def test_exif_rotation_and_downscale(self):
        from app.page_images import images_to_pdf

        # Orientation 6 = rotate 90° → a 3000×1000 landscape becomes portrait.
        rotated = self._img((10, 10, 10), (3000, 1000), "JPEG", exif_orientation=6)
        pdf = images_to_pdf([("photo.jpeg", rotated)])
        with fitz.open(stream=pdf, filetype="pdf") as doc:
            r = doc[0].rect
            self.assertLess(r.width, r.height)
            self.assertLessEqual(round(max(r.width, r.height)), 2200)

    def test_errors_are_french_and_name_the_file(self):
        from app.page_images import ImageInputError, images_to_pdf

        with self.assertRaises(ImageInputError):
            images_to_pdf([])
        with self.assertRaises(ImageInputError):
            images_to_pdf([("a.png", b"x")] * 61)
        with self.assertRaises(ImageInputError) as ctx:
            images_to_pdf([("scan.gif", b"GIF89a")])
        self.assertIn("scan.gif", str(ctx.exception))
        with self.assertRaises(ImageInputError) as ctx:
            images_to_pdf([("ok.png", self._img((1, 2, 3), (5, 5))), ("cassee.jpg", b"not an image")])
        self.assertIn("cassee.jpg", str(ctx.exception))

    def test_render_pdf_pages_long_side(self):
        from app.page_images import images_to_pdf, render_pdf_pages

        pdf = images_to_pdf([("a.png", self._img((200, 200, 200), (600, 900))), ("b.png", self._img((0, 0, 0), (900, 600)))])
        imgs = render_pdf_pages(pdf, max_side=2000)
        self.assertEqual(len(imgs), 2)
        for data in imgs:
            with Image.open(io.BytesIO(data)) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertLessEqual(max(im.size), 2000)
                self.assertGreaterEqual(max(im.size), 1990)


if __name__ == "__main__":
    unittest.main()
