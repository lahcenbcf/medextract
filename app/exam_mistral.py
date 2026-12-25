"""
Photo exams read by Mistral OCR (POST /exam/read with reader="mistral").

Network-free on purpose: the OCR call is injected, so the markdown → plain
text conversion and the reader switch are testable with fakes. The result has
the SAME shape as the Sonnet vision path, so z_api and the human check see no
difference except `reader` and `readUsage`.

The Mistral text is made to look like the Sonnet transcription
(TRANSCRIBE_SYSTEM_PROMPT): plain text, question numbers and option letters
kept, a figure on its own line as « [FIGURE : image <id>] », tables row by row
with « | » between cells, no Markdown.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional

from app.exam_chunks import (
    VISION_ALL_FAILED_DETAIL,
    VisionReadError,
    clean_extracted_text,
    page_failed_marker,
    vision_markup_warnings,
)

READERS = ("mistral", "sonnet")
DEFAULT_READER = "sonnet"  # /exam/read without `reader` keeps the old behaviour
MISTRAL_NOT_CONFIGURED_DETAIL = "Mistral OCR n'est pas configuré sur le serveur."
MISTRAL_FALLBACK_WARNING = "Mistral OCR indisponible : lecture faite par Sonnet."


def normalize_reader(reader: Optional[str]) -> str:
    r = (reader or "").strip().lower()
    return r if r in READERS else DEFAULT_READER


# ─── Markdown → plain text ──────────────────────────────────────────────
# `![img-0.jpeg](img-0.jpeg)` (figure) / `[tbl-0.html](tbl-0.html)` (table)
_IMAGE_REF = re.compile(r"!\[[^\]]*\]\(([^)\s]+)[^)]*\)")
_TABLE_REF = re.compile(r"\[([^\]]+)\]\(([^)\s]+\.html)\)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_HRULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_PIPE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_ITALIC = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
_ESCAPED = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>])")


class _TableRows(HTMLParser):
    """Cells of an HTML table, row by row (rowspan / colspan are not expanded)."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self._row: Optional[List[str]] = None
        self._cell: Optional[List[str]] = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            if self._row is None:
                self._row = []
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_rows(html: str) -> str:
    """An HTML table → one line per row, cells separated by « | »."""
    parser = _TableRows()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception:  # noqa: BLE001 - malformed HTML: keep what was parsed
        pass
    lines = [" | ".join(c for c in row) for row in parser.rows if any(c for c in row)]
    return "\n".join(lines)


def _pipe_row(line: str) -> str:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return " | ".join(c.strip() for c in re.split(r"(?<!\\)\|", s))


def _inline(line: str) -> str:
    line = _BOLD.sub(r"\2", line)
    line = _ITALIC.sub(r"\1", line)
    return _ESCAPED.sub(r"\1", line)


def mistral_markdown_to_text(markdown: str, tables: Optional[Dict[str, str]] = None) -> str:
    """
    One page of Mistral OCR markdown → plain text in the Sonnet transcription
    style. `tables` maps a table placeholder id (« tbl-0.html ») to its HTML.
    """
    tables = tables or {}
    text = (markdown or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _IMAGE_REF.sub(lambda m: f"\n[FIGURE : image {m.group(1)}]\n", text)

    def _table(m: "re.Match[str]") -> str:
        html = tables.get(m.group(2)) or tables.get(m.group(1))
        if html is None:
            return m.group(0)
        return "\n" + html_table_to_rows(html) + "\n"

    text = _TABLE_REF.sub(_table, text)
    # An HTML table left inline in the markdown.
    text = re.sub(
        r"<table\b.*?</table>",
        lambda m: "\n" + html_table_to_rows(m.group(0)) + "\n",
        text,
        flags=re.S | re.I,
    )

    out: List[str] = []
    for line in text.split("\n"):
        if _PIPE_SEPARATOR.match(line) and "-" in line:
            continue  # |---|:---:|
        if _HRULE.match(line):
            continue
        if line.strip().startswith("|"):
            out.append(_inline(_pipe_row(line)))
            continue
        line = _HEADING.sub("", line)
        out.append(_inline(line).rstrip())
    joined = "\n".join(out)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _page_tables(page: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for t in page.get("tables") or []:
        if isinstance(t, dict) and t.get("id"):
            out[str(t["id"])] = str(t.get("content") or t.get("html") or "")
    return out


# Formats a browser shows; anything else is left as its text marker.
_IMAGE_MIMES = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg", "webp": "image/webp"}
MAX_IMAGE_B64 = 8_000_000  # ~6 MB once decoded


def _page_images(page: Dict[str, Any]) -> List[Dict[str, str]]:
    """The pictures Mistral cut out of a page: [{"id", "mime", "data" (base64)}]."""
    out: List[Dict[str, str]] = []
    for img in page.get("images") or []:
        if not isinstance(img, dict) or not img.get("id"):
            continue
        data = str(img.get("image_base64") or "")
        mime = _IMAGE_MIMES.get(str(img["id"]).rsplit(".", 1)[-1].lower(), "")
        m = re.match(r"data:(image/[a-z+]+);base64,", data[:64], re.I)
        if m:
            mime = m.group(1).lower()
            data = data[m.end():]
        if not data or mime not in _IMAGE_MIMES.values() or len(data) > MAX_IMAGE_B64:
            continue
        out.append({"id": str(img["id"]), "mime": mime, "data": data})
    return out


def mistral_pages_to_read(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    A Mistral OCR response → the read-only result of the Sonnet path:
    {"pages": [{"n", "text", "images"?}], "pagesRead", "failedPages", "readErrors",
     "warnings"}. A page with no text → « [PAGE n ILLISIBLE] » + a warning.
    Raises VisionReadError when no page has any text.
    """
    raw_pages = sorted(
        [p for p in (raw.get("pages") or []) if isinstance(p, dict)],
        key=lambda p: int(p.get("index", 0)),
    )
    pages: List[Dict[str, Any]] = []
    failed: List[int] = []
    errors: Dict[int, str] = {}
    for i, page in enumerate(raw_pages):
        n = i + 1
        txt = clean_extracted_text(
            mistral_markdown_to_text(page.get("markdown") or "", _page_tables(page))
        )
        if not txt:
            failed.append(n)
            errors[n] = "ValueError: page sans texte"
            txt = page_failed_marker(n)
        # Ids can start again at img-0 on every page: make them unique in the exam.
        txt = re.sub(r"(\[FIGURE : image )(?=[^\]\n]+\])", rf"\g<1>p{n}-", txt)
        entry: Dict[str, Any] = {"n": n, "text": txt}
        images = [{**i, "id": f"p{n}-{i['id']}"} for i in _page_images(page)]
        if images:
            entry["images"] = images
        pages.append(entry)
    if not pages or len(failed) == len(pages):
        raise VisionReadError(VISION_ALL_FAILED_DETAIL, errors)
    warnings = [
        f"Page {n} illisible : Mistral OCR n'y a trouvé aucun texte, "
        f"« {page_failed_marker(n)} » mis à sa place."
        for n in failed
    ]
    joined = "\n\n".join(p["text"] for p in pages)
    return {
        "pages": pages,
        "pagesRead": len(pages) - len(failed),
        "failedPages": failed,
        "readErrors": errors,
        "warnings": warnings + vision_markup_warnings(joined),
    }


# ─── Reader switch ──────────────────────────────────────────────────────
class MistralNotConfigured(RuntimeError):
    """MISTRAL_API_KEY missing on the server → 422."""


def read_exam_pages(
    reader: Optional[str],
    *,
    mistral_configured: bool,
    claude_available: bool,
    mistral_read: Callable[[], Dict[str, Any]],
    sonnet_read: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Read a scanned exam with the chosen engine.

    `mistral_read()` / `sonnet_read()` return the /exam/read body (without
    "reader"); either may raise. "mistral" without a server key raises
    MistralNotConfigured. When Mistral fails for the whole document and Claude
    is available, Sonnet reads it and a warning says so; otherwise Mistral's
    exception propagates. The returned dict carries "reader".
    """
    choice = normalize_reader(reader)
    if choice == "sonnet":
        return {**sonnet_read(), "reader": "sonnet"}
    if not mistral_configured:
        raise MistralNotConfigured(MISTRAL_NOT_CONFIGURED_DETAIL)
    try:
        return {**mistral_read(), "reader": "mistral"}
    except Exception as exc:
        if not claude_available:
            raise
        print(f"[exam/read] Mistral OCR failed, Sonnet used: {type(exc).__name__}")
        out = sonnet_read()
        out["warnings"] = [MISTRAL_FALLBACK_WARNING] + list(out.get("warnings") or [])
        return {**out, "reader": "sonnet"}
