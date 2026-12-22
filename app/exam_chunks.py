"""
Exam → chunks of WHOLE questions, for automatic correction (POST /exam/chunks).

Pure functions only: no I/O, no OCR, no network, no paid call. The endpoint in
app/main.py extracts the text natively (PyMuPDF / python-docx via the existing
extractors) and hands it here.

Pipeline:
  1. clean_extracted_text  — drop extractor markers (<!--loc:…-->, [[IMG_n]]).
  2. split_answer_key      — an answer key / « corrigé type » at the END of the
                             document is cut off and parsed (« 1 A », « 2-BD »…).
  3. detect_question_starts — numbered question lines with increasing numbers;
                             option lines (A. / b) …) are never question starts,
                             and a numbered line only opens a new question once
                             the previous one has shown its options (so the
                             numbered sub-propositions of a K-type question are
                             not mistaken for questions).
  4. build units            — standalone questions, or clinical cases (intro +
                             ALL their questions).
  5. pack                   — ~max_questions per chunk, a case never split unless
                             it exceeds MAX_CHUNK_CHARS (then the intro is
                             repeated at the top of the continuation).
  6. fewer than 3 questions → size-based fallback (~6,000 chars at blank lines).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

MAX_CHUNK_CHARS = 14000
FALLBACK_CHUNK_CHARS = 6000
MIN_CHARS_PER_PAGE = 200
UNNAMED_INTRO_MIN_CHARS = 250

CONTINUATION_PREFIX = "[Suite du cas clinique — contexte rappelé]"
KEY_HEADER_LINE = "Corrigé fourni dans le document :"
SCANNED_PDF_DETAIL = "PDF scanné : pas de texte lisible. OCR nécessaire."

# ─── Regexes ────────────────────────────────────────────────────────────
_LOC_MARKER = re.compile(r"<!--loc:[^>]*-->")
_IMG_MARKER = re.compile(r"\[\[IMG_\d+\]\]")
_BR = re.compile(r"<br\s*/?>", re.I)
# Leading markdown / bullet noise before a label: "**1.**", "## Q3", "- A."
_LEAD_NOISE = re.compile(r"^[\s>*_#•▪◦·\-–—]*")

_Q_PREFIXED = re.compile(
    r"^(?:QCM|QCS|QROC|Question|Q|N\s*°|No\.?)\s*(?:n\s*°\s*)?(\d{1,3})(?!\d)\s*[.)\-–:°]?",
    re.I,
)
# Bare number: "1.", "1)", "1-", "1 -", "1:" — never "1.5 mg" or "12 mg".
_Q_BARE = re.compile(r"^(\d{1,3})\s*(?:[.)]|[-–:])(?!\d)")
_OPTION = re.compile(r"^\(?[A-Ha-h]\)?\s*[.)\-–:/]\s*\S")
_CASE_HEADER = re.compile(
    r"^(?:cas\s+cliniques?|cas\s*n\s*°|cas\s+\d|dossiers?(?:\s+cliniques?)?\b|"
    r"observations?\b|vignettes?\b|[ée]nonc[ée]\s+commun)",
    re.I,
)
_CASE_END = re.compile(
    r"^(?:(?:QCM|QCS|questions?)\s+(?:ind[ée]pendant|isol[ée]|libre)|hors\s+cas)",
    re.I,
)
_KEY_HEADER = re.compile(
    r"^(?:r[ée]ponses?|corrig[ée]s?(?:\s+type)?|grille(?:\s+de\s+(?:r[ée]ponses?|correction))?|"
    r"cl[ée]s?(?:\s+de\s+correction)?|solutions?)\b",
    re.I,
)
# One key entry: "1 A", "2-BD", "3 : A,C", "4) ACE", "| 5 | B |"
_KEY_PAIR = re.compile(
    r"(?<![\dA-Za-z])(\d{1,3})\s*[-:.)=|]?\s*\|?\s*([A-E](?:\s*[,+]?\s*[A-E]){0,4})(?![A-Za-z])"
)


# ─── Small helpers ──────────────────────────────────────────────────────
def _strip_noise(line: str) -> str:
    return _LEAD_NOISE.sub("", line or "").strip()


def clean_extracted_text(text: str) -> str:
    """Remove extractor-only markers and normalise blank lines."""
    t = _LOC_MARKER.sub("", text or "")
    t = _IMG_MARKER.sub("[image]", t)
    t = _BR.sub("\n", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = "\n".join(line.rstrip() for line in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def count_pdf_pages(extracted_pdf_text: str) -> int:
    """Pages of a PDF from the `<!--loc:page=N-->` markers of extract_pdf."""
    return len(re.findall(r"<!--loc:page=\d+-->", extracted_pdf_text or ""))


def is_scanned_pdf(chars: int, pages: Optional[int]) -> bool:
    """True when a PDF has (almost) no text layer: < MIN_CHARS_PER_PAGE on average."""
    if not pages:
        return chars < MIN_CHARS_PER_PAGE
    return (chars / pages) < MIN_CHARS_PER_PAGE


def is_option_line(line: str) -> bool:
    return bool(_OPTION.match(_strip_noise(line)))


def is_case_header(line: str) -> bool:
    return bool(_CASE_HEADER.match(_strip_noise(line)))


def question_number(line: str) -> Tuple[Optional[int], bool]:
    """(number, prefixed) if the line opens a numbered question, else (None, False)."""
    s = _strip_noise(line)
    if not s or _OPTION.match(s):
        return None, False
    m = _Q_PREFIXED.match(s)
    if m:
        return int(m.group(1)), True
    m = _Q_BARE.match(s)
    if m:
        return int(m.group(1)), False
    return None, False


# ─── Answer key ─────────────────────────────────────────────────────────
def _key_pairs(line: str) -> List[Tuple[int, str]]:
    flat = line.replace("|", " ")
    return [
        (int(n), re.sub(r"[\s,+]", "", ans).upper())
        for n, ans in _KEY_PAIR.findall(flat)
    ]


def _is_pure_key_line(line: str) -> bool:
    flat = line.replace("|", " ")
    if not _KEY_PAIR.search(flat):
        return False
    rest = _KEY_PAIR.sub("", flat)
    return not rest.strip(" \t-–;,./:*_")


def _is_table_noise(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.strip("|-: \t")


def _is_key_header_like(line: str) -> bool:
    s = _strip_noise(line).strip("|: ")
    if not s or is_option_line(line) or question_number(line)[0] is not None:
        return False
    if _KEY_HEADER.match(s):
        return True
    low = s.lower()
    return len(s) < 80 and bool(
        re.search(r"r[ée]ponse|corrig|n\s*°|question|qcm", low)
    ) and not re.search(r"\?", s)


def split_answer_key(text: str) -> Tuple[str, Dict[int, str], str]:
    """
    Detect an answer key at the END of the document.

    Returns (text_without_key, {question_number: "BD"}, raw_key_text).
    The key is only taken when it holds at least 3 entries (5 without a header).
    """
    lines = text.split("\n")
    i = len(lines) - 1
    while i >= 0 and not lines[i].strip():
        i -= 1
    end = i
    start = None
    has_header = False
    pairs: List[Tuple[int, str]] = []
    while i >= 0:
        line = lines[i]
        if not line.strip() or _is_table_noise(line):
            i -= 1
            continue
        if _is_pure_key_line(line):
            pairs = _key_pairs(line) + pairs
            start = i
            i -= 1
            continue
        if _is_key_header_like(line) and pairs:
            has_header = has_header or bool(_KEY_HEADER.match(_strip_noise(line).strip("|: ")))
            start = i
            i -= 1
            # keep climbing: a title line ("Corrigé type") may sit above a table header
            continue
        break
    if start is None or len(pairs) < (3 if has_header else 5):
        return text, {}, ""
    key: Dict[int, str] = {}
    for n, ans in pairs:
        key.setdefault(n, ans)  # PDF tables appear twice (text + table) → first wins
    raw = "\n".join(l for l in lines[start : end + 1] if l.strip() and not _is_table_noise(l))
    body = "\n".join(lines[:start]).rstrip()
    return body, key, raw


# ─── Question detection ─────────────────────────────────────────────────
def detect_question_starts(lines: List[str]) -> List[Tuple[int, int]]:
    """[(line_index, question_number)] in document order."""
    accepted: List[Tuple[int, int]] = []
    last_num = 0
    options_in_current = 0
    case_since_last = False
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        if is_case_header(line):
            case_since_last = True
            continue
        if is_option_line(line):
            if accepted:
                options_in_current += 1
            continue
        n, prefixed = question_number(line)
        if n is None:
            continue
        if not accepted:
            ok = n <= 3 or prefixed
        else:
            in_sequence = last_num < n <= last_num + 3
            restart = n == 1 and case_since_last
            if not (in_sequence or restart):
                ok = False
            elif options_in_current >= 2:
                ok = True
            else:
                # Previous question showed no options yet: this numbered line is
                # most likely a K-type sub-proposition. Only an explicit
                # "Question N" / "QCM N" label overrides that.
                ok = prefixed
        if ok:
            accepted.append((idx, n))
            last_num = n
            options_in_current = 0
            case_since_last = False
    return accepted


def _text_len(lines: List[str]) -> int:
    return len("\n".join(l for l in lines if l.strip()).strip())


def _join(lines: List[str]) -> str:
    return "\n".join(lines).strip()


# ─── Units: standalone questions and clinical cases ─────────────────────
def _build_units(lines: List[str], starts: List[Tuple[int, int]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Returns (preamble, units). A unit is {"type": "q", "text", "num"} or
    {"type": "case", "intro", "qs": [{"text", "num"}]}."""
    units: List[Dict[str, Any]] = []
    first = starts[0][0]
    pre_lines = lines[:first]
    preamble_lines = pre_lines
    current_case: Optional[Dict[str, Any]] = None

    # Case intro in the preamble: from a case header, or a long last paragraph.
    hdr = next((k for k, l in enumerate(pre_lines) if is_case_header(l)), None)
    if hdr is not None:
        preamble_lines = pre_lines[:hdr]
        current_case = {"type": "case", "intro": _join(pre_lines[hdr:]), "qs": []}
    else:
        blanks = [k for k, l in enumerate(pre_lines) if not l.strip() and k < len(pre_lines) - 1]
        last_par_start = (blanks[-1] + 1) if blanks else 0
        last_par = pre_lines[last_par_start:]
        if last_par_start > 0 and _text_len(last_par) >= UNNAMED_INTRO_MIN_CHARS:
            preamble_lines = pre_lines[:last_par_start]
            current_case = {"type": "case", "intro": _join(last_par), "qs": []}

    pending_prefix = ""
    for i, (s, n) in enumerate(starts):
        e = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
        seg = lines[s:e]
        last_opt = max((k for k, l in enumerate(seg) if is_option_line(l)), default=None)
        split_at = len(seg)
        new_intro: Optional[str] = None
        ends_case = False
        if last_opt is not None:
            tail = seg[last_opt + 1 :]
            hdr_k = next((k for k, l in enumerate(tail) if is_case_header(l)), None)
            end_k = next((k for k, l in enumerate(tail) if _CASE_END.match(_strip_noise(l))), None)
            if hdr_k is not None and (end_k is None or hdr_k <= end_k):
                split_at = last_opt + 1 + hdr_k
                new_intro = _join(tail[hdr_k:])
            elif end_k is not None:
                split_at = last_opt + 1 + end_k
                ends_case = True
            elif _text_len(tail) >= UNNAMED_INTRO_MIN_CHARS:
                lead = next((k for k, l in enumerate(tail) if l.strip()), 0)
                split_at = last_opt + 1 + lead
                new_intro = _join(tail[lead:])
        body = _join(seg[:split_at])
        if pending_prefix:
            body = f"{pending_prefix}\n\n{body}"
            pending_prefix = ""
        q = {"text": body, "num": n}
        if current_case is not None:
            current_case["qs"].append(q)
        else:
            units.append({"type": "q", **q})
        if new_intro is not None or ends_case:
            if current_case is not None:
                units.append(current_case)
            current_case = None
            if new_intro is not None:
                current_case = {"type": "case", "intro": new_intro, "qs": []}
            else:
                pending_prefix = _join(seg[split_at:])
    if current_case is not None:
        units.append(current_case)
    if pending_prefix:
        units.append({"type": "q", "text": pending_prefix, "num": None})
    return _join(preamble_lines), units


# ─── Packing ────────────────────────────────────────────────────────────
class _Packer:
    def __init__(self, max_questions: int, max_chars: int):
        self.max_q = max(1, max_questions)
        self.max_chars = max_chars
        self.chunks: List[Dict[str, Any]] = []
        self._parts: List[str] = []
        self._nums: List[int] = []
        self._count = 0
        self._chars = 0

    def flush(self) -> None:
        if self._parts:
            self.chunks.append({"text": "\n\n".join(self._parts), "nums": list(self._nums)})
        self._parts, self._nums, self._count, self._chars = [], [], 0, 0

    def _add(self, text: str, nums: List[int], count: int) -> None:
        self._parts.append(text)
        self._nums.extend(nums)
        self._count += count
        self._chars += len(text) + 2

    def add_question(self, q: Dict[str, Any]) -> None:
        count = 1 if q.get("num") is not None else 0
        if self._parts and (
            self._count + count > self.max_q or self._chars + len(q["text"]) > self.max_chars
        ):
            self.flush()
        self._add(q["text"], [q["num"]] if q.get("num") is not None else [], count)

    def add_case(self, case: Dict[str, Any]) -> None:
        intro, qs = case["intro"], case["qs"]
        if not qs:
            self._add(intro, [], 0)
            return
        total = len(intro) + sum(len(q["text"]) + 2 for q in qs)
        if total <= self.max_chars:
            if self._parts and (
                self._count + len(qs) > self.max_q or self._chars + total > self.max_chars
            ):
                self.flush()
            self._add(intro, [], 0)
            for q in qs:
                self._add(q["text"], [q["num"]], 1)
            return
        # Case longer than one chunk: split on question boundaries, intro repeated.
        self.flush()
        self._add(intro, [], 0)
        for q in qs:
            if self._count > 0 and self._chars + len(q["text"]) > self.max_chars:
                self.flush()
                self._add(f"{CONTINUATION_PREFIX}\n{intro}", [], 0)
            self._add(q["text"], [q["num"]], 1)
        self.flush()


# ─── Size fallback ──────────────────────────────────────────────────────
def size_chunks(text: str, target: int = FALLBACK_CHUNK_CHARS) -> List[str]:
    """~target-char chunks cut at blank lines (hard-cut at line ends if needed)."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: List[str] = []
    for p in paragraphs:
        if len(p) <= target:
            pieces.append(p)
            continue
        buf = ""
        for line in p.split("\n"):
            if buf and len(buf) + len(line) + 1 > target:
                pieces.append(buf)
                buf = ""
            buf = f"{buf}\n{line}" if buf else line
        if buf:
            pieces.append(buf)
    chunks: List[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > target:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


# ─── Entry point ────────────────────────────────────────────────────────
def build_exam_chunks(
    text: str,
    max_questions: int = 8,
    max_chars: int = MAX_CHUNK_CHARS,
) -> Dict[str, Any]:
    """
    Split cleaned exam text into chunks of whole questions.

    Returns {"questions": int, "chunks": [str], "warnings": [str]}.
    """
    warnings: List[str] = []
    cleaned = clean_extracted_text(text)
    body, key, raw_key = split_answer_key(cleaned)
    lines = body.split("\n")
    starts = detect_question_starts(lines)

    if len(starts) < 3:
        warnings.append(
            "Questions non détectées de façon fiable (moins de 3) : découpage par "
            f"taille (~{FALLBACK_CHUNK_CHARS} caractères). Une question peut être "
            "coupée entre deux morceaux."
        )
        chunks = size_chunks(body)
        if raw_key:
            chunks = [f"{c}\n\n{KEY_HEADER_LINE}\n{raw_key}" for c in chunks]
            warnings.append(
                "Corrigé détecté en fin de document : ajouté en entier à chaque morceau."
            )
        estimate = len(key) if key else sum(
            1 for l in lines if question_number(l)[0] is not None
        )
        return {"questions": estimate, "chunks": chunks, "warnings": warnings}

    preamble, units = _build_units(lines, starts)
    packer = _Packer(max_questions, max_chars)
    for u in units:
        if u["type"] == "case":
            packer.add_case(u)
        else:
            packer.add_question(u)
    packer.flush()
    packed = packer.chunks
    if preamble and packed:
        packed[0]["text"] = f"{preamble}\n\n{packed[0]['text']}"

    if any(len(c["text"]) > max_chars for c in packed):
        warnings.append(
            f"Au moins un morceau dépasse {max_chars} caractères (question très longue)."
        )

    texts: List[str]
    if key:
        nums = [n for _, n in starts]
        unique = len(nums) == len(set(nums))
        covered = sum(1 for n in nums if n in key) / len(nums)
        if unique and covered >= 0.8:
            texts = []
            for c in packed:
                entries = [f"{n} : {key[n]}" for n in c["nums"] if n in key]
                t = c["text"]
                if entries:
                    t = f"{t}\n\n{KEY_HEADER_LINE}\n" + "\n".join(entries)
                texts.append(t)
            missing = [n for n in nums if n not in key]
            if missing:
                warnings.append(
                    "Corrigé du document incomplet : pas de réponse pour la/les "
                    f"question(s) {', '.join(str(n) for n in missing[:20])}."
                )
        else:
            texts = [f"{c['text']}\n\n{KEY_HEADER_LINE}\n{raw_key}" for c in packed]
            warnings.append(
                "Corrigé détecté mais impossible à rattacher question par question "
                "(numérotation répétée ou incomplète) : ajouté en entier à chaque morceau."
            )
    else:
        texts = [c["text"] for c in packed]

    return {"questions": len(starts), "chunks": texts, "warnings": warnings}
