"""
Exam → chunks of WHOLE questions, for automatic correction (POST /exam/chunks).

Pure functions only: no I/O, no OCR, no network, no paid call. The endpoint in
app/main.py extracts the text natively (PyMuPDF / python-docx via the existing
extractors) and hands it here. A scanned PDF is transcribed page by page by a
vision model injected as read_page_fn (transcribe_pages); the joined text then
takes exactly the same path as native text.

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

Optional model cutting (build_exam_chunks(..., boundary_fn=…)): steps 3–4 are
replaced by a small model that returns LINE NUMBERS only (question / case /
other starts) for the numbered lines of the body; the code cuts the original
text and feeds the same packer (step 5) and answer-key mapping. The LLM call is
injected by app/main.py, so this module stays network-free. Any failure or
implausible answer → rules path + MODEL_FALLBACK_WARNING.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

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
        if text:  # a case cut by the model may have no separate intro
            self._parts.append(text)
            self._chars += len(text) + 2
        self._nums.extend(nums)
        self._count += count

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
                if intro:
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



# ─── Model-based cutting (boundaries only — the code cuts) ──────────────
MODEL_WINDOW_LINES = 400
MODEL_WINDOW_OVERLAP = 30
MODEL_MIN_SHARE_OF_RULES = 0.6
MODEL_FALLBACK_WARNING = (
    "Découpage par le modèle indisponible : règles de numérotation utilisées."
)
DEFAULT_CUT_MODEL = "claude-haiku-5-5"

CUT_SYSTEM_PROMPT = """Tu repères les limites des questions dans le texte d'un examen de médecine (QCM / QCS, souvent avec des cas cliniques).

Le texte t'est donné ligne par ligne, chaque ligne précédée de son numéro : « L12: … ». Tu renvoies UNIQUEMENT des numéros de ligne, JAMAIS de texte : ne recopie, ne corrige et ne reformule rien.

Renvoie un objet JSON {"items": [...]}, un élément par début de bloc, dans l'ordre du document :
- {"start": <numéro de ligne>, "kind": "question", "n": <numéro de la question tel qu'imprimé, ou null>, "case": <identifiant du cas ou null>} : première ligne de chaque question (son énoncé).
- {"start": <numéro de ligne>, "kind": "case", "n": null, "case": "<identifiant>"} : première ligne de l'énoncé d'un cas clinique (vignette patient, « Cas clinique », « Dossier », énoncé commun à plusieurs questions, ou nouvelles données apportées au milieu d'un cas). Toutes les questions qui dépendent de cette vignette portent le MÊME identifiant « case », qu'il y ait une seule question ou plusieurs. Des nouvelles données au milieu d'un cas reprennent l'identifiant du cas en cours.
- {"start": <numéro de ligne>, "kind": "other", "n": null, "case": null} : en-tête, consigne, pied de page ou titre qui n'appartient à aucune question.

Règles :
- Une ligne de proposition, lettrée ou numérotée (« A. », « B) », « a- », ou « 1. » dans la liste d'énoncés d'une question de type K), n'est JAMAIS un début de question.
- Une question de type K (énoncés numérotés 1, 2, 3… suivis de combinaisons lettrées comme « A. 1+2 », « B. 1+3 ») est UNE SEULE question : un seul élément, à la ligne de son énoncé.
- Même règle quand les énoncés sont en minuscules (a, b, c, d, e) et les combinaisons en majuscules, sur une ou plusieurs lignes (« A(a-b) B (a-c) C (d-e) D (b-e) E : toutes les réponses sont justes », ou sans tiret : « A(b-c) B(e) C(abc) ») : UNE SEULE question. La ligne de combinaisons appartient à la question qui la précède ; ce n'est ni un début de question, ni un bloc « other ».
- Les sous-questions d'un cas clinique sont des questions distinctes : un élément « question » chacune, avec l'identifiant du cas.
- Une question sans cas clinique a "case": null.
- Ne saute aucune question. N'invente aucun numéro de ligne absent du texte.
- Le texte peut être un extrait d'un document plus long : il peut commencer ou finir au milieu d'une question ; ne signale que les débuts que tu vois."""

CUT_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "start": {"type": "INTEGER"},
                    "kind": {"type": "STRING", "enum": ["question", "case", "other"]},
                    "n": {"type": "INTEGER", "nullable": True},
                    "case": {"type": "STRING", "nullable": True},
                },
                "required": ["start", "kind"],
            },
        }
    },
    "required": ["items"],
}

# boundary_fn(numbered_window_text) -> {"items": [...]} (dict, list or JSON string)
BoundaryFn = Callable[[str], Any]

_KIND_RANK = {"question": 3, "case": 2, "other": 1}


class ModelCutError(ValueError):
    """The model's boundaries are unusable → rules fallback."""


def _windows(total: int, size: int = MODEL_WINDOW_LINES, overlap: int = MODEL_WINDOW_OVERLAP) -> List[Tuple[int, int]]:
    """1-based inclusive line windows of at most `size` lines, `overlap` shared."""
    if total <= size:
        return [(1, total)]
    out: List[Tuple[int, int]] = []
    s = 1
    while True:
        e = min(s + size - 1, total)
        out.append((s, e))
        if e >= total:
            return out
        s = e - overlap + 1


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _parse_model_payload(raw: Any) -> List[Any]:
    if isinstance(raw, str):
        s = raw.strip()
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
        try:
            raw = json.loads(s)
        except Exception:
            m = re.search(r"\{.*\}", s, re.S)
            if not m:
                raise ModelCutError("réponse non JSON")
            try:
                raw = json.loads(m.group(0))
            except Exception as exc:
                raise ModelCutError("réponse non JSON") from exc
    if isinstance(raw, dict):
        raw = raw.get("items")
    if not isinstance(raw, list):
        raise ModelCutError("pas de liste « items »")
    return raw


def _merge_item(old: Optional[Dict[str, Any]], new: Dict[str, Any]) -> Dict[str, Any]:
    """Two items on the same line: the higher kind wins (question > case > other),
    keeping a case id and a printed number from either."""
    if old is None:
        return new
    win, lose = (new, old) if _KIND_RANK[new["kind"]] > _KIND_RANK[old["kind"]] else (old, new)
    return {
        "start": win["start"],
        "kind": win["kind"],
        "n": win["n"] if win["n"] is not None else lose["n"],
        "case": win["case"] or lose["case"],
    }


def _collect_model_items(window_texts: List[Tuple[int, int, str]], boundary_fn: BoundaryFn) -> List[Dict[str, Any]]:
    """Call the model per window, validate, merge by line number."""
    merged: Dict[int, Dict[str, Any]] = {}
    alias: Dict[str, str] = {}

    def resolve(cid: Optional[str]) -> Optional[str]:
        seen = set()
        while cid in alias and cid not in seen:
            seen.add(cid)
            cid = alias[cid]
        return cid

    half = MODEL_WINDOW_OVERLAP // 2
    last = len(window_texts) - 1
    for w, (ws, we, text) in enumerate(window_texts):
        lo = ws if w == 0 else ws + half
        hi = we if w == last else we - half
        own: Dict[int, Dict[str, Any]] = {}
        for it in _parse_model_payload(boundary_fn(text)):
            if not isinstance(it, dict):
                raise ModelCutError("élément invalide")
            start = _as_int(it.get("start"))
            if start is None or start < ws or start > we:
                raise ModelCutError(f"ligne hors limites : {it.get('start')!r}")
            kind = str(it.get("kind") or "").strip().lower()
            if kind not in _KIND_RANK:
                kind = "other"
            raw_case = it.get("case")
            case = None if raw_case in (None, "") else f"w{w}:{raw_case}"
            item = {"start": start, "kind": kind, "n": _as_int(it.get("n")), "case": case}
            own[start] = _merge_item(own.get(start), item)
        for start, item in own.items():
            prev = merged.get(start)
            if w > 0 and prev is not None and prev["case"] and item["case"]:
                # Same line seen by two windows: one case, two local ids.
                a, b = resolve(item["case"]), resolve(prev["case"])
                if a != b:
                    alias[a] = b
            if lo <= start <= hi:
                merged[start] = _merge_item(prev, item)
    out = []
    for start in sorted(merged):
        item = dict(merged[start])
        item["case"] = resolve(item["case"])
        out.append(item)
    return out


def _validate_model_items(items: List[Dict[str, Any]], total_lines: int, rules_count: int) -> None:
    starts = [it["start"] for it in items]
    if any(not (1 <= s <= total_lines) for s in starts):
        raise ModelCutError("ligne hors limites")
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ModelCutError("lignes non croissantes")
    qn = sum(1 for it in items if it["kind"] == "question")
    min_q = 3 if rules_count >= 3 else 1
    if qn < min_q:
        raise ModelCutError(f"trop peu de questions ({qn})")
    if rules_count >= 5 and qn < MODEL_MIN_SHARE_OF_RULES * rules_count:
        raise ModelCutError(f"{qn} questions contre {rules_count} par les règles")


def _model_units(
    lines: List[str], line_idx: List[int], items: List[Dict[str, Any]]
) -> Tuple[str, List[Dict[str, Any]], Dict[int, Optional[int]]]:
    """(preamble, units, {sequence → printed number}) from the model's boundaries.
    Units use a running sequence as "num" so the packer counts every question."""
    preamble = _join(lines[: line_idx[items[0]["start"] - 1]])
    units: List[Dict[str, Any]] = []
    printed: Dict[int, Optional[int]] = {}
    intros: Dict[str, str] = {}
    cur: Optional[Dict[str, Any]] = None
    seq = 0

    def close() -> None:
        nonlocal cur
        if cur is not None:
            units.append({"type": "case", "intro": cur["intro"], "qs": cur["qs"]})
        cur = None

    def last_question() -> Optional[Dict[str, Any]]:
        if cur is not None and cur["qs"]:
            return cur["qs"][-1]
        if cur is None and units and units[-1]["type"] == "q":
            return units[-1]
        if cur is None and units and units[-1]["type"] == "case" and units[-1]["qs"]:
            return units[-1]["qs"][-1]
        return None

    for i, it in enumerate(items):
        s = line_idx[it["start"] - 1]
        e = line_idx[items[i + 1]["start"] - 1] if i + 1 < len(items) else len(lines)
        text = _join(lines[s:e])
        kind, cid = it["kind"], it["case"]
        if kind == "other":
            q = last_question()
            if q is not None:
                q["text"] = f"{q['text']}\n\n{text}"
            elif cur is not None:
                cur["intro"] = f"{cur['intro']}\n\n{text}".strip()
            else:
                preamble = f"{preamble}\n\n{text}".strip()
        elif kind == "case":
            cid = cid or f"_case{i}"
            if cur is not None and cur["cid"] == cid:
                # New data given mid-case: stays inside the case, in reading order.
                if cur["qs"]:
                    cur["qs"][-1]["text"] = f"{cur['qs'][-1]['text']}\n\n{text}"
                else:
                    cur["intro"] = f"{cur['intro']}\n\n{text}".strip()
            else:
                close()
                cur = {"cid": cid, "intro": text, "qs": []}
                intros.setdefault(cid, text)
        else:
            seq += 1
            printed[seq] = it["n"]
            q = {"text": text, "num": seq}
            if cid is None:
                close()
                units.append({"type": "q", **q})
            elif cur is not None and cur["cid"] == cid:
                cur["qs"].append(q)
            else:
                close()
                intro = intros.get(cid, "")
                if intro:  # case resumed after other questions: context repeated
                    intro = f"{CONTINUATION_PREFIX}\n{intro}"
                cur = {"cid": cid, "intro": intro, "qs": [q]}
    close()
    return preamble, units, printed


# ─── Packing + answer key (shared by both paths) ────────────────────────
def _pack(preamble: str, units: List[Dict[str, Any]], max_questions: int, max_chars: int) -> List[Dict[str, Any]]:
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
    return packed


def _attach_key(
    packed: List[Dict[str, Any]],
    nums: List[Optional[int]],
    key: Dict[int, str],
    raw_key: str,
    warnings: List[str],
) -> List[str]:
    """packed[i]["nums"] and `nums` hold PRINTED question numbers (None = unknown)."""
    if not key:
        return [c["text"] for c in packed]
    known = [n for n in nums if n is not None]
    unique = bool(nums) and len(known) == len(nums) and len(known) == len(set(known))
    covered = (sum(1 for n in known if n in key) / len(nums)) if nums else 0.0
    if unique and covered >= 0.8:
        texts = []
        for c in packed:
            entries = [f"{n} : {key[n]}" for n in c["nums"] if n is not None and n in key]
            t = c["text"]
            if entries:
                t = f"{t}\n\n{KEY_HEADER_LINE}\n" + "\n".join(entries)
            texts.append(t)
        missing = [n for n in known if n not in key]
        if missing:
            warnings.append(
                "Corrigé du document incomplet : pas de réponse pour la/les "
                f"question(s) {', '.join(str(n) for n in missing[:20])}."
            )
        return texts
    warnings.append(
        "Corrigé détecté mais impossible à rattacher question par question "
        "(numérotation répétée ou incomplète) : ajouté en entier à chaque morceau."
    )
    return [f"{c['text']}\n\n{KEY_HEADER_LINE}\n{raw_key}" for c in packed]


def _too_long_warning(packed: List[Dict[str, Any]], max_chars: int, warnings: List[str]) -> None:
    if any(len(c["text"]) > max_chars for c in packed):
        warnings.append(
            f"Au moins un morceau dépasse {max_chars} caractères (question très longue)."
        )


def _cut_by_model(
    lines: List[str],
    rules_count: int,
    boundary_fn: BoundaryFn,
    max_questions: int,
    max_chars: int,
    key: Dict[int, str],
    raw_key: str,
) -> Dict[str, Any]:
    line_idx = [k for k, l in enumerate(lines) if l.strip()]
    if not line_idx:
        raise ModelCutError("texte vide")
    windows = [
        (ws, we, "\n".join(f"L{n}: {lines[line_idx[n - 1]].strip()}" for n in range(ws, we + 1)))
        for ws, we in _windows(len(line_idx))
    ]
    items = _collect_model_items(windows, boundary_fn)
    _validate_model_items(items, len(line_idx), rules_count)
    preamble, units, printed = _model_units(lines, line_idx, items)
    packed = _pack(preamble, units, max_questions, max_chars)
    for c in packed:  # sequence numbers → printed numbers, for the answer key
        c["nums"] = [printed.get(s) for s in c["nums"]]
    warnings: List[str] = []
    _too_long_warning(packed, max_chars, warnings)
    seqs = sorted(printed)
    texts = _attach_key(packed, [printed[s] for s in seqs], key, raw_key, warnings)
    return {"questions": len(seqs), "chunks": texts, "warnings": warnings}


# ─── Scanned PDF: page transcription by a vision model ──────────────────
# The model call is injected (read_page_fn), so this stays network-free.
DEFAULT_READ_MODEL = "claude-sonnet-5-5"
MAX_VISION_PAGES = 60
VISION_WORKERS = 4
TOO_MANY_PAGES_DETAIL = (
    "PDF scanné trop long : {pages} pages, {max} au maximum pour la lecture par le modèle."
)

TRANSCRIBE_SYSTEM_PROMPT = """Tu transcris la photo ou le scan d'une page imprimée d'un examen de médecine.

Transcris le texte imprimé de la page fidèlement et en entier, dans l'ordre de lecture, en texte brut.

Règles :
- Garde exactement les numéros des questions, les lettres ou numéros des propositions et les retours à la ligne.
- Ne corrige rien, ne traduis rien, ne résume rien et ne réponds à aucune question.
- Ignore l'écriture manuscrite, les coches, les cercles et le surlignage faits par un étudiant : ce ne sont pas les réponses officielles.
- En revanche, transcris un corrigé imprimé (« corrigé type », grille ou tableau de réponses) si la page en contient un.
- Là où apparaît une image, un ECG, une radiographie, un graphique ou un schéma, écris sur une ligne seule : [FIGURE : <description très courte>]
- Rends les tableaux ligne par ligne, avec « | » entre les cellules.
- Si un mot ou une ligne ne peut pas être lu, écris [ILLISIBLE] à sa place plutôt que de deviner.
- Ne renvoie rien d'autre que la transcription : pas de titre, pas de commentaire, pas de balises Markdown."""

VISION_ALL_FAILED_DETAIL = (
    "Lecture du PDF scanné par le modèle impossible : aucune page n'a pu être lue."
)

# read_page_fn(page_index_0_based) -> transcription text (raises on failure)
ReadPageFn = Callable[[int], str]


class VisionReadError(RuntimeError):
    """Every page failed. args = (French detail, {page_number: error})."""


def scanned_pdf_action(cut_provider: str, cut_api_key: str) -> str:
    """What to do with a scanned PDF: "vision" (Anthropic + key) or "refuse" (422)."""
    if (cut_provider or "").strip().lower() == "anthropic" and (cut_api_key or "").strip():
        return "vision"
    return "refuse"


def page_failed_marker(page_number: int) -> str:
    return f"[PAGE {page_number} ILLISIBLE]"


def transcribe_pages(
    page_count: int,
    read_page_fn: ReadPageFn,
    max_workers: int = VISION_WORKERS,
    retries: int = 1,
) -> Dict[str, Any]:
    """
    Read every page with read_page_fn (a few at a time), in page order.

    A page that fails (exception or empty text) is retried `retries` times; if
    it still fails, `[PAGE n ILLISIBLE]` takes its place and a warning names it.

    Returns {"text": str (pages joined by a blank line),
             "pages": [{"n": 1-based page number, "text": str}],
             "pagesRead": int, "warnings": [str],
             "failed": [page numbers 1-based],
             "errors": {page_number: "Type: message"}}.
    """
    from concurrent.futures import ThreadPoolExecutor

    errors: Dict[int, str] = {}

    def read_one(idx: int) -> Optional[str]:
        last = ""
        for _ in range(1 + max(0, retries)):
            try:
                txt = (read_page_fn(idx) or "").strip()
                if txt:
                    return txt
                last = "ValueError: transcription vide"
            except Exception as exc:  # one bad page must not fail the exam
                last = f"{type(exc).__name__}: {exc}"[:300]
        errors[idx + 1] = last
        return None

    if page_count <= 0:
        return {"text": "", "pages": [], "pagesRead": 0, "warnings": [], "failed": [], "errors": {}}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, page_count))) as pool:
        results = list(pool.map(read_one, range(page_count)))  # map keeps order

    failed = [i + 1 for i, r in enumerate(results) if r is None]
    texts = [r if r is not None else page_failed_marker(i + 1) for i, r in enumerate(results)]
    warnings = [
        f"Page {n} illisible : la lecture par le modèle a échoué deux fois, "
        f"« {page_failed_marker(n)} » mis à sa place."
        for n in failed
    ]
    return {
        "text": "\n\n".join(texts),
        "pages": [{"n": i + 1, "text": t} for i, t in enumerate(texts)],
        "pagesRead": page_count - len(failed),
        "warnings": warnings,
        "failed": failed,
        "errors": errors,
    }


def vision_markup_warnings(text: str) -> List[str]:
    """Warnings for the markers the transcription leaves for the reviewer."""
    warnings: List[str] = []
    illegible = (text or "").count("[ILLISIBLE]")
    if illegible:
        warnings.append(
            f"{illegible} passage(s) illisible(s) signalé(s) [ILLISIBLE] : "
            "à vérifier sur la photo."
        )
    figures = len(re.findall(r"\[FIGURE\b", text or ""))
    if figures:
        warnings.append(f"{figures} figure(s) signalée(s) : à insérer à la relecture")
    return warnings


def build_scanned_exam_chunks(
    page_count: int,
    read_page_fn: ReadPageFn,
    max_questions: int = 8,
    max_chars: int = MAX_CHUNK_CHARS,
    boundary_fn: Optional[BoundaryFn] = None,
    max_workers: int = VISION_WORKERS,
) -> Dict[str, Any]:
    """
    Scanned PDF: transcribe every page (read_page_fn), join them with a blank
    line, then the SAME cleaning / answer-key split / cutting as native text.

    Raises ValueError(TOO_MANY_PAGES_DETAIL…) beyond MAX_VISION_PAGES.
    Returns build_exam_chunks' dict plus "method": "vision", "pagesRead",
    "failedPages", "readErrors" and "chars" (cleaned transcription length);
    the reading warnings come first.
    """
    if page_count > MAX_VISION_PAGES:
        raise ValueError(TOO_MANY_PAGES_DETAIL.format(pages=page_count, max=MAX_VISION_PAGES))
    read = transcribe_pages(page_count, read_page_fn, max_workers=max_workers)
    if read["pagesRead"] == 0:
        # Nothing read: don't pay a cutting model to split error markers.
        raise VisionReadError(VISION_ALL_FAILED_DETAIL, read["errors"])
    text = clean_extracted_text(read["text"])
    out = build_exam_chunks(text, max_questions=max_questions, max_chars=max_chars, boundary_fn=boundary_fn)
    out["warnings"] = read["warnings"] + vision_markup_warnings(text) + out["warnings"]
    out["method"] = "vision"
    out["pagesRead"] = read["pagesRead"]
    out["failedPages"] = read["failed"]
    out["readErrors"] = read["errors"]
    out["chars"] = len(text)
    return out


# ─── Read only (POST /exam/read) and cut a checked text ─────────────────
# Photo exams: the pages are read first, a HUMAN checks the transcription,
# then the checked text is cut (POST /exam/chunks with `text`).
EMPTY_TEXT_DETAIL = "Texte vide : rien à découper."


def exam_read_action(
    ext: str, scanned: bool, cut_provider: str, cut_api_key: str, reader: str = "sonnet"
) -> str:
    """What POST /exam/read does: "native" (real text layer or .docx: nothing
    to read, no model call), "mistral" (scanned PDF, reader="mistral": no
    Claude key needed), "vision" (scanned PDF + Anthropic key) or "refuse"
    (scanned PDF without key → 422)."""
    if (ext or "").lower() != "pdf" or not scanned:
        return "native"
    if (reader or "").strip().lower() == "mistral":
        return "mistral"
    return scanned_pdf_action(cut_provider, cut_api_key)


def read_scanned_pages(
    page_count: int,
    read_page_fn: ReadPageFn,
    max_workers: int = VISION_WORKERS,
) -> Dict[str, Any]:
    """
    Scanned PDF, READ ONLY: transcribe every page, no cutting.

    Raises ValueError(TOO_MANY_PAGES_DETAIL…) beyond MAX_VISION_PAGES and
    VisionReadError when no page at all could be read.
    Returns {"pages": [{"n", "text"}] (a failed page holds « [PAGE n ILLISIBLE] »),
             "pagesRead", "failedPages", "readErrors",
             "warnings": reading warnings + marker warnings}.
    """
    if page_count > MAX_VISION_PAGES:
        raise ValueError(TOO_MANY_PAGES_DETAIL.format(pages=page_count, max=MAX_VISION_PAGES))
    read = transcribe_pages(page_count, read_page_fn, max_workers=max_workers)
    if read["pagesRead"] == 0:
        raise VisionReadError(VISION_ALL_FAILED_DETAIL, read["errors"])
    pages = [{"n": p["n"], "text": clean_extracted_text(p["text"])} for p in read["pages"]]
    joined = "\n\n".join(p["text"] for p in pages)
    return {
        "pages": pages,
        "pagesRead": read["pagesRead"],
        "failedPages": read["failed"],
        "readErrors": read["errors"],
        "warnings": read["warnings"] + vision_markup_warnings(joined),
    }


def build_text_exam_chunks(
    text: str,
    max_questions: int = 8,
    max_chars: int = MAX_CHUNK_CHARS,
    boundary_fn: Optional[BoundaryFn] = None,
) -> Dict[str, Any]:
    """
    Cut a text sent as is (a transcription checked by a person): the SAME
    cleaning / answer-key split / cutting as native text. Markers left in the
    text ([ILLISIBLE], [FIGURE : …]) give warnings first.

    Raises ValueError(EMPTY_TEXT_DETAIL) on an empty text.
    Returns build_exam_chunks' dict plus "method": "text" and "chars".
    """
    cleaned = clean_extracted_text(text)
    if not cleaned:
        raise ValueError(EMPTY_TEXT_DETAIL)
    out = build_exam_chunks(cleaned, max_questions=max_questions, max_chars=max_chars, boundary_fn=boundary_fn)
    out["warnings"] = vision_markup_warnings(cleaned) + out["warnings"]
    out["method"] = "text"
    out["chars"] = len(cleaned)
    return out


# ─── Entry point ────────────────────────────────────────────────────────
def build_exam_chunks(
    text: str,
    max_questions: int = 8,
    max_chars: int = MAX_CHUNK_CHARS,
    boundary_fn: Optional[BoundaryFn] = None,
) -> Dict[str, Any]:
    """
    Split cleaned exam text into chunks of whole questions.

    boundary_fn (optional): called with numbered lines (« L1: … ») of the
    question body, at most MODEL_WINDOW_LINES per call; returns the model's
    {"items": [...]} boundaries. Any failure or implausible answer falls back
    to the numbering rules with a warning — never an exception.

    Returns {"questions": int, "chunks": [str], "warnings": [str],
             "cutBy": "model" | "rules", "cutError": str | None}.
    """
    warnings: List[str] = []
    cleaned = clean_extracted_text(text)
    body, key, raw_key = split_answer_key(cleaned)
    lines = body.split("\n")
    starts = detect_question_starts(lines)

    cut_error: Optional[str] = None
    if boundary_fn is not None:
        try:
            out = _cut_by_model(lines, len(starts), boundary_fn, max_questions, max_chars, key, raw_key)
            out["cutBy"] = "model"
            out["cutError"] = None
            return out
        except Exception as exc:  # the model must never fail the request
            cut_error = f"{type(exc).__name__}: {exc}"[:300]
            warnings.append(MODEL_FALLBACK_WARNING)

    out = _cut_by_rules(lines, starts, max_questions, max_chars, key, raw_key, warnings)
    out["cutBy"] = "rules"
    out["cutError"] = cut_error
    return out


def _cut_by_rules(
    lines: List[str],
    starts: List[Tuple[int, int]],
    max_questions: int,
    max_chars: int,
    key: Dict[int, str],
    raw_key: str,
    warnings: List[str],
) -> Dict[str, Any]:
    body = "\n".join(lines)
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
    packed = _pack(preamble, units, max_questions, max_chars)
    _too_long_warning(packed, max_chars, warnings)
    texts = _attach_key(packed, [n for _, n in starts], key, raw_key, warnings)
    return {"questions": len(starts), "chunks": texts, "warnings": warnings}
