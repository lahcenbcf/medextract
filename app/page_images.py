"""
Page images ↔ PDF, for exams that reach the team as PHOTOS of printed pages.

- images_to_pdf: photos (jpg/png/webp) → one PDF, one page per image, in the
  order given. EXIF orientation applied, long side ≤ 2200 px, JPEG ~82 inside,
  page size = image size (1 px = 1 pt).
- render_pdf_pages: each page of a (scanned) PDF → JPEG bytes, long side
  ≤ 2000 px, for the vision transcription of POST /exam/chunks.

No network. Pillow does the decoding / EXIF rotation, PyMuPDF writes and
renders the PDF.
"""

from __future__ import annotations

import io
from typing import List, Sequence, Tuple

IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "webp")
MAX_IMAGES = 60
PDF_IMAGE_MAX_SIDE = 2200
PDF_IMAGE_QUALITY = 82
RENDER_MAX_SIDE = 2000
RENDER_QUALITY = 80


class ImageInputError(ValueError):
    """Bad input for images_to_pdf; the message is French and user-facing."""


def _ext(name: str) -> str:
    n = (name or "").lower()
    return n.rsplit(".", 1)[-1] if "." in n else ""


def _normalise_image(name: str, data: bytes) -> Tuple[bytes, int, int]:
    """Decode, apply EXIF orientation, flatten to RGB, downscale, JPEG-encode."""
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "P", "PA"):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")
            w, h = img.size
            if w < 1 or h < 1:
                raise ValueError("image vide")
            long_side = max(w, h)
            if long_side > PDF_IMAGE_MAX_SIDE:
                scale = PDF_IMAGE_MAX_SIDE / long_side
                img = img.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    Image.LANCZOS,
                )
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=PDF_IMAGE_QUALITY, optimize=True)
            return out.getvalue(), img.size[0], img.size[1]
    except ImageInputError:
        raise
    except Exception as exc:
        raise ImageInputError(
            f"Image illisible ou corrompue : « {name} »."
        ) from exc


def images_to_pdf(files: Sequence[Tuple[str, bytes]]) -> bytes:
    """[(filename, bytes)] in page order → PDF bytes. Raises ImageInputError."""
    import fitz  # PyMuPDF

    if not files:
        raise ImageInputError("Aucune image reçue.")
    if len(files) > MAX_IMAGES:
        raise ImageInputError(
            f"Trop d'images : {len(files)} reçues, {MAX_IMAGES} au maximum."
        )
    for name, _ in files:
        if _ext(name) not in IMAGE_EXTENSIONS:
            raise ImageInputError(
                f"Format non pris en charge : « {name} » (JPG, PNG ou WEBP attendu)."
            )
    pages = [_normalise_image(name, data) for name, data in files]
    doc = fitz.open()
    try:
        for jpeg, w, h in pages:
            page = doc.new_page(width=w, height=h)
            page.insert_image(fitz.Rect(0, 0, w, h), stream=jpeg)
        return doc.tobytes(garbage=3, deflate=True)
    finally:
        doc.close()


def pdf_page_count(pdf_bytes: bytes) -> int:
    import fitz

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return doc.page_count


def render_pdf_pages(
    pdf_bytes: bytes,
    max_side: int = RENDER_MAX_SIDE,
    quality: int = RENDER_QUALITY,
) -> List[bytes]:
    """Every page → JPEG bytes whose long side is at most `max_side` px."""
    import fitz

    out: List[bytes] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            r = page.rect
            long_pt = max(r.width, r.height) or 1.0
            zoom = max_side / long_pt
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            if max(pix.width, pix.height) > max_side:  # rounding guard
                zoom *= max_side / max(pix.width, pix.height)
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            out.append(pix.tobytes("jpeg", jpg_quality=quality))
    return out
