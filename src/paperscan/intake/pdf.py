"""PDF intake: which paper it is, its text page by page, and its figure images as embedded."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

_DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>{}|\\^`\]]+", re.I)
_XMP_DOI = re.compile(rb"<(?:prism:doi|pdfx:doi|crossmark:DOI)>\s*([^<\s]+)\s*<", re.I)
_METHODS = re.compile(r"STAR\s*.?\s*METHODS|Materials and methods|METHOD DETAILS|Experimental procedures|\bMethods\b", re.I)
MIN_FIGURE_PX = 300
MAX_IMAGES = 400


@dataclass
class PdfDoc:
    path: Path
    n_pages: int = 0
    doi: str | None = None
    title: str | None = None
    doc_type: str = "unknown"  # research article | figures file | no original data | unknown
    pages: list[str] = field(default_factory=list)
    images: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def text(self) -> str:
        return "\n".join(self.pages)


def _clean_doi(d: str) -> str:
    d = d.rstrip(".,;:)")
    return re.sub(r"(10\.7554/eLife\.\d+)\.\d{3}$", r"\1", d)  # eLife gives every figure its own DOI


def _find_doi(path: Path, info: dict, pages: list[str]) -> str | None:
    with open(path, "rb") as fh:
        m = _XMP_DOI.search(fh.read(4_000_000))
    if m:
        return _clean_doi(m.group(1).decode("latin-1"))
    for key in ("Subject", "Title", "Keywords"):
        m2 = _DOI.search(info.get(key) or "")
        if m2:
            return _clean_doi(m2.group(0))
    for page in pages[:2]:
        found = {_clean_doi(d) for d in _DOI.findall(page)}
        if found:
            return min(found, key=len)
    return None


def classify(pages: list[str]) -> str:
    head = pages[0][:1500] if pages else ""
    full = "\n".join(pages)
    if re.search(r"Figures and figure supplements", head):
        return "figures file"
    if re.search(r"Current Biology\s+(Magazine|Dispatches|Review)", head):
        return "no original data"
    if _METHODS.search(full) and re.search(r"\bFig(ure|\.)\s*\d", full) and len(pages) >= 5:
        return "research article"
    if len(full) > 2000:
        return "no original data"
    return "unknown"


def _page_text(page) -> str:
    textpage = page.get_textpage()
    try:
        return textpage.get_text_bounded()
    finally:
        textpage.close()


def read_pdf(path: str | Path, figure_dir: Path | None = None) -> PdfDoc:
    """Read one PDF. With ``figure_dir``, embedded images of figure size are saved there unchanged."""
    path = Path(path)
    doc = PdfDoc(path=path)
    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:  # pdfium raises its own error type for damaged files
        doc.error = f"{type(exc).__name__}: {exc}"
        return doc
    try:
        doc.n_pages = len(pdf)
        info = pdf.get_metadata_dict()
        for i in range(doc.n_pages):
            page = pdf[i]
            try:
                doc.pages.append(_page_text(page))
            except Exception:
                doc.pages.append("")
            if figure_dir is not None and len(doc.images) < MAX_IMAGES:
                _extract_images(page, i + 1, path.stem, figure_dir, doc.images)
            page.close()
        doc.doi = _find_doi(path, info, doc.pages)
        title = (info.get("Title") or "").strip()
        if len(re.findall(r"[A-Za-z]{3,}", title)) >= 3:
            doc.title = title
        doc.doc_type = classify(doc.pages)
    finally:
        pdf.close()
    return doc


def _extract_images(page, page_no: int, stem: str, figure_dir: Path, out: list[dict]) -> None:
    k = 0
    for obj in page.get_objects(max_depth=15):
        if obj.type != pdfium_c.FPDF_PAGEOBJ_IMAGE or len(out) >= MAX_IMAGES:
            continue
        try:
            md = obj.get_metadata()
            if max(md.width, md.height) < MIN_FIGURE_PX:
                continue
            k += 1
            prefix = figure_dir / f"{stem}_p{page_no:03d}_{k:02d}"
            figure_dir.mkdir(parents=True, exist_ok=True)
            obj.extract(str(prefix))
            saved = sorted(figure_dir.glob(prefix.name + ".*"))
            out.append({
                "file": saved[0].name if saved else None, "page": page_no, "width": md.width, "height": md.height,
                "dpi": round(min(md.horizontal_dpi, md.vertical_dpi)), "encoding": "+".join(obj.get_filters()) or "raw",
            })
        except Exception:
            continue
