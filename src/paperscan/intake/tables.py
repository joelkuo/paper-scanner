"""Read spreadsheets (xlsx, csv, tsv) while keeping the stored text of every number.

The stored text matters: it tells how many decimals a value really carries, which the
random-number and precision checks rely on. The xlsx reader therefore parses the XML inside
the file directly instead of going through a library that converts everything to floats.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import xlrd

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_CELL_REF = re.compile(r"^([A-Z]+)(\d+)$")
_NUMERIC_TEXT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")

SPREADSHEET_SUFFIXES = {".xlsx", ".xlsm", ".xls", ".csv", ".tsv"}


def col_letter(col: int) -> str:
    out = ""
    while col > 0:
        col, rem = divmod(col - 1, 26)
        out = chr(65 + rem) + out
    return out


def col_number(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def cell_name(row: int, col: int) -> str:
    return f"{col_letter(col)}{row}"


def decimals_of(raw: str, keep_trailing_zeros: bool = False) -> int:
    """Number of decimals a stored number carries.

    xlsx files store doubles with up to 17 significant digits ("1.0601520000000001"), so the
    value is first reduced to its shortest exact representation ("1.060152" -> 6 decimals).
    Text formats keep trailing zeros as written, which ``keep_trailing_zeros`` preserves.
    """
    try:
        if keep_trailing_zeros:
            mant = re.split(r"[eE]", raw.strip())
            dec = len(mant[0].split(".")[1]) if "." in mant[0] else 0
            return max(0, dec - int(mant[1])) if len(mant) > 1 else dec
        d = Decimal(repr(float(raw))).normalize()
    except (ValueError, InvalidOperation, IndexError):
        return 0
    exp = d.as_tuple().exponent
    return max(0, -exp) if isinstance(exp, int) else 0


@dataclass
class Cell:
    row: int
    col: int
    raw: str | None = None  # stored text of a number
    value: float | None = None
    text: str | None = None
    formula: str | None = None
    style: int | None = None


@dataclass
class Sheet:
    name: str
    cells: dict[tuple[int, int], Cell] = field(default_factory=dict)
    state: str = "visible"


@dataclass
class Workbook:
    path: Path
    kind: str
    sheets: list[Sheet] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    error: str | None = None


@dataclass
class Series:
    """A run of numbers read in one direction, with the cell each number came from."""

    file: str
    sheet: str
    orient: str  # "column", "row" or "block" (several columns read row by row)
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    decimals: np.ndarray
    header: str = ""

    def __len__(self) -> int:
        return int(self.values.size)

    def ref(self, i: int, j: int) -> str:
        """Cell range covered by elements i..j (inclusive)."""
        a, b = cell_name(int(self.rows[i]), int(self.cols[i])), cell_name(int(self.rows[j]), int(self.cols[j]))
        if self.orient == "block":
            c0, c1 = int(self.cols.min()), int(self.cols.max())
            return f"{col_letter(c0)}{int(self.rows[i])}:{col_letter(c1)}{int(self.rows[j])} (read row by row from {a} to {b})"
        return a if a == b else f"{a}:{b}"


# ---------------------------------------------------------------- xlsx


def _text_of(z: zipfile.ZipFile, name: str) -> bytes | None:
    try:
        return z.read(name)
    except KeyError:
        return None


def _shared_strings(z: zipfile.ZipFile) -> list[str]:
    data = _text_of(z, "xl/sharedStrings.xml")
    if not data:
        return []
    out = []
    for si in ET.fromstring(data).iter(f"{_NS}si"):
        parts = [t.text or "" for t in si.iter(f"{_NS}t") if not _inside_phonetic(si, t)]
        out.append("".join(parts))
    return out


def _inside_phonetic(si: ET.Element, t: ET.Element) -> bool:
    return any(t in list(rph.iter(f"{_NS}t")) for rph in si.iter(f"{_NS}rPh"))


def _first(root: ET.Element, local: str) -> str | None:
    for el in root.iter():
        if el.tag.rsplit("}", 1)[-1] == local:
            return (el.text or "").strip()
    return None


def _xlsx_meta(z: zipfile.ZipFile) -> dict:
    meta: dict = {}
    core = _text_of(z, "docProps/core.xml")
    if core:
        root = ET.fromstring(core)
        for key, local in [("creator", "creator"), ("last_modified_by", "lastModifiedBy"), ("created", "created"), ("modified", "modified")]:
            meta[key] = _first(root, local)
    app = _text_of(z, "docProps/app.xml")
    if app:
        root = ET.fromstring(app)
        meta["application"] = _first(root, "Application")
        meta["app_version"] = _first(root, "AppVersion")
    names = z.namelist()
    meta["has_calc_chain"] = "xl/calcChain.xml" in names
    meta["external_links"] = sum(1 for n in names if n.startswith("xl/externalLinks/") and n.endswith(".xml"))
    meta["comments"] = sum(1 for n in names if re.match(r"xl/comments\d*\.xml", n))
    styles = _text_of(z, "xl/styles.xml")
    font_of_style: list[str] = []
    if styles:
        root = ET.fromstring(styles)
        fonts = []
        fonts_el = root.find(f"{_NS}fonts")
        for f in fonts_el if fonts_el is not None else []:
            name = f.find(f"{_NS}name")
            fonts.append(name.get("val") if name is not None else "?")
        xfs = root.find(f"{_NS}cellXfs")
        for xf in xfs if xfs is not None else []:
            fid = int(xf.get("fontId", "0"))
            font_of_style.append(fonts[fid] if fid < len(fonts) else "?")
    meta["font_of_style"] = font_of_style
    return meta


def _read_xlsx(path: Path) -> Workbook:
    wb = Workbook(path=path, kind="xlsx")
    with zipfile.ZipFile(path) as z:
        strings = _shared_strings(z)
        wb.meta = _xlsx_meta(z)
        rels = {}
        rel_data = _text_of(z, "xl/_rels/workbook.xml.rels")
        if rel_data:
            for r in ET.fromstring(rel_data).iter(f"{_PKG_REL}Relationship"):
                target = r.get("Target", "")
                rels[r.get("Id")] = target.lstrip("/") if target.startswith("/") else "xl/" + target
        book = ET.fromstring(z.read("xl/workbook.xml"))
        for sh in book.iter(f"{_NS}sheet"):
            part = rels.get(sh.get(f"{_REL}id"))
            if not part or part not in z.namelist() or "worksheets/" not in part:
                continue
            sheet = Sheet(name=sh.get("name", "?"), state=sh.get("state", "visible"))
            _read_sheet_xml(z.read(part), strings, sheet)
            wb.sheets.append(sheet)
    return wb


def _read_sheet_xml(data: bytes, strings: list[str], sheet: Sheet) -> None:
    row_no = 0
    for _, row in ET.iterparse(io.BytesIO(data), events=("end",)):
        if row.tag != f"{_NS}row":
            continue
        row_no = int(row.get("r", row_no + 1))
        col_no = 0
        for c in row.iter(f"{_NS}c"):
            m = _CELL_REF.match(c.get("r", ""))
            col_no = col_number(m.group(1)) if m else col_no + 1
            v, f = c.find(f"{_NS}v"), c.find(f"{_NS}f")
            ctype = c.get("t", "n")
            style = int(c.get("s")) if c.get("s") else None
            cell = Cell(row=row_no, col=col_no, style=style)
            if f is not None:
                cell.formula = f.text or f"(shared formula {f.get('si', '')})"
            vtext = v.text if v is not None else None
            if ctype == "s" and vtext is not None:
                idx = int(vtext)
                cell.text = strings[idx] if idx < len(strings) else ""
            elif ctype == "inlineStr":
                cell.text = "".join(t.text or "" for t in c.iter(f"{_NS}t"))
            elif ctype in ("str", "e", "b"):
                cell.text = vtext
            elif vtext is not None:
                try:
                    cell.value = float(vtext)
                    cell.raw = vtext
                except ValueError:
                    cell.text = vtext
            if cell.value is not None or cell.text or cell.formula:
                sheet.cells[(row_no, col_no)] = cell
        row.clear()


# ---------------------------------------------------------------- delimited text


def _read_delimited(path: Path) -> Workbook:
    wb = Workbook(path=path, kind=path.suffix.lstrip(".").lower())
    text = path.read_bytes().decode("utf-8-sig", errors="replace")
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    if path.suffix.lower() == ".csv":
        head = text[:20000]
        counts = {d: head.count(d) for d in [",", ";", "\t"]}
        delim = max(counts, key=counts.get) if any(counts.values()) else ","
    sheet = Sheet(name=path.name)
    for r, fields in enumerate(csv.reader(io.StringIO(text), delimiter=delim), start=1):
        for c, item in enumerate(fields, start=1):
            s = item.strip().replace("\u2212", "-")
            if not s:
                continue
            if _NUMERIC_TEXT.match(s):
                sheet.cells[(r, c)] = Cell(row=r, col=c, raw=s, value=float(s))
            else:
                sheet.cells[(r, c)] = Cell(row=r, col=c, text=s)
    wb.sheets.append(sheet)
    wb.meta["keep_trailing_zeros"] = True
    return wb


def _read_xls(path: Path) -> Workbook:
    """Excel 97-2003 files. Numbers are stored as binary doubles, so their shortest exact text is used
    as the stored text. Formulas cannot be read from this format with xlrd."""
    book = xlrd.open_workbook(str(path))
    wb = Workbook(path=path, kind="xls")
    for sh in book.sheets():
        sheet = Sheet(name=sh.name, state="visible" if sh.visibility == 0 else "hidden")
        for r in range(sh.nrows):
            for c in range(sh.ncols):
                kind, value = sh.cell_type(r, c), sh.cell_value(r, c)
                if kind == xlrd.XL_CELL_NUMBER:
                    sheet.cells[(r + 1, c + 1)] = Cell(row=r + 1, col=c + 1, raw=repr(float(value)), value=float(value))
                elif kind == xlrd.XL_CELL_TEXT and str(value).strip():
                    sheet.cells[(r + 1, c + 1)] = Cell(row=r + 1, col=c + 1, text=str(value).strip())
        wb.sheets.append(sheet)
    wb.meta.update(last_modified_by=book.user_name or None, formulas_readable=False)
    return wb


def read_workbook(path: str | Path) -> Workbook:
    path = Path(path)
    try:
        if path.suffix.lower() in (".xlsx", ".xlsm"):
            return _read_xlsx(path)
        if path.suffix.lower() == ".xls":
            return _read_xls(path)
        if path.suffix.lower() in (".csv", ".tsv"):
            return _read_delimited(path)
    except (zipfile.BadZipFile, ET.ParseError, KeyError, OSError, ValueError, xlrd.XLRDError) as exc:
        return Workbook(path=path, kind=path.suffix.lstrip(".").lower(), error=f"{type(exc).__name__}: {exc}")
    return Workbook(path=path, kind=path.suffix.lstrip(".").lower(), error="unsupported file type")


# ---------------------------------------------------------------- numeric series


def _header_above(sheet: Sheet, row: int, col: int, reach: int = 3) -> str:
    labels = []
    for r in range(row - reach, row):
        cell = sheet.cells.get((r, col))
        if cell is not None and cell.text:
            labels.append(cell.text.strip())
    return " / ".join(labels)


def _runs(sorted_positions: list[int]) -> list[tuple[int, int]]:
    """Split sorted integers into maximal runs of consecutive values; returns index ranges."""
    out, start = [], 0
    for i in range(1, len(sorted_positions) + 1):
        if i == len(sorted_positions) or sorted_positions[i] != sorted_positions[i - 1] + 1:
            out.append((start, i))
            start = i
    return out


def numeric_series(wb: Workbook, min_len: int = 6, max_block_cells: int = 200_000) -> list[Series]:
    """All runs of numbers: down each column, along each row, and row by row across adjacent columns."""
    keep = bool(wb.meta.get("keep_trailing_zeros"))
    out: list[Series] = []
    fname = wb.path.name
    for sheet in wb.sheets:
        nums = {pos: c for pos, c in sheet.cells.items() if c.value is not None and np.isfinite(c.value)}
        by_col: dict[int, list[int]] = {}
        by_row: dict[int, list[int]] = {}
        for r, c in nums:
            by_col.setdefault(c, []).append(r)
            by_row.setdefault(r, []).append(c)

        def make(orient: str, cells: list[Cell], header: str = "", sheet_name: str = sheet.name) -> Series:
            return Series(
                file=fname, sheet=sheet_name, orient=orient,
                rows=np.array([c.row for c in cells]), cols=np.array([c.col for c in cells]),
                values=np.array([c.value for c in cells], dtype=np.float64),
                decimals=np.array([decimals_of(c.raw or "", keep) for c in cells]),
                header=header,
            )

        spans: dict[tuple[int, int], list[int]] = {}
        for col in sorted(by_col):
            rows = sorted(by_col[col])
            for a, b in _runs(rows):
                if b - a >= min_len:
                    out.append(make("column", [nums[(r, col)] for r in rows[a:b]], _header_above(sheet, rows[a], col)))
                    spans.setdefault((rows[a], rows[b - 1]), []).append(col)
        for row in sorted(by_row):
            cols = sorted(by_row[row])
            for a, b in _runs(cols):
                if b - a >= min_len:
                    out.append(make("row", [nums[(row, c)] for c in cols[a:b]]))
        for (r0, r1), cols in spans.items():
            for a, b in _runs(sorted(cols)):
                width, height = b - a, r1 - r0 + 1
                if width >= 2 and height >= 2 and width * height <= max_block_cells:
                    block_cols = sorted(cols)[a:b]
                    cells = [nums[(r, c)] for r in range(r0, r1 + 1) for c in block_cols]
                    out.append(make("block", cells))
    return out
