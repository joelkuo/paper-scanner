"""Test helpers: write tiny xlsx files by hand so tests control the stored text of every cell."""

from __future__ import annotations

import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from paperscan.intake.tables import cell_name

_CT = (
    '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    "{sheets}</Types>"
)
_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
    "</Relationships>"
)
_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def write_xlsx(path: Path, sheets: dict[str, dict[tuple[int, int], object]], creator: str = "tester") -> Path:
    """sheets: name -> {(row, col): value}. A str starting with '=' is a formula, other str is text,
    a float/int is stored with repr(); a tuple ("raw", "1.0600") stores that exact numeric text."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        ct = "".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        z.writestr("[Content_Types].xml", _CT.format(sheets=ct))
        z.writestr("_rels/.rels", _RELS)
        book = "".join(f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(sheets, start=1))
        z.writestr("xl/workbook.xml", f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{_MAIN}" xmlns:r="{_R}"><sheets>{book}</sheets></workbook>')
        rels = "".join(
            f'<Relationship Id="rId{i}" Type="{_R}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1)
        )
        z.writestr("xl/_rels/workbook.xml.rels", f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>')
        z.writestr(
            "docProps/core.xml",
            '<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:creator>{escape(creator)}</dc:creator></cp:coreProperties>',
        )
        for i, cells in enumerate(sheets.values(), start=1):
            rows: dict[int, list[str]] = {}
            for (r, c), v in sorted(cells.items()):
                ref = cell_name(r, c)
                if isinstance(v, tuple):
                    xml = f'<c r="{ref}"><v>{v[1]}</v></c>'
                elif isinstance(v, str) and v.startswith("="):
                    xml = f'<c r="{ref}"><f>{escape(v[1:])}</f><v>0</v></c>'
                elif isinstance(v, str):
                    xml = f'<c r="{ref}" t="inlineStr"><is><t>{escape(v)}</t></is></c>'
                else:
                    xml = f'<c r="{ref}"><v>{float(v)!r}</v></c>'
                rows.setdefault(r, []).append(xml)
            body = "".join(f'<row r="{r}">{"".join(cs)}</row>' for r, cs in sorted(rows.items()))
            z.writestr(f"xl/worksheets/sheet{i}.xml", f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{_MAIN}"><sheetData>{body}</sheetData></worksheet>')
    return path


def column(values, col: int = 2, first_row: int = 2, header: str | None = None) -> dict[tuple[int, int], object]:
    cells: dict[tuple[int, int], object] = {}
    if header is not None:
        cells[(first_row - 1, col)] = header
    for i, v in enumerate(values):
        cells[(first_row + i, col)] = v
    return cells


def write_pdf(path: Path, lines: list[str], pages: int = 1) -> Path:
    """A minimal text-only PDF (Helvetica), enough for the PDF reader to find text on every page."""
    objs: list[bytes] = []
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for _ in range(pages):
        text = "BT /F1 11 Tf 50 760 Td 14 TL " + " ".join(f"({ln.replace('(', '[').replace(')', ']')}) Tj T*" for ln in lines) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {len(objs) + 2} 0 R >>".encode())
        objs.append(f"<< /Length {len(text)} >>\nstream\n{text}\nendstream".encode())
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path
