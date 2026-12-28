"""Raw data: what the spreadsheet files themselves reveal (formulas, precision, hidden parts)."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..findings import Coverage, Finding, table
from ..intake.tables import Series, Workbook, cell_name

_RANDOM_FORMULA = re.compile(r"\bRAND(?:BETWEEN|ARRAY)?\s*\(|\bNORM\.?S?\.?INV\s*\(\s*RAND", re.I)
_MAX_BREAKS_PER_FILE = 8


def _formula_findings(wb: Workbook) -> list[Finding]:
    formulas = [(sh.name, c) for sh in wb.sheets for c in sh.cells.values() if c.formula]
    if not formulas:
        return []
    random_cells = [(name, c) for name, c in formulas if _RANDOM_FORMULA.search(c.formula or "")]
    out = []
    if random_cells:
        out.append(
            Finding(
                key=f"formula-random:{wb.path.name}", check="spreadsheet.formulas", category="raw data",
                severity="critical", confidence="high",
                title=f"{len(random_cells)} cells in {wb.path.name} are computed by a random-number formula",
                where=[f"{wb.path.name}, sheet '{n}', {cell_name(c.row, c.col)}" for n, c in random_cells[:20]],
                summary="Cells presented as data contain spreadsheet formulas that generate random numbers.",
                evidence=[table(["Sheet", "Cell", "Formula"], [[n, cell_name(c.row, c.col), "=" + (c.formula or "")] for n, c in random_cells[:40]])],
                innocent=["The sheet is a simulation or a randomisation list (for example group assignment) and is described as such."],
                verify="Open the file, click the cells and read the formula bar.",
            )
        )
    functions = Counter(f.upper() for _, c in formulas for f in re.findall(r"\b([A-Za-z][A-Za-z.]+)\s*\(", c.formula or ""))
    out.append(
        Finding(
            key=f"formula-any:{wb.path.name}", check="spreadsheet.formulas", category="raw data",
            severity="mild", confidence="high",
            title=f"{len(formulas)} cells in {wb.path.name} are formulas rather than entered values",
            where=[f"{wb.path.name}, sheet '{n}', {cell_name(c.row, c.col)}" for n, c in formulas[:10]],
            summary="Formulas are normal for means and totals. They matter when a column presented as raw measurements is computed from another column."
            + (f" Functions used: {', '.join(f'{k} ({v})' for k, v in functions.most_common(8))}." if functions else ""),
            evidence=[table(["Sheet", "Cell", "Formula"], [[n, cell_name(c.row, c.col), "=" + (c.formula or "")] for n, c in formulas[:25]], "First formulas")],
            verify="Check which columns the formulas fill and whether the paper presents those columns as measured.",
        )
    )
    return out


def precision_break(decimals: np.ndarray, min_seg: int = 6) -> dict | None:
    """Best split of a column into a part whose values carry more decimals and a part that never does."""
    n = decimals.size
    if n < 2 * min_seg:
        return None
    best = None
    for t in sorted(set(decimals.tolist()))[:-1]:
        cs = np.concatenate([[0], np.cumsum(decimals > t)])
        for k in range(min_seg, n - min_seg + 1):
            left, right = cs[k] / k, (cs[n] - cs[k]) / (n - k)
            if (left >= 0.6 and right == 0) or (right >= 0.6 and left == 0):
                score = (abs(left - right), min(k, n - k))
                if best is None or score > best[0]:
                    best = (score, k, t, left > right)
    if best is None:
        return None
    _, k, t, first_is_precise = best
    return {"split": k, "threshold": int(t), "first_is_precise": bool(first_is_precise)}


def _precision_findings(wb: Workbook, series: list[Series]) -> list[Finding]:
    rows = []
    for s in series:
        if s.orient != "column" or s.file != wb.path.name:
            continue
        br = precision_break(s.decimals)
        if br is None:
            continue
        k = br["split"]
        a, b = s.decimals[:k], s.decimals[k:]
        mode = lambda d: int(np.bincount(d).argmax())  # noqa: E731
        rows.append([s.sheet, s.header or "-", s.ref(0, k - 1), f"mostly {mode(a)} (max {int(a.max())})", s.ref(k, len(s) - 1), f"mostly {mode(b)} (max {int(b.max())})"])
    if not rows:
        return []
    return [
        Finding(
            key=f"precision-break:{wb.path.name}", check="spreadsheet.precision", category="raw data",
            severity="mild", confidence="medium",
            title=f"{len(rows)} column{'s' if len(rows) > 1 else ''} in {wb.path.name} change{'' if len(rows) > 1 else 's'} decimal precision part-way down",
            where=[f"{wb.path.name}, sheet '{r[0]}', {r[2]} vs {r[4]}" for r in rows[:_MAX_BREAKS_PER_FILE]],
            summary="Within one column, one stretch of values carries more decimals than the rest ever does. "
            "Values from one instrument or one script normally share a precision, so the two stretches probably have different origins.",
            evidence=[table(["Sheet", "Column", "First part", "Decimals", "Second part", "Decimals"], rows[:_MAX_BREAKS_PER_FILE],
                            "Columns with a clean change of precision" + (f" (first {_MAX_BREAKS_PER_FILE} of {len(rows)})" if len(rows) > _MAX_BREAKS_PER_FILE else ""))],
            innocent=["The column joins data from two instruments, two exports or two rounding settings.",
                      "Part of the column was typed by hand and part was pasted from software."],
            verify="Open the file and widen the column, or look at the cell values in the formula bar.",
            data={"columns": rows},
        )
    ]


def run(workbooks: list[Workbook], series: list[Series]) -> tuple[list[Finding], list[Coverage], list[dict]]:
    """Findings, coverage and a per-file description for the report."""
    readable = [wb for wb in workbooks if not wb.error]
    findings: list[Finding] = []
    files = []
    for wb in workbooks:
        info = {"file": wb.path.name, "error": wb.error}
        if not wb.error:
            hidden = [sh.name for sh in wb.sheets if sh.state != "visible"]
            info.update(
                sheets=[sh.name for sh in wb.sheets], hidden_sheets=hidden,
                numbers=sum(1 for sh in wb.sheets for c in sh.cells.values() if c.value is not None),
                formulas=sum(1 for sh in wb.sheets for c in sh.cells.values() if c.formula),
                **{k: wb.meta.get(k) for k in ("creator", "last_modified_by", "created", "modified", "application", "has_calc_chain", "external_links")},
            )
            findings += _formula_findings(wb) + _precision_findings(wb, series)
            if hidden:
                findings.append(
                    Finding(key=f"hidden-sheets:{wb.path.name}", check="spreadsheet.hidden", category="raw data", severity="mild",
                            confidence="high", title=f"{wb.path.name} contains hidden sheets: {', '.join(hidden)}",
                            where=[f"{wb.path.name}, sheet '{h}'" for h in hidden],
                            summary="Hidden sheets can hold earlier versions of the data or the calculations behind it.",
                            verify="In Excel: right-click a sheet tab and choose Unhide.")
                )
            if wb.meta.get("external_links"):
                findings.append(
                    Finding(key=f"external-links:{wb.path.name}", check="spreadsheet.links", category="raw data", severity="mild",
                            confidence="high", title=f"{wb.path.name} links to {wb.meta['external_links']} other workbook(s)",
                            where=[wb.path.name], summary="Linked workbooks show where values were pulled from; the link paths can name files and folders.",
                            verify="In Excel: Data > Edit Links.")
                )
        files.append(info)
    if not workbooks:
        status, note = "not applicable", "no spreadsheet in the folder"
    else:
        status = "ran" if readable else "could not run"
        note = f"{len(readable)} of {len(workbooks)} spreadsheet files read"
    coverage = [
        Coverage("spreadsheet.formulas", "Spreadsheet formulas left in data cells (including random-number formulas)", status, note),
        Coverage("spreadsheet.precision", "Changes of decimal precision within a column", status, note),
        Coverage("spreadsheet.hidden", "Hidden sheets and links to other workbooks", status, note),
    ]
    return findings, coverage, files
