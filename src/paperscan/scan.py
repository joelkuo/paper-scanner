"""Scan one paper: read its files, run the checks, write findings and the report."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import __version__
from .checks import context, group_stats, integrity_tool, prng_check, spreadsheet
from .findings import Coverage, Finding, load_findings, save_json
from .intake.pdf import PdfDoc, read_pdf
from .intake.tables import SPREADSHEET_SUFFIXES, numeric_series, read_workbook
from .prng.index import StreamIndex
from .report import effective, numbered, overall, render_html, render_markdown

# Checks that are planned but do not exist yet. Listing them keeps a clean report honest.
PLANNED = [
    ("stats.recompute", "Recomputed p-values, impossible means and percentages", "own check: milestone 2; paper-integrity covers part of it"),
    ("stats.digits", "Digit patterns and repeated numbers in tables and charts", "milestone 2"),
    ("figures.duplication", "Duplicated, overlapping or cloned image panels; spliced blots", "own check: milestone 3; paper-integrity covers part of it"),
    ("references.status", "Cited papers that are retracted or do not exist", "milestone 1, next step"),
    ("field.biology_pharmacy", "Biology and pharmacy checks (reagent sequences, cell lines, band sizes, pharmacokinetics)", "milestone 5"),
]


CLAIMS_LABEL = "Claims against tables, figures and legends; figures looked at by a reader"


def reviewer_coverage(run_dir: Path) -> Coverage:
    """The reading pass is done by the agent that runs /scan-paper, not by this program."""
    done = [name for name in ("agent_findings.json", "agent_review.json") if (run_dir / name).exists()]
    if done:
        note = f"reviewer pass recorded in {' and '.join(done)}"
        if (run_dir / "agent_review.json").exists():
            said = json.loads((run_dir / "agent_review.json").read_text()).get("_coverage_note")
            note = f"{said} ({note})" if said else note
        return Coverage("reviewer.reading", CLAIMS_LABEL, "ran", note)
    return Coverage("reviewer.reading", CLAIMS_LABEL, "not done yet", "done by the reviewing agent (/scan-paper), not by this program")


def link_precision_breaks(prng_findings: list[Finding], sheet_findings: list[Finding]) -> None:
    """Say so when a generated run ends exactly where its column changes decimal precision."""
    breaks = {}
    for f in sheet_findings:
        if f.check == "spreadsheet.precision":
            for sheet, _, first, first_dec, second, second_dec in f.data.get("columns", []):
                breaks[(f.key.split(":", 1)[1], sheet, first)] = (first_dec, second, second_dec)
                breaks[(f.key.split(":", 1)[1], sheet, second)] = (second_dec, first, first_dec)
    for f in prng_findings:
        for run in f.data.get("runs", []):
            hit = breaks.get((run["file"], run["sheet"], run["cells"]))
            if hit:
                f.summary += (f" In {run['file']}, the generated run {run['cells']} ends exactly where the column changes precision: "
                              f"{run['cells']} has {hit[0]} decimals, the rest of the column ({hit[1]}) {hit[2]}.")


def is_verdict(path: Path) -> bool:
    """Verdict files hold the known answer for a test paper and must never be read by a scan."""
    return any(part.lower().startswith(("verdict", "recipe")) for part in path.parts)


def paper_files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.is_file() and not p.name.startswith(".") and not is_verdict(p.relative_to(source)))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")[:120]


def _main_pdf(pdfs: list[PdfDoc]) -> PdfDoc | None:
    good = [d for d in pdfs if not d.error]
    if not good:
        return None
    rank = {"research article": 0, "no original data": 1, "unknown": 2, "figures file": 3}
    return min(good, key=lambda d: (rank.get(d.doc_type, 2), -len(d.text)))


def apply_agent_input(run_dir: Path, findings: list[Finding]) -> list[Finding]:
    """Merge what the reviewing agent wrote: extra findings and reassessments of machine findings."""
    findings = findings + [f for f in load_findings(run_dir / "agent_findings.json")]
    review_path = run_dir / "agent_review.json"
    if review_path.exists():
        reviews = json.loads(review_path.read_text())
        for f in findings:
            if f.key in reviews:
                f.review = reviews[f.key]
    return findings


def write_reports(run_dir: Path, scan: dict, findings: list[Finding], coverage: list[Coverage]) -> None:
    save_json(run_dir / "findings.json", findings)
    (run_dir / "report.md").write_text(render_markdown(scan, findings, coverage))
    (run_dir / "report.html").write_text(render_html(scan, findings, coverage))


def scan_paper(source: str | Path, out_root: str | Path = "runs", offline: bool = False, profile: str = "standard", log=print,
               integrity: bool = True) -> dict:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    t0 = time.time()
    files = paper_files(source)
    pdf_paths = [p for p in files if p.suffix.lower() == ".pdf"]
    sheet_paths = [p for p in files if p.suffix.lower() in SPREADSHEET_SUFFIXES]
    other = [p for p in files if p not in pdf_paths and p not in sheet_paths and p.name != "supplements.json"]

    # identity first, so the run folder can be named after the DOI
    pdfs = [read_pdf(p) for p in pdf_paths]
    main = _main_pdf(pdfs)
    doi = main.doi if main else None
    paper_id = _slug(doi) if doi else _slug(source.stem)
    run_dir = Path(out_root) / paper_id
    (run_dir / "text").mkdir(parents=True, exist_ok=True)
    log(f"scanning {source} -> {run_dir}")

    file_rows = []
    for path, doc in zip(pdf_paths, pdfs, strict=True):
        if doc.error:
            file_rows.append({"file": path.name, "kind": "pdf", "details": f"could not be read: {doc.error}"})
            continue
        with_images = read_pdf(path, figure_dir=run_dir / "figures")
        doc.images = with_images.images
        text = "".join(f"\n\n===== page {i} =====\n{t}" for i, t in enumerate(doc.pages, start=1))
        (run_dir / "text" / f"{path.stem}.txt").write_text(text)
        file_rows.append({"file": path.name, "kind": f"pdf: {doc.doc_type}", "details": f"{doc.n_pages} pages, {len(doc.images)} figure-size images saved to figures/, text saved to text/{path.stem}.txt"})

    workbooks = [read_workbook(p) for p in sheet_paths]
    series = [s for wb in workbooks if not wb.error for s in numeric_series(wb)]
    try:
        index = StreamIndex(profile)
    except FileNotFoundError:
        index = None

    findings: list[Finding] = []
    coverage: list[Coverage] = []
    sheet_findings, sheet_cov, sheet_info = spreadsheet.run(workbooks, series)
    for info in sheet_info:
        if info["error"]:
            details = f"could not be read: {info['error']}"
        else:
            details = (f"sheets: {', '.join(info['sheets'])}; {info['numbers']:,} numbers, {info['formulas']} formulas; "
                       f"author {info.get('creator') or '?'}, last saved by {info.get('last_modified_by') or '?'}; "
                       f"created {info.get('created') or '?'}, modified {info.get('modified') or '?'}")
        file_rows.append({"file": info["file"], "kind": "spreadsheet", "details": details})
    for p in other:
        file_rows.append({"file": p.name, "kind": "not read", "details": f"file type {p.suffix or '(none)'} is not supported yet"})
    manifest = next((p for p in files if p.name == "supplements.json"), None)
    if manifest:  # supplementary files that exist at the publisher but were not downloaded (videos, very large files)
        for entry in json.loads(manifest.read_text()).get("files", []):
            if not entry.get("saved") and "article plus supplement" not in entry.get("note", ""):
                file_rows.append({"file": entry["name"], "kind": "not downloaded", "details": entry.get("note", "")})

    prng_findings, prng_cov = prng_check.run(series, index, [wb.path.name for wb in workbooks if wb.error])
    link_precision_breaks(prng_findings, sheet_findings)
    findings += prng_findings + sheet_findings
    coverage += prng_cov + sheet_cov + group_stats.run(workbooks, "\n".join(d.text for d in pdfs if not d.error), run_dir)
    if integrity:
        ext_findings, ext_cov = integrity_tool.run(files, run_dir)
    else:
        ext_findings, ext_cov = [], [Coverage("paper-integrity", "Images, statistics, reagents and text checks by paper-integrity", "could not run", "switched off (--no-integrity)")]
    findings += ext_findings

    info, ctx_findings, ctx_cov = context.run(doi, main.title if main else None, run_dir, offline)
    findings += ctx_findings
    coverage += ctx_cov
    coverage += ext_cov + [reviewer_coverage(run_dir)] + [Coverage(check, label, "not built yet", note) for check, label, note in PLANNED]

    paper = {
        "id": paper_id, "doi": doi, "title": info.get("title") or (main.title if main else None), "journal": info.get("journal"),
        "year": info.get("year"), "cited_by": info.get("cited_by"), "authors": info.get("authors"),
        "doc_type": main.doc_type if main else "no pdf", "main_pdf": main.path.name if main else None,
    }
    scan = {"paper": paper, "source": str(source), "files": file_rows, "offline": offline, "version": __version__,
            "generated": time.strftime("%Y-%m-%d %H:%M"), "index_profile": profile if index else None}
    findings = apply_agent_input(run_dir, findings)
    save_json(run_dir / "scan.json", {**scan, "coverage": coverage})
    write_reports(run_dir, scan, findings, coverage)
    headline, text = overall(findings, coverage)
    sevs = [effective(f)[0] for f in findings]
    summary = {"run_dir": str(run_dir), "paper": paper, "headline": headline, "text": text,
               "counts": {s: sevs.count(s) for s in ("critical", "medium", "mild")},
               "top": [f"{lab}: {f.title}" for lab, f in numbered(findings)[:5]], "seconds": round(time.time() - t0, 1)}
    log(f"  {headline}: {text}")
    return summary


def rerender(run_dir: str | Path) -> dict:
    """Rebuild the reports of an existing run after the reviewing agent added findings or notes."""
    run_dir = Path(run_dir)
    scan = json.loads((run_dir / "scan.json").read_text())
    coverage = [reviewer_coverage(run_dir) if c["check"] == "reviewer.reading" else Coverage(**c) for c in scan.pop("coverage")]
    findings = [f for f in load_findings(run_dir / "findings.json") if f.source != "agent"]
    for f in findings:
        f.review = {}
    findings = apply_agent_input(run_dir, findings)
    write_reports(run_dir, scan, findings, coverage)
    headline, text = overall(findings, coverage)
    return {"run_dir": str(run_dir), "headline": headline, "text": text}


def scan_batch(folder: str | Path, out_root: str | Path = "runs", offline: bool = False, profile: str = "standard", log=print,
               integrity: bool = True) -> Path:
    """Scan every paper in a folder: each sub-folder is one paper, each loose PDF is one paper."""
    folder = Path(folder)
    units = sorted(p for p in folder.iterdir() if not p.name.startswith(".") and not is_verdict(Path(p.name)) and (p.is_dir() or p.suffix.lower() == ".pdf"))
    rows = []
    for unit in units:
        try:
            s = scan_paper(unit, out_root, offline, profile, log, integrity)
            c = s["counts"]
            rows.append([unit.name, s["paper"]["doc_type"], s["headline"], c["critical"], c["medium"], c["mild"], f"{s['run_dir']}/report.md"])
        except Exception as exc:  # one unreadable paper must not stop the batch
            rows.append([unit.name, "?", f"scan failed: {type(exc).__name__}: {exc}", "", "", "", ""])
    rank = {"HIGH CONCERN": 0, "SOME CONCERN": 1, "LOW CONCERN": 2, "NO FLAGS RAISED": 3, "NOT CHECKED": 4}
    rows.sort(key=lambda r: (rank.get(r[2], 5), r[0]))
    out = Path(out_root) / f"batch-{_slug(folder.name)}.md"
    lines = [f"# Batch scan: {folder}", "", f"{len(rows)} items, most concerning first. Scanned {time.strftime('%Y-%m-%d %H:%M')}.", "",
             "| Item | Type | Result | Critical | Medium | Mild | Report |", "|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |" for r in rows]
    out.write_text("\n".join(lines) + "\n")
    log(f"batch summary: {out}")
    return out
