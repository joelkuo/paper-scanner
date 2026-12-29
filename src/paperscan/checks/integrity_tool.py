"""Checks supplied by paper-integrity (https://github.com/mikaelhelias/paper-integrity).

paper-integrity covers ground this package has not built yet: duplicated images, edited blot
backgrounds, test statistics against p-values, reagent sequences, cell lines, leftover text.
It is AGPL-licensed, so none of its code is imported or copied here. It is started as a separate
program, by default in a container without network access, and its JSON report is read back.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image

from ..findings import Coverage, Finding, table

SOURCE = "paper-integrity"
IMAGE = "python:3.12-slim"
INPUT_SUFFIXES = {".pdf", ".xlsx", ".docx"}
CONFIDENCE = {"strong": "high", "moderate": "medium", "weak": "low"}
# tool -> (category, severity if the problem is real, what it looks for). The tool's own strength becomes the confidence.
TOOLS: dict[str, tuple[str, str, str]] = {
    "image-duplication": ("figures", "critical", "Same image content twice in the paper, also rotated, mirrored or cropped"),
    "edited-backgrounds": ("figures", "critical", "Splices and pasted or painted areas in blot and gel backgrounds"),
    "ai-images": ("figures", "critical", "Images that declare they were made with generative AI"),
    "statistics": ("statistics", "medium", "Test statistics against their p-values; impossible means and percentages"),
    "prng-data": ("raw data", "critical", "Number series matching random-number generators (second implementation)"),
    "reagents": ("field-specific", "medium", "Primer, siRNA and shRNA sequences that collide or are invalid"),
    "cell-lines": ("field-specific", "medium", "Cell lines known to be misidentified or contaminated"),
    "tortured-phrases": ("context", "medium", "Garbled synonyms left by paraphrasing software"),
    "chatbot-text": ("context", "medium", "Chatbot replies and prompts left in the text"),
    "hidden-text": ("context", "medium", "Text a reader cannot see but tools read"),
    "prompt-injection": ("context", "medium", "Instructions addressed to AI systems or reviewers"),
    "publication-notices": ("context", "critical", "Retraction or correction notices recorded in the paper's own file"),
    "provenance": ("context", "mild", "Disposable author email domains and PDF timestamp paradoxes"),
}
INNOCENT = {
    "image-duplication": ["The legend says the panels show the same sample, a zoom, a merged channel or a re-used control.",
                          "The matching regions are chart elements, schematics or labels, not data images."],
    "edited-backgrounds": ["Publisher compression or a legitimate lane rearrangement marked in the figure."],
    "statistics": ["The test was one-tailed or corrected for multiple comparisons.", "The statistic or the p-value is misprinted."],
}
VERIFY = {
    "image-duplication": "Compare the two regions in the PDF at high zoom and read both legends.",
    "edited-backgrounds": "Look at the region at high zoom with the contrast raised.",
    "statistics": "Recompute the p-value from the test statistic and its degrees of freedom.",
}


def home() -> Path:
    return Path(os.environ.get("PAPERSCAN_INTEGRITY_HOME") or Path.home() / ".local/share/paperscan/paper-integrity")


def runner() -> tuple[str | None, str]:
    """How paper-integrity can be started here: ('docker' | 'path' | None, explanation)."""
    if os.environ.get("PAPERSCAN_INTEGRITY", "").lower() in ("off", "0", "no"):
        return None, "switched off (PAPERSCAN_INTEGRITY=off or --no-integrity)"
    if shutil.which("docker") and (home() / "src/src/integrity").is_dir() and (home() / "deps").is_dir():
        return "docker", f"container without network, files read-only ({home()})"
    if shutil.which("integrity"):
        return "path", "the `integrity` program on PATH (not sandboxed)"
    return None, f"paper-integrity is not installed (expected in {home()}, see AGENTS.md)"


def _command(mode: str, data: Path, out: Path) -> list[str]:
    args = ["check", "/data" if mode == "docker" else str(data), "--offline", "--format", "json",
            "--out", "/out/integrity.jsonl" if mode == "docker" else str(out / "integrity.jsonl"), "--tools", ",".join(TOOLS)]
    if mode == "path":
        return ["integrity", *args]
    return [
        "docker", "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--user", f"{os.getuid()}:{os.getgid()}", "--memory", "6g", "--cpus", "4", "--tmpfs", "/tmp:rw,size=1g",
        "-e", "HOME=/tmp", "-e", "PYTHONPATH=/deps:/src/src", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "XDG_CACHE_HOME=/tmp/cache",
        "-v", f"{home() / 'src'}:/src:ro", "-v", f"{home() / 'deps'}:/deps:ro", "-v", f"{data.resolve()}:/data:ro", "-v", f"{out.resolve()}:/out",
        "-w", "/tmp", IMAGE, "python", "-c", "import sys; from integrity.cli import main; sys.exit(main())", *args,
    ]


def parse_reports(text: str) -> list[dict]:
    """paper-integrity writes one JSON object per file, one after the other."""
    dec, reports, i = json.JSONDecoder(), [], 0
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        obj, i = dec.raw_decode(text, i)
        reports += obj if isinstance(obj, list) else [obj]
    return reports


def _crop_pair(pdf: Path, pair: dict, dest: Path) -> bool:
    """Save the two matched regions side by side, so a reader can judge the match at a glance."""
    try:
        doc = pdfium.PdfDocument(str(pdf))
        crops = []
        for side in (pair["first"], pair["second"]):
            page = doc[int(side["page"]) - 1]
            x0, y0, x1, y1 = (float(v) for v in side["bbox"])
            scale = min(4.0, 640.0 / max(x1 - x0, 1.0))
            img = page.render(scale=scale).to_pil().convert("RGB")
            crops.append(img.crop((int(x0 * scale), int(y0 * scale), int(x1 * scale), int(y1 * scale))))
            page.close()
        doc.close()
        canvas = Image.new("RGB", (crops[0].width + crops[1].width + 24, max(c.height for c in crops)), "white")
        canvas.paste(crops[0], (0, 0))
        canvas.paste(crops[1], (crops[0].width + 24, 0))
        dest.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(dest)
        return True
    except Exception:  # an evidence picture is a convenience; the finding stands without it
        return False


def to_findings(reports: list[dict], files: dict[str, Path], run_dir: Path) -> list[Finding]:
    out: list[Finding] = []
    misread: dict[str, list[str]] = {}
    for rep in reports:
        fname = Path(rep.get("file", {}).get("path", "?")).name
        for n, f in enumerate(rep.get("findings", []), start=1):
            tool, strength = f.get("tool", "?"), f.get("strength", "weak")
            if strength not in CONFIDENCE:
                continue  # 'info' entries are notes, not findings
            category, severity, _ = TOOLS.get(tool, ("context", "medium", ""))
            if tool == "statistics" and "outside [0, 1]" in f.get("title", ""):
                misread.setdefault(fname, []).append(" ".join(str(f.get("evidence") or "").split())[:200])
                continue
            if tool == "hidden-text" and "without instructions" in f.get("title", ""):
                severity = "mild"  # usually figure lettering that lies outside the visible area
            details, loc = f.get("details") or {}, f.get("location") or {}
            pairs = details.get("pairs") or []
            where = [f"{fname}, {p.get('text', '')}" for p in pairs[:8]]
            if not where:
                spot = f"page {loc['page']}" if loc.get("page") else str(loc.get("source") or "")
                where = [f"{fname}, {spot}".rstrip(", ")]
            evidence: list[dict] = [{"type": "text", "text": str(f.get("evidence") or "")[:1200]}]
            if details.get("computed_p") is not None:
                evidence.append(table(["Test", "Value", "df", "Reported p", "Recomputed p"],
                                      [[details.get("kind"), details.get("value"), " ,".join(str(d) for d in (details.get("df1"), details.get("df2")) if d is not None),
                                        f"{details.get('operator', '=')} {details.get('reported_p')}", details.get("computed_p")]]))
            for k, pair in enumerate(pairs[:3], start=1):
                rel = Path("evidence") / f"{Path(fname).stem}-{tool}-{n}-{k}.png"
                if fname in files and files[fname].suffix.lower() == ".pdf" and _crop_pair(files[fname], pair, run_dir / rel):
                    evidence.append({"type": "image", "path": str(rel), "caption": pair.get("text", "")})
            out.append(Finding(
                key=f"integrity:{tool}:{fname}:{n}", check=f"paper-integrity.{tool}", category=category, severity=severity,
                confidence=CONFIDENCE[strength], title=f"{f.get('title', tool)} ({fname})", where=where,
                summary=str(f.get("explanation") or f.get("evidence") or "")[:700], evidence=evidence,
                innocent=INNOCENT.get(tool, []), verify=VERIFY.get(tool, ""), source=SOURCE,
                data={"tool": tool, "strength": strength, "pairs": len(pairs)},
            ))
    for fname, snippets in misread.items():
        # A p-value above 1 is a reading error far more often than a printing error: the text layer of a PDF
        # loses the exponent of "3.73 x 10^-11". One mild finding per file keeps them visible without alarm.
        out.append(Finding(
            key=f"integrity:statistics-p-range:{fname}", check="paper-integrity.statistics", category="statistics", severity="mild", confidence="low",
            title=f"{len(snippets)} p-value{'s were' if len(snippets) > 1 else ' was'} read as larger than 1 ({fname})", where=[fname],
            summary="A p-value cannot exceed 1. Most likely the paper prints these values in scientific notation (for example 3.73 x 10^-11) "
                    "and the text layer of the PDF lost the exponent, so they are reading errors rather than errors in the paper.",
            evidence=[{"type": "text", "text": "; ".join(snippets[:8]) + (f"; ... {len(snippets) - 8} more" if len(snippets) > 8 else "")}],
            innocent=["The PDF text layer dropped the multiplication sign or the minus sign of the exponent."],
            verify="Find the values in the PDF and read them as printed.", source=SOURCE, data={"tool": "statistics", "strength": "weak", "count": len(snippets)},
        ))
    return out


def to_coverage(reports: list[dict]) -> list[Coverage]:
    version = next((r.get("tool", {}).get("version") for r in reports if r.get("tool")), "?")
    rows = []
    for tool, (_, _, label) in TOOLS.items():
        runs = [r["tools"][tool] for r in reports if tool in r.get("tools", {})]
        done = [t for t in runs if t.get("status") == "ok"]
        if done:
            status, note = "ran", f"paper-integrity {version}: {len(done)} file(s), {sum(t.get('findings') or 0 for t in done)} finding(s)"
        elif runs and all(t.get("status") == "not run" for t in runs):
            status, note = "not applicable", f"paper-integrity {version}: {runs[0].get('reason', 'not applicable to these files')}"
        else:
            status, note = "could not run", f"paper-integrity {version}: {(runs[0].get('reason') or runs[0].get('status')) if runs else 'no report'}"
        rows.append(Coverage(f"paper-integrity.{tool}", f"{label} (paper-integrity)", status, note))
    return rows


def run(files: list[Path], run_dir: Path, timeout: int = 1800) -> tuple[list[Finding], list[Coverage]]:
    """Run paper-integrity on the paper's files; findings and coverage in this package's format."""
    one_row = lambda status, note: [Coverage("paper-integrity", "Images, statistics, reagents and text checks by paper-integrity", status, note)]  # noqa: E731
    mode, why = runner()
    if mode is None:
        return [], one_row("could not run", why)
    inputs = {p.name: p for p in files if p.suffix.lower() in INPUT_SUFFIXES}
    if not inputs:
        return [], one_row("not applicable", "no PDF, Word or Excel file in the folder")
    work = run_dir / "integrity"
    result, stamp = work / "out" / "integrity.jsonl", work / "out" / "inputs.json"
    signature = json.dumps([sorted((n, p.stat().st_size, p.stat().st_mtime_ns) for n, p in inputs.items()), list(TOOLS)])
    if not (result.exists() and stamp.exists() and stamp.read_text() == signature):  # otherwise the earlier report still holds
        shutil.rmtree(work, ignore_errors=True)
        (work / "input").mkdir(parents=True)
        (work / "out").mkdir()
        for name, path in inputs.items():  # only the paper's own files are handed over, never verdict files
            shutil.copy(path, work / "input" / name)
        try:
            proc = subprocess.run(_command(mode, work / "input", work / "out"), capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return [], one_row("could not run", f"{type(exc).__name__}: {str(exc)[:200]}")
        finally:
            shutil.rmtree(work / "input", ignore_errors=True)
        if proc.returncode != 0 or not result.exists():
            return [], one_row("could not run", f"paper-integrity exited with {proc.returncode}: {(proc.stderr or proc.stdout)[-300:].strip()}")
        stamp.write_text(signature)
    reports = parse_reports(result.read_text())
    return to_findings(reports, inputs, run_dir), to_coverage(reports)
