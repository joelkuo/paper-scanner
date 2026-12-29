import json

import numpy as np

from paperscan.intake.pdf import read_pdf
from paperscan.prng import generators as g
from paperscan.scan import paper_files, rerender, scan_batch, scan_paper

from .helpers import column, write_pdf, write_xlsx
from .test_prng_match import unrelated_normals


def _paper_folder(tmp_path):
    folder = tmp_path / "paper1"
    folder.mkdir()
    z = g.matlab_randn(0, 224)[205:224]
    values = np.round(1.055 + 0.01 * z, 6).tolist() + np.round(1.05 + 0.01 * unrelated_normals(39), 4).tolist()
    write_xlsx(folder / "fig6-data.xlsx", {"Figure 6": column(values, col=4, first_row=7, header="WT - 0.4%")})
    methods = ["Research article about biofilms. doi:10.5555/test.123", "Materials and methods", "Figure 1 shows the result."]
    write_pdf(folder / "article.pdf", methods, pages=6)
    (folder / "verdict_paper1.txt").write_text("the answer")
    (folder / "Recipe · Journal 2019, doi_10.5555_test.123.pdf").write_text("the answer, as a saved web page")
    (folder / "notes.docx").write_text("x")
    return folder


def test_pdf_reader_finds_text_doi_and_type(tmp_path):
    doc = read_pdf(write_pdf(tmp_path / "a.pdf", ["Report on cells. doi:10.5555/test.123", "Materials and methods", "Figure 2. Legend"], pages=5))
    assert doc.error is None and doc.n_pages == 5 and doc.doi == "10.5555/test.123" and doc.doc_type == "research article"
    assert "Materials and methods" in doc.pages[0]


def test_unreadable_pdf_reports_an_error(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf")
    assert read_pdf(p).error


def test_verdict_files_are_never_read(tmp_path):
    folder = _paper_folder(tmp_path)
    (folder / "verdicts").mkdir()
    (folder / "verdicts" / "list.xlsx").write_text("x")
    assert sorted(p.name for p in paper_files(folder)) == ["article.pdf", "fig6-data.xlsx", "notes.docx"]


def test_scan_writes_report_and_merges_reviewer_input(tmp_path, tiny_index, monkeypatch):
    monkeypatch.setenv("PAPERSCAN_CACHE", str(tiny_index.dir.parent.parent))
    folder = _paper_folder(tmp_path)
    out = tmp_path / "runs"
    summary = scan_paper(folder, out, offline=True, profile="tiny", log=lambda *_: None)
    run = out / "10.5555_test.123"
    assert summary["run_dir"] == str(run) and summary["headline"] == "HIGH CONCERN" and summary["counts"]["critical"] == 1
    report = (run / "report.md").read_text()
    assert "CRIT-1" in report and "D7:D25" in report and "round(1.055 + 0.01 z, 6)" in report
    assert "ends exactly where the column changes precision" in report  # the two raw-data signals are linked
    assert "verdict_paper1" not in report and "notes.docx" in report and "offline pass" in report
    assert "<h1>" in (run / "report.html").read_text() and (run / "text" / "article.txt").exists()
    scan = json.loads((run / "scan.json").read_text())
    assert {c["check"]: c["status"] for c in scan["coverage"]}["reviewer.reading"] == "not done yet"

    (run / "agent_review.json").write_text(json.dumps({"prng:matlab_randn:0": {"severity": "medium", "confidence": "high", "note": "The legend says these points are simulated."}}))
    (run / "agent_findings.json").write_text(json.dumps([{
        "key": "agent:n", "check": "agent.claims", "category": "claims", "severity": "mild", "confidence": "low", "source": "agent",
        "title": "Sample size differs between text and table", "where": ["page 2"], "summary": "n = 5 vs n = 6."}]))
    stored = json.loads((run / "findings.json").read_text())  # a finding from the external tool must survive a re-render
    stored.append({"key": "integrity:statistics:article.pdf:1", "check": "paper-integrity.statistics", "category": "statistics", "severity": "medium",
                   "confidence": "low", "title": "Reported p-value differs from the test statistic", "where": ["article.pdf, page 2"],
                   "summary": "t(28) = 2.10, p < 0.001", "source": "paper-integrity"})
    (run / "findings.json").write_text(json.dumps(stored))
    assert rerender(run)["headline"] == "SOME CONCERN"
    report = (run / "report.md").read_text()
    assert "MED-1" in report and "machine rated it critical/high" in report and "Sample size differs" in report
    assert "reviewer pass recorded" in report and "found by paper-integrity" in report


def test_batch_treats_loose_pdfs_and_subfolders_as_papers(tmp_path, tiny_index, monkeypatch):
    monkeypatch.setenv("PAPERSCAN_CACHE", str(tiny_index.dir.parent.parent))
    root = tmp_path / "issue"
    root.mkdir()
    _paper_folder(root)
    write_pdf(root / "essay.pdf", ["An essay without data."], pages=2)
    summary = scan_batch(root, tmp_path / "runs", offline=True, profile="tiny", log=lambda *_: None).read_text()
    lines = [ln for ln in summary.splitlines() if ln.startswith("| ") and "Item" not in ln]
    assert len(lines) == 2 and "paper1" in lines[0] and "HIGH CONCERN" in lines[0] and "essay.pdf" in lines[1] and "NOT CHECKED" in lines[1]
