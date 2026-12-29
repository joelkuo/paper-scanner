"""The paper-integrity adapter, tested on output recorded from the tool (no container is started)."""

import json

from paperscan.checks import integrity_tool
from paperscan.findings import Coverage, Finding
from paperscan.intake import fetch
from paperscan.report import overall

RECORDED = [
    {"tool": {"name": "integrity", "version": "0.2.0"}, "file": {"path": "/data/article.pdf", "format": "pdf"},
     "tools": {"image-duplication": {"version": "7", "status": "ok", "findings": 1}, "statistics": {"version": "1", "status": "ok", "findings": 1},
               "edited-backgrounds": {"version": "2", "status": "ok", "findings": 0}},
     "findings": [
         {"tool": "image-duplication", "strength": "moderate", "title": "Image content appears more than once, rotated or mirrored (1 pair)",
          "evidence": "page 1, figure and page 3, figure: similarity 1.00, rotated 270°", "location": {"page": 1, "bbox": [78.9, 95.8, 518.4, 515.1]},
          "explanation": "Panels with the same image content, in whole or in part.",
          "details": {"pairs": [{"first": {"page": 1, "bbox": [78.9, 95.8, 518.4, 515.1]}, "second": {"page": 3, "bbox": [70.0, 90.0, 500.0, 500.0]},
                                 "text": "page 1, figure and page 3, figure: similarity 1.00, rotated 270°"}]}},
         {"tool": "statistics", "strength": "strong", "title": "Statistical inconsistency: reported significant, computed p >= 0.10",
          "evidence": "r(48) = 0.21, p = 0.003", "location": {"source": "line 1"}, "explanation": "",
          "details": {"kind": "r", "value": 0.21, "df1": 48.0, "df2": None, "operator": "=", "reported_p": 0.003, "computed_p": 0.14351}},
         {"tool": "ai-disclosure", "strength": "info", "title": "No AI-use disclosure found", "evidence": "", "location": {}, "details": {}},
         {"tool": "statistics", "strength": "strong", "title": "Statistical inconsistency: impossible statistic (reported p = 3.73 is outside [0, 1])",
          "evidence": "paired t test, t(20) = 12.905, p = 3.73 3 1011", "location": {"page": 4}, "details": {}},
         {"tool": "statistics", "strength": "strong", "title": "Statistical inconsistency: impossible statistic (reported p = 5.27 is outside [0, 1])",
          "evidence": "t(40)=-5.9658, p=5.27x10-7", "location": {"page": 5}, "details": {}},
         {"tool": "hidden-text", "strength": "weak", "title": "Hidden text without instructions (3 passages)", "evidence": "cg gcc IG LSD", "location": {"page": 2}, "details": {}},
     ]},
    {"tool": {"name": "integrity", "version": "0.2.0"}, "file": {"path": "/data/table.xlsx", "format": "spreadsheet"},
     "tools": {"image-duplication": {"status": "not run", "reason": "not applicable to spreadsheet input"}, "statistics": {"status": "ok", "findings": 0}},
     "findings": []},
]


def test_recorded_report_becomes_findings_and_coverage(tmp_path):
    reports = integrity_tool.parse_reports(json.dumps(RECORDED[0], indent=1) + "\n" + json.dumps(RECORDED[1]))
    assert len(reports) == 2
    findings = integrity_tool.to_findings(reports, {}, tmp_path)
    assert [(f.check, f.severity, f.confidence, f.source) for f in findings] == [
        ("paper-integrity.image-duplication", "critical", "medium", "paper-integrity"),
        ("paper-integrity.statistics", "medium", "high", "paper-integrity"),  # the 'info' note is not a finding
        ("paper-integrity.hidden-text", "mild", "low", "paper-integrity"),  # lettering outside the visible area, as a rule
        ("paper-integrity.statistics", "mild", "low", "paper-integrity")]  # exponents lost by the PDF text layer: one entry per file
    assert findings[-1].title == "2 p-values were read as larger than 1 (article.pdf)" and "3.73 3 1011" in findings[-1].evidence[0]["text"]
    assert findings[0].where == ["article.pdf, page 1, figure and page 3, figure: similarity 1.00, rotated 270°"] and findings[0].category == "figures"
    assert findings[1].where == ["article.pdf, line 1"] and findings[1].evidence[1]["rows"][0][-1] == 0.14351
    cov = {c.check: c for c in integrity_tool.to_coverage(reports)}
    assert cov["paper-integrity.image-duplication"].status == "ran" and "1 file(s), 1 finding(s)" in cov["paper-integrity.image-duplication"].note
    assert cov["paper-integrity.statistics"].note.endswith("2 file(s), 1 finding(s)")
    assert cov["paper-integrity.reagents"].status == "could not run" and cov["paper-integrity.edited-backgrounds"].status == "ran"


def test_adapter_says_so_when_the_tool_cannot_run(tmp_path, monkeypatch):
    findings, cov = integrity_tool.run([tmp_path / "a.pdf"], tmp_path)  # switched off for all tests
    assert findings == [] and cov[0].status == "could not run" and "switched off" in cov[0].note
    monkeypatch.setenv("PAPERSCAN_INTEGRITY", "on")
    monkeypatch.setenv("PAPERSCAN_INTEGRITY_HOME", str(tmp_path / "nowhere"))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert integrity_tool.runner()[0] is None and "not installed" in integrity_tool.runner()[1]


def test_low_confidence_findings_count_one_level_lower_in_the_headline():
    def finding(severity, confidence):
        return Finding(key=f"k:{severity}:{confidence}", check="c", category="figures", severity=severity, confidence=confidence, title=f"{severity}/{confidence}", where=["x"], summary="s")
    cov = [Coverage("c", "label", "ran")]
    assert overall([finding("critical", "low")], cov)[0] == "SOME CONCERN" and "one level lower" in overall([finding("critical", "low")], cov)[1]
    assert overall([finding("critical", "low"), finding("critical", "medium")], cov)[0] == "HIGH CONCERN"
    assert overall([finding("medium", "low")], cov)[0] == "LOW CONCERN" and overall([finding("mild", "low")], cov)[0] == "LOW CONCERN"
    assert overall([finding("medium", "high")], cov)[0] == "SOME CONCERN" and overall([], cov)[0] == "NO FLAGS RAISED"


def test_elsevier_files_are_walked_until_two_numbers_are_missing(tmp_path, monkeypatch):
    at_publisher = {"mmc1.pdf": 1000, "mmc2.mp4": 5_000_000, "mmc4.xlsx": 2000, "mmc7.xlsx": 10}  # mmc7 lies behind two gaps
    monkeypatch.setattr(fetch, "_size_if_exists", lambda url: at_publisher.get(url.rsplit("-", 1)[-1]))
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)

    class Body:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"data"
    monkeypatch.setattr(fetch, "_open", lambda url, *a, **k: Body())
    files = fetch.fetch_elsevier("S0000000000000000", tmp_path)
    assert [(f["name"], f["saved"]) for f in files] == [("mmc1.pdf", True), ("mmc2.mp4", False), ("mmc4.xlsx", True)]
    assert files[1]["note"] == "video, not downloaded" and sorted(p.name for p in tmp_path.iterdir()) == ["mmc1.pdf", "mmc4.xlsx"]
