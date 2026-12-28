import numpy as np

from paperscan.checks import prng_check, spreadsheet
from paperscan.intake.tables import numeric_series, read_workbook
from paperscan.prng import generators as g

from .helpers import column, write_xlsx
from .test_prng_match import unrelated_normals


def test_precision_break_finds_the_boundary():
    dec = np.array([6, 6, 6, 6, 6, 5, 6, 6, 6, 5, 6, 6, 6, 6, 5, 6, 6, 6, 6] + [4] * 30 + [5, 3] + [4] * 7)
    assert spreadsheet.precision_break(dec) == {"split": 19, "threshold": 5, "first_is_precise": True}


def test_precision_break_ignores_columns_without_a_clean_change():
    rng = np.random.default_rng(0)
    assert spreadsheet.precision_break(np.full(60, 4)) is None
    assert spreadsheet.precision_break(rng.integers(2, 7, size=80)) is None
    assert spreadsheet.precision_break(np.array([6] * 5 + [4] * 5)) is None  # too short to judge


def test_random_number_formula_is_critical_and_other_formulas_mild(tmp_path):
    cells = column([1.5, 2.5, 3.5], col=1)
    cells[(2, 3)] = "=RANDBETWEEN(10,50)"
    cells[(3, 3)] = "=NORM.INV(RAND(),5,1)"
    cells[(5, 1)] = "=AVERAGE(A2:A4)"
    wb = read_workbook(write_xlsx(tmp_path / "f.xlsx", {"S": cells}))
    findings, coverage, files = spreadsheet.run([wb], numeric_series(wb))
    by_key = {f.key: f for f in findings}
    assert by_key["formula-random:f.xlsx"].severity == "critical" and len(by_key["formula-random:f.xlsx"].where) == 2
    assert by_key["formula-any:f.xlsx"].severity == "mild" and "3 cells" in by_key["formula-any:f.xlsx"].title
    assert all(c.status == "ran" for c in coverage) and files[0]["formulas"] == 3


def test_spreadsheet_without_anomalies_raises_nothing(tmp_path):
    wb = read_workbook(write_xlsx(tmp_path / "ok.xlsx", {"S": column(np.round(unrelated_normals(40), 3).tolist())}))
    findings, _, _ = spreadsheet.run([wb], numeric_series(wb))
    assert findings == []


def test_unreadable_spreadsheet_is_reported_in_coverage(tmp_path):
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"junk")
    findings, coverage, files = spreadsheet.run([read_workbook(bad)], [])
    assert findings == [] and coverage[0].status == "could not run" and files[0]["error"]


def test_prng_finding_groups_the_same_run_in_two_files(tmp_path, tiny_index):
    z = g.matlab_randn(0, 224)[205:224]
    gen = np.round(1.055 + 0.01 * z, 6).tolist()
    rest = np.round(1.05 + 0.01 * unrelated_normals(30), 4).tolist()
    series = []
    for name, first_row in [("a.xlsx", 7), ("b.xlsx", 8)]:
        wb = read_workbook(write_xlsx(tmp_path / name, {"Figure 6": column(gen + rest, col=4, first_row=first_row, header="WT")}))
        series += numeric_series(wb)
    findings, coverage = prng_check.run(series, tiny_index, [])
    assert len(findings) == 1 and coverage[0].status == "ran"
    f = findings[0]
    assert (f.severity, f.confidence, f.key) == ("critical", "high", "prng:matlab_randn:0")
    assert f.title.startswith("38 values in 2 places") and "a.xlsx, sheet 'Figure 6', D7:D25, column 'WT'" in f.where
    assert [r["cells"] for r in f.data["runs"]] == ["D7:D25", "D8:D26"] and f.data["runs"][0]["draws"] == [205, 223]
    assert "rng default" in f.evidence[-1]["text"]


def test_prng_check_states_when_it_cannot_run(tiny_index):
    assert prng_check.run([], tiny_index, [])[1][0].status == "not applicable"
    findings, coverage = prng_check.run([object()], None, [])
    assert findings == [] and coverage[0].status == "could not run"
