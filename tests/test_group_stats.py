"""Recomputing group comparisons from raw data: planted group tables and tables that must be left alone."""

import json

import numpy as np
from scipy import stats

from paperscan.checks import group_stats
from paperscan.intake.tables import read_workbook

from .helpers import write_xlsx
from .test_prng_match import unrelated_normals


def _tidy_cells():
    """A small copy of a 'raw data' table: one row per value, with the figure panel and the group in label columns."""
    cells = {(1, 1): "Figure", (1, 2): "Group #", (1, 3): "Condition", (1, 4): "Raw value", (1, 5): "Normalized value"}
    groups = [("4B", 1, "naive", 100, 7), ("4B", 2, "2.5 h", 80, 8), ("4B", 3, "satiated", 30, 9), ("4D", 4, "no stim", 90, 8), ("4D", 5, "stim", 135, 8)]
    data, r = {}, 2
    for fig, gid, cond, mean, n in groups:
        x = np.round(mean * (1 + 0.25 * unrelated_normals(n, f"g{gid}")), 2)
        data[gid] = x
        for v in x:
            cells.update({(r, 1): fig, (r, 2): gid, (r, 3): cond, (r, 4): float(v), (r, 5): float(v) / 100})
            r += 1
    return cells, data


def test_tidy_table_is_split_into_panels_and_tested(tmp_path):
    cells, data = _tidy_cells()
    wb = read_workbook(write_xlsx(tmp_path / "table-s4.xlsx", {"Sheet1": cells}))
    text = "All One-way ANOVA tests use post hoc Tukey corrections. *p < 0.05, **p < 0.01, ***p < 0.001 for all figures."
    cov = group_stats.run([wb], text, tmp_path)
    assert cov[0].status == "ran" and "2 tables of groups, 4 comparisons" in cov[0].note
    out = json.loads((tmp_path / "stats" / "recomputed.json").read_text())
    assert out["thresholds"] == [0.05, 0.01, 0.001] and out["stated_tests"] == ["All One-way ANOVA tests use post hoc Tukey corrections."]
    b, d = out["panels"]
    assert (b["panel"], [g["n"] for g in b["groups"]], [g["cells"] for g in b["groups"]]) == ("4B", [7, 8, 9], ["D2:D8", "D9:D16", "D17:D25"])
    assert b["groups"][1]["label"] == "2 | 2.5 h" and "'Normalized value' gives the same tests" in b["values"]  # raw and normalised listed once
    tukey = stats.tukey_hsd(data[1], data[2], data[3]).pvalue
    assert np.isclose(b["pairs"][0]["tukey"], tukey[0, 1]) and np.isclose(b["pairs"][2]["tukey"], tukey[1, 2])
    assert np.isclose(b["anova"]["p"], stats.f_oneway(data[1], data[2], data[3]).pvalue) and b["anova"]["df"] == [2, 21]
    assert d["panel"] == "4D" and d["anova"] is None and "tukey" not in d["pairs"][0]  # two groups: t tests only
    assert np.isclose(d["pairs"][0]["t_test"], stats.ttest_ind(data[4], data[5]).pvalue) and d["pairs"][0]["marks"]["t_test"] in ("*", "**", "***")
    table = (tmp_path / "stats" / "recomputed.md").read_text()
    assert "## table-s4.xlsx · Sheet1 · 4B · Raw value" in table and "| 1 vs 2 |" in table and "as stated in the paper" in table


def test_columns_side_by_side_are_offered_as_a_guess(tmp_path):
    cells = {(3, 2): "WT", (3, 3): "KO", (3, 4): "Rescue", (3, 5): "mean", (3, 7): "time (h)", (3, 8): "signal"}
    for k in range(6):
        cells.update({(4 + k, 2): float(np.round(10 + unrelated_normals(6, "wt")[k], 2)), (4 + k, 3): float(np.round(14 + unrelated_normals(6, "ko")[k], 2)),
                      (4 + k, 4): float(np.round(11 + unrelated_normals(6, "re")[k], 2)), (4 + k, 5): float(np.round(12 + unrelated_normals(6, "m")[k], 2)),
                      (4 + k, 7): float(k), (4 + k, 8): float(np.round(5 + unrelated_normals(6, "s")[k], 2))})
    panels = group_stats.find_panels(read_workbook(write_xlsx(tmp_path / "source-data.xlsx", {"Fig 2": cells})))
    assert len(panels) == 1 and [g.label for g in panels[0].groups] == ["WT", "KO", "Rescue"]  # not the summary column, the time axis or the lone signal
    assert panels[0].name == "B4:D9" and "a guess" in panels[0].layout
    res = group_stats.analyse(panels[0])
    assert len(res["pairs"]) == 3 and res["pairs"][0]["marks"]["tukey"] != "n.s."


def test_tables_that_are_not_group_tables_are_left_alone(tmp_path):
    stimuli = {(1, 1): "pulse duration", (1, 2): "carrier", (1, 3): "response"}  # stimulus settings repeat, but name no groups
    for k in range(30):
        stimuli.update({(2 + k, 1): float(4 * (1 + k // 2)), (2 + k, 2): 112.0, (2 + k, 3): float(np.round(unrelated_normals(30, "r")[k], 3))})
    different = {(1, 1): "weight (g)", (1, 2): "length (mm)"}  # two quantities on different scales, not two groups
    for k in range(8):
        different.update({(2 + k, 1): float(np.round(0.5 + 0.05 * unrelated_normals(8, "w")[k], 3)), (2 + k, 2): float(np.round(40 + 3 * unrelated_normals(8, "l")[k], 1))})
    wb = read_workbook(write_xlsx(tmp_path / "other.xlsx", {"stimuli": stimuli, "morphology": different}))
    assert group_stats.find_panels(wb) == []
    cov = group_stats.run([wb], "", tmp_path)
    assert cov[0].status == "not applicable" and not (tmp_path / "stats").exists()
    assert group_stats.run([], "", tmp_path)[0].note == "no readable spreadsheet in the folder"


def test_marks_and_stated_tests_are_read_from_the_paper():
    assert [group_stats.stars(p) for p in (0.2, 0.049, 0.014, 0.0017, 0.0004)] == ["n.s.", "*", "*", "**", "***"]
    sentences, thresholds, stated = group_stats.stated_tests("Data are mean ± SEM. (A) Cells (one-way ANOVA, n = 5) were counted. Groups were compared using two-tailed Student's t test. *p < 0.05; **p < 0.005.")
    assert thresholds == (0.05, 0.005) and stated and sentences == ["Groups were compared using two-tailed Student's t test."]  # the legend sentence is not a methods statement
    assert group_stats.stated_tests("No statistics here.") == ([], (0.05, 0.01, 0.001), False)
