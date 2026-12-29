"""Raw data: group comparisons recomputed from the paper's own data files.

A figure prints significance marks; the source data let anyone recompute them. This module finds
tables of replicate values arranged by group, runs the usual tests on them and writes a table
(stats/recomputed.md in the run folder). It raises no finding by itself, because the printed marks
sit in figure images that this program cannot read: the reviewer compares the table with the figure.
"""

from __future__ import annotations

import itertools
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

from ..findings import Coverage
from ..intake.tables import Sheet, Workbook, cell_name, numeric_series

CHECK = "rawdata.recompute"
LABEL = "Group comparisons recomputed from the raw data, to compare with the printed significance marks"
DEFAULT_THRESHOLDS = (0.05, 0.01, 0.001)
MAX_GROUPS = 10  # beyond this the pairwise table is longer than anyone reads
_TEST_WORDS = re.compile(r"ANOVA|t[ -]tests?\b|Tukey|Bonferroni|Dunnett|Mann[- ]Whitney|Wilcoxon|Kruskal|Holm|[SŠ]id[aá]k|Welch|bootstrap", re.I)
_MARK = re.compile(r"(\*{1,4})\s*p\s*<\s*(0?\.\d+)", re.I)
_GROUP_HEADER = re.compile(r"group|genotype|condition|treatment|sample|strain|cohort|dose|fig|panel", re.I)
_NOT_A_GROUP = re.compile(r"^\s*(mean|average|avg|std|s\.?d\.?|s\.?e\.?m\.?|error|n|count|median|min|max|p[- ]?values?|x|y|t|time|id|no\.?|#)\b", re.I)


@dataclass
class Group:
    label: str
    cells: str
    values: np.ndarray


@dataclass
class Panel:
    file: str
    sheet: str
    name: str  # the figure panel when the table names it, otherwise where the block sits
    layout: str  # "one row per value" or "one column per group"
    value_name: str
    groups: list[Group] = field(default_factory=list)


def stars(p: float, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS) -> str:
    return "*" * sum(p < t for t in thresholds) or "n.s."


def stated_tests(text: str) -> tuple[list[str], tuple[float, ...], bool]:
    """Sentences of the paper that name its tests, the thresholds behind its marks, and whether it states them."""
    marks = {len(m.group(1)): float(m.group(2)) for m in _MARK.finditer(text)}
    found = bool(marks) and 1 in marks
    thresholds = tuple(marks[k] for k in sorted(marks)) if found and list(marks.values()) == sorted(marks.values(), reverse=True) else DEFAULT_THRESHOLDS
    sentences, seen = [], set()
    for s in re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", text)):
        legend = re.search(r"\([A-Z](?:[–-][A-Z]| and [A-Z])?\)", s)  # panel letters: a figure legend, not the methods
        if _TEST_WORDS.search(s) and re.search(r"\b(were|was|used?|performed|tests? use|corrections?)\b", s, re.I) and 25 < len(s) < 220 and not legend:
            if s.lower() not in seen:
                seen.add(s.lower())
                sentences.append(s.strip())
    sentences.sort(key=lambda s: -len(_TEST_WORDS.findall(s)))
    return sentences[:5], thresholds, found


# ---------------------------------------------------------------- finding the groups


def _tidy_panels(wb: Workbook, sheet: Sheet) -> list[Panel]:
    """One row per value: label columns say which group and which figure panel a row belongs to."""
    rows = sorted({r for r, _ in sheet.cells})
    if len(rows) < 7:
        return []
    head, data = rows[0], rows[1:]
    headers = {c: sheet.cells[(head, c)].text for (r, c) in sheet.cells if r == head and sheet.cells[(r, c)].text}

    def item(r: int, c: int):
        cell = sheet.cells.get((r, c))
        return None if cell is None else (cell.value if cell.value is not None else cell.text)

    value_cols, label_cols = [], []
    for c in sorted(headers):
        vals = [item(r, c) for r in data]
        present = [v for v in vals if v is not None]
        if len(present) < 0.8 * len(data):
            continue
        blocks = sum(1 for i, v in enumerate(vals) if i == 0 or v != vals[i - 1])
        if all(isinstance(v, float) for v in present) and len(set(present)) >= 0.6 * len(present):
            value_cols.append(c)
        elif 2 <= blocks <= len(vals) / 2.5:
            label_cols.append(c)
    if not value_cols or not label_cols or not any(_GROUP_HEADER.search(headers[c]) for c in label_cols):
        return []  # without a column that names groups, repeated labels are more often stimulus settings than replicates
    panel_col = next((c for c in label_cols if re.search(r"fig|panel", headers[c], re.I)), None)
    name_cols = [c for c in label_cols if c != panel_col and not re.search(r"normali[sz]", headers[c], re.I)] or label_cols
    blocks: list[list[int]] = []  # consecutive rows that share every label
    for r in data:
        key = tuple(item(r, c) for c in label_cols)
        if blocks and key == tuple(item(blocks[-1][0], c) for c in label_cols):
            blocks[-1].append(r)
        else:
            blocks.append([r])
    if sum(len(b) >= 3 for b in blocks) < 0.8 * len(blocks):
        return []  # groups of one or two rows are not replicate groups
    panels: dict[tuple[str, int], Panel] = {}
    for block in blocks:
        pname = str(item(block[0], panel_col)) if panel_col else f"rows {data[0]}-{data[-1]}"
        label = " | ".join(str(item(block[0], c)).removesuffix(".0")[:42] for c in name_cols)
        for vc in value_cols:
            values = np.array([sheet.cells[(r, vc)].value for r in block if (r, vc) in sheet.cells and sheet.cells[(r, vc)].value is not None])
            if values.size >= 2:
                panel = panels.setdefault((pname, vc), Panel(wb.path.name, sheet.name, pname, "one row per value", headers[vc]))
                panel.groups.append(Group(label, f"{cell_name(block[0], vc)}:{cell_name(block[-1], vc)}", values))
    return [p for p in panels.values() if len(p.groups) >= 2]


def _wide_panels(wb: Workbook, sheet: Sheet, series) -> list[Panel]:
    """One column per group: neighbouring short columns of replicates, each under its own header."""
    cols = [s for s in series if s.sheet == sheet.name and s.orient == "column" and 3 <= len(s) <= 40 and s.header
            and not _NOT_A_GROUP.match(s.header.split(" / ")[-1])  # no summary columns, no axes
            and not (np.all(np.diff(s.values) > 0) or np.all(np.diff(s.values) < 0)) and np.ptp(s.values) > 0]  # no time axes, no constants
    cols.sort(key=lambda s: (int(s.rows[0]), int(s.cols[0])))
    panels, run = [], []
    for s in cols + [None]:
        if s is not None and run and s.rows[0] == run[-1].rows[0] and s.cols[0] == run[-1].cols[0] + 1:
            run.append(s)
            continue
        medians = [abs(float(np.median(r.values))) for r in run]
        one_scale = len(run) >= 2 and min(medians) > 0 and max(medians) / min(medians) <= 10  # groups of one measurement, not different quantities
        if one_scale and len({r.header for r in run}) == len(run):
            where = f"{run[0].ref(0, len(run[0]) - 1).split(' ')[0].split(':')[0]}:{run[-1].ref(0, len(run[-1]) - 1).split(' ')[0].split(':')[-1]}"
            panel = Panel(wb.path.name, sheet.name, where, "one column per group (a guess: check that the columns are replicate groups)", "values")
            panel.groups = [Group(r.header[:60], r.ref(0, len(r) - 1).split(" ")[0], r.values) for r in run]
            panels.append(panel)
        run = [s] if s is not None else []
    return panels


def find_panels(wb: Workbook) -> list[Panel]:
    out: list[Panel] = []
    series = numeric_series(wb, min_len=3)
    for sheet in wb.sheets:
        if sheet.state == "visible":
            out += _tidy_panels(wb, sheet) or _wide_panels(wb, sheet, series)
    return out


# ---------------------------------------------------------------- the tests


def analyse(panel: Panel, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS) -> dict:
    xs = [g.values for g in panel.groups]
    res = {"file": panel.file, "sheet": panel.sheet, "panel": panel.name, "layout": panel.layout, "values": panel.value_name, "anova": None, "pairs": [],
           "groups": [{"id": i + 1, "label": g.label, "cells": g.cells, "n": int(g.values.size), "mean": float(g.values.mean()),
                       "sd": float(g.values.std(ddof=1))} for i, g in enumerate(panel.groups)]}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        tukey = None
        if len(xs) >= 3:
            f, p = stats.f_oneway(*xs)
            res["anova"] = {"F": float(f), "p": float(p), "df": [len(xs) - 1, int(sum(x.size for x in xs) - len(xs))]}
            if len(xs) <= MAX_GROUPS:
                tukey = stats.tukey_hsd(*xs).pvalue
        if len(xs) <= MAX_GROUPS:
            for i, j in itertools.combinations(range(len(xs)), 2):
                pair = {"a": i + 1, "b": j + 1, "t_test": float(stats.ttest_ind(xs[i], xs[j]).pvalue),
                        "welch": float(stats.ttest_ind(xs[i], xs[j], equal_var=False).pvalue),
                        "mann_whitney": float(stats.mannwhitneyu(xs[i], xs[j], alternative="two-sided").pvalue)}
                if tukey is not None:
                    pair["tukey"] = float(tukey[i, j])
                pair["marks"] = {k: stars(v, thresholds) for k, v in pair.items() if k not in ("a", "b") and v == v}
                res["pairs"].append(pair)
    return res


def _drop_repeats(results: list[dict]) -> list[dict]:
    """Raw and normalised columns of one panel give the same tests when the normalisation is one factor: list them once."""
    kept: list[dict] = []
    for r in results:
        twin = next((k for k in kept if (k["file"], k["sheet"], k["panel"]) == (r["file"], r["sheet"], r["panel"]) and len(k["pairs"]) == len(r["pairs"])
                     and all(np.isclose(a["t_test"], b["t_test"], rtol=1e-6, atol=0) for a, b in zip(k["pairs"], r["pairs"], strict=True))), None)
        if twin is None:
            kept.append(r)
        else:
            twin["values"] += f" (the column '{r['values']}' gives the same tests)"
    return kept


def _p(v: float | None) -> str:
    return "-" if v is None or v != v else (f"{v:.2g}" if v >= 0.0001 else f"{v:.1e}")


def render(results: list[dict], sentences: list[str], thresholds: tuple[float, ...], stated: bool) -> str:
    marks = ", ".join(f"{'*' * (k + 1)} p < {t:g}" for k, t in enumerate(thresholds))
    out = ["# Group comparisons recomputed from the raw data", "",
           "For each table of replicate values by group, the usual tests are recomputed here. Compare the marks with those printed in the figure, "
           "using the test the paper states. A printed mark stronger than the recomputed one is a finding.", "",
           f"**Marks:** {marks} ({'as stated in the paper' if stated else 'usual thresholds; the paper text does not state its own'}).", ""]
    if sentences:
        out += ["**What the paper says about its tests:**", ""] + [f"- {s}" for s in sentences] + [""]
    for r in results:
        out += [f"## {r['file']} · {r['sheet']} · {r['panel']} · {r['values']}", "", f"*Layout: {r['layout']}.*"
                + (f" One-way ANOVA: F({r['anova']['df'][0]}, {r['anova']['df'][1]}) = {r['anova']['F']:.2f}, p = {_p(r['anova']['p'])}." if r["anova"] else ""), "",
                "| # | Group | Cells | n | Mean | SD |", "|---|---|---|---|---|---|"]
        out += [f"| {g['id']} | {g['label'].replace('|', '/')} | {g['cells']} | {g['n']} | {g['mean']:.4g} | {g['sd']:.3g} |" for g in r["groups"]]
        if r["pairs"]:
            out += ["", "| Pair | Tukey p | marks | t test p | marks | Welch p | Mann-Whitney p |", "|---|---|---|---|---|---|---|"]
            out += [f"| {q['a']} vs {q['b']} | {_p(q.get('tukey'))} | {q['marks'].get('tukey', '-')} | {_p(q['t_test'])} | {q['marks'].get('t_test', '-')} | "
                    f"{_p(q['welch'])} | {_p(q['mann_whitney'])} |" for q in r["pairs"]]
        else:
            out += ["", f"*More than {MAX_GROUPS} groups: pairwise tests not listed.*"]
        out.append("")
    return "\n".join(out)


def run(workbooks: list[Workbook], paper_text: str, run_dir: Path) -> list[Coverage]:
    readable = [wb for wb in workbooks if not wb.error]
    if not readable:
        return [Coverage(CHECK, LABEL, "not applicable", "no readable spreadsheet in the folder")]
    panels = [p for wb in readable for p in find_panels(wb)]
    if not panels:
        return [Coverage(CHECK, LABEL, "not applicable", "no table of replicate values by group recognised in the spreadsheets")]
    sentences, thresholds, stated = stated_tests(paper_text)
    results = _drop_repeats([analyse(p, thresholds) for p in panels])
    (run_dir / "stats").mkdir(parents=True, exist_ok=True)
    (run_dir / "stats" / "recomputed.md").write_text(render(results, sentences, thresholds, stated))
    (run_dir / "stats" / "recomputed.json").write_text(json.dumps({"thresholds": thresholds, "stated_tests": sentences, "panels": results}, indent=1))
    pairs = sum(len(r["pairs"]) for r in results)
    files = sorted({r["file"] for r in results})
    return [Coverage(CHECK, LABEL, "ran", f"{len(results)} tables of groups, {pairs} comparisons, from {', '.join(files)}: see stats/recomputed.md. "
                     "The printed marks are in the figures, which this program cannot read; the reviewer compares them")]
