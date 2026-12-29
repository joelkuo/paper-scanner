"""Raw data: numbers that reproduce the output of a seeded random-number generator."""

from __future__ import annotations

from collections import defaultdict

from ..findings import Coverage, Finding, code, table
from ..intake.tables import Series
from ..prng.generators import FAMILIES
from ..prng.index import StreamIndex
from ..prng.match import Match, find_matches

INNOCENT = [
    "The paper or its supplement says these values are simulated, synthetic or an illustration.",
    "The values are jitter that plotting software added to spread points, not measurements.",
    "They are imputed values (common for missing intensities in proteomics) and the methods say so.",
    "They are placeholders or plotting positions (for example for samples with no detected signal) that were left in the file.",
]


def _where(m: Match) -> str:
    head = f", column '{m.series.header}'" if m.series.header else ""
    return f"{m.series.file}, sheet '{m.series.sheet}', {m.cell_range}{head}"


def _fmt(v: float, dec: int) -> str:
    return f"{v:.{min(dec, 12)}f}" if dec < 13 else repr(v)


def _value_rows(m: Match, limit: int = 60) -> list[list]:
    """Stored values as stored; generator values with two more decimals, so the rounding can be checked by eye."""
    return [[r["cell"], _fmt(r["stored"], r["decimals"]), _fmt(r["generated"], min(r["decimals"] + 2, 12)), r["draw"]] for r in m.rows[:limit]]


def run(series: list[Series], index: StreamIndex | None, unreadable: list[str]) -> tuple[list[Finding], list[Coverage]]:
    label = "Numbers that reproduce a seeded random-number generator (NumPy, MATLAB, R, Python)"
    if index is None:
        return [], [Coverage("prng.seed_match", label, "could not run", "stream index not built (run: paperscan index build)")]
    if not series:
        note = "no spreadsheet with runs of numbers in the folder" + (f"; unreadable: {', '.join(unreadable)}" if unreadable else "")
        return [], [Coverage("prng.seed_match", label, "not applicable", note)]
    matches, stats = find_matches(series, index)
    groups: dict[tuple[str, int], list[Match]] = defaultdict(list)
    for m in matches:
        groups[(m.family, m.seed)].append(m)
    findings = []
    for (family, seed), runs in groups.items():
        runs.sort(key=lambda m: (m.offset, m.series.file))
        n_values = sum(m.n_match for m in runs)
        n_exact = sum(m.n_exact for m in runs)
        best = min(runs, key=lambda m: m.log10_p)
        generator = FAMILIES[family].describe(seed)
        same = len({(m.offset, m.n_span, m.formula()) for m in runs}) < len(runs)
        strong = any(m.n_match >= 8 and m.log10_p <= -12 for m in runs)
        title = (
            f"{n_values} values in {len(runs)} place{'s' if len(runs) > 1 else ''} equal the output of a random-number generator "
            f"({generator.split(',')[0].split('(')[0].strip()})"
        )
        parts = [
            f"{n_values} stored values are reproduced by {generator}.",
            f"{n_exact} of them agree with the generator to every stored decimal.",
            f"For numbers that were measured, a match this good would arise by chance about once in 10^{-best.log10_p:.0f} attempts.",
        ]
        if same:
            parts.append("Some of these places hold the same values (the same run of draws).")
        misses = sum(len(m.misses) for m in runs)
        if misses:
            parts.append(f"{misses} values inside the runs differ from the generator (possibly overwritten afterwards).")
        n_joint = sum(1 for m in runs if m.joint)
        if n_joint:
            parts.append(f"{n_joint} of the runs are too short to be convincing alone; they are listed because they follow the same generator stream as the others.")
        if any(m.hidden_step for m in runs):
            parts.append("Some values store many decimals but are whole multiples of a coarser step, as if rounded before a unit conversion; they were compared at that step.")
        if any(m.drift for m in runs):
            parts.append("In some runs the constant drifts slowly along the column, as when generated noise is added to a trend.")
        fractions = sorted({abs(m.spread_fraction) for m in runs if m.spread_fraction is not None})
        if fractions:
            parts.append(f"The spread is a round fraction of the centre ({', '.join(f'{c:.0%}' for c in fractions)}), as when a script sets the standard deviation as a percentage of the mean.")
        if any(m.sig_figs for m in runs):
            parts.append("The stored values are the generator values rounded to a fixed number of significant figures.")
        evidence = [
            table(
                ["Location", "Formula", "Draws (from 0)", "Reproduced"],
                [[_where(m), m.formula(), f"{m.draws[0]}-{m.draws[1]}", f"{m.n_match} of {m.n_span}"] for m in runs[:40]],
                "Runs found" + (f" (first 40 of {len(runs)})" if len(runs) > 40 else ""),
            ),
        ]
        shown = sorted(sorted(runs, key=lambda m: m.log10_p)[:3], key=lambda m: (m.series.file, m.offset))
        for m in shown:
            evidence += [
                table(["Cell", "Stored value", "Generator value", "Draw"], _value_rows(m),
                      f"Value by value: {_where(m)}" + (f" (first 60 of {len(m.rows)})" if len(m.rows) > 60 else "")),
                code(m.code(), "Regenerates the values above"),
            ]
        if len(runs) > len(shown):
            evidence.append({"type": "text", "text": f"Value tables are shown for the {len(shown)} strongest of {len(runs)} runs."})
        findings.append(
            Finding(
                key=f"prng:{family}:{seed}",
                check="prng.seed_match",
                category="raw data",
                severity="critical" if strong else "medium",
                confidence="high" if n_exact == n_values else "medium",
                title=title,
                where=[_where(m) for m in runs],
                summary=" ".join(parts),
                evidence=evidence,
                innocent=INNOCENT,
                verify="Run the code below in the named software and compare with the cells listed. "
                "Then read the figure legend and methods for these cells: do they say the values are simulated, jittered or imputed?",
                data={
                    "generator": generator, "family": family, "seed": seed,
                    "runs": [
                        {"file": m.series.file, "sheet": m.series.sheet, "cells": m.cell_range, "header": m.series.header,
                         "formula": m.formula(), "draws": list(m.draws), "matched": m.n_match, "span": m.n_span,
                         "exact": m.n_exact, "log10_chance": round(m.log10_p, 1), "transform": m.transform,
                         "accepted_jointly": m.joint, "hidden_step": m.hidden_step, "sig_figs": m.sig_figs}
                        for m in runs
                    ],
                },
            )
        )
    coarse = stats["windows"] - stats["windows_tested"]
    note = (
        f"{stats['series']} runs of numbers, {stats['windows_tested']:,} five-value windows tested against "
        f"{index.total_positions / 1e6:.0f} million generator draws ({index.profile} index)"
    )
    if coarse:
        note += f"; {coarse:,} windows were too coarsely rounded to test"
    if unreadable:
        note += f"; could not read: {', '.join(unreadable)}"
    return findings, [Coverage("prng.seed_match", label, "ran", note)]
