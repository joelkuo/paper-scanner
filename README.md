# paper-scanner

A pre-check for research papers: before investing time in a paper, scan it for anything that
looks wrong and get a report ranked by severity and confidence.

The scanner has two layers:

- `paperscan`, a Python program that measures: it reads the PDF and the data files of a paper,
  runs the checks and writes the findings with their evidence;
- `/scan-paper`, an agent skill (Devin) that runs the program, reads the paper, judges what the
  measurements mean and completes the report.

## Quick start

```
uv sync
uv run paperscan index build        # once: random-number stream index, 1.3 GB in ~/.cache/paperscan
uv run paperscan scan path/to/paper-folder
```

A paper folder holds the PDF plus any supplementary or raw-data files (xlsx, csv);
`uv run paperscan fetch path/to/paper-folder` downloads them for Elsevier / Cell Press and open-access papers. The report is
written to `runs/<paper-id>/report.html` (and `report.md`). In Devin, `/scan-paper path/to/paper-folder`
does the same and adds the reading pass.

## What is checked today

| Check | Status |
|---|---|
| Raw data that reproduces a seeded random-number generator (NumPy, MATLAB, R, Python) | built |
| Random-number formulas, other formulas, hidden sheets and precision changes in spreadsheets | built |
| Group comparisons recomputed from raw data (ANOVA with Tukey, t tests), for comparison with the printed significance marks | built; the comparison with the figure is done by the reviewing agent |
| Retraction, correction or expression of concern on record; PubPeer thread | built |
| Duplicated images, edited blot backgrounds, test statistics against p-values, reagent sequences, cell lines, leftover text | through [paper-integrity](https://github.com/mikaelhelias/paper-integrity), run as a separate program |
| Claims against tables, figures and legends | by the reviewing agent |
| Digit patterns, repeated numbers, impossible means | planned |
| References; biology and pharmacy checks | planned |

Every report ends with a coverage table that says which checks ran on that paper and which did not.
Findings are anomalies with evidence and innocent explanations to rule out. They are not verdicts.

See `AGENTS.md` for commands, layout and repository rules.
