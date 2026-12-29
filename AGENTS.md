# paper-scanner

Pre-check scanner for research papers. A Python package (`src/paperscan`) measures; an agent skill
(`.devin/skills/scan-paper`) reads the paper, judges the measurements and completes the report.

## Commands

Run everything from the repository root with `uv` (Python 3.12, dependencies in `pyproject.toml`).

| Task | Command |
|---|---|
| Install / update the environment | `uv sync` |
| Tests | `uv run pytest` |
| Lint | `uv run ruff check src tests bench` |
| Build the random-number stream index (once; under a minute, 1.3 GB in `~/.cache/paperscan`) | `uv run paperscan index build` |
| Fetch a paper's supplementary files next to its PDF | `uv run paperscan fetch papers/<folder>` (Elsevier / Cell Press, open-access PMC) |
| Scan one paper folder or PDF | `uv run paperscan scan Test/Test1` (add `--offline` for no lookups, `--no-integrity` to skip paper-integrity) |
| Scan every paper in a folder | `uv run paperscan batch "Test/Test2/Cell Press_20261228"` |
| Rebuild a report after adding agent findings | `uv run paperscan report runs/<paper-id>` |
| Recall benchmark on public cases | `uv run python bench/blacklight.py --n 45` (the sample the matcher was tuned on); add `--holdout` for the untouched rest |

Add dependencies with `uv add <name>`; `[tool.uv] exclude-newer` in `pyproject.toml` blocks very recent releases.

## Layout

- `src/paperscan/intake/`: reading PDFs and spreadsheets (stored text of every number is kept).
- `src/paperscan/prng/`: random-number streams of NumPy, MATLAB, R and Python, the stream index and the matcher.
- `src/paperscan/checks/`: one module per check family; each returns findings and coverage entries.
  `integrity_tool.py` runs paper-integrity as a separate program and converts its report.
  `group_stats.py` recomputes group comparisons from raw data into `runs/<id>/stats/recomputed.md`; it raises no finding,
  because the printed marks are in figure images: the reviewing agent compares them (step 4 of the skill).
- `src/paperscan/findings.py`, `report.py`, `scan.py`, `cli.py`: finding format, report, orchestration, CLI.
- `tests/`: every check has a planted-flaw test and a clean twin that must stay quiet.
- `bench/`: recall benchmarks on public known cases; downloads go to `bench/data/` (ignored by git).

## Rules for this repository

- The GitHub repository is public. Never commit papers, supplements, verdicts or scan reports:
  `Test/`, `papers/`, `verdict*`, `runs/` and `bench/data/` are in `.gitignore`. Keep it that way.
- Files or folders named `verdict*` hold known answers for test papers. Scans skip them and an agent
  doing a scan must not read them. Test2 verdicts stay sealed until the first blind run is scored.
- Write a failing planted-flaw test before adding a check, and a clean twin that must raise nothing.
- Report anomalies with evidence and innocent explanations. No accusations.
- Prefer libraries with permissive licences (no AGPL/GPL imports); the repository is public.
- The Tavily key is read from `TAVILY_API_KEY` or `~/.config/tavily/key`. Never print or commit it.
- Network notes: some corporate web filters block tavily.com, its docs and its hosted MCP endpoint while
  `api.tavily.com` still works, so Tavily is called through its API. Most publisher sites refuse scripted
  downloads; Europe PMC, the PMC open-data bucket (lists and serves all files of an open-access paper),
  Crossref and OpenAlex work.
- Where supplementary files can be fetched by script:
  - open-access papers: list `https://pmc-oa-opendata.s3.amazonaws.com/?list-type=2&prefix=PMC<id>.1/` (all files);
  - Elsevier / Cell Press: `https://ars.els-cdn.com/content/image/1-s2.0-<PII>-mmc<N>.<ext>`, with the PII from
    Crossref `alternative-id` (try N = 1..8 and pdf/xlsx/zip);
  - author manuscripts in PMC: text and XML only; the PMC site itself answers scripts with a browser check.
- A blind test stays blind only if the scan runs with `--offline` (no retraction or PubPeer lookups) and nobody
  searches the benchmark lists in `bench/data/` for the paper.
- `paper-integrity` (AGPL, https://github.com/mikaelhelias/paper-integrity) supplies the image, statistics, reagent and
  text checks until our own exist. Every scan runs it as a separate program in a container (no network, read-only
  mounts, non-root) and reads its JSON report. Do not import or copy its code into this repository: the repository
  is public, and that would put the whole scanner under the AGPL.
  - Install: unpack the repository into `~/.local/share/paperscan/paper-integrity/src`, then
    `uv pip install --target ~/.local/share/paperscan/paper-integrity/deps --python 3.12 pymupdf numpy opencv-python-headless`;
    the container image is `python:3.12-slim`. `PAPERSCAN_INTEGRITY_HOME` moves the folder, `PAPERSCAN_INTEGRITY=off` disables it.
  - Its weak image matches are often the same sample at two time points or zoom levels: look at the picture in
    `runs/<id>/evidence/` before judging.
- Files or folders named `verdict*` or `Recipe*` (saved Blacklight pages) are answer keys; scans skip both.
