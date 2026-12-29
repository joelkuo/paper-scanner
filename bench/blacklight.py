"""Recall of the seed-matching check on public known cases.

Blacklight (https://blacklight.science/posts/papers-report-rng-data/, 10 Dec 2026) lists 500
papers whose deposited data reproduce a seeded random-number generator, with a recipe for each.
This script downloads the deposited files of a sample of those papers from the PubMed Central
open-data bucket, runs the check on them and reports how many cases it finds.

    uv run python bench/blacklight.py --n 40

Downloads are cached in bench/data/blacklight (not committed).
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from paperscan.intake.tables import SPREADSHEET_SUFFIXES, numeric_series, read_workbook
from paperscan.prng.index import StreamIndex
from paperscan.prng.match import find_matches

POST = "https://blacklight.science/posts/papers-report-rng-data/"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
DATA = Path(__file__).parent / "data" / "blacklight"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) paperscan-benchmark"}


def fetch(url: str, dest: Path, max_bytes: int | None = None) -> Path | None:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
            size = int(r.headers.get("Content-Length") or 0)
            if max_bytes and size > max_bytes:
                return None
            dest.write_bytes(r.read())
    except Exception as exc:
        print(f"   download failed: {url} ({type(exc).__name__})")
        return None
    time.sleep(0.3)
    return dest


def load_cases() -> tuple[list[dict], dict[str, str]]:
    page = fetch(POST, DATA / "post.html")
    s = page.read_text(encoding="utf-8", errors="replace")
    papers = json.loads(re.search(r"const DATA\s*=\s*(\{.*?\})\s*;\s*(?:const|let|var|function)", s, re.S).group(1))["papers"]
    recipes = json.loads(re.search(r"RECIPE_REPORTS\s*=\s*(\{.*?\})\s*;", s, re.S).group(1))
    return papers, recipes


def recipe_text(rid: str) -> str:
    page = fetch(f"{POST}recipes/{rid}/", DATA / "recipes" / f"{rid}.html")
    if page is None:
        return ""
    t = re.sub(r"(?is)<(script|style|svg)[^>]*>.*?</\1>", " ", page.read_text(encoding="utf-8", errors="replace"))
    t = re.sub(r"(?i)<(br|/p|/div|/h\d|/li|/tr|/pre|/dd|/dt)[^>]*>", "\n", t)
    return re.sub(r"[ \t]+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))


def expected_families(text: str) -> set[str]:
    g = (re.search(r"\n\s*Generator\s+(.+?)\n", text) or [None, ""])[1].lower()
    out = set()
    normal = "normal" in g or "randn" in g or "rnorm" in g or "gauss" in g
    uniform = "uniform" in g or "rand()" in g or "runif" in g or "random()" in g or "random_sample" in g
    if "matlab" in g:
        out |= ({"matlab_randn"} if normal else set()) | ({"mt_uniform"} if uniform else set())
    if "default_rng" in g or "pcg" in g:
        out |= ({"numpy_pcg64_normal"} if normal else set()) | ({"numpy_pcg64_uniform"} if uniform else set())
    if "legacy" in g or "randomstate" in g or "np.random.seed" in g:
        out |= ({"numpy_legacy_normal"} if normal else set()) | ({"mt_uniform"} if uniform else set())
    if "r's default" in g or "set.seed" in g:
        out |= ({"r_rnorm"} if normal else set()) | ({"r_runif"} if uniform else set())
    if "python's random" in g or "random.seed" in g:
        out |= ({"python_gauss"} if normal else set()) | ({"python_random"} if uniform else set())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="number of papers to sample")
    ap.add_argument("--max-mb", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--holdout", action="store_true", help="test the listed papers that are NOT in the sample: cases the matcher was never tuned on")
    args = ap.parse_args()
    papers, recipes = load_cases()
    is_table = lambda u: u.startswith(BUCKET) and Path(u).suffix.lower() in SPREADSHEET_SUFFIXES  # noqa: E731
    first_formats = {".xlsx", ".xlsm", ".csv", ".tsv"}  # the formats read when the first sample was drawn; keeps that sample stable
    usable = [p for p in papers if any(is_table(d[0]) and Path(d[0]).suffix.lower() in first_formats for d in p["d"])]
    sample = random.Random(args.seed).sample(usable, min(args.n, len(usable)))
    if args.holdout:
        sample = [p for p in papers if any(is_table(d[0]) for d in p["d"]) and p not in sample]
    index = StreamIndex(args.profile)
    print(f"{len(papers)} listed papers; {len(usable)} have xlsx/csv files in the PMC bucket; testing {len(sample)} with the {args.profile} index\n")
    rows = []
    for p in sample:
        rid = recipes.get(p["u"], "")
        rtext = recipe_text(rid) if rid else ""
        gen_line = re.sub(r"\s+", " ", (re.search(r"\n\s*Generator\s+(.+?)\n", rtext) or [None, "?"])[1])[:110]
        want = expected_families(rtext)
        found, n_values, secs, n_numbers, files = set(), 0, 0.0, 0, 0
        for url in (d[0] for d in p["d"]):
            if not is_table(url):
                continue
            path = fetch(url, DATA / "files" / (rid or "x") / Path(url).name, int(args.max_mb * 1e6))
            if path is None:
                continue
            wb = read_workbook(path)
            if wb.error:
                print(f"   unreadable: {path.name}: {wb.error}")
                continue
            files += 1
            series = numeric_series(wb)
            n_numbers += sum(len(s) for s in series if s.orient == "column")
            t0 = time.time()
            matches, _ = find_matches(series, index)
            secs += time.time() - t0
            found |= {(m.family, m.seed) for m in matches}
            n_values += sum(m.n_match for m in matches)
        hit = bool(found)
        fam_ok = bool(want & {f for f, _ in found}) if want else None
        rows.append({"doi": p["u"], "journal": p["j"], "year": p["y"], "recipe": rid, "expected": gen_line, "files": files,
                     "numbers": n_numbers, "found": sorted(found), "values_matched": n_values, "hit": hit, "family_agrees": fam_ok, "seconds": round(secs, 1)})
        mark = "FOUND " if hit else ("no file" if not files else "MISSED")
        print(f"{mark} {p['u']:<34} {n_numbers:>8,} numbers {secs:6.1f}s | ours: {sorted(found)[:3]} ({n_values} values) | Blacklight: {gen_line}")
    tested = [r for r in rows if r["files"]]
    hits = [r for r in tested if r["hit"]]
    agree = [r for r in hits if r["family_agrees"]]
    print(f"\nrecall: {len(hits)} of {len(tested)} papers with readable files ({100 * len(hits) / max(1, len(tested)):.0f}%); "
          f"generator family agrees with Blacklight in {len(agree)} of {len(hits)} found")
    (DATA / f"results-{args.profile}{'-holdout' if args.holdout else ''}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
