"""Command line: paperscan scan | batch | report | index."""

from __future__ import annotations

import argparse
import json
import sys

from .intake.fetch import fetch_supplements
from .prng.index import StreamIndex, build_index, index_dir
from .scan import rerender, scan_batch, scan_paper


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="paperscan", description="Pre-check a research paper for anomalies.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in [("scan", "scan one paper (a folder with its PDF and data files, or a single PDF)"),
                       ("batch", "scan every paper in a folder (sub-folders and loose PDFs)")]:
        p = sub.add_parser(name, help=text)
        p.add_argument("path")
        p.add_argument("--out", default="runs", help="where run folders are written (default: runs)")
        p.add_argument("--offline", action="store_true", help="paper-only pass: no online lookups")
        p.add_argument("--index-profile", default="standard", choices=["tiny", "standard", "deep"])
        p.add_argument("--no-integrity", action="store_true", help="do not run paper-integrity (images, statistics, text checks)")
    p = sub.add_parser("fetch", help="download a paper's supplementary files next to its PDF (Elsevier, open-access PMC)")
    p.add_argument("path", help="folder that holds the paper's PDF")
    p.add_argument("--max-mb", type=float, default=60, help="skip files larger than this (default: 60)")
    p = sub.add_parser("report", help="rebuild the report of a run after adding agent_findings.json / agent_review.json")
    p.add_argument("run_dir")
    p = sub.add_parser("index", help="build or inspect the random-number stream index")
    p.add_argument("action", choices=["build", "info"])
    p.add_argument("--profile", default="standard", choices=["tiny", "standard", "deep"])
    args = ap.parse_args(argv)

    if args.cmd == "scan":
        summary = scan_paper(args.path, args.out, args.offline, args.index_profile, integrity=not args.no_integrity)
        print(json.dumps(summary, indent=1, ensure_ascii=False))
    elif args.cmd == "batch":
        scan_batch(args.path, args.out, args.offline, args.index_profile, integrity=not args.no_integrity)
    elif args.cmd == "fetch":
        fetch_supplements(args.path, args.max_mb)
    elif args.cmd == "report":
        print(json.dumps(rerender(args.run_dir), indent=1))
    elif args.action == "build":
        print(f"building {args.profile} index in {index_dir(args.profile)}")
        build_index(args.profile)
    else:
        try:
            idx = StreamIndex(args.profile)
        except FileNotFoundError as exc:
            print(exc)
            return 1
        print(f"{idx.dir}: {idx.total_positions:,} draws in {len(idx.families)} stream families")
        for name, meta in idx.meta["families"].items():
            print(f"  {name:<36} {meta['seeds']:>5} seeds  {meta['positions']:>12,} draws")
    return 0


if __name__ == "__main__":
    sys.exit(main())
