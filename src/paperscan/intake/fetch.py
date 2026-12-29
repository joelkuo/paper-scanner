"""Fetch the supplementary files of a paper from sources that allow scripted downloads.

Two routes work without a browser:
- Elsevier / Cell Press: the publisher's file server, addressed by the article's PII (from Crossref);
- open-access papers in PubMed Central: the PMC open-data bucket, which lists every file of the paper.
Only identity fields are read from Crossref and Europe PMC here, never editorial notices, so that
fetching files does not reveal whether a paper has been corrected or retracted.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .pdf import read_pdf

UA = {"User-Agent": "paperscan/0.1 (research pre-check tool)"}
ELSEVIER = "https://ars.els-cdn.com/content/image/1-s2.0-{pii}-mmc{n}.{ext}"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
KEEP = ("pdf", "xlsx", "xls", "csv", "zip", "docx", "txt")
VIDEO = ("mp4", "avi", "mov", "m4v", "wmv", "mpg")  # recorded in the manifest, not downloaded


def _open(url: str, method: str = "GET", timeout: int = 90):
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA, method=method), timeout=timeout)


def _size_if_exists(url: str) -> int | None:
    try:
        with _open(url, "HEAD", 30) as r:
            return int(r.headers.get("Content-Length") or 0)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return None
        raise


def crossref_pii(doi: str) -> str | None:
    msg = json.load(_open("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"), timeout=40))["message"]
    return next((a for a in msg.get("alternative-id", []) if re.fullmatch(r"S[0-9X]{16}", a)), None)


def open_access_pmcid(doi: str) -> str | None:
    q = urllib.parse.quote(f'DOI:"{doi}"')
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&format=json&resultType=lite"
    for r in json.load(_open(url, timeout=40)).get("resultList", {}).get("result", []):
        if r.get("pmcid") and r.get("isOpenAccess") == "Y":
            return r["pmcid"]
    return None


def fetch_elsevier(pii: str, dest: Path, max_mb: float = 60, pause: float = 0.1) -> list[dict]:
    """Files mmc1, mmc2, ... of an Elsevier article. Stops after two numbers in a row without a file."""
    out: list[dict] = []
    misses = 0
    for n in range(1, 41):
        hit = None
        for ext in KEEP + VIDEO:
            url = ELSEVIER.format(pii=pii, n=n, ext=ext)
            size = _size_if_exists(url)
            time.sleep(pause)
            if size is not None:
                hit = (ext, url, size)
                break
        if hit is None:
            misses += 1
            if misses >= 2:
                break
            continue
        misses = 0
        ext, url, size = hit
        entry = {"name": f"mmc{n}.{ext}", "url": url, "bytes": size, "saved": False, "note": ""}
        if ext in VIDEO:
            entry["note"] = "video, not downloaded"
        elif size > max_mb * 1e6:
            entry["note"] = f"larger than {max_mb:g} MB, not downloaded"
        else:
            path = dest / entry["name"]
            if not path.exists():
                with _open(url) as r:
                    path.write_bytes(r.read())
            entry["saved"] = True
        out.append(entry)
    return out


def fetch_pmc_bucket(pmcid: str, dest: Path, max_mb: float = 60) -> list[dict]:
    """Data files of an open-access paper from the PMC open-data bucket (not its figures, videos or text)."""
    listing = _open(f"{BUCKET}?list-type=2&prefix={pmcid}.1/&max-keys=1000", timeout=60).read().decode("utf-8", "replace")
    out = []
    for key, size in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", listing, re.S):
        name = key.split("/")[-1]
        ext = name.rsplit(".", 1)[-1].lower()
        if ext not in KEEP or name.startswith(pmcid):  # PMC<id>.1.pdf/.txt are the article itself
            continue
        entry = {"name": name, "url": BUCKET + urllib.parse.quote(key), "bytes": int(size), "saved": False, "note": ""}
        if int(size) > max_mb * 1e6:
            entry["note"] = f"larger than {max_mb:g} MB, not downloaded"
        else:
            path = dest / name
            if not path.exists():
                with _open(entry["url"]) as r:
                    path.write_bytes(r.read())
            entry["saved"] = True
        out.append(entry)
    return out


def fetch_supplements(folder: str | Path, max_mb: float = 60, log=print) -> dict:
    """Download the supplementary files of the paper whose PDF is in `folder`, next to that PDF."""
    folder = Path(folder)
    docs = [read_pdf(p) for p in sorted(folder.glob("*.pdf")) if not re.match(r"mmc\d+\.pdf$", p.name)]
    main = next((d for d in docs if not d.error and d.doi), None)
    manifest: dict = {"doi": main.doi if main else None, "route": None, "files": []}
    if main is None:
        manifest["note"] = "no PDF with a DOI in the folder"
    else:
        pii = crossref_pii(main.doi)
        pmcid = None if pii else open_access_pmcid(main.doi)
        if pii:
            manifest.update(route="Elsevier file server", files=fetch_elsevier(pii, folder, max_mb))
        elif pmcid:
            manifest.update(route="PMC open-data bucket", files=fetch_pmc_bucket(pmcid, folder, max_mb))
        else:
            manifest["note"] = "no scripted route for this publisher: add the supplementary files by hand"
        for entry in manifest["files"]:  # the publisher's 'article plus supplement' PDF repeats the article
            path = folder / entry["name"]
            if entry["saved"] and path.suffix == ".pdf":
                doc = read_pdf(path)
                if not doc.error and doc.n_pages > main.n_pages and main.doi.lower() in "\n".join(doc.pages[:2]).lower():
                    path.unlink()
                    entry.update(saved=False, note="article plus supplement in one file, removed")
    (folder / "supplements.json").write_text(json.dumps(manifest, indent=1))
    saved = [f["name"] for f in manifest["files"] if f["saved"]]
    log(f"{folder.name}: {manifest['route'] or manifest.get('note')}; saved {saved}; "
        f"not saved {[(f['name'], f['note']) for f in manifest['files'] if not f['saved']]}")
    return manifest
