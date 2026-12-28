"""Context: what the scholarly record already says about the paper (retractions, corrections, PubPeer)."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ..findings import Coverage, Finding, table

_UA = "paperscan/0.1"
_SERIOUS = {"retraction", "withdrawal", "removal", "expression_of_concern", "expression-of-concern"}


def _get_json(url: str, timeout: int = 40):
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def tavily_key() -> str | None:
    key = os.environ.get("TAVILY_API_KEY")
    if key:
        return key.strip()
    path = Path.home() / ".config" / "tavily" / "key"
    if path.exists():
        m = re.search(r"tvly-[A-Za-z0-9_-]{10,}", path.read_text())
        return m.group(0) if m else None
    return None


def _tavily(endpoint: str, payload: dict, key: str, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        "https://api.tavily.com" + endpoint, data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def crossref(doi: str) -> tuple[dict, list[Finding]]:
    msg = _get_json("https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"))["message"]
    parts = (msg.get("issued", {}).get("date-parts") or [[None]])[0]
    info = {
        "title": re.sub(r"\s+", " ", (msg.get("title") or [""])[0]).strip() or None,
        "journal": (msg.get("container-title") or [None])[0], "year": parts[0] if parts else None,
        "type": msg.get("type"), "publisher": msg.get("publisher"),
        "authors": [" ".join(filter(None, [a.get("given"), a.get("family")])) for a in msg.get("author", [])][:30],
    }
    findings = []
    updates = msg.get("updated-by") or []
    if updates:
        seen, rows, serious = set(), [], False
        for u in updates:
            sig = (u.get("type"), u.get("DOI"))
            if sig in seen:
                continue
            seen.add(sig)
            day = "-".join(str(p) for p in (u.get("updated", {}).get("date-parts") or [[]])[0])
            rows.append([u.get("label") or u.get("type"), day, "https://doi.org/" + str(u.get("DOI")), u.get("source") or ""])
            serious = serious or str(u.get("type", "")).lower() in _SERIOUS
        kinds = ", ".join(sorted({str(r[0]) for r in rows}))
        findings.append(
            Finding(
                key="context:crossref-updates", check="context.record", category="context",
                severity="critical" if serious else "mild", confidence="high",
                title=f"The publisher's record lists: {kinds}",
                where=[f"https://doi.org/{doi}"],
                summary="Crossref (which includes the Retraction Watch database) records editorial notices for this paper. "
                + ("A retraction or expression of concern means the paper should not be relied on without reading the notice."
                   if serious else "Read the notice to see which results it changes."),
                evidence=[table(["Notice", "Date", "Link", "Source"], rows)],
                verify="Open the notice link.",
            )
        )
    return info, findings


def openalex(doi: str) -> dict:
    d = _get_json("https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi, safe="/")
                  + "?select=id,is_retracted,cited_by_count,publication_year,type")
    return {"is_retracted": d.get("is_retracted"), "cited_by": d.get("cited_by_count"), "openalex_id": d.get("id")}


def pubpeer(doi: str, title: str | None, out_dir: Path, key: str) -> tuple[list[Finding], str]:
    res = _tavily("/search", {"query": f"{doi} {title or ''} PubPeer".strip(), "max_results": 6, "include_domains": ["pubpeer.com"]}, key)
    want = re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).split()[:8]
    hit = None
    for r in res.get("results", []):
        if "/publications/" not in (r.get("url") or ""):
            continue
        blob = re.sub(r"[^a-z0-9]+", " ", ((r.get("title") or "") + " " + (r.get("content") or "")).lower())
        if doi.lower() in ((r.get("content") or "") + (r.get("raw_content") or "")).lower() or (want and sum(w in blob for w in want) >= max(3, len(want) - 2)):
            hit = r
            break
    if hit is None:
        return [], "no PubPeer thread found by web search (a search can miss threads)"
    text = ""
    try:
        ext = _tavily("/extract", {"urls": [hit["url"]], "extract_depth": "advanced"}, key)
        text = (ext.get("results") or [{}])[0].get("raw_content") or ""
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
        pass
    if text:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "pubpeer.txt").write_text(text)
    n = len(set(re.findall(r"#(\d{1,3})\b", text)))
    finding = Finding(
        key="context:pubpeer", check="context.pubpeer", category="context", severity="medium", confidence="medium",
        title="The paper has a PubPeer thread" + (f" (about {n} comments)" if n else ""),
        where=[hit["url"]],
        summary="Readers have commented on this paper on PubPeer. Comments range from serious concerns to author replies and automated notes, so the thread has to be read."
        + (" The thread text is saved as context/pubpeer.txt." if text else ""),
        verify="Open the link and read the comments.",
        data={"url": hit["url"], "comments_estimate": n},
    )
    return [finding], f"thread found: {hit['url']}"


def run(doi: str | None, title: str | None, run_dir: Path, offline: bool) -> tuple[dict, list[Finding], list[Coverage]]:
    labels = {
        "context.record": "Retraction, correction or expression of concern on record (Crossref with Retraction Watch, OpenAlex)",
        "context.pubpeer": "PubPeer comments (through Tavily web search)",
    }
    if offline:
        return {}, [], [Coverage(k, v, "could not run", "offline pass: no lookups made") for k, v in labels.items()]
    if not doi:
        return {}, [], [Coverage(k, v, "could not run", "no DOI found in the files") for k, v in labels.items()]
    info: dict = {}
    findings: list[Finding] = []
    coverage: list[Coverage] = []
    try:
        info, findings = crossref(doi)
        note = "Crossref record read"
        try:
            oa = openalex(doi)
            info.update(oa)
            note += "; OpenAlex record read"
            if oa.get("is_retracted") and not any(f.severity == "critical" for f in findings):
                findings.append(Finding(key="context:openalex-retracted", check="context.record", category="context", severity="critical",
                                        confidence="high", title="OpenAlex marks this paper as retracted", where=[f"https://doi.org/{doi}"],
                                        summary="OpenAlex flags the paper as retracted although Crossref lists no notice.", verify="Search the journal site for the notice."))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            note += f"; OpenAlex failed ({type(exc).__name__})"
        coverage.append(Coverage("context.record", labels["context.record"], "ran", note))
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
        coverage.append(Coverage("context.record", labels["context.record"], "could not run", f"Crossref lookup failed: {type(exc).__name__}: {exc}"))
    key = tavily_key()
    if not key:
        coverage.append(Coverage("context.pubpeer", labels["context.pubpeer"], "could not run", "no Tavily key (TAVILY_API_KEY or ~/.config/tavily/key)"))
    else:
        try:
            found, note = pubpeer(doi, title or info.get("title"), run_dir / "context", key)
            findings += found
            coverage.append(Coverage("context.pubpeer", labels["context.pubpeer"], "ran", note))
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
            coverage.append(Coverage("context.pubpeer", labels["context.pubpeer"], "could not run", f"Tavily request failed: {type(exc).__name__}"))
    return info, findings, coverage
