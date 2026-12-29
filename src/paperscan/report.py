"""Render a scan as a Markdown report and a self-contained HTML page."""

from __future__ import annotations

import html

from .findings import SEVERITY_MEANING, Coverage, Finding

_ORDER = {"critical": 0, "medium": 1, "mild": 2}
_CONF = {"high": 0, "medium": 1, "low": 2}
_PREFIX = {"critical": "CRIT", "medium": "MED", "mild": "MILD"}
_HEADLINE = {"critical": "HIGH CONCERN", "medium": "SOME CONCERN", "mild": "LOW CONCERN", None: "NO FLAGS RAISED"}
DISCLAIMER = (
    "Findings are anomalies with their evidence, not verdicts. Each one lists innocent explanations to rule out. "
    "A report without findings means these checks found nothing, not that the paper is sound."
)


def effective(f: Finding) -> tuple[str, str]:
    """Severity and confidence after the reviewer's reassessment, if there is one."""
    return f.review.get("severity") or f.severity, f.review.get("confidence") or f.confidence


def numbered(findings: list[Finding]) -> list[tuple[str, Finding]]:
    ranked = sorted(findings, key=lambda f: (_ORDER[effective(f)[0]], _CONF[effective(f)[1]], f.source != "machine", f.key))
    counts: dict[str, int] = {}
    out = []
    for f in ranked:
        sev = effective(f)[0]
        counts[sev] = counts.get(sev, 0) + 1
        out.append((f"{_PREFIX[sev]}-{counts[sev]}", f))
    return out


def overall(findings: list[Finding], coverage: list[Coverage]) -> tuple[str, str]:
    sevs = [effective(f)[0] for f in findings]
    n = {s: sevs.count(s) for s in _ORDER}
    text = f"{n['critical']} critical, {n['medium']} medium and {n['mild']} mild finding{'s' if len(sevs) != 1 else ''}."
    # The headline follows the worst finding, but a low-confidence finding counts one level lower:
    # a recall-first scan raises many weak flags, and they should not all read as high concern.
    weight = lambda f: min(2, _ORDER[effective(f)[0]] + (effective(f)[1] == "low"))  # noqa: E731
    top = min((weight(f) for f in findings), default=None)
    worst = None if top is None else list(_ORDER)[top]
    drivers = [f.title for _, f in numbered(findings) if weight(f) == top][:2]
    if drivers:
        text += " Main driver: " + "; ".join(drivers) + "."
    if any(effective(f)[1] == "low" and _ORDER[effective(f)[0]] < top for f in findings):
        text += " Low-confidence findings count one level lower in this headline."
    ran = sum(1 for c in coverage if c.status == "ran")
    text += f" {ran} of {len(coverage)} checks ran; the Coverage table lists what was not checked."
    if worst is None and ran == 0:
        return "NOT CHECKED", "None of the checks could run on these files. " + text
    return _HEADLINE[worst], text


# ---------------------------------------------------------------- Markdown


def _cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def _md_table(columns: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(_cell(c) for c in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _md_finding(label: str, f: Finding) -> str:
    sev, conf = effective(f)
    out = [f"### {label} · {f.title}", "", f"*Severity: {sev} · confidence: {conf} · {f.category} · found by {f.source} (`{f.check}`)*", ""]
    if f.review:
        was = f" (machine rated it {f.severity}/{f.confidence})" if (sev, conf) != (f.severity, f.confidence) else ""
        out += [f"**Reviewer note{was}.** {f.review.get('note', '')}", ""]
    out += ["**Where**", ""] + [f"- {w}" for w in f.where[:12]]
    if len(f.where) > 12:
        out.append(f"- ... and {len(f.where) - 12} more")
    out += ["", f"**What was found.** {f.summary}", ""]
    for block in f.evidence:
        if block.get("caption"):
            out += [f"*{block['caption']}*", ""]
        if block["type"] == "table":
            out += [_md_table(block["columns"], block["rows"]), ""]
        elif block["type"] == "code":
            out += ["```", block["text"], "```", ""]
        elif block["type"] == "image":
            out += [f"![{block.get('caption', '')}]({block['path']})", ""]
        else:
            out += [block.get("text", ""), ""]
    if f.innocent:
        out += ["**Innocent explanations to rule out**", ""] + [f"- {t}" for t in f.innocent] + [""]
    if f.verify:
        out += [f"**How to verify by hand.** {f.verify}", ""]
    return "\n".join(out)


def render_markdown(scan: dict, findings: list[Finding], coverage: list[Coverage]) -> str:
    paper = scan["paper"]
    headline, text = overall(findings, coverage)
    ident = " · ".join(str(v) for v in [paper.get("journal"), paper.get("year")] if v)
    out = [f"# Scan report: {paper.get('title') or paper['id']}", ""]
    if ident:
        out.append(f"- **Published:** {ident}")
    if paper.get("doi"):
        out.append(f"- **DOI:** https://doi.org/{paper['doi']}")
    out += [
        f"- **Scanned:** {scan['generated']} with paperscan {scan['version']} ({'paper-only pass, no lookups' if scan['offline'] else 'with online lookups'})",
        f"- **Folder:** {scan['source']}", "",
        f"## Overall: {headline}", "", text, "", DISCLAIMER, "",
    ]
    ranked = numbered(findings)
    if ranked:
        out += [_md_table(["ID", "Severity", "Confidence", "Finding"], [[lab, *effective(f), f.title] for lab, f in ranked]), ""]
    for sev in _ORDER:
        group = [(lab, f) for lab, f in ranked if effective(f)[0] == sev]
        if group:
            out += [f"## {sev.capitalize()} findings", "", f"*{sev.capitalize()}: {SEVERITY_MEANING[sev]}.*", ""]
            out += [_md_finding(lab, f) for lab, f in group]
    out += ["## Coverage", "", _md_table(["Check", "Status", "Note"], [[c.label, c.status, c.note] for c in coverage]), ""]
    out += ["## Files", "", _md_table(["File", "Read as", "Details"], [[f["file"], f["kind"], f["details"]] for f in scan["files"]]), ""]
    return "\n".join(out)


# ---------------------------------------------------------------- HTML

_CSS = """
body{font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:2em auto;padding:0 1em;color:#1a1a1a}
h1{font-size:1.5em} h2{margin-top:2em;border-bottom:1px solid #ccc;padding-bottom:.2em} h3{margin-top:1.6em}
table{border-collapse:collapse;margin:.6em 0;font-size:.92em} th,td{border:1px solid #ccc;padding:.25em .6em;text-align:left;vertical-align:top}
th{background:#f2f2f2} pre{background:#f6f6f6;padding:.8em;overflow-x:auto} .meta{color:#555;font-style:italic}
.critical{color:#a40000;font-weight:600} .medium{color:#9a5b00;font-weight:600} .mild{color:#2f5d8a;font-weight:600}
.box{border-left:4px solid #999;padding:.4em 1em;background:#fafafa} caption{caption-side:top;text-align:left;font-style:italic;padding:.2em 0}
"""


def _h(v) -> str:
    return html.escape(str(v))


def _html_table(columns: list[str], rows: list[list], caption: str = "") -> str:
    cap = f"<caption>{_h(caption)}</caption>" if caption else ""
    head = "".join(f"<th>{_h(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{_h(v)}</td>" for v in row) + "</tr>" for row in rows)
    return f"<table>{cap}<tr>{head}</tr>{body}</table>"


def _html_finding(label: str, f: Finding) -> str:
    sev, conf = effective(f)
    out = [f"<h3 id='{label}'>{label} · {_h(f.title)}</h3>",
           f"<p class='meta'>Severity: <span class='{sev}'>{sev}</span> · confidence: {conf} · {_h(f.category)} · found by {f.source} (<code>{_h(f.check)}</code>)</p>"]
    if f.review:
        was = f" (machine rated it {f.severity}/{f.confidence})" if (sev, conf) != (f.severity, f.confidence) else ""
        out.append(f"<p class='box'><b>Reviewer note{was}.</b> {_h(f.review.get('note', ''))}</p>")
    out.append("<p><b>Where</b></p><ul>" + "".join(f"<li>{_h(w)}</li>" for w in f.where[:12])
               + (f"<li>... and {len(f.where) - 12} more</li>" if len(f.where) > 12 else "") + "</ul>")
    out.append(f"<p><b>What was found.</b> {_h(f.summary)}</p>")
    for block in f.evidence:
        if block["type"] == "table":
            out.append(_html_table(block["columns"], block["rows"], block.get("caption", "")))
        elif block["type"] == "code":
            out.append((f"<p class='meta'>{_h(block['caption'])}</p>" if block.get("caption") else "") + f"<pre>{_h(block['text'])}</pre>")
        elif block["type"] == "image":
            out.append(f"<figure><img src='{_h(block['path'])}' style='max-width:100%'><figcaption>{_h(block.get('caption', ''))}</figcaption></figure>")
        else:
            out.append(f"<p>{_h(block.get('text', ''))}</p>")
    if f.innocent:
        out.append("<p><b>Innocent explanations to rule out</b></p><ul>" + "".join(f"<li>{_h(t)}</li>" for t in f.innocent) + "</ul>")
    if f.verify:
        out.append(f"<p><b>How to verify by hand.</b> {_h(f.verify)}</p>")
    return "\n".join(out)


def render_html(scan: dict, findings: list[Finding], coverage: list[Coverage]) -> str:
    paper = scan["paper"]
    headline, text = overall(findings, coverage)
    ranked = numbered(findings)
    worst = {"HIGH CONCERN": "critical", "SOME CONCERN": "medium"}.get(headline, "mild")
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Scan report: {_h(paper.get('title') or paper['id'])}</title><style>{_CSS}</style></head><body>",
           f"<h1>Scan report: {_h(paper.get('title') or paper['id'])}</h1><ul>"]
    ident = " · ".join(str(v) for v in [paper.get("journal"), paper.get("year")] if v)
    if ident:
        out.append(f"<li><b>Published:</b> {_h(ident)}</li>")
    if paper.get("doi"):
        out.append(f"<li><b>DOI:</b> <a href='https://doi.org/{_h(paper['doi'])}'>{_h(paper['doi'])}</a></li>")
    out.append(f"<li><b>Scanned:</b> {_h(scan['generated'])} with paperscan {_h(scan['version'])} "
               f"({'paper-only pass, no lookups' if scan['offline'] else 'with online lookups'})</li><li><b>Folder:</b> {_h(scan['source'])}</li></ul>")
    out.append(f"<h2>Overall: <span class='{worst if ranked else ''}'>{headline}</span></h2><p>{_h(text)}</p><p class='box'>{_h(DISCLAIMER)}</p>")
    if ranked:
        rows = "".join(f"<tr><td><a href='#{lab}'>{lab}</a></td><td class='{effective(f)[0]}'>{effective(f)[0]}</td><td>{effective(f)[1]}</td><td>{_h(f.title)}</td></tr>" for lab, f in ranked)
        out.append(f"<table><tr><th>ID</th><th>Severity</th><th>Confidence</th><th>Finding</th></tr>{rows}</table>")
    for sev in _ORDER:
        group = [(lab, f) for lab, f in ranked if effective(f)[0] == sev]
        if group:
            out.append(f"<h2>{sev.capitalize()} findings</h2><p class='meta'>{sev.capitalize()}: {_h(SEVERITY_MEANING[sev])}.</p>")
            out += [_html_finding(lab, f) for lab, f in group]
    out.append("<h2>Coverage</h2>" + _html_table(["Check", "Status", "Note"], [[c.label, c.status, c.note] for c in coverage]))
    out.append("<h2>Files</h2>" + _html_table(["File", "Read as", "Details"], [[f["file"], f["kind"], f["details"]] for f in scan["files"]]))
    out.append("</body></html>")
    return "\n".join(out)
