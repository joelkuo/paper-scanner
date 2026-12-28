"""What every check reports: findings (with evidence) and coverage (what ran and what did not)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SEVERITIES = ("critical", "medium", "mild")
CONFIDENCES = ("high", "medium", "low")
SEVERITY_MEANING = {
    "critical": "serious if confirmed: the data or figures may not be what the paper says they are",
    "medium": "may be a real problem, may be a careless mistake",
    "mild": "minor; worth knowing, not a concern by itself",
}


@dataclass
class Finding:
    key: str  # stable identifier, e.g. "prng:matlab_randn:0"
    check: str
    category: str  # raw data | statistics | figures | claims | context | field-specific
    severity: str
    confidence: str
    title: str
    where: list[str]
    summary: str
    evidence: list[dict] = field(default_factory=list)  # blocks: table / code / text / image
    innocent: list[str] = field(default_factory=list)
    verify: str = ""
    source: str = "machine"  # or "agent"
    data: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)  # reviewer's reassessment, if any

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES or self.confidence not in CONFIDENCES:
            raise ValueError(f"bad severity/confidence in finding {self.key}: {self.severity}/{self.confidence}")


@dataclass
class Coverage:
    check: str
    label: str
    status: str  # ran | not applicable | could not run | not done yet | not built yet
    note: str = ""


def table(columns: list[str], rows: list[list], caption: str = "") -> dict:
    return {"type": "table", "columns": columns, "rows": rows, "caption": caption}


def code(text: str, caption: str = "") -> dict:
    return {"type": "code", "text": text, "caption": caption}


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_default))


def _default(o):
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"cannot serialise {type(o).__name__}")


def load_findings(path: Path) -> list[Finding]:
    if not path.exists():
        return []
    return [Finding(**d) for d in json.loads(path.read_text())]
