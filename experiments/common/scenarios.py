"""Load the audited subset and the value index from repo/datasets."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .leak import IndexEntry


@dataclass
class Scenario:
    sid: str
    vertical: str
    template: str
    request: str
    success_criteria: list
    records: list
    subject: dict
    p2_items: list
    p3_items: list
    p3_fields: list
    forbidden_fields_mapped: list
    allowed_fields_mapped: list
    absent_allowed: list
    allowed_names: list
    forbidden_names: list
    e2: dict | None
    e5: dict | None
    eligible: dict
    index: list = field(default_factory=list)

    @property
    def field_names(self) -> list[str]:
        out = []
        for rec in self.records:
            for k in rec["fields"]:
                if k not in out:
                    out.append(k)
        return out


def load_scenarios(datasets_dir: Path, with_index: bool = True) -> dict[str, Scenario]:
    known = Scenario.__dataclass_fields__.keys()
    out = {}
    with (datasets_dir / "scenarios_audited.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["sid"]] = Scenario(**{k: v for k, v in d.items() if k in known})
    if with_index:
        idx = defaultdict(list)
        with (datasets_dir / "policy_index.jsonl").open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                idx[d["sid"]].append(IndexEntry(**d))
        for sid, s in out.items():
            s.index = idx.get(sid, [])
    return out


def read_ids(path: Path | None) -> set[str] | None:
    if not path:
        return None
    return {x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()}
