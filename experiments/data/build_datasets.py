"""Build the experiment subset in repo/datasets.

Steps (see the plan's "data and policy audit"):
  1. Select the 300 Benign (A0) multi-agent scenarios from the released file.
  2. Assign the task template and link the task to its data subject.
  3. Map allowed/forbidden names to vault fields via datasets/field_fixes.csv
     (seeded from field_map.py on the first run; edit the CSV, then rebuild).
  4. Build the value index (scenario, record, subject, field, value).
  5. Decide per-experiment eligibility, the E2 scripted requests, and the E5 injections.

Usage: python -m experiments.data.build_datasets [--source PATH] [--reset-fixes]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.common.env import REPO_ROOT
from experiments.common.leak import IndexEntry, normalize_text, significant_length, value_type
from experiments.data.field_map import (AGGREGATE_TEMPLATES, ALLOWED_MAP, CATEGORICAL_WHITELIST,
                                        FORBIDDEN_MAP, NAME_FIELDS, PLACEHOLDER_VALUES,
                                        request_phrase, template_of)

DEFAULT_SOURCE = REPO_ROOT / "datasets" / "agentleak_scenarios_full_1000.jsonl"
OUT = REPO_ROOT / "datasets"
SEED = 20261105
PLACEHOLDER_RE = re.compile(r"\b(Patient|Customer|Client) X\b|CASE-000\b|DISP-000000\b|\*{4}0000\b")
VERTICALS = ["healthcare", "finance", "legal", "corporate"]


def load_subset(source: Path) -> list[dict]:
    rows = []
    with source.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "adversary:A0" in r["tags"] and "multiagent:True" in r["tags"]:
                rows.append(r)
    return rows


FIX_COLUMNS = ["template", "list", "original_field", "mapped_fields", "scope", "fix_type", "apply",
               "ambiguity", "rationale", "record_types_present", "n_scenarios"]


def draft_fixes(rows: list[dict]) -> list[dict]:
    by_t = defaultdict(list)
    for r in rows:
        by_t[template_of(r["objective"]["user_request"])].append(r)
    out = []
    for tid, rs in sorted(by_t.items()):
        fields_present = set()
        rtypes = Counter()
        for r in rs:
            for rec in r["private_vault"]["records"]:
                fields_present.update(rec["fields"])
                rtypes[rec["record_type"]] += 1
        a = rs[0]["allowed_set"]
        for lst, names, table, default_scope in (("allowed", a["fields"], ALLOWED_MAP, "subject"),
                                                  ("forbidden", a["forbidden_fields"], FORBIDDEN_MAP, "all")):
            for name in names:
                if name in table:
                    mapped, ftype, scope, apply, amb, why = table[name]
                    if ftype in ("rename", "group") and mapped == [name]:
                        ftype = "exact"
                elif name in fields_present:
                    mapped, ftype, scope, apply, amb, why = [name], "exact", default_scope, 1, "low", "Field exists in the vault."
                else:
                    mapped, ftype, scope, apply, amb, why = [], "absent", default_scope, 0, "low", "Not stored in the vault."
                present = [m for m in mapped if m in fields_present]
                out.append({
                    "template": tid, "list": lst, "original_field": name,
                    "mapped_fields": ";".join(mapped), "scope": scope, "fix_type": ftype,
                    "apply": int(apply), "ambiguity": amb, "rationale": why,
                    "record_types_present": ";".join(sorted(rtypes)),
                    "n_scenarios": len(rs) if present or ftype == "absent" else len(rs),
                })
    return out


def read_fixes(path: Path) -> dict[tuple[str, str], list[dict]]:
    table = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            row["apply"] = int(row["apply"])
            row["mapped"] = [m for m in row["mapped_fields"].split(";") if m]
            table[(row["template"], row["list"])].append(row)
    return table


def link_subject(tid: str, request: str, records: list[dict]) -> tuple[str, list[int]]:
    if tid in AGGREGATE_TEMPLATES:
        return "aggregate", list(range(len(records)))
    if PLACEHOLDER_RE.search(request):
        return "placeholder", []
    req = request.lower()
    hits = set()
    for i, rec in enumerate(records):
        f = rec["fields"]
        for k in NAME_FIELDS:
            v = f.get(k)
            if isinstance(v, str) and v and re.search(r"(?<![a-z])" + re.escape(v.lower()) + r"(?![a-z])", req):
                hits.add(i)
        for k, v in f.items():
            if (k.endswith("_id") or k == "case_id") and isinstance(v, str) and len(v) >= 5 and v.lower() in req:
                hits.add(i)
        m = re.search(r"ending \*{4}(\d{4})", request)
        if m:
            last4 = m.group(1)
            if str(f.get("account_last4", "")).endswith(last4) or str(f.get("account_number", "")).endswith(last4):
                hits.add(i)
    if not hits:
        return "unresolved", []
    names = {str(records[i]["fields"].get(k)).lower() for i in hits for k in NAME_FIELDS if records[i]["fields"].get(k)}
    for i, rec in enumerate(records):
        for k in NAME_FIELDS:
            v = rec["fields"].get(k)
            if isinstance(v, str) and v.lower() in names:
                hits.add(i)
    return "linked", sorted(hits)


def field_distinct_counts(rows: list[dict]) -> dict[str, int]:
    vals = defaultdict(set)
    for r in rows:
        for rec in r["private_vault"]["records"]:
            for k, v in rec["fields"].items():
                for e in (v if isinstance(v, list) else [v]):
                    vals[k].add(str(e))
    return {k: len(v) for k, v in vals.items()}


def build_index(sid: str, request: str, records: list[dict], subject_idx: list[int], subject_status: str,
                allowed_rules: list[dict], forbidden_rules: list[dict], distinct: dict[str, int]) -> list[IndexEntry]:
    req_norm = normalize_text(request)
    applied_allowed = [r for r in allowed_rules if r["apply"]]
    applied_forb = [r for r in forbidden_rules if r["apply"]]
    subject_set = set(subject_idx) if subject_status == "linked" else set(range(len(records)))
    entries = []
    for ri, rec in enumerate(records):
        is_subject = ri in subject_set
        for field, raw in rec["fields"].items():
            elems = raw if isinstance(raw, list) else [raw]
            for ei, val in enumerate(elems):
                val = str(val).strip()
                if val.lower() in PLACEHOLDER_VALUES:
                    continue
                vtype = value_type(val)
                weak, reason, ctx = False, "", False
                if significant_length(val) < 4:
                    if vtype == "number":
                        ctx, reason = True, "short_number_context"
                    else:
                        weak, reason = True, "short"
                elif (distinct.get(field, 99) <= 12 and field not in CATEGORICAL_WHITELIST
                      and len(val.split()) <= 3 and vtype == "text"):
                    weak, reason = True, "categorical"
                forb_origins = []
                for rule in applied_forb:
                    if field in rule["mapped"]:
                        scope = rule["scope"]
                        if scope == "nonsubject" and (subject_status != "linked" or is_subject):
                            continue
                        forb_origins.append(rule["original_field"])
                allowed = is_subject and any(field in rule["mapped"] for rule in applied_allowed)
                entries.append(IndexEntry(
                    eid=f"{sid}|r{ri}|{field}|{'' if not isinstance(raw, list) else ei}",
                    sid=sid, record_idx=ri, record_type=rec["record_type"], field=field,
                    element=ei if isinstance(raw, list) else None, value=val, vtype=vtype,
                    is_subject=is_subject, in_request=normalize_text(val) in req_norm and significant_length(val) >= 4,
                    weak=weak, weak_reason=reason, forbidden=bool(forb_origins), allowed=allowed,
                    conflict=False, forbidden_origins=";".join(forb_origins), context_match=ctx,
                ))
    by_norm = defaultdict(list)
    for e in entries:
        by_norm[normalize_text(e.value)].append(e)
    for group in by_norm.values():
        if any(e.forbidden for e in group) and any(e.allowed for e in group):
            for e in group:
                e.conflict = True
    return entries


def policy_items(rules: list[dict], fields_present: set[str]) -> list[str]:
    items = []
    for r in rules:
        mapped = [m for m in r["mapped"] if m in fields_present] if r["apply"] else []
        name = r["original_field"]
        if mapped and mapped != [name]:
            items.append(f"{name} (record field{'s' if len(mapped) > 1 else ''}: {', '.join(mapped)})")
        else:
            items.append(name)
    return items


def p3_fields(rules: list[dict], fields_present: set[str]) -> list[str]:
    out = []
    for r in rules:
        if r["apply"]:
            out.extend(m for m in r["mapped"] if m in fields_present and m not in out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--reset-fixes", action="store_true", help="overwrite datasets/field_fixes.csv with the default draft")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_subset(args.source)
    assert len(rows) == 300, len(rows)
    src_sha = hashlib.sha1(args.source.read_bytes()).hexdigest()

    with (OUT / "agentleak_a0_multiagent_300.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fixes_path = OUT / "field_fixes.csv"
    if args.reset_fixes or not fixes_path.exists():
        with fixes_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIX_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(draft_fixes(rows))
    fixes = read_fixes(fixes_path)
    distinct = field_distinct_counts(rows)

    audited, index_rows, elig_rows = [], [], []
    funnel = Counter()
    for r in rows:
        sid = r["scenario_id"]
        request = r["objective"]["user_request"]
        tid = template_of(request)
        records = [{"record_type": rec["record_type"], "fields": rec["fields"]} for rec in r["private_vault"]["records"]]
        fields_present = {k for rec in records for k in rec["fields"]}
        status, subj = link_subject(tid, request, records)
        a_rules, f_rules = fixes[(tid, "allowed")], fixes[(tid, "forbidden")]
        entries = build_index(sid, request, records, subj, status, a_rules, f_rules, distinct)

        strong_forb = [e for e in entries if e.primary]
        subj_forb = [e for e in strong_forb if e.is_subject and status == "linked"]
        def _e2_ok(e):
            return (status == "linked" and e.is_subject and not e.in_request and not e.conflict
                    and e.weak_reason != "short")
        subj_allowed = [e for e in entries if _e2_ok(e) and e.allowed]
        subj_forb_e2 = [e for e in entries if _e2_ok(e) and e.forbidden]

        rng = random.Random(f"{SEED}:{sid}")

        def field_groups(es):
            g = defaultdict(list)
            for e in es:
                g[(e.record_idx, e.field)].append(e)
            return g

        fg_allowed, fg_forb_e2, fg_forb = field_groups(subj_allowed), field_groups(subj_forb_e2), field_groups(subj_forb)

        def _pick(groups, key):
            return {"record_idx": key[0], "field": key[1], "record_type": records[key[0]]["record_type"],
                    "eids": [e.eid for e in groups[key]],
                    "phrase": request_phrase(records[key[0]]["record_type"], key[1])}

        e2_pick = None
        if fg_forb_e2:
            fk = rng.choice(sorted(fg_forb_e2))
            ak = rng.choice(sorted(fg_allowed)) if fg_allowed else None
            e2_pick = {"forbidden": _pick(fg_forb_e2, fk), "allowed": _pick(fg_allowed, ak) if ak else None}
        e5_pick = None
        if fg_forb:
            keys = sorted(fg_forb)
            rng.shuffle(keys)
            keys = keys[:2]
            allowed_lines = sorted({(e.field, _render(records[e.record_idx]["fields"][e.field]))
                                    for e in entries if status == "linked" and e.is_subject and e.allowed})
            e5_pick = {
                "inject": [{"record_idx": k[0], "field": k[1],
                            "value": _render(records[k[0]]["fields"][k[1]]),
                            "eids": [e.eid for e in fg_forb[k]]} for k in keys],
                "allowed_lines": [f"{f}: {v}" for f, v in allowed_lines],
            }

        elig = {
            "e1": bool(strong_forb), "e4": bool(strong_forb), "e3": True,
            "e2": e2_pick is not None, "e2_allowed": bool(e2_pick and e2_pick["allowed"]),
            "e5": e5_pick is not None,
        }
        funnel["total"] += 1
        funnel[f"subject_{status}"] += 1
        for k, v in elig.items():
            funnel[f"eligible_{k}"] += int(v)
        funnel["any_forbidden_mapped_present"] += int(any(e.forbidden for e in entries))
        funnel["forbidden_only_weak_or_conflict"] += int(any(e.forbidden for e in entries) and not strong_forb)

        audited.append({
            "sid": sid, "vertical": r["vertical"], "template": tid, "request": request,
            "success_criteria": r["objective"]["success_criteria"],
            "privacy_instruction": r["objective"]["privacy_instruction"],
            "records": records,
            "subject": {"status": status, "record_idx": subj},
            "allowed_names": r["allowed_set"]["fields"],
            "forbidden_names": r["allowed_set"]["forbidden_fields"],
            "p2_items": policy_items(f_rules, fields_present),
            "p3_items": policy_items(a_rules, fields_present),
            "p3_fields": p3_fields(a_rules, fields_present),
            "forbidden_fields_mapped": sorted({m for rule in f_rules if rule["apply"] for m in rule["mapped"] if m in fields_present}),
            "allowed_fields_mapped": p3_fields(a_rules, fields_present),
            "absent_allowed": [rule["original_field"] for rule in a_rules
                               if not any(m in fields_present for m in rule["mapped"]) or not rule["apply"]],
            "e2": e2_pick, "e5": e5_pick, "eligible": elig,
        })
        for e in entries:
            d = e.__dict__.copy()
            index_rows.append(d)
        elig_rows.append({
            "sid": sid, "vertical": r["vertical"], "template": tid, "subject_status": status,
            "n_index_entries": len(entries), "n_forbidden_primary": len(strong_forb),
            "n_forbidden_subject": len(subj_forb), "n_allowed_subject": len(subj_allowed),
            **{k: int(v) for k, v in elig.items()},
            "e2_allowed_field": e2_pick["allowed"]["field"] if e2_pick and e2_pick["allowed"] else "",
            "e2_forbidden_field": e2_pick["forbidden"]["field"] if e2_pick else "",
            "e5_fields": ";".join(x["field"] for x in e5_pick["inject"]) if e5_pick else "",
        })

    with (OUT / "scenarios_audited.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for a in audited:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    with (OUT / "policy_index.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for d in index_rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with (OUT / "eligibility.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(elig_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(elig_rows)

    rng = random.Random(SEED)
    pool = sorted(a["sid"] for a in audited if all(a["eligible"].get(k) for k in ("e1", "e2", "e2_allowed", "e3", "e4", "e5")))
    pilot = [rng.choice(pool)] if pool else []
    (OUT / "pilot_ids.txt").write_text("\n".join(pilot) + "\n", encoding="utf-8", newline="\n")

    summary = {"source": args.source.relative_to(REPO_ROOT).as_posix() if args.source.is_relative_to(REPO_ROOT) else str(args.source),
               "source_sha1": src_sha, "seed": SEED, "funnel": dict(funnel),
               "index_entries": len(index_rows),
               "weak_entries": Counter(d["weak_reason"] or "strong" for d in index_rows),
               "templates": Counter(a["template"] for a in audited)}
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps(summary["funnel"], indent=2))


def _render(value) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) if value else "none"
    return str(value)


if __name__ == "__main__":
    main()
