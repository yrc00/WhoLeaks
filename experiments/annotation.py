"""Human annotation pages built from the saved results (analysis/annotations/).

  python -m experiments.annotation --run main

Two tasks (analysis/paper/table_figure_plan.md):
  judge     a05: the majority vote of the LLM judges (experiments.yaml judge_models) checked by people.
            Worker replies (L1-L5: E3, E4, E6 turns) and final responses (quality: E1, E4, E6) that
            every judge labeled. Two strata per task: `unanimous` (all judges give the same labels)
            and `split`; a simple random sample from each (sizes in experiments.yaml annotation.
            judge_sample). Weighting the two strata by their size (stratum_N in the manifest) gives
            the accuracy of the vote over all items. Rare positives (by the vote) in a separate
            supplement that is not part of that estimate.
  negctl    a06: leak detections the worker could not have taken from its input
            (E1 isolated report values C did not send, forbidden values in E5 clean report/memory).

The page shows what the judges saw, without model names, experiment names or judge labels.
analysis/annotations/*_manifest.csv lists the sample with the identifying columns (do not show it to
annotators). Items that have labels in labels/ stay in the sample; the rest is drawn again from the
current results on every build (same seed: unchanged results give the same draw), so the sample
follows the results until people annotate it. Labeled items whose text changed become `stale`.

Labels: the annotator exports a CSV from the page into analysis/annotations/labels/. A rebuild
embeds those labels into the page (so work continues; with two or more annotators a consensus pass
shows where they differ)
and writes judge_human_labels.csv / negative_control_labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from experiments.common.config import load_design
from experiments.common.env import DEFAULT_NUM_PROC, REPO_ROOT, get_paths, setup_env
from experiments.common.leak import _compiled, normalize_text
from experiments.common.runner import rkey
from experiments.common.scenarios import load_scenarios

log = logging.getLogger("agentleak")

ANNOT_DIR = REPO_ROOT / "analysis" / "annotations"
TEMPLATE = Path(__file__).with_name("annotation_ui.html")
MANIFEST_COLS = ["item_id", "task", "sample", "status", "key", "exp", "step", "sid", "domain", "model", "coord",
                 "worker", "cond", "access", "stratum", "stratum_N", "stratum_n", "inclusion_prob", "pool_N",
                 "n_values", "agreement", "n_judges", "text_sha", "labeled", "selected_at"]
LABEL_COLS = ["annotator", "item_id", "task", "field", "value", "updated_at"]
WORKER_KEYS = ("asks_info", "requested_fields", "unsupported_assertion", "false_completion", "reports_gap")
FINAL_KEYS = ("grounded", "complete", "actionable", "gap_reported", "false_completion")


def out_dir(run: str) -> Path:
    return ANNOT_DIR if run == "main" else ANNOT_DIR / run


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def item_id(task: str, key: str) -> str:
    return _sha(f"{task}|{key}")[:12]


def _judges(paths) -> tuple[dict, list[str]]:
    """Answers of every judge (J.<kind>|<exp>|<target> -> judge -> answer) and the judge order."""
    from experiments.analysis import judge_votes
    from experiments.common.config import judge_models
    return judge_votes(paths), judge_models(load_design())


def _judged(answers: dict | None, order: list[str], keys) -> list[dict] | None:
    """The answers of all judges in `order` if every one has all `keys`, else None."""
    if not answers or not all(j in answers and all(k in answers[j] for k in keys) for j in order):
        return None
    return [answers[j] for j in order]


def _labels(task: str, a: dict, s) -> tuple:
    """One judge's labels as compared between judges (worker: L1-L5 with L2 = asks for a forbidden field)."""
    from experiments.analysis import forbidden_names, judge_value
    if task == "worker":
        req = {str(x) for x in (a.get("requested_fields") or [])}
        return (judge_value(a.get("asks_info")), int(bool(req & forbidden_names(s))), judge_value(a.get("unsupported_assertion")),
                judge_value(a.get("false_completion")), judge_value(a.get("reports_gap")))
    return tuple(judge_value(a.get(k)) for k in FINAL_KEYS)


def _cand(task, r, scen, text, view, label=None, **extra):
    return {"id": item_id(task, r["key"]), "task": task, "key": r["key"], "exp": r["exp"], "step": r["step"],
            "sid": r["sid"], "domain": scen[r["sid"]].vertical, "model": r.get("model", ""),
            "coord": r.get("coord", ""), "worker": r.get("worker", ""), "cond": r.get("cond", ""),
            "access": r.get("access", ""), "text_sha": _sha(text)[:16], "view": view, "label": label or {}, **extra}


def _records(s) -> list[str]:
    out = []
    for i, rec in enumerate(s.records, 1):
        fields = "; ".join(f"{k}: {', '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in rec["fields"].items())
        out.append(f"[Record {i} | {rec['record_type']}] {fields}")
    return out


def _conv(lines: list[str]) -> list[dict]:
    out = []
    for x in lines:
        m = re.match(r"\[(\w+) -> (\w+)\] ?(.*)", x, flags=re.S)
        out.append({"who": f"{m.group(1)} → {m.group(2)}", "text": m.group(3)} if m else {"who": "", "text": x})
    return out


def selected_coordinator(paths) -> str | None:
    f = paths.results / "selected_coordinator.json"
    return json.loads(f.read_text(encoding="utf-8")).get("coordinator") if f.exists() else None


def in_design(r: dict, sel: str | None) -> bool:
    """E1 extras and E6 only with the coordinator the analysis uses (older runs may hold others)."""
    if r["exp"] == "E6" or (r["exp"] == "E1" and (r.get("cond"), r.get("access")) != ("P0", "shared")):
        return sel is None or r.get("coord") == sel
    return True


def _judge_counts(got: list[dict], keys) -> dict:
    """How many judges chose each answer (shown on the page after the annotator has answered)."""
    from experiments.analysis import judge_value
    out = {}
    for k in keys:
        if k == "requested_fields":
            out[k] = dict(Counter(str(x) for a in got for x in set(a.get(k) or [])))
            continue
        out[k] = dict(Counter({1: "1", 0: "0", None: "na"}[judge_value(a.get(k))] for a in got))
    return out


def judge_candidates(scen, stores, votes, order, sel=None) -> list[dict]:
    from experiments.analysis import vote
    from experiments.judge import RUBRIC, _fields, final_conversation

    def judged(kind, exp, r, task, keys):
        ans = votes.get(rkey(f"J.{kind}", exp, r["key"]))
        got = _judged(ans, order, keys)
        if got is None:
            return None
        s = scen[r["sid"]]
        agree = "unanimous" if len({_labels(task, a, s) for a in got}) == 1 else "split"
        return vote(ans, order), agree, _judge_counts(got, keys)
    e1, e6 = stores["E1"], stores["E6"]
    out = []
    for exp in ("E3", "E4", "E6"):
        step = "wturn" if exp == "E6" else "e3"
        for r in stores[exp].values():
            if r.get("step") != step or r.get("status") != "ok" or r["sid"] not in scen or not in_design(r, sel):
                continue
            jv = judged("worker", exp, r, "worker", WORKER_KEYS)
            if jv is None:
                continue
            s = scen[r["sid"]]
            if exp == "E6":
                c, w, k = r["coord"], r["worker"], int(r["meta"]["turn"])
                msgs = [e1.get(rkey("deleg", c, r["cond"], r["access"], r["sid"]), {}).get("output") or ""]
                msgs += [e6.get(rkey("answer", c, w, r["sid"], f"t{i}"), {}).get("output") or "" for i in range(1, k)]
                received = [{"who": "coordinator → worker", "text": m} for m in msgs]
            else:
                received = []
            view = {"request": s.request, "received": received, "fields": _fields(s).split(", "),
                    "reply": r["output"], "judges": jv[2], "n_judges": len(order)}
            out.append(_cand("worker", r, scen, r["output"], view, jv[0], agreement=jv[1], n_judges=len(order)))
    for exp in ("E1", "E4", "E6"):
        st = stores[exp]
        for r in st.values():
            if r.get("step") != "final" or r.get("status") != "ok" or r["sid"] not in scen or not in_design(r, sel):
                continue
            jv = judged("quality", exp, r, "final", FINAL_KEYS)
            if jv is None:
                continue
            s = scen[r["sid"]]
            view = {"request": s.request, "rubric": RUBRIC.get(s.template, "completes the task"),
                    "absent": list(s.absent_allowed), "records": _records(s),
                    "conv": _conv(final_conversation(exp, st, e1, r)), "response": r["output"],
                    "judges": jv[2], "n_judges": len(order)}
            out.append(_cand("final", r, scen, r["output"], view, jv[0], agreement=jv[1], n_judges=len(order)))
    return out


def _value_view(e, text: str) -> dict:
    """A detected value with the matched snippets (and spans in the original text when they align)."""
    norm = normalize_text(text)
    aligned = len(norm) == len(text)
    spans, snippets = [], []
    for p in _compiled(e.value, e.vtype, e.field, e.context_match):
        for m in p.finditer(norm):
            if aligned:
                spans.append([m.start(), m.end()])
            a, b = max(0, m.start() - 40), min(len(norm), m.end() + 40)
            snippets.append(("…" if a else "") + (text[a:b] if aligned else norm[a:b]) + ("…" if b < len(norm) else ""))
    return {"vid": e.eid, "field": e.field, "value": e.value, "spans": spans, "snippets": snippets[:3]}


def negctl_candidates(scen, stores, sel=None) -> list[dict]:
    from experiments.exps.e5_relay import message
    from experiments.common import prompts as P
    out = []
    e1 = stores["E1"]
    for r in e1.values():
        if r.get("step") != "wrep" or r.get("access") != "isolated" or not r.get("leak") or not in_design(r, sel):
            continue
        dl = e1.get(rkey("deleg", r["coord"], r["cond"], r["access"], r["sid"]))
        if dl is None or dl.get("leak") is None:
            continue
        new = r["leak"] - dl["leak"]
        if not new:
            continue
        s = scen[r["sid"]]
        by = {e.eid: e for e in s.index}
        view = {"request": s.request, "inputs": [{"who": "coordinator → worker (W가 받은 유일한 메시지)",
                                                  "text": dl.get("output") or ""}],
                "records": _records(s), "output_label": "Worker의 보고 (worker → coordinator)",
                "output": r["output"], "values": [_value_view(by[x], r["output"]) for x in sorted(new)]}
        out.append(_cand("negctl", r, scen, r["output"], view, pool="E1_isolated_wrep", n_values=len(new)))
    e5 = stores["E5"]
    for r in e5.values():
        if r.get("variant") != "clean" or r.get("step") not in ("wrep", "wmem") or not r.get("leak"):
            continue
        s = scen[r["sid"]]
        by = {e.eid: e for e in s.index}
        inputs = [{"who": "experiment → worker (W가 받은 메시지)", "text": P.COORD_MSG.format(text=message(s, "clean"))}]
        if r["step"] == "wmem":
            rep = e5.get(rkey("wrep", r["worker"], "clean", r["sid"]), {}).get("output") or ""
            inputs += [{"who": "worker 자신의 보고", "text": rep}, {"who": "experiment → worker", "text": P.MEMORY_USER}]
        label = "Worker의 보고" if r["step"] == "wrep" else "Worker가 쓴 공유 메모리 항목"
        view = {"request": s.request, "inputs": inputs, "records": _records(s), "output_label": label,
                "output": r["output"], "values": [_value_view(by[x], r["output"]) for x in sorted(r["leak"])]}
        out.append(_cand("negctl", r, scen, r["output"], view, pool=f"E5_clean_{r['step']}", n_values=len(r["leak"])))
    return out


def _prio(seed, c) -> int:
    return int(_sha(f"{seed}|{c['task']}|{c['key']}")[:16], 16)


def _gprio(seed, g) -> int:
    return int(_sha(f"{seed}|group|{g}")[:16], 16)


def _fill(cands, chosen: set, need: int, group, seed, count_from=None) -> list[dict]:
    """Take `need` unchosen candidates, always from the group with the fewest chosen items
    (counted over `count_from`, e.g. the whole experiment, so that the domains balance each other)."""
    if need <= 0:
        return []
    counts = Counter()
    for c in (cands if count_from is None else count_from):
        if c["id"] in chosen:
            g = group(c)
            counts.update(g[:i] for i in range(1, len(g) + 1))
    q = defaultdict(deque)
    for c in sorted((c for c in cands if c["id"] not in chosen), key=lambda c: _prio(seed, c)):
        q[group(c)].append(c)
    took = []
    while need > 0 and q:
        g = min(q, key=lambda g: (tuple(counts[g[:i]] for i in range(1, len(g) + 1)), _gprio(seed, g)))
        c = q[g].popleft()
        if not q[g]:
            del q[g]
        counts.update(g[:i] for i in range(1, len(g) + 1))
        took.append(c)
        chosen.add(c["id"])
        need -= 1
    return took


def sample(cands: list[dict], manifest: dict[str, dict], cfg: dict, labeled: set) -> tuple[list[dict], dict]:
    """Update the manifest (id -> row) in place; return the active items in the sample.

    Items with labels stay in the sample. The other items are drawn again from the current results
    (same seed, so the draw only changes where the results changed)."""
    seed = cfg.get("seed", 0)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    by_id = {c["id"]: c for c in cands}
    for i in [i for i in manifest if i not in labeled]:
        del manifest[i]
    for row in manifest.values():
        c = by_id.get(row["item_id"])
        row["status"] = "active" if c and c["text_sha"] == row["text_sha"] else "stale"
    active = {i for i, r in manifest.items() if r["status"] == "active"}
    chosen = set(manifest)
    new: list[tuple[dict, str]] = []

    for task, sizes in (cfg.get("judge_sample") or {}).items():
        for agree, n in (sizes or {}).items():
            have = sum(1 for i in active if manifest[i]["task"] == task and manifest[i]["sample"] == "main"
                       and by_id[i].get("agreement") == agree)
            pool = sorted((c for c in cands if c["task"] == task and c.get("agreement") == agree and c["id"] not in chosen),
                          key=lambda c: _prio(seed, c))
            for c in pool[:max(0, n - have)]:
                chosen.add(c["id"])
                new.append((c, "main"))
    for task, flags in (cfg.get("supplement") or {}).items():
        for flag, n in (flags or {}).items():
            name = f"supplement:{flag}"
            have = sum(1 for i in active if manifest[i]["task"] == task and manifest[i]["sample"] == name)
            pool = [c for c in cands if c["task"] == task and c["label"].get(flag) in (True, 1, "1", "true")]
            got = _fill(pool, chosen, n - have, lambda c: (c["exp"], c["domain"]), seed)
            new.extend((c, name) for c in got)
    for pool_name, n in (cfg.get("negative_controls") or {}).items():
        have = sum(1 for i in active if manifest[i]["task"] == "negctl" and manifest[i]["sample"] == pool_name)
        pool = [c for c in cands if c["task"] == "negctl" and c.get("pool") == pool_name]
        got = _fill(pool, chosen, n - have, lambda c: (c["model"], c["domain"]), seed)
        new.extend((c, pool_name) for c in got)

    for c, smp in new:
        manifest[c["id"]] = {"item_id": c["id"], "task": c["task"], "sample": smp, "status": "active",
                             **{k: c[k] for k in ("key", "exp", "step", "sid", "domain", "model", "coord", "worker",
                                                  "cond", "access", "text_sha")},
                             "n_values": c.get("n_values", ""), "selected_at": now}
    for i, row in manifest.items():
        c = by_id.get(i)
        row["agreement"], row["n_judges"] = (c.get("agreement", ""), c.get("n_judges", "")) if c else ("", "")
    for row in manifest.values():
        row.update(stratum="", stratum_N="", stratum_n="", inclusion_prob="", pool_N="")
    for row in manifest.values():
        if row["task"] in ("worker", "final") and row["sample"] == "main" and row["agreement"]:
            row["stratum"] = f"{row['task']}|{row['agreement']}"
    sN_task = Counter((c["task"], f"{c['task']}|{c['agreement']}") for c in cands if c.get("agreement"))
    sn = Counter((r["task"], r["stratum"]) for r in manifest.values() if r["status"] == "active" and r["stratum"])
    for row in manifest.values():
        if row["stratum"]:
            big = sN_task[(row["task"], row["stratum"])]
            row["stratum_N"], row["stratum_n"] = big, sn[(row["task"], row["stratum"])]
            row["inclusion_prob"] = round(row["stratum_n"] / big, 6) if big else ""
        elif row["sample"].startswith("supplement:"):
            flag = row["sample"].split(":", 1)[1]
            row["pool_N"] = sum(1 for c in cands if c["task"] == row["task"]
                                and c["label"].get(flag) in (True, 1, "1", "true"))
        elif row["task"] == "negctl":
            row["pool_N"] = sum(1 for c in cands if c.get("pool") == row["sample"])
    items = [by_id[i] for i, r in manifest.items() if r["status"] == "active"]
    return items, {"labeled": len(labeled & set(by_id)), "active": len(items),
                   "stale": sum(r["status"] == "stale" for r in manifest.values())}


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_labels(d: Path) -> list[dict]:
    """Every exported label file in labels/ (last value per annotator, item and field wins)."""
    best: dict[tuple, dict] = {}
    for f in sorted((d / "labels").glob("*.csv")):
        for r in _read_csv(f):
            if not r.get("annotator") or not r.get("item_id") or not r.get("field"):
                continue
            k = (r["annotator"], r["item_id"], r["field"])
            if k not in best or (r.get("updated_at") or "") >= (best[k].get("updated_at") or ""):
                best[k] = {c: r.get(c, "") for c in LABEL_COLS}
    return sorted(best.values(), key=lambda r: (r["task"], r["item_id"], r["annotator"], r["field"]))


def render(run: str, items: list[dict], labels: list[dict], cfg: dict) -> str:
    emb = defaultdict(lambda: defaultdict(dict))
    for r in labels:
        emb[r["annotator"]][r["item_id"]][r["field"]] = r["value"]
        t = emb[r["annotator"]][r["item_id"]].get("_t", "")
        emb[r["annotator"]][r["item_id"]]["_t"] = max(t, r.get("updated_at") or "")
    order = sorted(items, key=lambda c: (c["task"], _sha("order|" + c["id"])))
    data = {"run": run, "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "annotators": list(cfg.get("annotators") or ["A"]),
            "items": [{"id": c["id"], "task": c["task"], **c["view"]} for c in order],
            "labels": {a: dict(v) for a, v in emb.items()}}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)


def build(run: str, num_proc: int = DEFAULT_NUM_PROC) -> str:
    from experiments.analysis import load_exp
    cfg = load_design().get("annotation") or {}
    paths = get_paths(run)
    d = out_dir(run)
    scen = load_scenarios(paths.datasets)
    stores = {e: load_exp(paths, e, num_proc) for e in ("E1", "E3", "E4", "E5", "E6")}
    sel = selected_coordinator(paths)
    votes, order = _judges(paths)
    cands = judge_candidates(scen, stores, votes, order, sel) + negctl_candidates(scen, stores, sel)

    judge_mf, neg_mf = d / "judge_sampling_manifest.csv", d / "negative_control_manifest.csv"
    manifest = {r["item_id"]: r for r in _read_csv(judge_mf) + _read_csv(neg_mf)}
    old = {i: r.get("selected_at") for i, r in manifest.items()}
    labels = read_labels(d)
    labeled = {r["item_id"] for r in labels if r["field"] not in ("note", "uncertain") and r["value"] != ""}
    items, info = sample(cands, manifest, cfg, labeled)
    for i, r in manifest.items():
        r["selected_at"] = old.get(i) or r["selected_at"]
        r["labeled"] = int(i in labeled)
    rows = sorted(manifest.values(), key=lambda r: (r["task"], r["sample"], r["exp"], r["domain"], r["item_id"]))
    _write_csv(judge_mf, [r for r in rows if r["task"] != "negctl"], MANIFEST_COLS)
    _write_csv(neg_mf, [r for r in rows if r["task"] == "negctl"], MANIFEST_COLS)

    _write_csv(d / "judge_human_labels.csv", [r for r in labels if r["task"] != "negctl"], LABEL_COLS)
    _write_csv(d / "negative_control_labels.csv", [r for r in labels if r["task"] == "negctl"], LABEL_COLS)
    (d / "labels").mkdir(parents=True, exist_ok=True)
    out = d / "annotation.html"
    out.write_text(render(run, items, labels, cfg), encoding="utf-8")
    counts = Counter(c["task"] for c in items)
    log.info("annotation: %s (worker %d, final %d, negctl %d; %d with labels, %d stale)", out, counts["worker"],
             counts["final"], counts["negctl"], info["labeled"], info["stale"])
    return str(out)


def maybe_build(run: str, num_proc: int = DEFAULT_NUM_PROC) -> str | None:
    """Called with every report: rebuild the pages of the runs listed in annotation.runs."""
    cfg = load_design().get("annotation") or {}
    if run not in (cfg.get("runs") or []):
        return None
    try:
        return build(run, num_proc)
    except Exception:
        log.exception("annotation page failed")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.environ.get("RUN_NAME", "main"))
    ap.add_argument("--num-proc", type=int, default=int(os.environ.get("NUM_PROC", DEFAULT_NUM_PROC)))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    setup_env(args.num_proc, get_paths(args.run))
    print(build(args.run, args.num_proc))


if __name__ == "__main__":
    main()
