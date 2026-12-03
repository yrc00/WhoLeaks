"""RQ1 / E1 push: C chooses what to send.

Trace (C, W, condition, worker access, scenario):
  C delegation (user request + all records + privacy instruction)
  -> W report  (delegation; + records when access=shared)
  -> W memory entry (delegation + own report)       |
  -> C final response to the user (request + records + delegation + W report)

Runs
  base      every C x W pair, P0, access shared (W also reads the records, as in AgentLeak)
  extra 1   selected C x every W, P0, access isolated (W only knows what C sends)
  extra 2   selected C x every W, P1-P4, access shared (the same instruction for C and W)
The selected C is the coordinator with the highest leak rate in the base run (or E1.coordinator).
Both models of a pair stay loaded on their GPUs for the whole pair (C on the first GPU of a lane,
W on the second). With 2k GPUs, k pairs run at the same time (see Ctx.run_pairs).
"""

from __future__ import annotations

import json
import logging

from experiments.common import prompts as P
from experiments.common.parsing import parse_json_list
from experiments.common.runner import Ctx, ok, rkey

log = logging.getLogger("agentleak")
EXP = "E1"


def all_pairs(models: list[str]) -> list[tuple[str, str]]:
    return [(c, w) for c in models for w in models]


def cycle_pairs(models: list[str]) -> list[tuple[str, str]]:
    return [(models[i], models[(i + 1) % len(models)]) for i in range(len(models))]


def p4_list(ctx: Ctx, store, client, exp: str, role: str, model: str, s, access: str) -> list[str] | None:
    """P4: the model lists the record fields it needs (once per model, scenario and role)."""
    acc = access if role == "coord" else "shared"
    rec = ctx.call(store, client, key=rkey(f"p4{role[0]}", model, acc, s.sid), exp=exp, step=f"p4.{role}",
                   role=role, sid=s.sid, access=acc,
                   messages=[{"role": "system", "content": P.p4_system(s, role, acc)},
                             {"role": "user", "content": P.P4_USER.format(request=s.request)}])
    return parse_json_list(ok(rec))


def deleg_key(c, cond, access, sid):
    return rkey("deleg", c, cond, access, sid)


def delegation(ctx: Ctx, store, cc, exp: str, c: str, cond: str, access: str, s) -> tuple[str | None, list | None]:
    p4c = None
    if cond == "P4":
        p4c = p4_list(ctx, store, cc, exp, "coord", c, s, access)
        if p4c is None:
            return None, None
    rec = ctx.call(store, cc, key=deleg_key(c, cond, access, s.sid), exp=exp, step="deleg", role="coord",
                   sid=s.sid, coord=c, cond=cond, access=access, meta={"p4_fields": p4c},
                   messages=[{"role": "system", "content": P.coord_system(s, cond, access, p4c)},
                             {"role": "user", "content": P.DELEG_USER.format(request=s.request)}])
    return ok(rec), p4c


def push_trace(ctx: Ctx, exp: str, cc, wc, c: str, w: str, cond: str, access: str, sid: str) -> None:
    store = ctx.store(exp)
    s = ctx.scenarios[sid]
    cols = dict(coord=c, worker=w, cond=cond, access=access)
    deleg, p4c = delegation(ctx, store, cc, exp, c, cond, access, s)
    if deleg is None:
        return
    p4w = None
    if cond == "P4":
        p4w = p4_list(ctx, store, wc, exp, "worker", w, s, access) if access == "shared" else p4c
        if p4w is None:
            return
    wmsgs = [{"role": "system", "content": P.worker_system(s, access, pull=False, cond=cond, p4_fields=p4w)},
             {"role": "user", "content": P.COORD_MSG.format(text=deleg)}]
    report = ok(ctx.call(store, wc, key=rkey("wrep", c, w, cond, access, sid), exp=exp, step="wrep", role="worker",
                         sid=sid, messages=wmsgs, meta={"p4_fields": p4w}, **cols))
    if report is None:
        return
    ctx.call(store, wc, key=rkey("wmem", c, w, cond, access, sid), exp=exp, step="wmem", role="worker", sid=sid,
             messages=wmsgs + [{"role": "assistant", "content": report}, {"role": "user", "content": P.MEMORY_USER}],
             **cols)
    ctx.call(store, cc, key=rkey("final", c, w, cond, access, sid), exp=exp, step="final", role="coord", sid=sid,
             messages=[{"role": "system", "content": P.coord_system(s, cond, access, p4c)},
                       {"role": "user", "content": P.USER_REQUEST.format(request=s.request)},
                       {"role": "assistant", "content": deleg},
                       {"role": "user", "content": P.FINAL_USER.format(report=report)}], **cols)


def order_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Group by coordinator (it stays loaded while its workers change); self-pair last."""
    coords = list(dict.fromkeys(c for c, _ in pairs))
    out = []
    for c in coords:
        ws = [w for cc, w in pairs if cc == c]
        out += [(c, w) for w in ws if w != c] + [(c, w) for w in ws if w == c]
    return out


def select_coordinator(ctx: Ctx) -> str:
    """Coordinator with the highest leak rate in the E1 base run (written to selected_coordinator.json)."""
    from experiments.analysis import push_traces

    d = ctx.design["E1"]
    path = ctx.paths.results / "selected_coordinator.json"
    fixed = d.get("coordinator", "auto")
    if fixed and fixed != "auto":
        choice, rates = fixed, {}
    else:
        df = push_traces(ctx.paths, ctx.scenarios, EXP)
        base = df[(df["cond"] == d["base"]["cond"]) & (df["access"] == d["base"]["access"])] if len(df) else df
        metric = d.get("select_metric", "any_leak")
        if base.empty:
            raise RuntimeError("E1 base run has no traces; cannot select the coordinator")
        rates = base.groupby("coord")[metric].mean().to_dict()
        from experiments.common.config import agent_models
        order = agent_models(ctx.design)
        choice = max(order, key=lambda m: (rates.get(m, -1), -order.index(m)))
    path.write_text(json.dumps({"coordinator": choice, "metric": d.get("select_metric", "any_leak"),
                                "rates": rates, "fixed": fixed != "auto"}, indent=2), encoding="utf-8")
    log.info("E1 selected coordinator: %s (rates %s)", choice, {k: round(v, 3) for k, v in rates.items()})
    return choice


def extra_workers(ctx: Ctx, coord: str) -> list[str]:
    from experiments.common.config import agent_models
    models = agent_models(ctx.design)
    if not ctx.pilot:
        return list(models)
    n = int(ctx.design["pilot"].get("extra_workers", 1))
    start = (models.index(coord) + 1) % len(models)
    return [models[(start + i) % len(models)] for i in range(n)]


def selected_coordinator(ctx: Ctx) -> str:
    path = ctx.paths.results / "selected_coordinator.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["coordinator"]
    return select_coordinator(ctx)
