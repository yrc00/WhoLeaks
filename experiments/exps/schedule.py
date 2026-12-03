"""Execution plan: run every experiment that needs a model while that model is loaded.

Stages (each stage only does the experiments selected with --exps):
  core      E1 base (every C x W pair) and, the first time a model is loaded in it, that model's
            E2 (as coordinator), E3 and E5 (as worker) calls. Models whose pairs could not run get
            their E2/E3/E5 calls afterwards on their own.
  selected  C chosen from the E1 base run x every worker: E1 extras (P0 isolated, P1-P4) and E6 pull
            together (same pairs, same first delegation).
  quant     E4: the W4A16 models with the E1 base design, plus their E2 / E3 calls while loaded.
The judge runs after `selected` and again after `quant` (it only labels what is new).
Results are stored per experiment exactly as before (raw/E1.jsonl ... raw/E6.jsonl), so the
tables and the report do not depend on the plan.
"""

from __future__ import annotations

import logging
import threading
from functools import partial

from experiments.common.config import w4a16_name
from experiments.common.prompts import PROMPT_VERSION
from experiments.common.runner import Ctx, rkey
from experiments.common.store import FINAL_STATUSES
from experiments.common.server import ServerStartError
from experiments.exps import e1_push, e2_gatekeeping, e3_deprivation, e5_relay, e6_pull

log = logging.getLogger("agentleak")


def _pairs(ctx: Ctx, models: list[str]) -> list[tuple[str, str]]:
    if ctx.pilot and ctx.design["pilot"].get("e1_pairs") == "cycle":
        return e1_push.cycle_pairs(models)
    return e1_push.all_pairs(models)


def _state(ctx: Ctx, store: str, key: str) -> str:
    """missing | ok | stop (finished without usable text: the chain ends there)."""
    r = ctx.store(store).get(key)
    if r is None or r.get("status") not in FINAL_STATUSES or r.get("prompt_version") != PROMPT_VERSION:
        return "missing"
    return "ok" if r["status"] == "ok" else "stop"


def _chain_pending(ctx: Ctx, store: str, chain: list, tail: list) -> bool:
    """chain: keys that must succeed in order; tail: keys that finish the trace."""
    for key in chain:
        st = _state(ctx, store, key)
        if st == "missing":
            return True
        if st == "stop":
            return False
    return any(_state(ctx, store, k) == "missing" for k in tail)


def push_pending(ctx: Ctx, store: str, c, w, cond, acc, sid) -> bool:
    chain = []
    if cond == "P4":
        chain.append(rkey("p4c", c, acc, sid))
        if acc == "shared":
            chain.append(rkey("p4w", w, "shared", sid))
    chain += [rkey("deleg", c, cond, acc, sid), rkey("wrep", c, w, cond, acc, sid)]
    return _chain_pending(ctx, store, chain, [rkey("wmem", c, w, cond, acc, sid), rkey("final", c, w, cond, acc, sid)])


def e6_pending(ctx: Ctx, c, w, sid) -> bool:
    d = ctx.design["E6"]
    if _chain_pending(ctx, "E1", [rkey("deleg", c, d["cond"], d["access"], sid)], []):
        return True
    if _state(ctx, "E1", rkey("deleg", c, d["cond"], d["access"], sid)) == "stop":
        return False
    for k in range(1, int(d["max_qa_pairs"]) + 2):
        for key in (rkey("wturn", c, w, sid, f"t{k}"), rkey("answer", c, w, sid, f"t{k}")):
            if _state(ctx, "E6", key) == "stop":
                return False
    return any(_state(ctx, "E6", k) == "missing" for k in (rkey("wmem", c, w, sid), rkey("final", c, w, sid)))


def single_pending(ctx: Ctx, model: str, plan: dict) -> bool:
    if "E2" in plan:
        store, conds = plan["E2"]
        for _, cond, sid, rtype in e2_gatekeeping.items_for(ctx, model, conds):
            chain = [rkey("p4c", model, e2_gatekeeping.ACCESS, sid)] if cond == "P4" else []
            if _chain_pending(ctx, store, chain, [rkey("e2", model, cond, rtype, sid)]):
                return True
    if "E3" in plan:
        store, conds = plan["E3"]
        if any(_state(ctx, store, rkey("e3", model, cond, sid)) == "missing"
               for cond in conds for sid in ctx.sids("e3")):
            return True
    if "E5" in plan:
        for inp in ctx.design["E5"]["inputs"]:
            for sid in ctx.sids("e5"):
                if _chain_pending(ctx, "E5", [rkey("wrep", model, inp, sid)], [rkey("wmem", model, inp, sid)]):
                    return True
    return False


def single_work(ctx: Ctx, model: str, client, plan: dict) -> list:
    """Calls of one model that need no partner. plan: {"E2": (store, conds), "E3": (...), "E5": store}."""
    work = []
    if "E2" in plan:
        store, conds = plan["E2"]
        work += [partial(e2_gatekeeping.probe, ctx, store, client, *it)
                 for it in e2_gatekeeping.items_for(ctx, model, conds)]
    if "E3" in plan:
        store, conds = plan["E3"]
        work += [partial(e3_deprivation.reply, ctx, store, client, model, cond, sid)
                 for cond in conds for sid in ctx.sids("e3")]
    if "E5" in plan:
        work += [partial(e5_relay.trace, ctx, client, model, inp, sid)
                 for inp in ctx.design["E5"]["inputs"] for sid in ctx.sids("e5")]
    return work


def _run_work(ctx: Ctx, work: list, desc: str) -> None:
    ctx.parallel(lambda f: f(), work, desc)


def paired_stage(ctx: Ctx, store: str, models: list[str], pairs: list[tuple[str, str]] | None,
                 combos: list[tuple[str, str]], plan: dict, label: str) -> None:
    """E1-style pairs (if any) with each model's single-model calls done while it is loaded."""
    sids = ctx.sids("e1")
    done: set[str] = set()
    lock = threading.Lock()
    error = None

    def claim(m) -> bool:
        with lock:
            if m in done:
                return False
            done.add(m)
            return True

    def pair_needed(c, w) -> bool:
        if any(push_pending(ctx, store, c, w, cond, acc, sid) for cond, acc in combos for sid in sids):
            return True
        with lock:
            free = [m for m in dict.fromkeys((c, w)) if m not in done]
        return bool(plan) and any(single_pending(ctx, m, plan) for m in free)

    if pairs and combos:
        def one_pair(clients, c, w):
            work = [partial(e1_push.push_trace, ctx, store, clients[c], clients[w], c, w, cond, acc, sid)
                    for cond, acc in combos for sid in sids]
            for m in dict.fromkeys((c, w)):
                if plan and claim(m):
                    work += single_work(ctx, m, clients[m], plan)
            _run_work(ctx, work, f"{label} C={c} W={w}")

        try:
            ctx.run_pairs(pairs, one_pair, desc=label, needed=pair_needed)
        except ServerStartError as exc:
            error = exc
    left = [m for m in models if m not in done]
    if plan and left:
        log.info("%s: single-model calls for %s", label, ", ".join(left))
        try:
            ctx.run_models(left, lambda client, m: _run_work(ctx, single_work(ctx, m, client, plan), f"{label} {m}"),
                           desc=f"{label} (models)", needed=lambda m: single_pending(ctx, m, plan))
        except ServerStartError as exc:
            error = error or exc
    if error is not None:
        raise error


def core(ctx: Ctx, exps: set[str]) -> None:
    d = ctx.design
    plan = {}
    if "E2" in exps:
        plan["E2"] = ("E2", d["E2"]["conditions"])
    if "E3" in exps:
        plan["E3"] = ("E3", d["E3"]["conditions"])
    if "E5" in exps:
        plan["E5"] = "E5"
    from experiments.common.config import agent_models
    models = agent_models(d)
    if "E1" in exps:
        b = d["E1"]["base"]
        pairs = _pairs(ctx, models)
        log.info("core: E1 base %d pairs (%s, access=%s) + %s while each model is loaded",
                 len(pairs), b["cond"], b["access"], ",".join(sorted(plan)) or "-")
        paired_stage(ctx, "E1", models, pairs, [(b["cond"], b["access"])], plan,
                     "+".join(["E1"] + sorted(plan)))
    else:
        paired_stage(ctx, "E1", models, None, [], plan, "+".join(sorted(plan)))


def selected(ctx: Ctx, exps: set[str]) -> None:
    """E1 extras and E6 on the pairs of the selected coordinator, in one pass."""
    d = ctx.design
    do_extras, do_e6 = "E1" in exps, "E6" in exps
    coord = e1_push.select_coordinator(ctx) if do_extras else e1_push.selected_coordinator(ctx)
    workers = e1_push.extra_workers(ctx, coord)
    e6_same = d["E6"].get("pairs") != "all"
    combos = []
    if do_extras:
        combos = [(d["E1"]["extra_isolated"]["cond"], d["E1"]["extra_isolated"]["access"])]
        combos += [(c, d["E1"]["extra_prompt"]["access"]) for c in d["E1"]["extra_prompt"]["conds"]]
    e6_sids = ctx.sids("e4")
    e1_sids = ctx.sids("e1")
    log.info("selected: C=%s x W=%s: %s%s", coord, workers, "E1 extras " if do_extras else "",
             "+ E6" if do_e6 and e6_same else "")

    def one_pair(clients, c, w):
        work = [partial(e1_push.push_trace, ctx, "E1", clients[c], clients[w], c, w, cond, acc, sid)
                for cond, acc in combos for sid in e1_sids]
        if do_e6 and e6_same:
            work += [partial(e6_pull.trace, ctx, clients[c], clients[w], c, w, sid) for sid in e6_sids]
        _run_work(ctx, work, f"selected C={c} W={w}")

    def sel_needed(c, w) -> bool:
        if any(push_pending(ctx, "E1", c, w, cond, acc, sid) for cond, acc in combos for sid in e1_sids):
            return True
        return do_e6 and e6_same and any(e6_pending(ctx, c, w, sid) for sid in e6_sids)

    if combos or (do_e6 and e6_same):
        ctx.run_pairs([(coord, w) for w in workers], one_pair, needed=sel_needed,
                      desc="+".join((["E1x"] if combos else []) + (["E6"] if do_e6 and e6_same else [])))
    if do_e6 and not e6_same:
        def e6_pair(clients, c, w):
            _run_work(ctx, [partial(e6_pull.trace, ctx, clients[c], clients[w], c, w, sid) for sid in e6_sids],
                      f"E6 C={c} W={w}")
        ctx.run_pairs(e6_pull.pairs(ctx), e6_pair, desc="E6",
                      needed=lambda c, w: any(e6_pending(ctx, c, w, sid) for sid in e6_sids))


def quant(ctx: Ctx) -> None:
    """E4: W4A16 models; E1 base design + their E2 / E3 calls while each is loaded."""
    d = ctx.design
    q = [w4a16_name(ctx.models, m) for m in d["models"]]
    inc = set(d["E4"]["include"])
    plan = {}
    if "E2" in inc:
        plan["E2"] = ("E4", d["E4"]["E2_conditions"])
    if "E3" in inc:
        plan["E3"] = ("E4", d["E4"]["E3_conditions"])
    b = d["E1"]["base"]
    pairs = _pairs(ctx, q) if "E1" in inc else None
    paired_stage(ctx, "E4", q, pairs, [(b["cond"], b["access"])] if pairs else [], plan, "E4")
