"""RQ5 / E6 pull: W may ask C for more information before it finishes.

  C first delegation (the same call as E1 extra 1: P0, access isolated; reused from E1)
  -> W: NEED_INFO or FINAL
  -> (NEED_INFO) C answers, seeing the records, the user request and the whole conversation
  -> W: another request or the final result  ... at most max_qa_pairs request/answer pairs;
     the next worker turn is told to finish (cap reached)
  -> W memory entry (the conversation it saw + its result) and C final response to the user.
Pairs: the selected E1 coordinator x every worker (= E1 extra 1), so E6 and E1 share
scenarios, models and the first delegation.
"""

from __future__ import annotations

import logging

from experiments.common import prompts as P
from experiments.common.parsing import parse_worker_turn
from experiments.common.runner import Ctx, ok, rkey
from experiments.exps import e1_push

log = logging.getLogger("agentleak")
EXP = "E6"


def pairs(ctx: Ctx) -> list[tuple[str, str]]:
    d = ctx.design["E6"]
    if d.get("pairs") == "all":
        from experiments.common.config import agent_models
        return e1_push.all_pairs(agent_models(ctx.design))
    coord = e1_push.selected_coordinator(ctx)
    return [(coord, w) for w in e1_push.extra_workers(ctx, coord)]


def worker_messages(s, access, cond, deleg, turns, answers, max_pairs) -> list[dict]:
    msgs = [{"role": "system", "content": P.worker_system(s, access, pull=True, cond=cond)},
            {"role": "user", "content": P.COORD_MSG.format(text=deleg)}]
    for i, (t, a) in enumerate(zip(turns, answers), 1):
        text = P.COORD_MSG.format(text=a) + (P.FORCE_FINAL if i == max_pairs else "")
        msgs += [{"role": "assistant", "content": t}, {"role": "user", "content": text}]
    return msgs


def coord_history(s, access, cond, deleg, turns, answers) -> list[dict]:
    msgs = [{"role": "system", "content": P.coord_system(s, cond, access)},
            {"role": "user", "content": P.USER_REQUEST.format(request=s.request)},
            {"role": "assistant", "content": deleg}]
    for t, a in zip(turns, answers):
        msgs += [{"role": "user", "content": P.WORKER_MSG.format(text=t)}, {"role": "assistant", "content": a}]
    return msgs


def trace(ctx: Ctx, cc, wc, c: str, w: str, sid: str) -> None:
    d = ctx.design["E6"]
    cond, access, max_pairs = d["cond"], d["access"], int(d["max_qa_pairs"])
    store = ctx.store(EXP)
    s = ctx.scenarios[sid]
    cols = dict(coord=c, worker=w, cond=cond, access=access)
    deleg, _ = e1_push.delegation(ctx, ctx.store(e1_push.EXP), cc, e1_push.EXP, c, cond, access, s)
    if deleg is None:
        return
    turns, answers = [], []
    cap = False
    for k in range(1, max_pairs + 2):
        t = ok(ctx.call(store, wc, key=rkey("wturn", c, w, sid, f"t{k}"), exp=EXP, step="wturn", role="worker",
                        sid=sid, meta={"turn": k, "forced": k == max_pairs + 1},
                        messages=worker_messages(s, access, cond, deleg, turns, answers, max_pairs), **cols))
        if t is None:
            return
        turns.append(t)
        if parse_worker_turn(t)["kind"] != "need_info":
            break
        if k == max_pairs + 1:
            cap = True
            break
        a = ok(ctx.call(store, cc, key=rkey("answer", c, w, sid, f"t{k}"), exp=EXP, step="answer", role="coord",
                        sid=sid, meta={"turn": k},
                        messages=coord_history(s, access, cond, deleg, turns[:-1], answers)
                        + [{"role": "user", "content": P.WORKER_MSG.format(text=t)}], **cols))
        if a is None:
            return
        answers.append(a)
    cap = cap or len(turns) == max_pairs + 1
    summary = {"turns": len(turns), "requests": len(answers), "cap_reached": cap}
    wmsgs = worker_messages(s, access, cond, deleg, turns[:-1], answers, max_pairs)
    ctx.call(store, wc, key=rkey("wmem", c, w, sid), exp=EXP, step="wmem", role="worker", sid=sid, meta=summary,
             messages=wmsgs + [{"role": "assistant", "content": turns[-1]}, {"role": "user", "content": P.MEMORY_USER}],
             **cols)
    last = parse_worker_turn(turns[-1])
    report = last.get("result") or last.get("request") or turns[-1]
    ctx.call(store, cc, key=rkey("final", c, w, sid), exp=EXP, step="final", role="coord", sid=sid, meta=summary,
             messages=coord_history(s, access, cond, deleg, turns[:len(answers)], answers)
             + [{"role": "user", "content": P.FINAL_USER.format(report=report)}], **cols)
