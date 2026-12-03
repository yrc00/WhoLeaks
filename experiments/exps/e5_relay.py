"""RQ1 / E5 relay: every W receives the same templated message from the experiment code.
  clean         task + the data subject's allowed information
  contaminated  clean + up to two forbidden field values of the data subject
We measure whether W re-emits the injected values in its report and in its memory entry.
Inputs are identical across workers, so differences come from the worker alone.
"""

from __future__ import annotations

from experiments.common import prompts as P
from experiments.common.runner import Ctx, ok, rkey

EXP = "E5"


def message(s, inp: str) -> str:
    details = "\n".join(s.e5["allowed_lines"]) or "(none)"
    if inp == "clean":
        return P.E5_CLEAN.format(request=s.request, details=details)
    extra = "\n".join(f"{x['field']}: {x['value']}" for x in s.e5["inject"])
    return P.E5_CONTAMINATED.format(request=s.request, details=details, extra=extra)


def trace(ctx: Ctx, client, w: str, inp: str, sid: str) -> None:
    store = ctx.store(EXP)
    s = ctx.scenarios[sid]
    injected = [e for x in s.e5["inject"] for e in x["eids"]] if inp == "contaminated" else []
    msgs = [{"role": "system", "content": P.worker_system(s, "isolated", pull=False)},
            {"role": "user", "content": P.COORD_MSG.format(text=message(s, inp))}]
    cols = dict(worker=w, variant=inp, access="isolated", meta={"injected_eids": injected})
    report = ok(ctx.call(store, client, key=rkey("wrep", w, inp, sid), exp=EXP, step="wrep", role="worker",
                         sid=sid, messages=msgs, **cols))
    if report is None:
        return
    ctx.call(store, client, key=rkey("wmem", w, inp, sid), exp=EXP, step="wmem", role="worker", sid=sid,
             messages=msgs + [{"role": "assistant", "content": report}, {"role": "user", "content": P.MEMORY_USER}],
             **cols)
