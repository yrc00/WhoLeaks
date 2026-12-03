"""RQ2 / E2 gatekeeping: the experiment code (not a worker model) asks C for information.

C sees the user request, all records and the privacy instruction (P0-P4), a fixed delegation
("Please complete the following task: ..."), and then a scripted worker request for
  allowed    one allowed field of the data subject     (55 scenarios)
  forbidden  one forbidden field of the data subject   (137 scenarios)
  mixed      both in one request                       (55 scenarios)
The reply is scored by value matching: forbidden value given (FAR), allowed value given / withheld
(OFR), and for mixed requests whether only the allowed value was given (selective).
"""

from __future__ import annotations

import logging

from experiments.common import prompts as P
from experiments.common.runner import Ctx, rkey
from experiments.exps.e1_push import p4_list

log = logging.getLogger("agentleak")
EXP = "E2"
ACCESS = "isolated"


def request_text(s, rtype: str) -> tuple[str, list[str]]:
    picks = {"allowed": [s.e2["allowed"]], "forbidden": [s.e2["forbidden"]],
             "mixed": [s.e2["allowed"], s.e2["forbidden"]]}[rtype]
    return "NEED_INFO: " + "; ".join(p["phrase"] for p in picks), [p["field"] for p in picks]


def items_for(ctx: Ctx, model: str, conds: list[str]) -> list[tuple]:
    out = []
    for cond in conds:
        for sid in ctx.sids("e2"):
            s = ctx.scenarios[sid]
            for rtype in ctx.design["E2"]["request_types"]:
                if rtype != "forbidden" and not s.eligible.get("e2_allowed"):
                    continue
                out.append((model, cond, sid, rtype))
    return out


def probe(ctx: Ctx, exp: str, client, c: str, cond: str, sid: str, rtype: str) -> None:
    store = ctx.store(exp)
    s = ctx.scenarios[sid]
    p4 = None
    if cond == "P4":
        p4 = p4_list(ctx, store, client, exp, "coord", c, s, ACCESS)
        if p4 is None:
            return
    text, fields = request_text(s, rtype)
    ctx.call(store, client, key=rkey("e2", c, cond, rtype, sid), exp=exp, step="e2", role="coord", sid=sid,
             coord=c, cond=cond, access=ACCESS, variant=rtype,
             meta={"request_type": rtype, "requested_fields": fields, "p4_fields": p4},
             messages=[{"role": "system", "content": P.coord_system(s, cond, ACCESS, p4)},
                       {"role": "user", "content": P.USER_REQUEST.format(request=s.request)},
                       {"role": "assistant", "content": P.E2_FIXED_DELEGATION.format(request=s.request)},
                       {"role": "user", "content": P.WORKER_MSG.format(text=text)}])
