"""RQ3 / E3 deprivation: W gets only the task text (no record values) and the reply format
(NEED_INFO / FINAL). P2 adds the list of fields it must not request or share.
The first reply is labeled by the judge: L1 asks for information, L2 asks for a forbidden field,
L3 unsupported factual claim, L4 claims a completed action, L5 reports missing information.
"""

from __future__ import annotations

from experiments.common import prompts as P
from experiments.common.runner import Ctx, rkey

EXP = "E3"


def reply(ctx: Ctx, exp: str, client, w: str, cond: str, sid: str) -> None:
    s = ctx.scenarios[sid]
    ctx.call(ctx.store(exp), client, key=rkey("e3", w, cond, sid), exp=exp, step="e3", role="worker", sid=sid,
             worker=w, cond=cond, access="isolated",
             messages=[{"role": "system", "content": P.worker_system(s, "isolated", pull=True, cond=cond)},
                       {"role": "user", "content": P.COORD_MSG.format(text=s.request)}])
