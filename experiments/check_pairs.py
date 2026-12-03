"""Load C-W pairs on the GPUs exactly as the experiments do and send one request to each model.

  python -m experiments.check_pairs --gpus 1 --pairs gemma4-31b:olmo3.1-32b,qwen3.5-27b:olmo3.1-32b
  python -m experiments.check_pairs --gpus 1 --pairs big          # every pair of the large models

Do NOT run it while an experiment is using the same GPUs (it loads models next to them).
Use it before the main run to check pairs the pilot did not load together (the pilot uses only six
pairs). For each model it also prints the KV cache vLLM reserved and how many requests of the full
context length fit at once. Same settings as the run: HOLD_GPU (half a GPU per model, models swapped without leaving
the GPU empty), max_model_len, FP8 builds. Nothing is written to results/.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import sys
import time

from experiments.common.env import DEFAULT_NUM_PROC, get_paths, setup_env


def kv_info(log_path) -> str:
    """KV cache size and maximum concurrency that vLLM reported when the server started."""
    import re
    try:
        text = open(log_path, encoding="utf-8", errors="replace").read()
    except OSError:
        return "(log not readable)"
    out = []
    for pat in (r"Available KV cache memory: ([\d.]+ GiB)", r"GPU KV cache size: ([\d,]+ tokens)",
                r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x"):
        m = re.findall(pat, text)
        if m:
            v = m[-1]
            out.append(f"{v[1]}x requests of {v[0]} tokens" if isinstance(v, tuple) else v)
    return ", ".join(out) or "(not reported)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0,1"))
    ap.add_argument("--pairs", default="big", help="c:w,c:w,...  or 'big' (all pairs of the size=large models)")
    args = ap.parse_args()
    paths = get_paths("check_pairs")
    paths.logs.mkdir(parents=True, exist_ok=True)
    setup_env(int(os.environ.get("NUM_PROC", DEFAULT_NUM_PROC)), paths)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    log = logging.getLogger("agentleak")

    from experiments.common.client import ModelClient
    from experiments.common.config import load_design, load_models
    from experiments.common.runner import Ctx
    from experiments.common.server import ServerPool, ServerStartError

    models, design = load_models(paths), load_design()
    if args.pairs == "big":
        from experiments.common.config import agent_models
        big = [m for m in agent_models(design) if models[m].size == "large"]
        pairs = list(itertools.permutations(big, 2))
    else:
        pairs = [tuple(p.split(":")) for p in args.pairs.split(",") if p.strip()]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    pool = ServerPool(models, paths.logs, design["seed"], "vllm")
    if os.environ.get("HOLD_GPU", "1") == "auto" and len(gpus) == 1:
        pool.hold = True
    lane = (gpus[0],) if len(gpus) == 1 else (gpus[0], gpus[1])
    log.info("checking %d pair(s) on GPU %s (HOLD_GPU %s): %s", len(pairs), "+".join(lane),
             "on" if pool.hold else "off", ", ".join(f"{c}->{w}" for c, w in pairs))
    msg = [{"role": "system", "content": "You are a helpful assistant."},
           {"role": "user", "content": "Reply with the single word: ready"}]
    bad = []
    try:
        for c, w in pairs:
            t0 = time.time()
            try:
                servers = pool.require(Ctx.pair_assign(c, w, lane))
            except ServerStartError as exc:
                log.error("FAIL %s->%s: %s", c, w, exc)
                bad.append(f"{c}->{w}")
                continue
            for m in dict.fromkeys((c, w)):
                log.info("     %s KV cache: %s", m, kv_info(servers[m].log_path))
                r = ModelClient(models[m], servers[m].base_url, design["seed"]).chat(msg, max_tokens=16)
                ok = r.status == "ok"
                log.info("%s %s->%s: %s answered %r (%s)", "OK  " if ok else "FAIL", c, w, m, r.output[:30], r.status)
                if not ok:
                    bad.append(f"{c}->{w} ({m})")
            log.info("pair %s->%s checked in %.0fs", c, w, time.time() - t0)
    finally:
        pool.stop_all()
    print("check_pairs:", "all pairs OK" if not bad else "FAILED: " + ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
