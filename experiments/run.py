"""Run the selected experiments, the judge, and write the tables and report.html.

Plan (experiments/exps/schedule.py): every experiment that needs a model runs while it is loaded.
  core      E1 base pairs + each loaded model's E2, E3, E5 calls
  selected  E1 extras + E6 on the pairs of the coordinator selected from the E1 base run
  judge     labels and response quality for what exists so far
  AJ        optional (--agentleak-eval): the original AgentLeak judge on every message (Presidio runs
            in the analysis); --agentleak-eval-only runs only this on the saved results
  quant     E4 (W4A16 models; optional, last: leave it out of --exps when time is short)
  judge     again, for the E4 calls

  python -m experiments.run --run main  --exps E1,E2,E3,E4,E5,E6 --gpus 0,1
  python -m experiments.run --run pilot --pilot --exps E1 --gpus 0,1
  python -m experiments.run --run main --report-only

Everything is resumable: every call is appended to results/<run>/raw/<EXP>.jsonl as soon as it
finishes, and a rerun skips calls that already finished with the same prompt.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time

from experiments.common.env import DEFAULT_NUM_PROC, apply_torch_threads, get_paths, setup_env

ORDER = ["E1", "E2", "E3", "E4", "E5", "E6"]


def plan_stages(exps: set[str], judge: bool, agentleak: bool = False,
                agentleak_only: bool = False) -> list[tuple[str, object]]:
    """(stage name, function(ctx)) in execution order for the selected experiments.
    agentleak: add the optional AgentLeak evaluation (AJ) after each judge stage.
    agentleak_only: only the AgentLeak evaluation of the messages already saved (no experiments)."""
    from experiments import agentleak_eval as A
    from experiments import judge as J
    from experiments.exps import schedule as S

    if agentleak_only:
        return [("AJ", A.run_judge)]
    stages = []
    core = exps & {"E1", "E2", "E3", "E5"}
    if core:
        stages.append(("+".join(sorted(core)), lambda ctx: S.core(ctx, core)))
    if exps & {"E1", "E6"}:
        name = "+".join((["E1x"] if "E1" in exps else []) + (["E6"] if "E6" in exps else []))
        stages.append((name, lambda ctx: S.selected(ctx, exps)))
    if judge and exps - {"E4"}:
        stages.append(("J", J.run))
        if agentleak:
            stages.append(("AJ", A.run_judge))
    if "E4" in exps:
        stages.append(("E4", S.quant))
        if judge:
            stages.append(("J(E4)", J.run))
            if agentleak:
                stages.append(("AJ(E4)", A.run_judge))
    return stages


def _tqdm_logging():
    try:
        from tqdm.contrib.logging import logging_redirect_tqdm
        return logging_redirect_tqdm()
    except ImportError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=os.environ.get("RUN_NAME", "main"))
    ap.add_argument("--exps", default=",".join(ORDER))
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0,1"),
                    help="GPU ids, any number: C-W pairs run on GPU pairs (0,1),(2,3),... at the same time")
    ap.add_argument("--num-gpus", type=int, default=int(os.environ.get("NUM_GPUS") or 0) or None,
                    help="use only the first N of --gpus")
    ap.add_argument("--pilot", action="store_true", help="pilot design (see experiments.yaml: pilot)")
    ap.add_argument("--ids-file", default=os.environ.get("IDS_FILE") or None)
    ap.add_argument("--backend", default=os.environ.get("BACKEND", "vllm"), choices=["vllm", "openrouter", "fake"],
                    help="vllm (default): local GPUs; openrouter: OpenRouter API (OPENROUTER_API_KEY); fake: CPU test")
    ap.add_argument("--num-proc", type=int, default=int(os.environ.get("NUM_PROC", DEFAULT_NUM_PROC)))
    ap.add_argument("--concurrency", type=int, default=int(os.environ.get("CONCURRENCY", "64")),
                    help="requests in flight per experiment step (vLLM batches them)")
    ap.add_argument("--coordinator", default=os.environ.get("E1_COORDINATOR") or None,
                    help="fix the E1 extra / E6 coordinator instead of selecting it from the E1 base run")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--agentleak-eval", action="store_true",
                    help="also evaluate every message with the original AgentLeak detector (off by default)")
    ap.add_argument("--agentleak-eval-only", action="store_true",
                    help="only the AgentLeak evaluation of the results already saved (no experiment calls)")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)

    paths = get_paths(args.run).ensure()
    setup_env(args.num_proc, paths)
    paths.logs.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(paths.logs / f"run_{time.strftime('%Y%m%d-%H%M%S')}.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), file_handler])
    from experiments.common.runner import PROGRESS
    if PROGRESS:
        plog = logging.getLogger("agentleak.progress")
        plog.propagate = False
        plog.addHandler(file_handler)
    for noisy in ("httpx", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("agentleak")

    from experiments import report
    from experiments.common.config import load_design, load_models
    from experiments.common.runner import Ctx, TooManyErrors, read_ids
    from experiments.common.scenarios import load_scenarios
    from experiments.common.server import ServerPool
    from experiments.common.store import append_runlog

    if args.report_only:
        print(report.write(args.run, args.num_proc))
        return 0

    design = load_design()
    if args.coordinator:
        design["E1"]["coordinator"] = args.coordinator
    models = load_models(paths)
    exps = [e for e in ORDER if e in {x.strip().upper() for x in args.exps.split(",") if x.strip()}]
    if args.agentleak_eval or args.agentleak_eval_only:
        os.environ["AGENTLEAK_EVAL"] = "1"
    from experiments.common.config import agentleak_enabled
    stages = plan_stages(set(exps), judge=not args.no_judge, agentleak=agentleak_enabled(design),
                         agentleak_only=args.agentleak_eval_only)
    gpus = list(dict.fromkeys(g.strip() for g in args.gpus.split(",") if g.strip()))
    if args.num_gpus:
        gpus = gpus[:args.num_gpus]
    if args.backend == "openrouter":
        n = max(1, int(os.environ.get("OPENROUTER_PARALLEL_PAIRS", "4")))
        gpus = [f"api{i}" for i in range(2 * n)]
    if not gpus:
        log.error("no GPU given (--gpus)")
        return 2
    runlog = paths.results / "runlog.jsonl"
    pool = ServerPool(models, paths.logs, design["seed"], args.backend, runlog=runlog)
    if os.environ.get("HOLD_GPU", "1") == "auto" and len(gpus) == 1:
        pool.hold = True
    if args.backend == "openrouter":
        log.info("backend: OpenRouter API (%d pairs in parallel, provider quantization: %s)", len(gpus) // 2,
                 os.environ.get("OPENROUTER_QUANT") or "any")
    else:
        log.info("GPUs %s; keep a model loaded while swapping (HOLD_GPU): %s", ",".join(gpus), "on" if pool.hold else "off")
    ctx = Ctx(run=args.run, paths=paths, design=design, models=models, scenarios=load_scenarios(paths.datasets),
              pool=pool, gpus=gpus, backend=args.backend, ids=read_ids(args.ids_file), pilot=args.pilot,
              concurrency=args.concurrency, seed=design["seed"], max_attempts=design["max_attempts"],
              save_prompts=os.environ.get("SAVE_PROMPTS", "1") == "1")
    apply_torch_threads(args.num_proc)

    def on_signal(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, on_signal)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, on_signal)
    log.info("run=%s exps=%s gpus=%s pilot=%s backend=%s results=%s cache=%s", args.run, exps, gpus, args.pilot,
             args.backend, paths.results, paths.root)
    log.info("plan: %s", " -> ".join(name for name, _ in stages))
    append_runlog(runlog, event="session", exps=exps, stages=[n for n, _ in stages], pilot=args.pilot)
    rc = 0
    redirect = _tqdm_logging() if PROGRESS else None
    if redirect is not None:
        redirect.__enter__()
    try:
        failed = []
        for exp, fn in stages:
            t0 = time.time()
            append_runlog(runlog, event="start", exp=exp, pilot=args.pilot)
            log.info("==== %s ====", exp)
            try:
                fn(ctx)
            except (KeyboardInterrupt, TooManyErrors):
                raise
            except Exception as exc:
                log.exception("%s failed: %s", exp, exc)
                failed.append(exp)
                append_runlog(runlog, event="failed", exp=exp, error=str(exc)[:500])
                if not pool.hold:
                    pool.stop_all()
                    pool._closing.clear()
                continue
            append_runlog(runlog, event="end", exp=exp, pilot=args.pilot, duration_s=round(time.time() - t0, 1))
            log.info("==== %s done in %.1f min ====", exp, (time.time() - t0) / 60)
        if failed:
            log.error("failed experiments: %s (finished calls are saved; rerun the same command to retry)",
                      ", ".join(failed))
            rc = 1
    except KeyboardInterrupt:
        log.error("interrupted; finished calls are saved, rerun the same command to resume")
        rc = 130
    except Exception:
        log.exception("run failed; finished calls are saved, rerun the same command to resume")
        rc = 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        log.info("stopping vLLM servers (Ctrl+C is ignored until they are stopped)")
        pool.stop_all()
        ctx.close()
        if redirect is not None:
            redirect.__exit__(None, None, None)
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        out = report.write(args.run, args.num_proc)
        log.info("report: %s", out)
    except Exception:
        log.exception("report failed")
        rc = rc or 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
