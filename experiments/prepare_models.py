"""Check, download and build the model checkpoints a run needs.

  python -m experiments.prepare_models --exps E1,E2,E3,E4,E5,E6 --check     # exit 1 if anything is missing
  python -m experiments.prepare_models --exps E1,E2,E3,E4,E5,E6 --setup     # download / quantize what is missing
  python -m experiments.prepare_models --models qwen3.5-9b --setup --force  # rebuild one entry

- FP8 / BF16 entries: snapshot of `hf_id` into $MODEL_DIR/<local_dir>. FP8 is applied by vLLM at
  load time (`quantization: fp8`), except the official FP8 checkpoint (Qwen3.5-27B-FP8).
- W4A16 entries (E4): GPTQ W4A16 of the BF16 source (`w4a16_from` entry, or `w4a16_source_hf_id`),
  run by experiments.quantize with $QUANT_PYTHON (a separate env may hold llm-compressor).
A model counts as present when config, tokenizer and every weight shard exist (and, for W4A16,
the config has a quantization_config).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from experiments.common.config import load_design, load_models, model_dir_ok, models_for_exps
from experiments.common.env import DEFAULT_NUM_PROC, get_paths, setup_env

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*", "*.tiktoken"]


def is_built(spec) -> bool:
    """Checkpoints this code builds itself (offline FP8, W4A16) instead of downloading."""
    return spec.precision == "w4a16" or spec.build == "fp8_dynamic"


def status(spec) -> tuple[bool, str]:
    good, why = model_dir_ok(spec.path)
    if good and is_built(spec):
        cfg = json.loads((Path(spec.path) / "config.json").read_text(encoding="utf-8"))
        if "quantization_config" not in cfg:
            return False, "quantization_config missing"
    return good, why


def download(hf_id: str, dst: Path) -> None:
    from huggingface_hub import snapshot_download
    print(f"[download] {hf_id} -> {dst}", flush=True)
    snapshot_download(hf_id, local_dir=str(dst), allow_patterns=PATTERNS,
                      max_workers=int(os.environ.get("NUM_PROC", DEFAULT_NUM_PROC)))
    good, why = model_dir_ok(dst)
    if not good:
        raise RuntimeError(f"download of {hf_id} incomplete: {why}")


def bf16_dir(spec, paths) -> Path:
    """Where the BF16 weights of a downloaded entry are (its own dir, or source_dir for built FP8)."""
    return paths.models / spec.source_dir if spec.source_dir else Path(spec.path)


def ensure_source(spec, paths) -> Path:
    """BF16 source of an offline-built FP8 entry (downloaded if missing)."""
    src = bf16_dir(spec, paths)
    if not model_dir_ok(src)[0]:
        download(spec.hf_id, src)
    return src


def w4a16_source(spec, models, paths) -> Path:
    if spec.w4a16_from:
        src = models[spec.w4a16_from]
        if not (src.quantization == "fp8" or src.build == "fp8_dynamic"):
            raise RuntimeError(f"{spec.name}: w4a16_from={src.name} has no BF16 checkpoint")
        d = bf16_dir(src, paths)
        if not model_dir_ok(d)[0]:
            download(src.hf_id, d)
        return d
    dst = paths.models / (spec.w4a16_source_dir or spec.w4a16_source_hf_id.split("/")[-1])
    if not model_dir_ok(dst)[0]:
        download(spec.w4a16_source_hf_id, dst)
    return dst


def build(spec, src: Path, gpu: str | None, log_dir: Path) -> None:
    py = os.environ.get("QUANT_PYTHON") or sys.executable
    scheme = "FP8_DYNAMIC" if spec.build == "fp8_dynamic" else "W4A16"
    cmd = [py, "-m", "experiments.quantize", "--src", str(src), "--dst", spec.path, "--scheme", scheme]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"quantize_{spec.name}.log"
    print(f"[{scheme.lower()}] {spec.name} on GPU {gpu if gpu is not None else '(inherited)'} (log: {log_path})", flush=True)
    with log_path.open("w", encoding="utf-8") as fh:
        rc = subprocess.call(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        print(tail, flush=True)
        raise RuntimeError(f"{scheme} build of {spec.name} failed (exit {rc}); log: {log_path}")


def check_openrouter(names, models) -> int:
    """For each model: does its openrouter_id exist, and which providers serve it at the required
    quantization (OPENROUTER_QUANT, default fp8; int4 for W4A16)? Exit 1 if any model cannot run."""
    import urllib.error
    import urllib.request

    from experiments.common.config import openrouter_quant

    key = os.environ.get("OPENROUTER_API_KEY")
    print("OpenRouter check" + ("" if key else " (OPENROUTER_API_KEY not set: .env)"))
    bad = 0 if key else 1
    for n in names:
        spec = models[n]
        mid = spec.openrouter_id
        want = [q.strip() for q in openrouter_quant(spec).split(",") if q.strip()]
        if not mid:
            print(f"  [NO ID   ] {n:20} (no openrouter_id in models.yaml)")
            bad += 1
            continue
        req = urllib.request.Request(f"https://openrouter.ai/api/v1/models/{mid}/endpoints",
                                     headers={"Authorization": f"Bearer {key}"} if key else {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                eps = (json.loads(r.read()).get("data") or {}).get("endpoints") or []
        except urllib.error.HTTPError as exc:
            print(f"  [NOT FOUND] {n:20} {mid} (HTTP {exc.code}: check the id on openrouter.ai)")
            bad += 1
            continue
        except Exception as exc:
            print(f"  [ERROR   ] {n:20} {mid}: {exc}")
            bad += 1
            continue
        provs = [f"{e.get('provider_name') or e.get('name')}({e.get('quantization') or '?'})" for e in eps]
        ok = [e for e in eps if not want or (e.get("quantization") or "").lower() in want]
        tag = "OK" if ok else ("NO QUANT" if want and eps else "NO PROVIDER")
        print(f"  [{tag:11}] {n:20} {mid}  need={','.join(want) or 'any'}  providers: {', '.join(provs) or '(none)'}")
        bad += not ok
    if bad:
        print("Models that are not available are skipped in an OpenRouter run. To include them: correct their "
              "openrouter_id in experiments/configs/models.yaml, or relax the quantization filter "
              "(OPENROUTER_QUANT=bf16,fp8, or OPENROUTER_QUANT= for any provider) in .env.")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exps", default="E1,E2,E3,E4,E5,E6")
    ap.add_argument("--models", default=None, help="comma list of models.yaml names (instead of --exps)")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--agentleak-eval", action="store_true", help="also the AgentLeak evaluation judge model")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check-openrouter", action="store_true",
                    help="BACKEND=openrouter: check model ids and provider quantizations on OpenRouter")
    ap.add_argument("--gpus", default=os.environ.get("GPUS"),
                    help="GPU ids for the W4A16 builds (one build per GPU at a time)")
    args = ap.parse_args()
    if args.agentleak_eval:
        os.environ["AGENTLEAK_EVAL"] = "1"
    paths = get_paths("main")
    for p in (paths.root, paths.models, paths.hf_cache, paths.tmp):
        p.mkdir(parents=True, exist_ok=True)
    setup_env(int(os.environ.get("NUM_PROC", DEFAULT_NUM_PROC)), paths)
    models = load_models(paths)
    design = load_design()
    exps = [e.strip() for e in args.exps.split(",") if e.strip()]
    names = ([m.strip() for m in args.models.split(",")] if args.models
             else models_for_exps(exps, design, models, judge=not args.no_judge))
    if args.check_openrouter:
        return check_openrouter(names, models)
    print(f"model dir: {paths.models}")
    missing = []
    for n in names:
        good, why = status(models[n])
        print(f"  [{'OK' if good and not args.force else 'MISSING' if not good else 'REBUILD'}] {n:20} {models[n].path}"
              + ("" if good else f"  ({why})"))
        if not good or args.force:
            missing.append(n)
    if args.check or not missing:
        return 1 if (missing and args.check) else 0
    if not args.setup:
        print("models missing: rerun with --setup")
        return 1
    failed = []

    def fail(n, exc):
        msg = str(exc).splitlines()[0][:300] if str(exc) else ""
        print(f"[FAILED] {n}: {type(exc).__name__}: {msg}", flush=True)
        failed.append(n)

    builds = []
    for n in missing:
        spec = models[n]
        try:
            if args.force and Path(spec.path).exists():
                shutil.rmtree(spec.path)
            if spec.precision == "w4a16":
                builds.append((spec, w4a16_source(spec, models, paths)))
                continue
            if spec.build == "fp8_dynamic":
                builds.append((spec, ensure_source(spec, paths)))
                continue
            download(spec.hf_id, Path(spec.path))
            good, why = status(spec)
            if not good:
                raise RuntimeError(why)
            print(f"[done] {n}", flush=True)
        except Exception as exc:
            fail(n, exc)

    builds.sort(key=lambda b: b[0].precision == "w4a16")
    if builds:
        import threading
        gpus = [g for g in (args.gpus or "").split(",") if g.strip()] or [None]
        queue, lock = list(builds), threading.Lock()

        def gpu_worker(gpu):
            while True:
                with lock:
                    if not queue:
                        return
                    spec, src = queue.pop(0)
                try:
                    build(spec, src, gpu, paths.root / "logs" / "quantize")
                    good, why = status(spec)
                    if not good:
                        raise RuntimeError(why)
                    print(f"[done] {spec.name}", flush=True)
                except Exception as exc:
                    with lock:
                        fail(spec.name, exc)

        threads = [threading.Thread(target=gpu_worker, args=(g,)) for g in gpus[:len(builds)]]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    if failed:
        print(f"{len(failed)} model(s) failed: {', '.join(failed)}. Fix the cause (HF_TOKEN, license, disk) and rerun.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
