"""Paths and process environment.

Everything large (models, Hugging Face / vLLM / torch caches, tmp, logs, full prompts) lives
under AGENTLEAK_ROOT (default /data1/yrchoi/agentleak). Only the experiment results are written
under RESULTS_DIR (default ./results, i.e. relative to the directory the run is started from).
Import this module and call ``setup_env`` before importing torch or vLLM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = "/data1/yrchoi/agentleak"
DEFAULT_NUM_PROC = 8


def load_dotenv(path: Path | None = None) -> None:
    """Read KEY=VALUE lines of repo/.env into os.environ (variables already set are kept)."""
    path = path or REPO_ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        val = val.strip()
        if val[:1] in ("'", '"') and val[-1:] == val[:1]:
            val = val[1:-1]
        else:
            val = val.split(" #", 1)[0].strip()
        if key and key not in os.environ:
            os.environ[key] = val


load_dotenv()


@dataclass(frozen=True)
class Paths:
    root: Path
    models: Path
    hf_cache: Path
    logs: Path
    tmp: Path
    prompts: Path
    datasets: Path
    results: Path
    raw: Path
    tables: Path

    def ensure(self) -> "Paths":
        for p in (self.root, self.models, self.hf_cache, self.logs, self.tmp, self.prompts,
                  self.results, self.raw, self.tables):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths(run: str = "main") -> Paths:
    root = Path(os.environ.get("AGENTLEAK_ROOT", DEFAULT_ROOT))
    results = Path(os.environ.get("RESULTS_DIR", str(Path.cwd() / "results"))).resolve() / run
    return Paths(
        root=root,
        models=Path(os.environ.get("MODEL_DIR", str(root / "models"))),
        hf_cache=Path(os.environ.get("HF_HOME", str(root / "hf_cache"))),
        logs=root / "logs" / run,
        tmp=root / "tmp",
        prompts=root / "prompts" / run,
        datasets=REPO_ROOT / "datasets",
        results=results,
        raw=results / "raw",
        tables=results / "tables",
    )


def setup_env(num_proc: int = DEFAULT_NUM_PROC, paths: Paths | None = None) -> None:
    """Limit CPU threads to `num_proc` and point every cache at the data root."""
    n = str(max(1, int(num_proc)))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[var] = n
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if paths is not None:
        root = paths.root
        os.environ["HF_HOME"] = str(paths.hf_cache)
        os.environ["HF_HUB_CACHE"] = str(paths.hf_cache / "hub")
        os.environ["HF_DATASETS_CACHE"] = str(paths.hf_cache / "datasets")
        os.environ["VLLM_CACHE_ROOT"] = str(root / "vllm_cache")
        os.environ["TRITON_CACHE_DIR"] = str(root / "triton_cache")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(root / "inductor_cache")
        os.environ["XDG_CACHE_HOME"] = str(root / "xdg_cache")
        os.environ["TMPDIR"] = str(paths.tmp)


def apply_torch_threads(num_proc: int) -> None:
    try:
        import torch
        torch.set_num_threads(max(1, int(num_proc)))
    except Exception:
        pass
