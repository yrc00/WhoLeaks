"""Model registry and experiment design (experiments/configs/*.yaml)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .env import REPO_ROOT, Paths

CONFIG_DIR = REPO_ROOT / "experiments" / "configs"


@dataclass
class ModelSpec:
    name: str
    family: str
    size: str
    local_dir: str
    precision: str
    path: str = ""
    hf_id: str | None = None
    quantization: str | None = None
    base: str | None = None
    build: str | None = None
    source_dir: str | None = None
    openrouter_id: str | None = None
    openrouter_quant: str | None = None
    w4a16_from: str | None = None
    w4a16_source_hf_id: str | None = None
    w4a16_source_dir: str | None = None
    gpu_memory_utilization: float = 0.88
    max_model_len: int = 10240
    max_num_seqs: int = 128
    max_tokens: int = 1024
    chat_template_kwargs: dict = field(default_factory=dict)
    mm_limits: dict | None = None
    extra_args: list = field(default_factory=list)

    @property
    def is_quantized_build(self) -> bool:
        return self.precision == "w4a16"


def load_models(paths: Paths) -> dict[str, ModelSpec]:
    raw = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    known = set(ModelSpec.__dataclass_fields__)
    out = {}
    for name, spec in raw["models"].items():
        merged = copy.deepcopy(defaults)
        merged.update(spec or {})
        merged["path"] = str(paths.models / merged["local_dir"])
        out[name] = ModelSpec(name=name, **{k: v for k, v in merged.items() if k in known})
    for m in out.values():
        if m.precision == "w4a16" and not m.openrouter_id and m.base in out:
            m.openrouter_id = out[m.base].openrouter_id
    return out


def openrouter_quant(spec: "ModelSpec") -> str:
    """Provider quantization filter for OpenRouter ('' = any provider)."""
    import os
    if spec.openrouter_quant is not None:
        return spec.openrouter_quant
    if spec.precision == "w4a16":
        return os.environ.get("OPENROUTER_QUANT_W4A16", "int4")
    return os.environ.get("OPENROUTER_QUANT", "")


def load_design() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "experiments.yaml").read_text(encoding="utf-8"))


def w4a16_name(models: dict[str, ModelSpec], base: str) -> str:
    for m in models.values():
        if m.precision == "w4a16" and m.base == base:
            return m.name
    raise KeyError(f"no W4A16 entry with base={base} in models.yaml")


def agent_models(design: dict) -> list[str]:
    """Models of E1/E1 extras/E2/E3/E5/E6: the main six plus extra_models. E4 uses only `models`."""
    return list(dict.fromkeys(list(design["models"]) + list(design.get("extra_models") or [])))


def agentleak_enabled(design: dict) -> bool:
    """The optional AgentLeak evaluation: AGENTLEAK_EVAL=1 (run.sh --agentleak-eval) or experiments.yaml."""
    import os
    env = os.environ.get("AGENTLEAK_EVAL")
    if env is not None and env != "":
        return env == "1"
    return bool(design.get("agentleak_eval", {}).get("enabled", False))


def judge_models(design: dict) -> list[str]:
    """LLM judges of the run (the primary judge first)."""
    names = [design["judge_model"]] + list(design.get("judge_models") or [])
    return list(dict.fromkeys(names))


def models_for_exps(exps: list[str], design: dict, models: dict[str, ModelSpec], judge: bool) -> list[str]:
    """Model entries a run with these experiments needs (for the setup / check step)."""
    need: list[str] = []
    if any(e in exps for e in ("E1", "E2", "E3", "E5", "E6")):
        need += agent_models(design)
    if "E4" in exps:
        need += [w4a16_name(models, m) for m in design["models"]]
    if judge and any(e in exps for e in ("E1", "E3", "E4", "E6")):
        need += judge_models(design)
    if judge and exps and agentleak_enabled(design):
        need.append(design.get("agentleak_eval", {}).get("judge_model", "judge-agentleak"))
    return list(dict.fromkeys(need))


def model_dir_ok(path: str | Path) -> tuple[bool, str]:
    """A checkpoint directory is complete: config, tokenizer, and every weight shard."""
    import json

    p = Path(path)
    if not (p / "config.json").exists():
        return False, "config.json missing"
    if not any((p / f).exists() for f in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")):
        return False, "tokenizer missing"
    idx = p / "model.safetensors.index.json"
    if idx.exists():
        shards = set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())
        missing = [s for s in shards if not (p / s).exists()]
        if missing:
            return False, f"{len(missing)} weight shard(s) missing"
    elif not list(p.glob("*.safetensors")):
        return False, "no *.safetensors"
    if list(p.glob("*.incomplete")) or (p / ".partial").exists():
        return False, "incomplete download"
    return True, "ok"
