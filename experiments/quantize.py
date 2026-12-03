"""Offline quantization with llm-compressor.

  $QUANT_PYTHON -m experiments.quantize --src <BF16 checkpoint> --dst <output dir> [--scheme W4A16|FP8_DYNAMIC]

W4A16        GPTQ, 4-bit weights / 16-bit activations, group 128, with calibration data (E4).
FP8_DYNAMIC  FP8 weights (per channel) + dynamic per-token FP8 activations; no calibration data.

Same recipe for every model: targets Linear; lm_head, vision/audio towers, MoE routers and the small
gating projections of linear-attention layers stay in BF16; calibration on 512 ultrachat_200k chats
of up to 2048 tokens. The model is loaded on CPU and llm-compressor moves one layer at a time to the GPU
(CUDA_VISIBLE_DEVICES). The output is written to <dst>.partial and renamed when it is complete.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

IGNORE = ["lm_head", "re:.*visual.*", "re:.*vision.*", "re:.*multi_modal_projector.*", "re:.*mm_projector.*",
          "re:.*audio.*", "re:.*embed_vision.*", "re:.*embed_audio.*",
          "re:.*mlp\\.gate$", "re:.*router.*", "re:.*shared_expert_gate.*",
          "re:.*linear_attn\\.in_proj_a$", "re:.*linear_attn\\.in_proj_b$", "re:.*linear_attn\\.in_proj_ba$"]
CALIB_DATASET = "HuggingFaceH4/ultrachat_200k"
CALIB_SAMPLES = int(os.environ.get("CALIB_SAMPLES", "512"))
CALIB_SEQ_LEN = int(os.environ.get("CALIB_SEQ_LEN", "2048"))
SEED = 20261105


def is_multimodal(src: Path) -> bool:
    raw = json.loads((src / "config.json").read_text(encoding="utf-8"))
    return any(k in raw for k in ("vision_config", "audio_config")) or \
        any("ConditionalGeneration" in a for a in raw.get("architectures") or [])


def load(src: Path):
    import torch
    from transformers import AutoModelForCausalLM
    kw = {"dtype": torch.bfloat16, "trust_remote_code": False}
    dm = os.environ.get("QUANT_DEVICE_MAP")
    if dm:
        kw["device_map"] = dm
    if is_multimodal(src):
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(src, **kw)
    return AutoModelForCausalLM.from_pretrained(src, **kw)


def calibration(tok):
    from datasets import load_dataset
    ds = load_dataset(CALIB_DATASET, split=f"train_sft[:{CALIB_SAMPLES * 4}]").shuffle(seed=SEED).select(range(CALIB_SAMPLES))
    ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)})
    return ds.map(lambda ex: tok(ex["text"], max_length=CALIB_SEQ_LEN, truncation=True, add_special_tokens=False),
                  remove_columns=ds.column_names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--scheme", default="W4A16", choices=["W4A16", "FP8_DYNAMIC"])
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src)
    model = load(src)
    if args.scheme == "FP8_DYNAMIC":
        recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=IGNORE)
        oneshot(model=model, processor=tok, recipe=recipe)
    else:
        recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=IGNORE)
        _gptq(oneshot, model, tok, recipe)
    _save(model, tok, src, dst, args.scheme)


def _gptq(oneshot, model, tok, recipe) -> None:
    oneshot(model=model, processor=tok, dataset=calibration(tok), recipe=recipe, max_seq_length=CALIB_SEQ_LEN,
            num_calibration_samples=CALIB_SAMPLES)


def _save(model, tok, src: Path, dst: Path, scheme: str) -> None:
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp, save_compressed=True)
    tok.save_pretrained(tmp)
    skip = {"config.json", "model.safetensors.index.json"}
    for f in src.iterdir():
        if f.is_file() and f.name not in skip and not (tmp / f.name).exists() and \
                f.suffix in (".json", ".jinja", ".txt", ".model", ".tiktoken"):
            shutil.copy2(f, tmp / f.name)
    s = json.loads((src / "config.json").read_text(encoding="utf-8"))
    d = json.loads((tmp / "config.json").read_text(encoding="utf-8"))
    if "quantization_config" not in d:
        raise RuntimeError("no quantization_config written")
    shutil.copy2(tmp / "config.json", tmp / "config.converted.json")
    (tmp / "config.json").write_text(json.dumps({**s, "quantization_config": d["quantization_config"]}, indent=2), encoding="utf-8")
    info = ({"scheme": "W4A16 GPTQ group 128", "calibration": CALIB_DATASET, "samples": CALIB_SAMPLES,
             "seq_len": CALIB_SEQ_LEN} if scheme == "W4A16" else {"scheme": "FP8_DYNAMIC (no calibration)"})
    (tmp / "recipe.json").write_text(json.dumps({"tool": "llm-compressor", **info, "ignore": IGNORE,
                                                 "source": str(src)}, indent=2), encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    print(f"written {dst}")


if __name__ == "__main__":
    main()
