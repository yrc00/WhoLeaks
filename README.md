# Privacy Leakage in Coordinator–Worker LLM Agents

**English** | [한국어](README_ko.md)

Experiments measuring privacy leakage between coordinator and worker LLM agents, based on the AgentLeak benchmark.

## Setup

Use a Linux server with NVIDIA GPUs. Run commands from the repository root.

```bash
conda create -n agentleak python=3.12 -y
conda activate agentleak
pip install -r requirements.txt

# Separate environment for offline FP8 and E4 W4A16 conversion
conda create -n agentleak-quant python=3.12 -y
conda run -n agentleak-quant pip install -r requirements-quant.txt
conda run -n agentleak-quant which python

cp .env.example .env
```

Edit `.env` before running:

```dotenv
HF_TOKEN=hf_your_token_here
AGENTLEAK_ROOT=/path/to/writable/agentleak
QUANT_PYTHON=/path/to/conda/envs/agentleak-quant/bin/python
GPUS=0,1
```

- `AGENTLEAK_ROOT` stores models, caches, temporary files, logs and prompts. Set it to a writable location with enough space for model downloads and conversions; the default is `/data1/yrchoi/agentleak`.
- Accept the Gemma 4 and Llama-3.1 model licenses on Hugging Face using the account associated with `HF_TOKEN`.
- The pinned vLLM version in `requirements.txt` is required for the configured models. Keep conversion dependencies in the separate environment to avoid changing the runtime's torch/transformers versions.
- `.env` loads automatically. Command-line options and existing shell variables take precedence over `.env`, followed by defaults in [scripts/config.sh](scripts/config.sh).

The prepared datasets are in `datasets/`. To rebuild them after changing the field mapping:

```bash
python -m experiments.data.build_datasets
```

See [datasets/README.md](datasets/README.md) for data files and field mappings.

## Run experiments

```bash
conda activate agentleak

# Pilot: one scenario per experiment (still loads the configured models)
bash scripts/run_pilot.sh

# Full run
bash scripts/run.sh

# Run without E4, then run E4 separately
bash scripts/run.sh --exps E1,E2,E3,E5,E6
bash scripts/run.sh --exps E4

# Choose GPUs
bash scripts/run.sh --gpus 0,1,2,3

# Check the pipeline with a fake backend, without GPUs or model downloads
bash scripts/run_pilot.sh --fake
```

The scripts check models, download or convert missing models, run the selected experiments and judges, and generate CSV tables and `report.html`. Experiments sharing a loaded model run together; E4 runs last, followed by its judging stage.

| Experiment | Purpose |
|---|---|
| E1 | Task delegation and privacy leakage between coordinator and worker |
| E2 | Coordinator responses to allowed, forbidden and mixed information requests |
| E3 | Worker behavior without access to records |
| E4 | E1–E3 with GPTQ W4A16 models |
| E5 | Worker re-propagation of supplied forbidden information |
| E6 | Worker requests for additional information from the coordinator |

Models and serving settings are in [models.yaml](experiments/configs/models.yaml). Experiment conditions, judges and pilot settings are in [experiments.yaml](experiments/configs/experiments.yaml).

### Common options

Both run scripts accept these options:

| Option | Effect |
|---|---|
| `--exps E1,E5` | Run only the selected experiments |
| `--gpus 0,1` | Select GPUs; `all` uses every GPU reported by `nvidia-smi` |
| `--num-gpus N` | Use the first N selected GPUs |
| `--coordinator qwen3.5-9b` | Set the coordinator for E1 extras and E6 |
| `--skip-setup` | Fail if models are missing instead of downloading/converting them |
| `--no-judge` | Skip behavior and response-quality judging |
| `--agentleak-eval` | Also evaluate with the original AgentLeak detector |
| `--agentleak-eval-only` | Run only that evaluation on saved results |
| `--report-only` | Rebuild tables and the HTML report from saved results |
| `--openrouter` | Use the OpenRouter API instead of local models |
| `--fake` | Use a fake backend for a CPU pipeline check |

Run `bash scripts/run.sh --help` for available options. Additional `.env` settings include `MODEL_DIR`, `RESULTS_DIR`, `CONCURRENCY`, `NUM_PROC` and `HOLD_GPU`; see [scripts/config.sh](scripts/config.sh). By default, `HOLD_GPU=1` uses half the GPU memory per model to overlap model swaps; set `HOLD_GPU=0` to give each model more memory.

### Pre-run checks

```bash
# Check required local models without downloading them
python -m experiments.prepare_models --exps E1,E2,E3,E5,E6 --check

# Test loading large-model pairs; use a GPU with no experiment running
python -m experiments.check_pairs --gpus 1 --pairs big
```

### OpenRouter (optional)

Set `OPENROUTER_API_KEY` in `.env`, then run:

```bash
bash scripts/run_pilot.sh --openrouter --exps E1,E2,E3,E5,E6
bash scripts/run.sh --openrouter --exps E1,E2,E3,E5,E6
```

API results go to `results/pilot_openrouter/` and `results/main_openrouter/`. E4 requires local W4A16 models and must run on GPUs. Unavailable API models are skipped with a warning. See [.env.example](.env.example) for optional provider and parallelism settings.

## Resume and inspect outputs

Each completed call is saved immediately. Rerun the same command to resume; completed calls with matching prompts are skipped. Calls affected by prompt changes are regenerated. The GPU count may change between runs.

Default output locations are `results/pilot/` and `results/main/` (`results/pilot_fake/` for the fake pilot):

| Path within a run | Contents |
|---|---|
| `raw/E*.jsonl`, `raw/J.jsonl` | Experiment calls and judge outputs |
| `runlog.jsonl` | Stage progress, model load times and failures |
| `tables/*.csv` | Aggregated results |
| `report.html` | HTML report |
| `raw/AJ.jsonl`, `eval/` | Original AgentLeak evaluation, when enabled |

Server logs are in `$AGENTLEAK_ROOT/logs/<run>/`; conversion logs are in `$AGENTLEAK_ROOT/logs/quantize/`. Full prompts are saved to `$AGENTLEAK_ROOT/prompts/<run>/` by default (`SAVE_PROMPTS=0` disables this).

```bash
# Rebuild the main report without running models
bash scripts/run.sh --report-only
```

## Paper

The paper *Who Leaks When Agents Delegate? Benign Privacy Leakage in Coordinator–Worker LLM Systems* names the experiments by research question:

| Experiment | Paper |
|---|---|
| E1 base pairs (81 pairs, P0, shared access) | RQ1: where leakage happens and whether pairing matters |
| E1 extras (P0–P4 instructions, isolated access) | RQ1: privacy instructions and worker access restriction |
| E5 | RQ1: controlled relay |
| E2 | RQ2: coordinator gatekeeping |
| E3 | RQ3: worker behavior without information |
| E6 | RQ4: interactive delegation (pull vs. push) |
| E4 | Appendix C: precision analysis (FP8 vs. W4A16) |
| J | Appendix E: judge agreement |

Files referenced in the paper:

| Content | Location |
|---|---|
| Result tables used in the paper | [paper/tables/](paper/tables/) (copied unchanged from `results/main/tables/`; see [paper/README.md](paper/README.md)) |
| Policy mappings (allowed/forbidden fields per scenario) | [datasets/policy_index.jsonl](datasets/policy_index.jsonl), audited from [datasets/field_fixes.csv](datasets/field_fixes.csv) with [experiments/data/field_map.py](experiments/data/field_map.py) |
| Prompts (agents, privacy instructions P0–P4) | [experiments/common/prompts.py](experiments/common/prompts.py) |
| Scripted field requests (RQ2) | [experiments/exps/e2_gatekeeping.py](experiments/exps/e2_gatekeeping.py) |
| Judge prompts | [experiments/judge.py](experiments/judge.py) |

Raw call logs (`results/main/raw/`, about 1 GB) are not included because of their size.

## License and attribution

MIT License; see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and data provenance limits. This repository extends [AgentLeak](https://github.com/Privatris/AgentLeak) by Faouzi El Yagoubi and Ranwa Al Mallah (Polytechnique Montréal). Original copyright and license notices are retained. Citation details: [this software](CITATION.cff) and the [AgentLeak paper](agentleak/CITATION.cff).
