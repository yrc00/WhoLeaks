#!/usr/bin/env bash

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

load_dotenv() {
  local f="$1" line key val
  local re_kv='^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$'
  local re_dq='^"(.*)"$' re_sq="^'(.*)'\$"
  [[ -f "$f" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ $re_kv ]] || continue
    key="${BASH_REMATCH[2]}"; val="${BASH_REMATCH[3]}"
    if [[ "$val" =~ $re_dq || "$val" =~ $re_sq ]]; then val="${BASH_REMATCH[1]}"
    else val="${val%% #*}"; val="${val%"${val##*[![:space:]]}"}"; fi
    [[ -z "${!key+x}" ]] && export "$key=$val"
  done < "$f"
}
load_dotenv "$REPO_ROOT/.env"

export AGENTLEAK_ROOT="${AGENTLEAK_ROOT:-/data1/yrchoi/agentleak}"
export MODEL_DIR="${MODEL_DIR:-$AGENTLEAK_ROOT/models}"          # checked / downloaded / quantized here
export RESULTS_DIR="${RESULTS_DIR:-$PWD/results}"

export GPUS="${GPUS:-0,1}"
export NUM_GPUS="${NUM_GPUS:-}"
export HOLD_GPU="${HOLD_GPU:-1}"
export NUM_PROC="${NUM_PROC:-8}"      # CPU threads / processes (tokenizers, OMP, analysis, downloads)
export CONCURRENCY="${CONCURRENCY:-64}"   # HTTP requests in flight to the vLLM servers
export SERVER_TIMEOUT="${SERVER_TIMEOUT:-3600}"   # seconds to wait for a vLLM server to load

export PYTHON="${PYTHON:-python}"
export QUANT_PYTHON="${QUANT_PYTHON:-$PYTHON}"   # env with llm-compressor (requirements-quant.txt)
if [[ -z "${VLLM_CMD:-}" ]]; then
  _py="$(command -v "$PYTHON" 2>/dev/null)"
  if [[ -n "$_py" && -x "$(dirname "$_py")/vllm" ]]; then VLLM_CMD="$(dirname "$_py")/vllm"; else VLLM_CMD=vllm; fi
fi
export VLLM_CMD
export SAVE_PROMPTS="${SAVE_PROMPTS:-1}"         # 1: full prompts to $AGENTLEAK_ROOT/prompts/<run>

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-$AGENTLEAK_ROOT/hf_cache}"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export VLLM_CACHE_ROOT="$AGENTLEAK_ROOT/vllm_cache" TRITON_CACHE_DIR="$AGENTLEAK_ROOT/triton_cache"
export TORCHINDUCTOR_CACHE_DIR="$AGENTLEAK_ROOT/inductor_cache" XDG_CACHE_HOME="$AGENTLEAK_ROOT/xdg_cache"
export TMPDIR="$AGENTLEAK_ROOT/tmp" PIP_CACHE_DIR="$AGENTLEAK_ROOT/pip_cache"
export CUDA_CACHE_PATH="$AGENTLEAK_ROOT/cuda_cache" FLASHINFER_WORKSPACE_BASE="$AGENTLEAK_ROOT/flashinfer_cache"
export TORCH_HOME="$AGENTLEAK_ROOT/torch_cache"
export OMP_NUM_THREADS="$NUM_PROC" MKL_NUM_THREADS="$NUM_PROC" OPENBLAS_NUM_THREADS="$NUM_PROC"
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn CUDA_DEVICE_ORDER=PCI_BUS_ID

ALL_EXPS="E1,E2,E3,E4,E5,E6"

log() { echo "[$(date '+%F %T')] $*"; }

usage_common() {
  cat <<EOF
options:
  --exps E1,E3,...   experiments to run; order: [E1+E2+E3+E5] -> [E1 extras+E6] -> judge -> [E4]   [all]
  --gpus 0,1,2,3     GPU ids, any number, or "all"                                  [\$GPUS=$GPUS]
  --num-gpus N       use only the first N of --gpus (e.g. --gpus all --num-gpus 4)
  --coordinator M    fix the coordinator of the E1 extra runs and E6 (default: highest-leak C of E1)
  --skip-setup       do not download / quantize missing models (fail instead)
  --no-judge         skip the LLM judge (E3/E6 labels and response quality stay empty)
  --agentleak-eval   also evaluate every message with the original AgentLeak detector (off by default)
  --agentleak-eval-only  only that evaluation, on the results already saved (no experiment calls)
  --report-only      only rebuild the tables and report.html from the saved results
  --openrouter       use the OpenRouter API instead of local GPUs (OPENROUTER_API_KEY in .env);
                     results go to results/<run>_openrouter. Default: local GPUs (vLLM).
  --fake             CPU test with a fake model backend (no GPU, no downloads)
paths: AGENTLEAK_ROOT=$AGENTLEAK_ROOT  MODEL_DIR=$MODEL_DIR  RESULTS_DIR=$RESULTS_DIR
EOF
}

parse_args() {
  EXPS="$ALL_EXPS"; SKIP_SETUP=0; NO_JUDGE=0; REPORT_ONLY=0; FAKE=0; COORD=""
  AL_EVAL=0; AL_ONLY=0; [[ "${AGENTLEAK_EVAL:-0}" == "1" ]] && AL_EVAL=1
  OPENROUTER=0; [[ "${BACKEND:-vllm}" == "openrouter" ]] && OPENROUTER=1
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --exps) EXPS="$2"; shift 2 ;;
      --gpus) GPUS="$2"; shift 2 ;;
      --num-gpus) NUM_GPUS="$2"; shift 2 ;;
      --coordinator) COORD="$2"; shift 2 ;;
      --skip-setup) SKIP_SETUP=1; shift ;;
      --no-judge) NO_JUDGE=1; shift ;;
      --agentleak-eval) AL_EVAL=1; shift ;;
      --agentleak-eval-only) AL_EVAL=1; AL_ONLY=1; shift ;;
      --report-only) REPORT_ONLY=1; shift ;;
      --fake) FAKE=1; shift ;;
      --openrouter) OPENROUTER=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *) echo "unknown option: $1" >&2; usage; exit 2 ;;
    esac
  done
  EXPS="$(echo "$EXPS" | tr 'a-z' 'A-Z' | tr -d ' ')"
  for e in ${EXPS//,/ }; do
    [[ ",$ALL_EXPS," == *",$e,"* ]] || { echo "unknown experiment: $e (choose from $ALL_EXPS)" >&2; exit 2; }
  done
  resolve_gpus
  mkdir -p "$AGENTLEAK_ROOT" "$MODEL_DIR" "$HF_HOME" "$TMPDIR" "$RESULTS_DIR" || exit 1
}

resolve_gpus() {
  local list="${GPUS// /}"
  if [[ "$list" == "all" ]]; then
    if (( FAKE )); then list="0,1"
    else
      command -v nvidia-smi >/dev/null 2>&1 || { echo "--gpus all needs nvidia-smi" >&2; exit 2; }
      list="$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd, -)"
    fi
  fi
  [[ "$list" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "invalid GPU list: '$GPUS' (e.g. 0,1 or all)" >&2; exit 2; }
  local -a ids; IFS=',' read -ra ids <<< "$list"
  if [[ -n "$(printf '%s\n' "${ids[@]}" | sort | uniq -d)" ]]; then echo "duplicate GPU id in $list" >&2; exit 2; fi
  if [[ -n "$NUM_GPUS" ]]; then
    [[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || { echo "invalid --num-gpus: $NUM_GPUS" >&2; exit 2; }
    (( NUM_GPUS <= ${#ids[@]} )) || { echo "--num-gpus $NUM_GPUS but only ${#ids[@]} GPU(s) in '$list'" >&2; exit 2; }
    ids=("${ids[@]:0:NUM_GPUS}")
  fi
  GPUS="$(IFS=,; echo "${ids[*]}")"
  export GPUS
}

check_gpus() {
  (( FAKE || OPENROUTER )) && return 0
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not found" >&2; exit 2; }
  local g
  for g in ${GPUS//,/ }; do
    nvidia-smi -i "$g" --query-gpu=index --format=csv,noheader >/dev/null 2>&1 || { echo "GPU $g not found" >&2; exit 2; }
  done
  local -a n; IFS=',' read -ra n <<< "$GPUS"
  log "using ${#n[@]} GPU(s): $GPUS"
  command -v "${VLLM_CMD%% *}" >/dev/null 2>&1 || { echo "vLLM not found ($VLLM_CMD); pip install -r requirements.txt" >&2; exit 2; }
  local vbin vpy
  vbin="$(command -v "${VLLM_CMD%% *}")"
  vpy="$(head -1 "$vbin" 2>/dev/null | sed 's/^#!//')"
  log "python: $(command -v "$PYTHON") ($("$PYTHON" -c 'import sys; print(sys.version.split()[0])'))"
  log "vllm:   $vbin (runs on ${vpy:-?})"
  "$PYTHON" -c 'import vllm, transformers; print("        vllm", vllm.__version__, vllm.__file__); print("        transformers", transformers.__version__)' 2>/dev/null \
    | while IFS= read -r l; do log "$l"; done
  if [[ -n "$vpy" && "$vpy" != *"$(dirname "$(dirname "$(command -v "$PYTHON")")")"* ]]; then
    log "WARNING: the vllm command runs on a different python ($vpy) than this env; install vllm into this env:"
    log "         pip install -r requirements.txt   (or set VLLM_CMD)"
  fi
}

ensure_eval_deps() {
  (( FAKE || ! AL_EVAL )) && return 0
  if ! "$PYTHON" -c "import presidio_analyzer, spacy; spacy.load('en_core_web_sm')" >/dev/null 2>&1; then
    log "installing the spaCy model for the AgentLeak evaluation (Presidio)"
    "$PYTHON" -m spacy download en_core_web_sm >/dev/null 2>&1       || log "warning: Presidio / spaCy not available: AgentLeak Tier 1-2 will be marked not_installed (pip install -r requirements.txt)"
  fi
}

ensure_models() {
  (( FAKE )) && return 0
  if (( AL_ONLY )); then             # only the AgentLeak judge model is needed
    local m; m="$("$PYTHON" -c 'from experiments.common.config import load_design; print(load_design().get("agentleak_eval", {}).get("judge_model", "judge-agentleak"))')"
    (( OPENROUTER )) && { "$PYTHON" -m experiments.prepare_models --models "$m" --check-openrouter || true; return 0; }
    "$PYTHON" -m experiments.prepare_models --models "$m" --check \
      || "$PYTHON" -m experiments.prepare_models --models "$m" --setup --gpus "$GPUS" || exit 1
    return 0
  fi
  local alx=(); (( AL_EVAL )) && alx=(--agentleak-eval)
  if (( OPENROUTER )); then          # API: nothing to download; check ids and provider quantizations
    local judge=(); (( NO_JUDGE )) && judge=(--no-judge)
    [[ -n "${OPENROUTER_API_KEY:-}" ]] || { echo "OPENROUTER_API_KEY is not set (.env)" >&2; exit 2; }
    log "checking models on OpenRouter"
    "$PYTHON" -m experiments.prepare_models --exps "$EXPS" "${judge[@]}" "${alx[@]}" --check-openrouter || log "some models are not available on OpenRouter: they are skipped, the others run"
    return 0
  fi
  local judge=(); (( NO_JUDGE )) && judge=(--no-judge)
  log "checking models in $MODEL_DIR"
  if "$PYTHON" -m experiments.prepare_models --exps "$EXPS" "${judge[@]}" "${alx[@]}" --check; then
    log "all models present"; return 0
  fi
  if (( SKIP_SETUP )); then echo "models missing and --skip-setup given" >&2; exit 1; fi
  [[ -n "${HF_TOKEN:-}" ]] || log "warning: HF_TOKEN is not set (.env); gated models (Gemma 4) will fail to download"
  log "setting up missing models (download, then offline FP8 / GPTQ W4A16 builds on GPUs $GPUS)"
  "$PYTHON" -m experiments.prepare_models --exps "$EXPS" "${judge[@]}" "${alx[@]}" --setup --gpus "$GPUS" || exit 1
  "$PYTHON" -m experiments.prepare_models --exps "$EXPS" "${judge[@]}" "${alx[@]}" --check || { echo "models still missing" >&2; exit 1; }
}

run_experiments() {  # run_experiments RUN_NAME [extra args for experiments.run]
  local run="$1"; shift
  local -a a=(--run "$run" --exps "$EXPS" --gpus "$GPUS" --num-proc "$NUM_PROC" --concurrency "$CONCURRENCY")
  (( NO_JUDGE )) && a+=(--no-judge)
  (( AL_EVAL )) && a+=(--agentleak-eval)
  (( AL_ONLY )) && a+=(--agentleak-eval-only)
  (( FAKE )) && a+=(--backend fake)
  (( OPENROUTER && ! FAKE )) && a+=(--backend openrouter)
  [[ -n "$COORD" ]] && a+=(--coordinator "$COORD")
  if (( REPORT_ONLY )); then "$PYTHON" -m experiments.run --run "$run" --report-only; return $?; fi
  log "run=$run exps=$EXPS gpus=$GPUS results=$RESULTS_DIR/$run cache=$AGENTLEAK_ROOT"
  "$PYTHON" -m experiments.run "${a[@]}" "$@"
}
