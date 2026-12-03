#!/usr/bin/env bash
# Full experiment: check models -> download / quantize missing ones -> check again ->
# [E1 base + E2 + E3 + E5] -> [E1 extras + E6] -> judge -> [E4] -> judge -> tables + report.html
# (each loaded model runs every experiment that needs it; E4 last, so it can be left out when time is short).
#
#   bash scripts/run.sh                         # everything
#   bash scripts/run.sh --exps E1,E2,E3,E5,E6   # everything except E4 (run E4 later with --exps E4)
#   bash scripts/run.sh --gpus 2,3              # other GPUs
#   bash scripts/run.sh --openrouter            # OpenRouter API instead of GPUs -> results/main_openrouter
#   bash scripts/run.sh --report-only           # rebuild results/main/report.html
#
# Results: $RESULTS_DIR/main (default ./results/main): raw/E*.jsonl (one line per call, with tokens
# and time), tables/*.csv, report.html. Stopping and rerunning the same command resumes.
# Paths and GPU / process settings: scripts/config.sh.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh" || exit 1
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; usage_common; }
parse_args "$@"

RUN_NAME="${RUN_NAME:-main}"
(( OPENROUTER )) && RUN_NAME="${RUN_NAME}_openrouter"   # API results never mix with GPU results
if (( ! REPORT_ONLY )); then
  check_gpus
  ensure_eval_deps
  ensure_models
fi
run_experiments "$RUN_NAME"
rc=$?
log "done (rc=$rc): $RESULTS_DIR/$RUN_NAME/report.html"
exit $rc
