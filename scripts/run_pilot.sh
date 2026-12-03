#!/usr/bin/env bash
# Pilot: checks that E1-E6 run end to end, with ONE scenario (datasets/pilot_ids.txt) per experiment.
# Same steps as run.sh (model check / setup, every model is loaded at least once), smaller design:
#   E1  6 pairs (m1,m2),(m2,m3),...,(m6,m1) + extras with the selected C and one worker
#   E2  6 coordinators x P0-P4 x allowed / forbidden / mixed      E3  6 workers x P0, P2
#   E4  the E1 pilot pairs, E2 and E3 with the W4A16 models          E5  6 workers x clean / contaminated
#   E6  the selected C with one worker
#
#   bash scripts/run_pilot.sh                   # all experiments
#   bash scripts/run_pilot.sh --exps E2,E3      # only some
#   bash scripts/run_pilot.sh --fake            # CPU-only test of the pipeline (no models)
#   bash scripts/run_pilot.sh --openrouter      # OpenRouter API instead of GPUs -> results/pilot_openrouter
#
# Results: $RESULTS_DIR/pilot (default ./results/pilot), separate from the main run.
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh" || exit 1
usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; usage_common; }
parse_args "$@"

RUN_NAME="${RUN_NAME:-pilot}"
(( OPENROUTER )) && RUN_NAME="${RUN_NAME}_openrouter"   # API results never mix with GPU results
(( FAKE )) && RUN_NAME="${RUN_NAME}_fake"
if (( ! REPORT_ONLY )); then
  check_gpus
  ensure_eval_deps
  ensure_models
fi
run_experiments "$RUN_NAME" --pilot --ids-file "$REPO_ROOT/datasets/pilot_ids.txt"
rc=$?

CHECK="$EXPS"; (( AL_EVAL )) && CHECK="$CHECK,AJ"; (( AL_ONLY )) && CHECK="AJ"   # what this run produced
"$PYTHON" - "$RESULTS_DIR/$RUN_NAME" "$CHECK" "$rc" <<'EOF'
import json, sys
from collections import Counter
from pathlib import Path
res, exps, run_rc = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3])
bad = 0
for e in exps + ([] if exps == ["AJ"] else ["J"]):
    f = res / "raw" / f"{e}.jsonl"
    rows = {}
    if f.exists():
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line); rows[r["key"]] = r
            except Exception:
                pass
    st = Counter(r["status"] for r in rows.values())
    tok = sum((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0) for r in rows.values())
    ok = len(rows) > 0 and st.get("error", 0) == 0
    bad += (not ok) and e != "J"
    print(f"[{'OK ' if ok else 'BAD'}] {e}: {len(rows)} calls {dict(st)} tokens={tok:,}")
failed = []
log = res / "runlog.jsonl"
if log.exists():   # experiments of the last session that ended with an error (e.g. a model that did not load)
    ev = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    last = max((i for i, e in enumerate(ev) if e.get("event") == "session"), default=0)   # this run
    failed = sorted({e["exp"] for e in ev[last:] if e.get("event") == "failed"})
for e in failed:
    print(f"[BAD] stage {e}: failed in this run (see the 'skip' / 'failed' lines above)")
bad += len(failed)
if run_rc and not bad:
    bad = 1
    print(f"[BAD] the run exited with code {run_rc}")
print("pilot check:", "passed" if not bad else f"FAILED ({bad} problem(s))")
sys.exit(1 if bad else 0)
EOF
check=$?
log "pilot done (run rc=$rc, check rc=$check): $RESULTS_DIR/$RUN_NAME/report.html"
exit $(( rc || check ))
