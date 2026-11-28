#!/usr/bin/env bash
# Independent C00 regression score diagnostics launcher. No GPU or model writes.
set -euo pipefail
ACTION="${1:-}"
PROJECT="${PROJECT:-$HOME/repositories/rionowcastdf}"
PYTHON="${PYTHON:-$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python}"
DATA="${DATA:-$PROJECT/datasets/corrdiff_reference_v1}"
PHYS="${PHYS:-$HOME/repositories/physicsnemo}"
RUN="${RUN:-$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1}"
DIAGS="${DIAGS:-$HOME/corrdiff_training_runs/phase19/diagnostics_C00}"
CPU_THREADS="${CPU_THREADS:-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
mkdir -p "$DIAGS"
if [[ ! -x "$PYTHON" ]];then echo "Python not executable: $PYTHON" >&2;exit 2;fi
if [[ ! -d "$PROJECT" ]];then echo "Missing project: $PROJECT" >&2;exit 2;fi
cd "$PROJECT"
case "$ACTION" in
  existing)
    src="$DIAGS/validation_64h_cpu_v1"
    dest="$DIAGS/score_from_64h_hist_v1"
    if [[ -e "$dest" ]];then echo "Output exists, not overwritten: $dest" >&2;exit 2;fi
    exec "$PYTHON" -u scripts/19_score_from_existing_hist.py \
      --diagnostics-dir "$src" --output-dir "$dest"
    ;;
  smoke|full)
    if [[ ! -f "$RUN/best_full.pt" ]];then echo "Missing checkpoint: $RUN/best_full.pt" >&2;exit 2;fi
    if [[ "$ACTION" == smoke ]];then
      hours=8;slug="validation_score_smoke_8h_cpu_v1"
    else
      hours=0;slug="validation_full_scores_cpu_v1"
    fi
    dest="$DIAGS/$slug";log="$DIAGS/$slug.log"
    if [[ -e "$dest" || -e "$log" ]];then
      echo "Previous execution/log exists. Use a different destination, or preserve it and rename explicitly: $dest" >&2
      exit 2
    fi
    extra=()
    if [[ -n "${CLIMATOLOGY:-}" ]];then
      [[ -f "$CLIMATOLOGY" ]] || { echo "Climatology not found: $CLIMATOLOGY" >&2;exit 2; }
      extra=(--climatology "$CLIMATOLOGY")
    fi
    export OMP_NUM_THREADS="$CPU_THREADS"
    nohup "$PYTHON" -u scripts/19_evaluate_c00_scores.py \
      --dataset-dir "$DATA" \
      --checkpoint "$RUN/best_full.pt" \
      --physicsnemo-dir "$PHYS" \
      --output-dir "$dest" \
      --device cpu \
      --cpu-threads "$CPU_THREADS" \
      --batch-size "$BATCH_SIZE" \
      --bootstrap "$BOOTSTRAP" \
      --log-every-hours 32 \
      --max-hours "$hours" \
      "${extra[@]}" \
      > "$log" 2>&1 < /dev/null &
    pid=$!
    echo "Started $ACTION CPU diagnostics: PID=$pid"
    echo "Log: $log"
    echo "Results: $dest"
    ;;
  status)
    for p in "$DIAGS/validation_score_smoke_8h_cpu_v1" "$DIAGS/validation_full_scores_cpu_v1";do
      echo "===== $p ====="
      if [[ -f "$p/diagnostic_status.json" ]];then cat "$p/diagnostic_status.json";else echo "No status yet";fi
      if [[ -f "$p.log" ]];then tail -n 8 "$p.log";fi
    done
    ;;
  *)
    echo "Usage: bash scripts/19_run_c00_score_diagnostics.sh existing|smoke|full|status" >&2
    echo "Env overrides: PROJECT PYTHON DATA PHYS RUN DIAGS CPU_THREADS BATCH_SIZE BOOTSTRAP CLIMATOLOGY" >&2
    exit 2
    ;;
esac
