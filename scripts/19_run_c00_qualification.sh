#!/usr/bin/env bash
set -euo pipefail
PROJECT="${PROJECT:-$HOME/repositories/rionowcastdf}"
PYTHON="${PYTHON:-$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python}"
DATA="${DATA:-$PROJECT/datasets/corrdiff_reference_v1}"
PHYS="${PHYS:-$HOME/repositories/physicsnemo}"
DOCTOR="${DOCTOR:-$HOME/corrdiff_environment_bundles/doctor_reproduced_cu129_v4.json}"
BASE="${BASE:-$HOME/corrdiff_training_runs/phase19}"
OUT="${OUT:-$BASE/qualification_C00_v1}"
GPU_UUID="${GPU_UUID:-GPU-593dbef3-fd2f-c552-f399-268a83e97ba6}"
HOURS="${HOURS:-64}"; MEMBERS="${MEMBERS:-4}"; STEPS="${STEPS:-12}"
SIGMA_MIN="${SIGMA_MIN:-0.01}"; SIGMA_MAX="${SIGMA_MAX:-8}"
BATCH_SIZE="${BATCH_SIZE:-4}"; MAX_TEMP_C="${MAX_TEMP_C:-85}"
mkdir -p "$OUT"; cd "$PROJECT"
case "${1:-}" in
 audit)
   exec "$PYTHON" -u scripts/19_audit_c00.py --dataset-dir "$DATA" --regression-run "$BASE/C00_regression_full_seed42_v1" --diffusion-run "$BASE/C00_diffusion_full_seed42_v1" --doctor-report "$DOCTOR" --output-dir "$OUT/audit"
   ;;
 smoke|generate)
   action="$1"; if [[ "$action" == smoke ]]; then n=2; name=smoke; else n="$HOURS"; name=campaign; fi
   test -f "$OUT/audit/audit.json" || { echo 'Execute audit primeiro'; exit 2; }
   if [[ "$action" == generate ]];then
     "$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="COMPLETED", "Smoke não concluído"' "$OUT/smoke/generation_status.json"
   fi
   export CUDA_VISIBLE_DEVICES="$GPU_UUID"
   exec "$PYTHON" -u scripts/19_generate_evaluate_c00.py generate --audit "$OUT/audit/audit.json" --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" --output-dir "$OUT/$name" --gpu-uuid "$GPU_UUID" --hours "$n" --members "$MEMBERS" --steps "$STEPS" --sigma-min "$SIGMA_MIN" --sigma-max "$SIGMA_MAX" --batch-size "$BATCH_SIZE" --max-temp-c "$MAX_TEMP_C"
   ;;
 evaluate-smoke|evaluate)
   name=campaign; [[ "$1" == evaluate-smoke ]] && name=smoke
   exec "$PYTHON" -u scripts/19_generate_evaluate_c00.py evaluate --generation-dir "$OUT/$name" --output-dir "$OUT/${name}_results"
   ;;
 status)
   date; nvidia-smi --query-gpu=index,uuid,temperature.gpu,utilization.gpu,clocks.sm,memory.used --format=csv
   for p in "$OUT/smoke" "$OUT/campaign"; do
     echo "===== $p ====="; if [[ -f "$p/generation_status.json" ]];then cat "$p/generation_status.json";echo;fi
     if [[ -d "$p/hours" ]];then find "$p/hours" -name 'hour_*.npz' -type f | wc -l;fi
   done
   ;;
 *) echo 'Usage: 19_run_c00_qualification.sh audit|smoke|evaluate-smoke|generate|evaluate|status' >&2; exit 2;;
esac
