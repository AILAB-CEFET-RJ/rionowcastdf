#!/usr/bin/env bash
# C00 frozen regression -> masked EDM residual training -> validation generation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python}"
DATA="${DATA:-$ROOT/datasets/corrdiff_reference_v1}"
PHYS="${PHYS:-$HOME/repositories/physicsnemo}"
RUNS="${RUNS:-$HOME/corrdiff_training_runs/phase19}"
REG="${REG:-$RUNS/C00_regression_full_seed42_v1/best_full.pt}"
DOCTOR="${DOCTOR_REPORT:-$HOME/corrdiff_environment_bundles/doctor_reproduced_cu129_v4.json}"
GPU="${GPU:-0}"
MAX_GPU_TEMP="${MAX_GPU_TEMP:-80}"
BATCH="${BATCH:-4}"
WORKERS="${WORKERS:-2}"
MODEL_CHANNELS="${MODEL_CHANNELS:-64}"
SEED="${SEED:-42}"
STEPS="${STEPS:-8}"
MEMBERS="${MEMBERS:-4}"
DRY_RUN="${DRY_RUN:-0}"
DIFF_RUN="${DIFF_RUN:-$RUNS/C00_diffusion_full_seed${SEED}_v1}"
SMOKE_RUN="${SMOKE_RUN:-$RUNS/C00_diffusion_smoke_seed${SEED}_v1}"
GEN_SMOKE="${GEN_SMOKE:-$RUNS/C00_generation_smoke_seed${SEED}_v1}"
GEN_FULL="${GEN_FULL:-$RUNS/C00_generation_validation_full_seed${SEED}_v1}"
ACTION="${1:-help}"
die(){ printf '[C00-DIFF] ERROR: %s\n' "$*" >&2; exit 2; }
say(){ printf '[C00-DIFF] %s\n' "$*"; }
usage(){ cat <<EOF
Uso: bash scripts/19_run_c00_diffusion.sh ACTION
Acoes: preflight | smoke | train | resume | status | generation-smoke | generation-full | generation-resume
Variaveis de ambiente: PY DATA PHYS RUNS REG DOCTOR_REPORT GPU MAX_GPU_TEMP
                       BATCH WORKERS MODEL_CHANNELS SEED DIFF_RUN MEMBERS STEPS DRY_RUN
Exemplos:
 bash scripts/19_run_c00_diffusion.sh preflight
 bash scripts/19_run_c00_diffusion.sh smoke
 bash scripts/19_run_c00_diffusion.sh train
 bash scripts/19_run_c00_diffusion.sh status
 bash scripts/19_run_c00_diffusion.sh generation-smoke
 bash scripts/19_run_c00_diffusion.sh generation-full
 bash scripts/19_run_c00_diffusion.sh generation-resume
 DRY_RUN=1 bash scripts/19_run_c00_diffusion.sh train
As execucoes demoradas usam nohup e supervisao termica. Nao inicia treinamento sem acao explicita.
EOF
}
require_local(){
 [[ -x "$PY" ]] || die "Python ausente: $PY"
 [[ -f scripts/19_train_c00.py && -f scripts/18_reference_model_smoke.py ]] || die 'Treinador F19 ou modelo F18 ausente no repositório'
 [[ -f "$REG" && -f "$DATA/summary.json" && -f "$DOCTOR" ]] || die 'Checkpoint de regressão, dados ou Doctor ausentes'
 [[ "$GPU" =~ ^[0-9]+$ && "$BATCH" =~ ^[1-9][0-9]*$ && "$WORKERS" =~ ^[0-9]+$ ]] || die 'Parametros GPU/BATCH/WORKERS invalidos'
}
verify_reg(){
 "$PY" scripts/19_verify_c00_diffusion_pair.py --dataset-dir "$DATA" --regression-checkpoint "$REG"
}
verify_pair(){
 local diff_ckpt="$DIFF_RUN/best_full.pt"
 [[ -f "$diff_ckpt" ]] || die "Checkpoint de difusão ainda ausente: $diff_ckpt"
 "$PY" scripts/19_verify_c00_diffusion_pair.py --dataset-dir "$DATA" --regression-checkpoint "$REG" --diffusion-checkpoint "$diff_ckpt"
}
launch(){
 local folder="$1";shift
 local outfile="${folder}.log"
 if [[ "$DRY_RUN" == 1 ]];then
   printf '[DRY_RUN] log=%s\n' "$outfile"
   printf '[DRY_RUN] command:';printf ' %q' "$@";printf '\n'
   return
 fi
 [[ ! -e "$folder" && ! -e "$outfile" ]] || die "Saída existente: $folder ou $outfile (não sobrescrever)"
 mkdir -p "$(dirname "$folder")"
 nohup "$PY" -u scripts/19_guard_gpu.py --gpu "$GPU" --max-temp "$MAX_GPU_TEMP" \
   -- "$@" > "$outfile" 2>&1 < /dev/null &
 say "Iniciado PID $!; log: $outfile"
}
base_train=("$PY" -u scripts/19_train_c00.py --stage diffusion \
 --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" --doctor-report "$DOCTOR" \
 --regression-checkpoint "$REG" --epochs 1 --batch-size "$BATCH" \
 --workers "$WORKERS" --model-channels "$MODEL_CHANNELS" \
 --lr 0.0001 --grad-clip 1.0 --seed "$SEED" --gpu "$GPU" \
 --checkpoint-every 2000 --validate-every 5000 --val-hours 64 --log-every 100)
base_generate=("$PY" -u scripts/19_evaluate_c00_generation.py \
 --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" \
 --regression-checkpoint "$REG" --diffusion-checkpoint "$DIFF_RUN/best_full.pt" \
 --gpu "$GPU" --batch-size "$BATCH" --members "$MEMBERS" \
 --num-steps "$STEPS" --seed "$SEED" --save-every-hours 16)
case "$ACTION" in
 help|-h|--help) usage ;;
 preflight)
   require_local;verify_reg
   mkdir -p "$RUNS/preflight"
   target="$RUNS/preflight/c00_diffusion_$(date -u +%Y%m%dT%H%M%SZ).json"
   "$PY" scripts/19_preflight_c00.py --dataset-dir "$DATA" \
      --physicsnemo-dir "$PHYS" --doctor-report "$DOCTOR" --gpu "$GPU" --output "$target"
   say "PASS: $target"
   ;;
 smoke)
   require_local;verify_reg
   launch "$SMOKE_RUN" "${base_train[@]}" --run-dir "$SMOKE_RUN" --rehearsal-updates 8
   ;;
 train)
   require_local;verify_reg
   if [[ "$DRY_RUN" != 1 ]];then
     [[ -f "$SMOKE_RUN/status.json" ]] || die 'Execute e valide primeiro: smoke'
     "$PY" - "$SMOKE_RUN/status.json" <<'PY_GATE'
import json,sys
s=json.load(open(sys.argv[1]));assert s.get('status')=='REHEARSAL_DONE', 'Smoke não aprovado'
PY_GATE
   fi
   launch "$DIFF_RUN" "${base_train[@]}" --run-dir "$DIFF_RUN"
   ;;
 resume)
   require_local;verify_reg
   [[ -f "$DIFF_RUN/latest.pt" ]] || die 'Ausente latest.pt para retomar'
   if [[ "$DRY_RUN" == 1 ]];then
     printf '[DRY_RUN] resume:';printf ' %q' "${base_train[@]}" --run-dir "$DIFF_RUN" --resume;printf '\n'
   else
     logfile="$DIFF_RUN/resume_$(date -u +%Y%m%dT%H%M%SZ).log"
     nohup "$PY" -u scripts/19_guard_gpu.py --gpu "$GPU" --max-temp "$MAX_GPU_TEMP" \
       -- "${base_train[@]}" --run-dir "$DIFF_RUN" --resume > "$logfile" 2>&1 < /dev/null &
     say "Retomada PID $!; log: $logfile"
   fi
   ;;
 status)
   for target in "$SMOKE_RUN/status.json" "$DIFF_RUN/status.json" "$GEN_SMOKE/status.json" "$GEN_FULL/status.json";do
     if [[ -f "$target" ]];then say "$target";cat "$target";else say "Ausente: $target";fi
   done
   ;;
 generation-smoke)
   require_local;verify_pair
   launch "$GEN_SMOKE" "${base_generate[@]}" --max-hours 8 --members 2 --output-dir "$GEN_SMOKE"
   ;;
 generation-full)
   require_local;verify_pair
   launch "$GEN_FULL" "${base_generate[@]}" --max-hours 0 --output-dir "$GEN_FULL"
   ;;
 generation-resume)
   require_local;verify_pair
   [[ -f "$GEN_FULL/progress_state.json" ]] || die 'Sem progresso de geração para retomar'
   if [[ "$DRY_RUN" == 1 ]];then
     printf '[DRY_RUN] generation-resume:';printf ' %q' "${base_generate[@]}" --max-hours 0 --output-dir "$GEN_FULL" --resume;printf '\n'
   else
     logfile="$GEN_FULL/resume_$(date -u +%Y%m%dT%H%M%SZ).log"
     nohup "$PY" -u scripts/19_guard_gpu.py --gpu "$GPU" --max-temp "$MAX_GPU_TEMP" \
       -- "${base_generate[@]}" --max-hours 0 --output-dir "$GEN_FULL" --resume > "$logfile" 2>&1 < /dev/null &
     say "Geração retomada PID $!; log: $logfile"
   fi
   ;;
 *)usage;die "Acao desconhecida: $ACTION" ;;
esac
