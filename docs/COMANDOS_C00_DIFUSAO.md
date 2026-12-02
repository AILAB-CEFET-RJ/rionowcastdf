# Comandos de execução — C00 difusão residual

Execute **na máquina Linux/NVIDIA que efetivamente fará o treinamento**, depois do Doctor. O ZIP da Fase 20 recebido pelo orientador transfere o Zarr e os wheels, mas pode não copiar o checkpoint C00 da regressão.

## A. Implantar os scripts sem sobrescrever trabalho local

```bash
cd "$HOME/repositories/rionowcastdf"
unzip -n "$HOME/FASE19_C00_DIFUSAO_RESIDUAL_2026-11-28.zip" -d .
source "$HOME/corrdiff_reference_reproduced_cu129_v4/bin/activate"
python -m unittest discover -s tests -p 'test_phase19_c00_diffusion_generation.py' -v
```

Verificar se o `best_full.pt` do regressor está disponível:

```bash
ls -lh "$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/best_full.pt"
sha256sum "$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/best_full.pt"
```

Se estiver apenas na `librae`, transferir **da segunda máquina** por SSH interativo (host e porta já testados na máquina pessoal; o destino ainda precisa de acesso):

```bash
mkdir -p "$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1"
rsync -avh --partial -e 'ssh -p 49177' \
  vsantos@librae.eic.cefet-rj.br:/home/vsantos/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/best_full.pt \
  "$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/"
```

Se a autenticação por senha for exigida, o `rsync` interativo solicitará a senha ao operador. Não incluir senha em argumentos, scripts, Git ou relatórios. Para a segunda máquina, definir o Doctor correto:

```bash
export DOCTOR_REPORT="$HOME/corrdiff_environment_bundles/doctor_second_machine_gpu0.json"
```

Na `librae` (se o driver permitir o teste e a temperatura estiver segura), o padrão é o Doctor `doctor_reproduced_cu129_v4.json`; não é necessário o `export` acima.

## B. Preflight e treinamento

```bash
cd "$HOME/repositories/rionowcastdf"
source "$HOME/corrdiff_reference_reproduced_cu129_v4/bin/activate"

# Mostrar os parâmetros; não inicia treino nem acessa GPU
bash scripts/19_run_c00_diffusion.sh preflight

# Ensaio de 8 atualizações, novo diretório, nohup + limite térmico
bash scripts/19_run_c00_diffusion.sh smoke

# Acompanhar e confirmar REHEARSAL_DONE
cat "$HOME/corrdiff_training_runs/phase19/C00_diffusion_smoke_seed42_v1/status.json"

# Depois do smoke aprovado: uma época completa
bash scripts/19_run_c00_diffusion.sh train

# Ver status (treino e geração)
bash scripts/19_run_c00_diffusion.sh status
```

Monitorar treinamento:

```bash
RUN="$HOME/corrdiff_training_runs/phase19/C00_diffusion_full_seed42_v1"
tail -f "${RUN}.log"
```

Retomar somente se houver processo encerrado e `latest.pt` válido:

```bash
bash scripts/19_run_c00_diffusion.sh resume
```

Aproveitar parâmetros alteráveis **antes** do treino (que devem ser preservados na retomada): `BATCH`, `WORKERS`, `MODEL_CHANNELS`, `GPU`, `SEED`, `DOCTOR_REPORT`, `MAX_GPU_TEMP`. Exemplo: `BATCH=2 MAX_GPU_TEMP=78 bash scripts/19_run_c00_diffusion.sh smoke`.

## C. Gerar e avaliar

Só após `status.json` da difusão apresentar `COMPLETED`:

```bash
bash scripts/19_run_c00_diffusion.sh generation-smoke
cat "$HOME/corrdiff_training_runs/phase19/C00_generation_smoke_seed42_v1/status.json"

# Validação integral (14.425 horários, 4 membros por horário)
bash scripts/19_run_c00_diffusion.sh generation-full
```

Monitorar:

```bash
GEN="$HOME/corrdiff_training_runs/phase19/C00_generation_validation_full_seed42_v1"
tail -f "${GEN}.log"
cat "$GEN/status.json"
```

Se a geração for interrompida por temperatura/terminal e o processo estiver encerrado:

```bash
bash scripts/19_run_c00_diffusion.sh generation-resume
```

Quando concluída:

```bash
python scripts/19_plot_c00_generation.py --generation-dir "$GEN"
python scripts/19_report_c00_generation.py --generation-dir "$GEN"
python - <<'PY'
import json,os
p=os.path.expanduser('~/corrdiff_training_runs/phase19/C00_generation_validation_full_seed42_v1/summary.json')
s=json.load(open(p))
print('status:',s['status'],'full_validation:',s['full_validation'],'crosscheck:',s['regression_reference_crosscheck'])
for name in ('unique_regression','unique_member_00','unique_ensemble_mean'):
    q=s['metrics'][name]
    print(name,'MSE',q['mse'],'MAE',q['mae'],'CSI>=20',q['thresholds']['20']['csi'])
PY
```

## D. Cuidados de integridade

- Não apagar datasets, checkpoints ou direções de execução. Nomes existentes fazem o script recusar sobrescrita.
- `smoke` não habilita conclusão científica. `generation-full` e a checagem de MSE são exigidas antes de qualquer interpretação.
- Temperatura >= limite dispara parada. O checkpoint de treino persiste a cada 2000 passos, não a cada passo; a retomada repete os últimos passos não salvos.
- Se o GPU Doctor falhar, **não** contornar o requisito. Ajustar ambiente/driver de forma controlada.
- Os testes `test_primary`/`test_stress_ood` permanecem bloqueados.
