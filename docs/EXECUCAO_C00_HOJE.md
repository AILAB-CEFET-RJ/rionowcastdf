# Fase 19: protocolo de partida do treinamento C00 completo

**Estado:** implementação proposta e testada em CPU para invariantes de protocolo; execução GPU e pré-checagem de equivalência do leitor exigidas no servidor `librae`. A execução completa **não foi iniciada pelo assistente**. Base remota inspecionada: `AILAB-CEFET-RJ/rionowcastdf`, branch `chore/reorganizar-estrutura`, commit `e534726b7129feb8e5252b13d4fc53def657ca91` (12 nov. 2026). Consultar HEAD antes de registrar a campanha.

## 1. Premissas e alcance

- **Dataset vigente:** `datasets/corrdiff_reference_v1`, representação `target_code / 50`, 48 patches de 32x32 por horário, stride 8, entrada ERA5 raw12 normalizada com estatísticas congeladas **apenas de treino**.
- **Treino:** 75.319 horas, 3.615.312 patches; **validação:** 14.425 horas, 692.400 patches. Os dois conjuntos de teste de 2023 e 2024 não são abertos por este código.
- **Hardware:** GPU única inicialmente (`cuda:0`); não usar `torchrun`, DDP ou duas placas ainda. Runtime aprovado com CUDA 12, duas RTX 2080 Ti físicas, Doctor 11/11 PASS. 
- **Arquitetura:** instancia as mesmas classes reais PhysicsNeMo do smoke F18 (`CorrDiffRegressionUNet` e `EDMPrecondSuperResolution`) com `model_channels=64`, 32x32, `channel_mult=[1,2,2]` e embeddings de posição do smoke; qualquer mudança posterior dessa configuração exige nova identidade de experimento.
- **Objetivo desta entrega:** iniciar a *primeira passagem completa* pela partição de treino C00, em um processo sem limite de atualizações, com validação integral ao final da época. **Uma época não equivale a convergência nem à campanha multi-seed C00 da Fase 17.**
- **Dependência:** os oito arquivos do pacote `phase18_reference_migration_v1.zip` já devem estar no projeto (o usuário executou seus smokes); o novo treinador usa `scripts/18_reference_model_smoke.py` como fábrica de modelos e `configs/phase18_reference_contract.json` como proteção de identidade.

## 2. Instalação dos novos arquivos

Transferir o ZIP desta entrega ao servidor. No checkout correto:

```bash
cd "$HOME/repositories/rionowcastdf"
git status --short
git branch --show-current
unzip -n /CAMINHO/Fases_19_21_C00_Implementacao_2026-11-13.zip -d .
PYTHON="$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python"
"$PYTHON" -m unittest discover -s tests -p 'test_phase19_c00_protocol.py' -v
```

**Não utilizar** `git add .` na raiz: os datasets, os outputs e eventuais logs podem conter dados operacionais.

## 3. Preflight obrigatório, com equivalência do leitor

```bash
cd "$HOME/repositories/rionowcastdf"
PYTHON="$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python"
DATA="$PWD/datasets/corrdiff_reference_v1"
PHYS="$HOME/repositories/physicsnemo"
RUNS="$HOME/corrdiff_training_runs/phase19"
mkdir -p "$RUNS"

"$PYTHON" -u scripts/19_preflight_c00.py \
  --dataset-dir "$DATA" \
  --physicsnemo-dir "$PHYS" \
  --doctor-report "$HOME/corrdiff_environment_bundles/doctor_reproduced_cu129_v4.json" \
  --gpu 0 \
  --output "$RUNS/preflight_C00_v1.json"
```

Critério: JSON com `status=PASS`, contagens exatas, amostras do leitor rápido idênticas às do `ReferenceReader` por split, Doctor aprovado e commit NVIDIA correto. Se falhar, **não iniciar treinamento**.

## 4. Rehearsal operacional (8 atualizações, saída separada)

Essa etapa é apenas uma verificação de I/O e checkpoint de campanha, diferente dos smokes F18. Observe o log, confirme checkpoint e validação amostral. O destino deve ser novo.

```bash
nohup "$PYTHON" -u scripts/19_train_c00.py \
  --stage regression \
  --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" \
  --run-dir "$RUNS/C00_regression_rehearsal_v1" \
  --epochs 1 --batch-size 8 --workers 2 \
  --model-channels 64 --gpu 0 --seed 42 --lr 0.0001 \
  --checkpoint-every 4 --validate-every 4 \
  --val-hours 2 --log-every 1 --rehearsal-updates 8 \
  > "$RUNS/C00_regression_rehearsal_v1.log" 2>&1 < /dev/null &
echo "PID=$!"
```

```bash
tail -f "$RUNS/C00_regression_rehearsal_v1.log"
cat "$RUNS/C00_regression_rehearsal_v1/status.json"
```

Critério: `REHEARSAL_DONE`, checkpoints `latest.pt`, evento `validation_sampled` com perda finita e `test_splits_accessed=false`. A validação do rehearsal cobre dois horários completos e **não** representa validação do modelo.

## 5. Iniciar a primeira regressão C00 com cobertura integral

**Este comando lança o treinamento de verdade.** Não há limite de passos; a época consome 3.615.312 patches. Uma época terá 451.914 batches com `batch-size=8`, exceto se todos os pixels de algum batch forem inválidos (batch consumido sem atualização). O código salva automaticamente o cursor por checkpoint; uma interrupção não exige reiniciar desde o zero.

```bash
nohup "$PYTHON" -u scripts/19_train_c00.py \
  --stage regression \
  --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" \
  --run-dir "$RUNS/C00_regression_full_seed42_v1" \
  --epochs 1 --batch-size 8 --workers 2 \
  --model-channels 64 --gpu 0 --seed 42 --lr 0.0001 \
  --grad-clip 1.0 --checkpoint-every 2000 \
  --validate-every 5000 --val-hours 64 --log-every 100 \
  > "$RUNS/C00_regression_full_seed42_v1.log" 2>&1 < /dev/null &
echo "PID=$!"
```

Acompanhar:

```bash
tail -f "$RUNS/C00_regression_full_seed42_v1.log"
watch -n 5 nvidia-smi
cat "$RUNS/C00_regression_full_seed42_v1/status.json"
head -n 5 "$RUNS/C00_regression_full_seed42_v1/metrics.csv"
```

Status esperado durante a execução: `RUNNING`. Status `COMPLETED` **somente depois** de percorrer o treino e avaliar os 692.400 patches de validação ao fim da época. O arquivo `best_full.pt` surge somente após uma validação integral. As validações intermediárias usam uma seleção temporal determinística de 64 horas (3.072 patches), **não** todo o conjunto.

### Retomar após interrupção

**Usar o mesmo comando** com `--resume` e mesmo `--run-dir` (o redirecionamento de log pode usar um novo arquivo). Não mudar épocas, tamanho de batch, LR, sementes, código do treinador ou número de workers, pois o manifesto de reprodutibilidade é verificado. Exemplo:

```bash
nohup "$PYTHON" -u scripts/19_train_c00.py \
  --stage regression --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" \
  --run-dir "$RUNS/C00_regression_full_seed42_v1" \
  --epochs 1 --batch-size 8 --workers 2 \
  --model-channels 64 --gpu 0 --seed 42 --lr 0.0001 \
  --grad-clip 1.0 --checkpoint-every 2000 \
  --validate-every 5000 --val-hours 64 --log-every 100 \
  --resume > "$RUNS/C00_regression_full_seed42_v1_resume.log" 2>&1 < /dev/null &
```

Não iniciar dois processos apontando para o mesmo run-dir. O arquivo de lock impede escrita simultânea.

## 6. Executar difusão C00 depois do checkpoint de regressão validado

A difusão precisa do **`best_full.pt` de regressão**, não dos checkpoints técnicos de F18. Antes de iniciar:

```bash
"$PYTHON" - <<'PY'
import json, pathlib
p=pathlib.Path.home()/'corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/status.json'
s=json.loads(p.read_text());print(s['status']);assert s['status']=='COMPLETED'
PY
```

Depois:

```bash
nohup "$PYTHON" -u scripts/19_train_c00.py \
  --stage diffusion \
  --dataset-dir "$DATA" --physicsnemo-dir "$PHYS" \
  --regression-checkpoint "$RUNS/C00_regression_full_seed42_v1/best_full.pt" \
  --run-dir "$RUNS/C00_diffusion_full_seed42_v1" \
  --epochs 1 --batch-size 8 --workers 2 \
  --model-channels 64 --gpu 0 --seed 42 --lr 0.0001 \
  --grad-clip 1.0 --checkpoint-every 2000 \
  --validate-every 5000 --val-hours 64 --log-every 100 \
  > "$RUNS/C00_diffusion_full_seed42_v1.log" 2>&1 < /dev/null &
```

A validação EDM usa ruídos reproduzíveis por seed separado, com normalização pelo número de pixels válidos. A regressão é congelada. Este treinamento completo da difusão começa somente após a regressão completa ter sido selecionada.

## 7. Limitações e critérios de avanço

- O treino atual é **FP32, GPU única**. Duas GPUs, FP16/mixed precision e DDP são possíveis trabalhos posteriores, não premissas verificadas de F19.
- O pacote foi validado por **oito testes CPU de protocolo**, sem execução GPU nem amostra Zarr real neste ambiente. O preflight e rehearsal no CEFET são bloqueios explícitos antes do lançamento longo.
- A rede com `model_channels=64` corresponde à configuração `mini` do exemplo NVIDIA verificado (o smoke anterior utilizou `32` por padrão). Esta é uma nova identidade experimental, agora percorrendo a partição integral. Mudar largura, perda, amostragem ou estratégia de balanceamento exige novo run-ID.
- Treinar com perda média sem ponderação pode favorecer ausência de eco. A validação intermediária registra também erro sobre pixels com eco na regressão. Antes de declarar qualidade científica, confrontar baselines e extremos e fechar o protocolo de métricas.
- Uma época cobre todos os patches, mas não assegura convergência. Novas épocas ou arquiteturas/hiperparâmetros devem ser planejadas em novas campanhas ou em extensões formalmente registradas, não editando o manifesto de uma execução existente.
- Para a defesa, as métricas finais devem ter denominadores por pixel único/hora e intervalos de incerteza compatíveis com dependência temporal; não considerar patches sobrepostos como independentes.

## 8. Versionar o código sem registrar dados

```bash
git add adapter/reference_training_dataset.py \
  scripts/19_train_c00.py scripts/19_preflight_c00.py scripts/19_plot_training.py \
  tests/test_phase19_c00_protocol.py \
  docs/EXECUCAO_C00_HOJE.md docs/PLANO_FASES_19_A_21.md

git diff --cached --check
git commit -m 'feat: add resumable masked full-reference C00 training protocol'
git push origin chore/reorganizar-estrutura
```

Ajuste o comando de `git add` apenas se os dois arquivos de documentação estiverem nos caminhos corretos. O relatório acadêmico das fases 0–17 e as figuras podem ser adicionados ao repositório em commit documental separado.

## 9. Produzir curvas a partir de dados reais

Depois que o treinamento começar a registrar perdas, gerar gráficos exclusivamente a partir do `metrics.csv`, sem interpolar dados inexistentes:

```bash
"$PYTHON" scripts/19_plot_training.py \
  --run-dir "$RUNS/C00_regression_full_seed42_v1" \
  --output-dir "$RUNS/C00_regression_full_seed42_v1/figures"
```

O gráfico distingue loss de treino, validação **amostral** e validação **integral** e mantém os pontos em seu índice original de atualização. Não interpretar a primeira queda/aumento como tendência convergente sem análise de janela mais longa e baselines.
