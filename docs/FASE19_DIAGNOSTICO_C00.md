# Fase 19 — Diagnóstico científico da regressão C00 (ERA5 → radar Sumaré)

**Versão:** 2026-11-24 · **Escopo:** validação temporal de 2021–2022, somente.  
**Não altera:** Zarr, código do treino, `best_full.pt`, `latest.pt`, `manifest.json` ou `status.json`.  
**Testes bloqueados:** `test_primary` e `test_stress_ood` não são abertos.

## 1. Propósito

O treinamento integral C00 terminou com `best_full.pt`, 451.914 atualizações e MSE global de **0,0031042153984329342** na validação integral. A previsão trivial zero obteve **0,0032346136**, correspondente a skill global **+4,03%**. Esse resultado não prova habilidade de localizar os ecos, avaliar eventos intensos nem generalização fora do período de validação.

Este pacote responde a perguntas específicas:

1. A rede acerta *onde* há eco, para limiares de 20 a 50 dBZ?
2. A saída está próxima de zero, suavizada, negativa ou acima da escala treinada?
3. O ganho contra a previsão nula persiste em pixels únicos, removendo multiplicidade de patches?
4. O desempenho supera uma referência climatológica estimada **apenas com o treino**?
5. Quais horários e regiões apresentam maiores erros?
6. Quão sensível é o ganho a grupos temporais (análise exploratória por mês)?

## 2. Arquivos entregues

```text
adapter/reference_regression_diagnostics.py     # contadores, scores e mosaicos em NumPy
scripts/19_build_c00_climatology.py              # climatologia treino-only, global e espacial
scripts/19_evaluate_c00_regression.py            # inferência determinística + avaliações
scripts/19_render_c00_diagnostics.py             # desenha figuras sem PyTorch e sem Zarr
tests/test_phase19_c00_diagnostics.py            # testes da camada científica
docs/FASE19_DIAGNOSTICO_C00.md                    # este documento
```

Não substitua arquivos existentes; descompacte com `unzip -n`, verifique `git status` e mantenha o código congelado do treinamento intacto.

## 3. Preparação na `librae`

```bash
PROJECT="$HOME/repositories/rionowcastdf"
PYTHON="$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python"
DATA="$PROJECT/datasets/corrdiff_reference_v1"
PHYS="$HOME/repositories/physicsnemo"
RUN="$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1"
DIAGS="$HOME/corrdiff_training_runs/phase19/diagnostics_C00"

cd "$PROJECT"
# Transferir antes o ZIP para a máquina e apontar o caminho real abaixo:
unzip -n /CAMINHO/FASE19_DIAGNOSTICO_C00_2026-11-24.zip -d "$PROJECT"

"$PYTHON" -m unittest discover -s tests -p 'test_phase19_c00_diagnostics.py' -v

# Checar checkpoint e contrato
ls -lh "$RUN/best_full.pt" "$DATA/validation.zarr/.zgroup"
cat "$RUN/status.json"
sha256sum "$RUN/best_full.pt"
```

Esperamos hash do checkpoint: `6ae378efab99857e0661a9daacf5fc335a8d6eb31825a73345677c237582e31d`. O avaliador recalcula o SHA e verifica as identidades congeladas, o estado `COMPLETED`, o `run_kind=full`, o split `validation`, o contrato da Fase 18 e o commit exato do PhysicsNeMo. Não abre `test_primary` ou `test_stress_ood`.

### 3.1 Smoke de CPU — recomendado primeiro

CPU é o padrão por causa do superaquecimento anterior da GPU 0. Comece com **8 horários** para validar o encadeamento; a amostra é pequena demais para qualquer conclusão científica:

```bash
mkdir -p "$DIAGS"

nohup "$PYTHON" -u scripts/19_evaluate_c00_regression.py \
  --dataset-dir "$DATA" \
  --checkpoint "$RUN/best_full.pt" \
  --physicsnemo-dir "$PHYS" \
  --output-dir "$DIAGS/cpu_smoke_8h_v1" \
  --device cpu --cpu-threads 4 --batch-size 8 --max-hours 8 \
  > "$DIAGS/cpu_smoke_8h_v1.log" 2>&1 < /dev/null &
echo "PID=$!"

tail -f "$DIAGS/cpu_smoke_8h_v1.log"
```

O script cria `diagnostic_status.json` com `COMPLETED` ou `FAILED`, sem modificar nenhum artefato do treinamento. O CPU pode ser lento; não há necessidade de aquecer a GPU 0 para esse primeiro ensaio.

### 3.2 Amostra sistemática de 64 horários (comparável ao protocolo de validação reduzida)

```bash
nohup "$PYTHON" -u scripts/19_evaluate_c00_regression.py \
  --dataset-dir "$DATA" \
  --checkpoint "$RUN/best_full.pt" \
  --physicsnemo-dir "$PHYS" \
  --output-dir "$DIAGS/validation_64h_cpu_v1" \
  --device cpu --cpu-threads 4 --batch-size 8 --max-hours 64 \
  > "$DIAGS/validation_64h_cpu_v1.log" 2>&1 < /dev/null &
```

A seleção por `np.linspace(0,14424,64,dtype=int)` segue o mesmo princípio de horários fixos do `val_indices` utilizado na Fase 19, **mas a predição usa o checkpoint final**, não aquele disponível nos passos intermediários do treinamento. Portanto, as perdas não têm de coincidir com os resultados dos passos anteriores. A amostra é sistemática e **não substitui** a validação integral.

### 3.3 Climatologia *train-only* — duas alternativas

Uma previsão climatológica escalar utiliza a média dos valores de `target_code/50` sobre pixels válidos únicos do **treinamento**. A climatologia espacial calcula uma média por posição da grade 70×84. Onde não houver amostras válidas no treino, a climatologia espacial usa a média escalar, e o fato é registrado no JSON.

Para uma referência preliminar (256 horários de treino escolhidos sistematicamente):

```bash
nohup "$PYTHON" -u scripts/19_build_c00_climatology.py \
  --dataset-dir "$DATA" \
  --output "$DIAGS/climatology_train_256h.npz" \
  --max-hours 256 \
  > "$DIAGS/climatology_train_256h.log" 2>&1 < /dev/null &
```

Para uma climatologia **completa**, mais adequada como baseline definitivo, utilize todos os 75.319 horários de treino (`--max-hours 0`). É uma leitura grande de Zarr, executada em CPU e sem rede neural:

```bash
nohup "$PYTHON" -u scripts/19_build_c00_climatology.py \
  --dataset-dir "$DATA" \
  --output "$DIAGS/climatology_train_full.npz" \
  --max-hours 0 \
  > "$DIAGS/climatology_train_full.log" 2>&1 < /dev/null &
```

Depois de gerar uma climatologia, execute **nova avaliação** com uma saída diferente (nunca sobrescrever resultados existentes), acrescentando:

```text
--climatology "$DIAGS/climatology_train_full.npz"
```

O avaliador verifica o hash do `.npz` e a identidade do contrato do dataset, rejeitando arquivo adulterado ou proveniente de outro conjunto. `climatology_train_256h` deve ser identificada como **preliminar**, nunca como climatologia integral do período 2011–2020.

### 3.4 Avaliação integral da validação

A avaliação integral reexecuta as previsões com `best_full.pt` em **todos os 14.425 horários / 692.400 patches**. Pode ser dispendiosa. Recomenda-se executar primeiro o smoke e a avaliação de 64 horários.

Se for seguro usar a GPU 1 **após teste de refrigeração**, a chamada é:

```bash
nohup "$PYTHON" -u scripts/19_evaluate_c00_regression.py \
  --dataset-dir "$DATA" \
  --checkpoint "$RUN/best_full.pt" \
  --physicsnemo-dir "$PHYS" \
  --output-dir "$DIAGS/validation_full_gpu1_v1" \
  --device cuda:1 --max-temp-c 80 --thermal-every-hours 1 \
  --batch-size 8 --max-hours 0 \
  --climatology "$DIAGS/climatology_train_full.npz" \
  > "$DIAGS/validation_full_gpu1_v1.log" 2>&1 < /dev/null &
```

**Atenção:** o monitor do programa verifica temperatura no início e depois de cada horário, mas não é uma proteção física contínua contra falhas repentinas. Não utilize GPU 0 sob aquecimento não corrigido. Se necessário, use `--device cpu` no comando integral, sabendo que poderá demorar bastante. O programa não oferece `--resume` nesta versão: se interrompido, escolha uma nova saída para reiniciar a análise. Os resultados de uma execução já concluída permanecem intactos.

### 3.5 Gerar imagens em outro venv, sem alterar o venv validado

Se `matplotlib` não estiver instalado no ambiente PhysicsNeMo, os dados numéricos serão mantidos e o script registrará `plot_warning`. Você pode criar um venv simples de visualização, **sem alterar** `corrdiff_reference_reproduced_cu129_v4`:

```bash
python3 -m venv "$HOME/.venvs/c00-diagnostics-plots"
"$HOME/.venvs/c00-diagnostics-plots/bin/python" -m pip install numpy matplotlib
"$HOME/.venvs/c00-diagnostics-plots/bin/python" \
  "$PROJECT/scripts/19_render_c00_diagnostics.py" \
  --diagnostic-dir "$DIAGS/validation_64h_cpu_v1"
```

O renderizador lê apenas os resultados salvos e os mosaicos `.npz`; não abre Zarr nem requer PhysicsNeMo.

## 4. Formulação dos indicadores

Seja \(Y\in\{0,0.4,0.5,\ldots,1\}\) o código radar normalizado, \(\hat Y\) o escore contínuo da regressão, e \(M\) a máscara válida.

### 4.1 MSE, MAE, viés e erros condicionais

- `MSE = sum_{M=1}(Yhat-Y)^2 / n_valid`;
- `RMSE = sqrt(MSE)`;
- `MAE = sum_{M=1}|Yhat-Y| / n_valid`;
- `bias = sum_{M=1}(Yhat-Y) / n_valid`;
- `echo_mse` restringe pixels de alvo `Y>=0.4`;
- `no_echo_mse` restringe pixels válidos com `Y==0`;
- MSE por classe verdadeira (0, 20, 25, ..., 50) identifica onde ocorrem erros.

A predição **não é arredondada nem limitada** a `[0,1]` antes das métricas. Frações negativas e maiores que 1 são relatadas. Uma saída contínua como 0,63 não é medição física de 31,5 dBZ.

### 4.2 Confusão de eventos por limiar

Para cada \(t\in\{20,25,30,35,40,45,50\}\) dBZ, definimos `evento observado = M & (Y >= float32(t/50))` e `evento previsto = M & (Yhat >= float32(t/50))`.

A partir de TP, FP, FN e TN:

- `POD/recall = TP/(TP+FN)` (probabilidade de detecção);
- `precision = TP/(TP+FP)`;
- `FAR = FP/(TP+FP)` (**false alarm ratio**, não false positive rate);
- `CSI = TP/(TP+FP+FN)`;
- `F1 = 2TP/(2TP+FP+FN)`;
- `frequency_bias = (TP+FP)/(TP+FN)`.

Denominadores zero geram `null` no JSON ou campos vazios no CSV, **não zero arbitrário**. Não são utilizados pixels desconhecidos ou testes bloqueados.

### 4.3 Baselines e skill

Previsão zero: `Yhat=0`. Previsão climatológica escalar: `Yhat=mean_train`. Previsão climatológica espacial: média **do treino** no mesmo ponto da grade (amostras válidas únicas). `skill = 1 - MSE_model / MSE_baseline`.

Um skill positivo revela ganho em relação ao baseline **nesse escopo e métrica**, não garante POD/CSI positivos nem ganho sobre climatologia em todos os períodos.

### 4.4 Duas maneiras de contabilizar o espaço

- **`patch_*`:** cada um dos 48 patches por horário contribui com seus próprios pixels. É a mesma ponderação utilizada na validação da Fase 19 e permite comparar MSE global diretamente com `0.0031042153984329342` quando `--max-hours 0` e `best_full.pt` são usados. Pixels espaciais cobertos várias vezes possuem multiplicidade maior.
- **`unique_*`:** recompõe a grade 70×84 a cada horário, verifica que alvo e máscara coincidam nas sobreposições, e calcula a **média das predições** para cada pixel coberto por mais de um patch. Cada pixel válido da grade entra uma vez na métrica. É uma avaliação distinta do objetivo patch-weighted; seus valores não precisam coincidir.

Ambas as avaliações são reproduzíveis. Os pixels únicos por horário **ainda não são independentes no tempo**.

### 4.5 Distribuição das previsões

Histogramas: todos os pixels válidos, condicionados por eco ou sem eco. A faixa do histograma é `[-1,2]` com passo 0,005 na escala `code/50`. Valores fora da faixa são contabilizados à parte; quantis informados são **aproximados e condicionados a essa faixa**. Registra proporção de previsões negativas, superiores a 1 e acima de 0,4.

### 4.6 Dependência temporal

O script armazena totais quadráticos **por horário** e aplica reamostragem exploratória de blocos de **mês UTC**. O intervalo percentil de 95% não é inferência garantida: meses adjacentes podem ser dependentes, e seleções sistemáticas de 64 horários não representam amostragem aleatória estrita. Uma análise científica definitiva deve acrescentar episódios meteorológicos, sazonalidade e incerteza por blocos temporais adequados.

### 4.7 Mapas representativos

O programa seleciona, dentre os horários **efetivamente avaliados**, um com maior fração de eco, um com maior MSE único e, se disponível, um sem eco. Salva matrizes em `maps_data/*.npz` e figuras observação/previsão/erro em `figures/`.

Esses horários são exemplos **selecionados por critério**, não uma amostra aleatória, e não podem substituir estatísticas agregadas. Eles não representam todo o período se apenas 8 ou 64 horários foram avaliados.

## 5. Artefatos produzidos

```text
diagnostics_C00/
  validation_64h_cpu_v1/
    diagnostic_status.json          # RUNNING, COMPLETED ou FAILED
    summary.json                    # contratos, amostragem, resultados e CI exploratório
    metrics_by_hour.csv             # por horário: patch e grade única
    thresholds_patch.csv            # POD, FAR, CSI, F1, bias e confusão por limiar
    thresholds_unique.csv           # mesmos limiares após de-duplicação espacial
    classes_patch.csv               # MSE e média predita por classe observada
    classes_unique.csv
    prediction_histogram.csv
    maps_data/
      high_echo.npz                 # radar, predição, máscara e timestamp
      hard_case.npz
      no_echo.npz                   # somente se disponível
    figures/
      distribuicao_previsoes.png
      metricas_por_limiar.png
      baselines_mse.png
      mse_por_horario.png
      mapa_*.png
```

A climatologia possui dois artefatos relacionados:

- `climatology_train_full.npz`: média escalar, campo de médias, contagens por grade;
- `climatology_train_full.json`: contrato, total de horários, método de amostragem, hash do `.npz`, fonte apenas treino.

## 6. Critérios de aceitação da avaliação integral

1. `diagnostic_status.json` com `status=COMPLETED`.
2. `summary.json` com `full_validation=true`, `validation_hours_used=14425`, `validation_patches_used=692400` e `test_splits_accessed=false`.
3. `metrics.patch_model.summary.valid_pixels == 706116268` e `echo_pixels == 9268621`.
4. `metrics.patch_model.summary.mse` deve reproduzir **aproximadamente** `0.0031042153984329342` (pequenas diferenças de ponto flutuante conforme CPU/CUDA são possíveis).
5. `comparison.patch.zero_mse` deve reproduzir **aproximadamente** `0.0032346136`.
6. Identidade `best_full.pt` e `reference_fingerprint` devem coincidir com o treinamento.
7. Métricas POD/FAR/CSI devem ser interpretadas por limiar; ganhos em MSE não garantem boa detecção.
8. Climatologia amostral e integral jamais devem ser relatadas como equivalentes.

## 7. Limitações e decisões posteriores

- Este pacote é diagnóstico da **regressão**. Não treina difusão nem modifica a Fase 19.
- Saídas de C00 são contínuas; limiares operacionais derivados são uma decisão de avaliação, não classes previstas pela rede.
- Alvos observacionais são **classes de refletividade exibida**, não precipitação horária nem 0 dBZ medido.
- Os mapas usam índices de grade e não constituem um novo georreferenciamento físico.
- Testes principais e OOD devem continuar bloqueados até a seleção final do protocolo.
- Para estudos de eventos extremos será útil acrescentar métricas por evento, *Fractions Skill Score* (FSS), contornos, objetos e análise diurna/sazonal; essas rotinas não estão implementadas nesta versão.
- Antes de nova inferência GPU prolongada na `librae`, investigar refrigeração; a placa 0 já alcançou 93 °C e `SW Thermal Slowdown: Active`.

## 8. Ver resultados rapidamente

```bash
OUT="$HOME/corrdiff_training_runs/phase19/diagnostics_C00/validation_64h_cpu_v1"
cat "$OUT/diagnostic_status.json"
"$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python" - "$OUT/summary.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
print('Horas:', x['validation_hours_used'], 'integral:', x['full_validation'])
print('Skill patch versus zero:', x['comparison']['patch']['skill_vs_zero'])
print('Skill pixels únicos versus zero:', x['comparison']['unique']['skill_vs_zero'])
print('MSE pixels com eco:', x['metrics']['patch_model']['summary']['echo_mse'])
print('Intervalo exploratório por mês:', x['month_block_bootstrap']['unique'])
PY
```

**Próxima decisão científica:** confrontar os ganhos de MSE com POD/CSI/FAR e climatologia; analisar os casos de eco. Somente então decidir se há mérito em ampliar a regressão ou começar a difusão residual C00 com o checkpoint atual.
