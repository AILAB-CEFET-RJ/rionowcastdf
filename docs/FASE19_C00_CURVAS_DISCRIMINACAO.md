# Fase 19 — Discriminação, ROC/PR e avaliação integral de regressão C00

Data da implementação: 25/11/2026. Escopo: **somente validação**. Mantém treino, checkpoint, dataset congelado e testes de 2023–2024 intactos.

## Pergunta científica

A regressão C00 produziu apenas valores entre aproximadamente -0,0146 e +0,1137 na amostra sistemática de 64 horários. Portanto não classificou **nenhum** pixel como >=20 dBZ (código/50 >= 0,4), embora tenha reduzido a MSE global em comparação à previsão nula. Isso **não basta** para concluir que o modelo não discrimina, pois um escore baixo pode ainda estar ordenado entre pixels com/sem eco. Este pacote avalia essa discriminação sem fingir que a saída é uma probabilidade calibrada.

## Arquivos e funções

- `adapter/reference_score_diagnostics.py`: métricas e acumulação de histogramas, sem PyTorch, Zarr ou GPU.
- `scripts/19_score_from_existing_hist.py`: aproveita `prediction_histogram.csv` dos 64 horários já concluídos; gera somente **ROC/PR e varredura aproximadas, por patch e para o evento >=20 dBZ**. Não reexecuta a rede.
- `scripts/19_evaluate_c00_scores.py`: cópia **aditiva** do avaliador original, acrescida da análise de discriminação de eventos >=20/30/40/45 dBZ, com as duas formas de agregação (patch e pixels únicos). O avaliador original `19_evaluate_c00_regression.py` permanece intacto.
- `scripts/19_run_c00_score_diagnostics.sh`: lançador `existing`, `smoke`, `full`, `status`, com `nohup` no modo CPU para inferência.
- `tests/test_phase19_score_diagnostics.py`: testes de fórmulas, máscaras, pontas e float32.

## Instalação

O ZIP contém arquivos em caminhos relativos à raiz do repositório. Transferi-lo à máquina com o projeto e executar:

```bash
cd "$HOME/repositories/rionowcastdf"
unzip -n /CAMINHO/FASE19_C00_SCORE_ROC_PR_FULL_2026-11-25.zip -d .
source "$HOME/corrdiff_reference_reproduced_cu129_v4/bin/activate"
python -m unittest discover -s tests -p 'test_phase19_score_diagnostics.py' -v
```

Não executar `pip install -r requirements_phase18.txt` nesse ambiente, pois o arquivo do repositório usa dependências Zarr 2.x incompatíveis com o venv de treino validado com Zarr 3. A instalação do kit não exige pacotes novos além de NumPy, PyTorch e matplotlib usados anteriormente; se matplotlib não estiver disponível, usar `--no-plots` manualmente ou gerar figuras posteriormente.

## 1. Analisar os 64 horários já concluídos SEM rerodar a U-Net

```bash
cd "$HOME/repositories/rionowcastdf"
bash scripts/19_run_c00_score_diagnostics.sh existing
cat "$HOME/corrdiff_training_runs/phase19/diagnostics_C00/score_from_64h_hist_v1/score_summary.json"
```

Fontes exigidas: `diagnostics_C00/validation_64h_cpu_v1/{diagnostic_status.json,summary.json,prediction_histogram.csv}` com status `COMPLETED`.

Resultados gerados em **diretório novo** `score_from_64h_hist_v1/`:

- `score_summary.json`: AUROC aproximada, Average Precision aproximada, prevalência e lift de AP/prevalência.
- `roc_pr_20dbz_binned.csv`: pontos de ROC e PR (bin de escore 0,005).
- `score_sweep_20dbz_binned.csv`: confusão TP/FP/FN/TN e CSI/POD/FAR por corte de escore (aproximados).
- `roc_pr_20dbz.png`: visualização se matplotlib estiver disponível.

As curvas não são exatas: foram reconstruídas a partir do histograma anterior. **Amostra de 64 horários, selecionada sistematicamente; apenas patch-weighted; não usar como resultado final.**

## 2. Teste técnico do novo avaliador em CPU

```bash
bash scripts/19_run_c00_score_diagnostics.sh smoke
bash scripts/19_run_c00_score_diagnostics.sh status
```

O smoke usa oito horários, novo diretório, sem acesso a testes bloqueados.

## 3. Avaliação científica integral (CPU)

```bash
bash scripts/19_run_c00_score_diagnostics.sh full
# Acompanhar mesmo depois de fechar o terminal:
tail -f "$HOME/corrdiff_training_runs/phase19/diagnostics_C00/validation_full_scores_cpu_v1.log"
# Estado final:
cat "$HOME/corrdiff_training_runs/phase19/diagnostics_C00/validation_full_scores_cpu_v1/diagnostic_status.json"
```

`--max-hours 0` significa os **14.425 horários de validação**, ou **692.400 patches**. O programa usa CPU por padrão e pode demandar leitura e computação extensas. Não executar novamente no mesmo diretório; uma interrupção antes de `COMPLETED` exigirá uma nova execução em outro diretório (não há resume da inferência integral nesta versão).

Para controlar recursos: `CPU_THREADS=4 BATCH_SIZE=8 bash scripts/19_run_c00_score_diagnostics.sh full`. Em outra máquina, ajustar `PROJECT`, `PYTHON`, `DATA`, `PHYS`, `RUN` se os caminhos forem diferentes. Exemplo: `PYTHON="$HOME/venvs/corrdiff/bin/python" ... bash ...`.

### Integridade automática da avaliação integral

- Apenas leitura do `validation.zarr`; `test_primary` e `test_stress_ood` não são abertos.
- Valida fingerprint do dataset, commit PhysicsNeMo e checkpoint concluído.
- Confere que a nova contagem de pixels válidos e de eco equivale à validação original do treino; compara MSE patch com tolerância de `3e-6` absoluta para pequenas diferenças numéricas entre CPU e GPU.
- Em caso de falha, grava `diagnostic_status.json` com `FAILED`.
- Não faz seleção/ajuste de parâmetros do modelo. A escolha exploratória de limiar por CSI usa apenas a validação e **não autoriza abertura dos testes** antes de congelar o protocolo.

## Métricas

### Alvo binário, escore da rede e limiares

Para cada intensidade `T` de {20,30,40,45} dBZ, o evento observado é `Y >= np.float32(T/50)`. O preditor é a **saída numérica bruta** da regressão, sem clipping ou transformação em dBZ e **não é uma probabilidade**.

São utilizados limiares de escore pré-declarados `[-0.02, -0.01, 0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.4]` (quantizados a float32 antes da comparação). O CSV `score_sweep_exact.csv` contém contagens **exatas** de TP/FP/FN/TN, além de POD, precisão, FAR, FPR, CSI, F1 e viés de frequência, para esses cortes.

### ROC-AUC / Average Precision (PR)

Curvas são construídas em bins de escore de 0,001 no intervalo [-1,2], com escores extremos agregados nas pontas. Produzem `auroc_binned` (área trapezoidal ROC) e `average_precision_binned` (integração em degraus da curva precisão–recall). Valores são **aproximados** por discretização; o JSON registra resolução e contagem de valores fora da faixa.

A linha horizontal de referência PR corresponde à **prevalência do evento**, não a uma precisão operacional constante. AUROC=0,5 equivale a classificação sem discriminação em termos de ordenação; AP da classificação constante equivale à prevalência. A AUPRC/average precision é mais informativa que accuracy quando apenas ~1,3% dos pixels têm eco.

`score_summary.csv` contém AUROC, AP e prevalência para cada evento e forma de agregação; `score_roc_pr_binned.csv` fornece pontos para plotar, e `score_sweep_exact.csv` a varredura definida acima.

### Agregações

- **patch**: cada previsão nos 48 patches contribui, inclusive repetições geométricas. Comparável ao treinamento Fase 19.
- **unique**: cada célula da grade 70×84 conta uma vez por horário; nas regiões de sobreposição, as **previsões** são combinadas por média aritmética; os alvos e máscaras devem concordar perfeitamente.

Não interpretar milhões de pixels correlacionados como observações independentes. A análise bootstrap por mês continua exploratória.

### Evidências e arquivos finais

Para além dos artefatos do diagnóstico antigo (`summary.json`, `metrics_by_hour.csv`, mapas, etc.), o diretório completo terá:

```
score_diagnostics.json        # métricas detalhadas, escopo, proveniência e ressalvas
score_summary.csv             # AP, AUROC, prevalência por evento e agregação
score_sweep_exact.csv         # limiar de escore x TP/FP/FN/TN e métricas
score_roc_pr_binned.csv       # coordenadas de curvas ROC/PR por bins
figures/score_roc_pr_20dbz.png
figures/score_roc_pr_30dbz.png
figures/score_roc_pr_40dbz.png
figures/score_roc_pr_45dbz.png
figures/score_csi_sweep_unique.png
```

O arquivo `score_diagnostics.json` registra `test_splits_accessed=false`, `checkpoint_sha256`, `dataset_fingerprint`, `full_validation` e o alerta explícito de que os cortes selecionados têm **uso exploratório**.

## Critério de interpretação

1. Verificar a curva de 20 dBZ. `AUROC>0.5` ou `AP>prevalência` indica capacidade de ordenação na amostra, mas não garante utilidade espacial operacional; observar intervalos e variabilidade temporal antes de concluir.
2. Se ROC/AP forem próximos do classificador constante e o CSI em vários cortes for baixo, a dificuldade vai além da amplitude: a regressão pode não distinguir eventos de não eventos satisfatoriamente.
3. Se discriminação for positiva, porém nenhuma saída atinge 0,4, existe um problema de amplitude/calibração dos **escores** para detecção (não afirmar calibração probabilística). Investigar normalização, função de perda, balanceamento e quantidade de treinamento antes de escolher o protocolo para C01–C10.
4. Comparar com climatologias derivadas **somente do treino** e a avaliação integral. O baseline zero da validação integral foi `MSE = 0,0032346136`, e o C00 `MSE = 0,0031042154` (ganho 4,03%). ROC/PR não substituem essas métricas, complementam-nas.
5. Não abrir testes bloqueados para escolher limiares ou hiperparâmetros. O ganho de comparação entre C01–C10 requer um protocolo congelado comum e baselines adequados.

## Observações operacionais

- A saída `best_full.pt` da regressão permanece imutável.
- Se o diretório de saída existir, o script falha intencionalmente com `FileExistsError`.
- `Ctrl+C` no `tail -f` apenas fecha a visualização do log, não termina o `nohup`.
- Se a GPU da `librae` segue com histórico de superaquecimento, mantenha `--device cpu`.
- O cálculo integral não foi executado no dataset real durante a implementação; exige validação na máquina de destino. As fórmulas foram testadas com dados sintéticos.
