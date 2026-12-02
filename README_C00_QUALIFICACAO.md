# C00 — campanha de avaliação para a qualificação (Fase 19)

**Escopo:** validação, exclusivamente. Referência congelada `corrdiff_reference_v1`, alvo `target_code / 50`, 48 patches por horário; nenhuma leitura dos testes bloqueados. Não modifica o treinador, os checkpoints, o dataset ou o ambiente. A entrega contém novos scripts; não houve commit remoto. O repositório consultado foi `AILAB-CEFET-RJ/rionowcastdf`, branch `chore/reorganizar-estrutura`.

## Instalação no checkout local

Transfira o ZIP à máquina `librae` por seu método habitual (por exemplo, `scp` com o acesso que já utiliza). Confira `unzip -l` e extraia na raiz do repositório, sem sobrescrever arquivos existentes:

```bash
cd "$HOME/repositories/rionowcastdf"
unzip -n "$HOME/c00_evaluation_qualification.zip"
chmod +x scripts/19_run_c00_qualification.sh
PY="$HOME/corrdiff_reference_reproduced_cu129_v4/bin/python"
"$PY" -m py_compile scripts/19_audit_c00.py scripts/19_generate_evaluate_c00.py
"$PY" tests/test_c00_qualification_metrics.py
```

Use o checkout que corresponde aos hashes dos manifestos de treinamento, não faça `git pull` indiscriminado. A auditoria falha se os hashes de código/Doctor/manifesto não coincidirem; nesse caso, investigue e recupere a versão original, sem editar os manifestos. O script da Fase 18 continua destinado ao smoke técnico; o novo gerador aceita o esquema completo da Fase 19.

## Executar em ordem

```bash
cd "$HOME/repositories/rionowcastdf"
LAUNCH=scripts/19_run_c00_qualification.sh
OUT="$HOME/corrdiff_training_runs/phase19/qualification_C00_v1"
export OUT
bash "$LAUNCH" audit
bash "$LAUNCH" smoke
bash "$LAUNCH" evaluate-smoke
```

A auditoria confere status, hashes, origem do modelo de regressão, fingerprint, checkpoints carregáveis em CPU, finitude dos pesos, consistência do CSV e da loss completa. Em uma época, exige igualdade dos pesos best/latest. Gera curvas PNG/PDF/SVG, CSVs deduplicados por `kind,epoch,update` (último registro cronológico) e `metodologia.md`. Originais intactos. O smoke gera dois horários extremos do intervalo ordenado, com o mesmo sampler/configuração da campanha; não prova habilidade meteorológica.

Após `PASS` na auditoria, `COMPLETED` no smoke e inspeção dos mapas, lance a campanha de 64 horários, 4 membros, 12 passos Heun, sigma mínimo 0,01 e máximo 8. Trata-se de protocolo preliminar proposto, não de sampler cientificamente otimizado; congele e registre sua configuração antes da campanha. O treinamento não é repetido.

```bash
nohup bash "$LAUNCH" generate > "$OUT/campaign.log" 2>&1 < /dev/null &
echo "PID=$!"
bash "$LAUNCH" status
tail -n 20 "$OUT/campaign.log"
```

Não lance duas execuções no mesmo diretório. Se o guard térmico interromper, resfrie/investigue o equipamento e retome com **os mesmos parâmetros** e diretório, somente após o processo encerrar. O arquivo `generation.lock` não precisa ser removido. Cada horário completo é salvo atomicamente; a retomada pula shards íntegros por forma e finitude. Um horário interrompido é refeito. Não altere os scripts durante a campanha. O UUID padrão é o da GPU física 1 utilizada na retomada. O guard consulta a temperatura por UUID sem sudo, antes/depois de blocos de inferência e encerra a 85 °C; não é proteção térmica de hardware em tempo real. Monitore também as duas placas. Não aumente o limite para forçar a execução. Não altere a GPU em uma campanha já iniciada (o manifesto inclui UUID).

Para uma campanha menor, configure `HOURS=32` **antes do primeiro generate**. Para aumentar membros ou mudar sampler, use novo diretório OUT e repita audit e smoke. A amostra usa horários equidistantes por índice da validação, iguais aos 64 horários usados na validação amostral quando HOURS=64. Não confundir com amostragem aleatória ou garantia de representatividade de extremos. Não misture resultados de diferentes configurações.

Quando a geração estiver `COMPLETED`:

```bash
bash "$LAUNCH" evaluate
cat "$OUT/campaign_results/summary.json"
cat "$OUT/campaign_results/resultados_preliminares.md"
```

Avaliação CPU dos NPZs, sem nova inferência. Diretórios `audit`, `smoke_results` e `campaign_results` devem ser novos; para repetir avaliação, preserve os resultados anteriores e use o CLI Python com outro `--output-dir`.

## Diagnóstico da regressão existente (opcional, depois da campanha principal)

```bash
"$PY" -u scripts/19_evaluate_c00_scores.py \
  --dataset-dir "$HOME/repositories/rionowcastdf/datasets/corrdiff_reference_v1" \
  --checkpoint "$HOME/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/best_full.pt" \
  --physicsnemo-dir "$HOME/repositories/physicsnemo" \
  --output-dir "$OUT/regression_scores_64h" \
  --device cpu --cpu-threads 4 --max-hours 64 --batch-size 8 --bootstrap 1000
```

A opção `--max-hours 0` avalia todos os 14.425 horários e pode ser demorada. Não é pré-requisito para a campanha comparativa; a nova pipeline já avalia regressão e CorrDiff nos mesmos horários. Não executar diagnósticos intensivos em paralelo sem observar o impacto sobre o I/O/CPU e a temperatura.

## Produtos

- `audit/audit.json`, `metodologia.md`, `metrics_*_dedup.csv`, `curva_*.*`.
- `campaign/generation_manifest.json`, `generation_status.json`, `hours/hour_*.npz`: campos de radar, máscara, regressão e membros (70×84), timestamps UTC; output separado do treino.
- `campaign_results/summary.json`, `resultados_preliminares.md`, `metrics_summary.csv`, `metrics_by_hour.csv`, `thresholds.csv`, `classes.csv`, `fss.csv`, `histogram.csv`, `spectra.csv`, `brier.csv`, `reliability.csv`, `rank_histogram.csv`.
- Figuras PNG, PDF e SVG: limiares, histogramas, FSS, espectros exploratórios, calibração, mapas comparativos e dispersão/ensembles de exemplos selecionados.

## Decisões metodológicas para os capítulos 6 e 7

1. Entradas Raw12 padronizadas com o leitor compartilhado, alvo já normalizado. Não aplicar log1p/expm1, não tratar ausência de eco exibido como 0 dBZ físico ou chuva zero. Métricas contínuas em código/50; limiares da paleta em classes dBZ. Previsões brutas sem clipping nas métricas; figuras usam classes de exibição e máscara cinza.
2. Regressão congelada e resíduo EDM gerado pelo sampler PhysicsNeMo. Cada membro é uma realização por patch com semente determinística; latentes independentes entre patches e sobreposição resolvida por média aritmética. Isso **não** constitui amostra de uma difusão conjunta sobre o domínio; a média espacial pode reduzir variância e suavizar extremos. A geração não é nowcasting futuro: pareamento contemporâneo ERA5–radar.
3. Campos mosaico antes das métricas principais: comparar radar, regressão, baseline zero, membro 1 e média dos membros. Pooled agrega todos os membros, repetindo o denominador por membro; não significa observações independentes. Métricas em pixels válidos, contagem explícita; CSI/POD/FAR indefinidos com denominador zero. Não usar loss EDM como RMSE de reconstrução.
4. FSS em janelas 1/3/5/9/17 pixels (aprox. 2/6/10/18/34 km de largura), somente janelas totalmente válidas e internas; escore por razão de somas. Espectros radiais exploratórios de campos mascarados, centrados e com janela Hann; não interpretar como espectros físicos livres do efeito da máscara.
5. CRPS empírico (não fair-CRPS), Brier por limiar, dispersão RMS, confiabilidade por probabilidade discreta e histograma de ranks com desempate aleatorizado; poucos membros e correlação espacial/temporal limitam conclusões de calibração. Sem intervalos de confiança para a nova avaliação; bootstrap por blocos temporais fica para análise posterior.
6. Exemplos primeiro horário, maior fração de eco, maior MSE da regressão e sem eco (quando disponível), explicitamente selecionados pós-campanha para ilustração. Não são evidência independente de qualidade. Para extremos raros, apresentar denominadores, evitar conclusões se ausentes. A validação final do treinamento já é integral; a campanha de geração amostral é uma investigação distinta.
7. Registrar migração térmica GPU 0 → GPU 1, hashes de checkpoints, diferença entre loss EDM e MSE de regressão, sem alegar superioridade a priori. Testes bloqueados preservados. Ablações C01–C10 após a qualificação.

## Verificação e limites desta entrega

Sintaxe Python e shell conferidas; funções NumPy de CRPS, somas de janelas, identidade FSS e sementes verificadas com dados sintéticos. O servidor, o Zarr real, os checkpoints reais e o runtime GPU não estão acessíveis a partir deste ambiente. A execução real da auditoria, o carregamento estrito do modelo e o smoke com a configuração final são gates obrigatórios. Não há métricas meteorológicas reais inventadas. O sampler e o leitor seguem as chamadas recuperadas dos scripts da branch; validação de interface em GPU ainda pendente.
