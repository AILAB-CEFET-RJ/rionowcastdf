# Proposta de formalização das fases 19, 20 e 21

**Observação:** essa numeração ainda não aparecia versionada na branch `chore/reorganizar-estrutura` consultada em 13/11/2026. Abaixo há uma **proposta de contrato**, sujeita a congelamento metodológico antes da campanha completa.

## Fase 19 — Infraestrutura de treinamento e referência C00

**Pergunta:** a regressão e a difusão residual podem ser treinadas integralmente em ERA5–Radar Sumaré com máscaras, persistência e rastreabilidade suficientes para avaliação científica?

**Passos:**
1. Congelar identidade do dataset Zarr, normalização raw12, contratos e commit PhysicsNeMo; comprovar equivalência entre leitor de treinamento rápido e leitor científico verificado.
2. Consolidar modelo, semente, otimizador, LR, critérios de clipping, precisão, política de validação, registro de casos com eco e identidade do código. Rodar rehearsal separado do treino definitivo.
3. Regressão C00, percorrendo todos os patches de treino por época, salvando modelo+otimizador+RNG+cursor para retomada, validação intermediária representativa e validação integral no final de cada época.
4. Selecionar checkpoint de regressão usando **apenas validação**; congelar regressão no treinamento de difusão. Executar treino completo da difusão com perda EDM residual mascarada.
5. Recuperar checkpoints, gerar amostras, monitorar estabilidade, comparar com `no_echo`, média de treino, ridge e persistência quando comparável. Documentar custos computacionais e eventuais falhas.
6. Definir critérios de convergência e encerramento: histórico suficiente de perda e métricas, checkpoint selecionado, geração verificável e ausência de vazamento temporal; um único passe pelo treino não basta necessariamente.

**Saídas:** `manifest.json`, `metrics.csv`, `latest.pt`, `best_full.pt`, `status.json` e auditorias de reexecução/geração; figuras de curvas treino/validação e comparações mascaradas. **Gates:** nenhum split de teste aberto; hashes corretos; validação completa; sem NaN/Inf; integridade de checkpoint.

## Fase 20 — Campanha de ablações e replicabilidade C00–C10

**Pergunta:** quais famílias de variáveis ERA5 e quais representações derivadas afetam o desempenho meteorológico e a distribuição gerada?

**Preparação:** calcular a estatística dos oito canais derivados em todos os **75.319 horários de treino**, sem contar sobreposição de patches duas vezes. Congelar hashes de fórmulas, médias/desvios e catálogo de canais. Definir uma estratégia comum de hiperparâmetros e orçamento para comparações justas; separar seleção de hiperparâmetros de avaliação final.

**Experimentos:** C00 raw12; C01–03 suficiência de umidade/térmicas/dinâmica; C04–06 necessidade por remoção de família; C07 raw12+8 derivados; C08 diferença de umidade; C09 dois contrastes térmicos; C10 cinco canais derivados de vento. Executar as três sementes 42/43/44 e as duas modalidades (regressão isolada, regressão+difusão), conforme F17: **66 execuções planejadas**. Checkpoints e evidências de treino separados por identidade de experimento, split, seed e etapa.

**Cuidados:** alterações de distribuição ou balanceamento não devem ser introduzidas sem declarar um protocolo paralelo. Grupos derivados não introduzem observações novas e efeitos de C07 não provam causalidade. Considerar custo computacional e possibilidade de reduzir campanhas secundárias com justificativa documentada.

**Saídas:** tabela de 66 execuções concluídas/não concluídas, hashes, curvas, custos, checkpoints selecionados, métricas de validação e resultados de geração. Não usar conjuntos de teste para escolha dos melhores hiperparâmetros.

## Fase 21 — Avaliação, inferência e análise científica final

**Perguntas:** os modelos superam baselines para ocorrência, intensidade codificada, estrutura espacial, extremos e distribuição? A conclusão é estável no tempo e em diferentes regimes meteorológicos?

**Protocolo:** congelar configuração e checkpoint a partir de treino+validação; avaliar uma vez em `test_primary` (2023) e `test_stress_ood` (2024), separadamente; registrar cobertura amostral desigual, viés de disponibilidade, mudanças de distribuição e suporte radar ainda fisicamente provisório.

**Métricas recomendadas:** MAE/RMSE mascarados em `code/50`, CSI/POD/FAR/F1 para limiares 20/30/35/40/45 dBZ codificados; Brier score e confiabilidade **somente se probabilidades forem definidas e calibradas**; Fraction Skill Score (FSS) espacial por limiar/escala sobre grade sem sobreposição; estatística de distribuição e extremos; variabilidade do ensemble; consumo de GPU e tempo. Métricas com variáveis físicas de precipitação não são diretamente válidas para códigos gráficos discretos.

**Inferência:** bootstrap por bloco temporal (horário/dia/evento, conforme dependência) e análise de robustez por período/estação/regime; reportar intervalos de confiança e tamanhos de efeito em vez de testes ingênuos por patch. Separar avaliação de ganho preditivo, calibração, estrutura espacial e interpretação física.

**Saídas:** matrizes de comparação C00–C10, mapas de exemplo selecionados por regra prévia, intervalos de confiança, figuras de extremos, diagramas de confiabilidade quando aplicáveis, tabelas finais dos Capítulos 5/6 e conclusões.

## Marcos de aprovação

- **19/primeira partida:** preflight, testes, rehearsal e treinamento de regressão full **iniciado**; o início pode ocorrer no dia 13/11/2026 sem afirmar conclusão.
- **19/fechamento:** C00 regressão + difusão com validação integral, checkpoints definitivos selecionados, retomada e geração comprovadas.
- **20/fechamento:** matriz experimental da Fase 17 executada no escopo formalmente escolhido; relatórios auditáveis.
- **21/fechamento:** avaliação cega sobre testes congelados e discussão estatística/metodológica final.
