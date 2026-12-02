# Protocolo experimental: CorrDiff C00, difusão residual

## 1. Objetivo e hipótese

Avaliar se a etapa gerativa residual melhora a reconstrução das estruturas e intensidades codificadas do radar Sumaré relativamente à regressão determinística C00 congelada. A análise prévia de validação revelou MSE patch de 0,003104215389, AUROC de aproximadamente 0,83 para eco >=20 dBZ, porém nenhuma previsão de regressão alcançou o limiar físico normalizado 0,4. Logo, a informação discriminativa presente no regressor não bastou para reproduzir amplitudes.

Uma regressão com baixo erro quadrático em dados esparsos não implica distribuição espacial ou intensidade adequadas. **A melhora pela difusão é hipótese experimental, não resultado já demonstrado.**

## 2. Definições e fluxo matemático

- Entrada \(X\): 12 campos ERA5 padronizados por estatísticas do treino, forma `[B,12,32,32]`.
- Alvo \(Y\): código de refletividade do radar dividido por 50, valores discretos {0, 0.4, ..., 1}.
- Máscara \(M\): verdadeiro somente para observação radar válida; zero dentro de região válida significa *sem eco exibido*.
- Média determinística: \(\mu_\phi(X)=f_\phi(0,X)\), checkpoint C00 congelado.
- Resíduo limpo: \(R = M\odot (Y-\mu_\phi(X))\).
- Condicionamento EDM: `[mu_phi(X),X]` com 13 canais, **sem alvo ou máscara como canal**.
- Ruído de treino: \(\sigma\sim\mathrm{LogNormal}(-1.2,1.2)\), \(\epsilon\sim\mathcal N(0,I)\).
- Entrada ruidosa: \(R+\sigma\epsilon\); perda EDM mascarada por pixels válidos, `sigma_data=0.5`.
- Geração: \(\widehat Y_k = \mu_\phi(X) + \widehat R_k\), por sementes de ruído independentes e amostragem `deterministic_sampler` (Heun/EDM). O nome *deterministic* refere-se ao integrador condicionado no ruído inicial, não à unicidade das amostras.

Os valores contínuos preditos continuam na escala **code/50**; eles não são probabilidades, nem equivalem diretamente a refletividade física medida. Não converter o escore de 0,1 para 5 dBZ.

## 3. Dados e integridade

- Raiz: `~/repositories/rionowcastdf/datasets/corrdiff_reference_v1`.
- Treino: 75.319 horários, 3.615.312 patches.
- Validação: 14.425 horários, 692.400 patches.
- `test_primary` e `test_stress_ood`: **bloqueados** até protocolo final, não abrir.
- Dataset fingerprint: `76abc8c1b525f5cbd1319390a867fdf260a072a5a8bc1ae0b06f0cf2080dc8c4`.
- Regression SHA256: `6ae378efab99857e0661a9daacf5fc335a8d6eb31825a73345677c237582e31d`.
- PhysicsNeMo commit: `c15bd23eb56216c32bd3e30180593e5685be9bc2`.

O verificador falha se esses identificadores não corresponderem. Treinar a difusão usando outra regressão exige uma nova identidade experimental formal, e não substituir arquivos deste C00.

## 4. Protocolo de treino inicial

| Item | Configuração inicial |
|---|---|
| Etapa | `--stage diffusion` do treinador existente da F19 |
| Inicialização | pesos novos da difusão; regressão C00 congelada |
| Modelo | `EDMPrecondSuperResolution`, `model_channels=64` |
| Hardware | uma GPU NVIDIA; CPU apenas para os testes de contrato |
| Batch size | 4 (ponto inicial conservador para VRAM; definido antes do treino) |
| Precision | FP32 |
| Adam | LR 1e-4, sem scheduler |
| Gradient clipping | norma 1,0 |
| Semente | 42 |
| Época piloto | 1 sobre todo o treino |
| Checkpoints | cada 2000 atualizações, atômicos, com RNG e cursor |
| Validação intermediária | 64 horários fixos; exclusivamente monitoramento |
| Validação de fim de época | TODOS os patches de validação; perda EDM mascarada |
| Temperatura | máximo inicial 80 ºC; interromper ao atingir |

**Nota:** uma época não demonstra convergência. Depois do treinamento piloto, revisar perdas, estabilidade e geração antes de definir épocas adicionais, sementes 43/44 ou variações na perda/arquitetura. Essas mudanças terão identidades e manifests distintos.

O `19_train_c00.py` foi desenvolvido anteriormente e é reutilizado sem alterações por este pacote. O arquivo `best_full.pt` da difusão é escolhido pela perda EDM de validação; isso não equivale a declarar que produz a melhor reconstrução meteorológica.

## 5. Contratos de preflight e rehearsal

- `preflight`: verifica Doctor `passed`, commit PhysicsNeMo, Zarr, leitor e equivalência com leitor de referência, GPU e checkpoint C00.
- `smoke`: **oito atualizações reais** com `MaskedResidualEDMLoss`, escreve checkpoint/status `REHEARSAL_DONE` e não modifica o run do treinamento completo.
- `train`: exige o smoke aprovado e começa um run novo; nunca sobrescreve. Processos longos via `nohup` e supervisor térmico.
- `resume`: lê o `latest.pt` e verifica o mesmo manifest; se temperatura interromper, pode haver recomputação desde o último checkpoint.

## 6. Validação gerativa

Após treino `COMPLETED`, executar oito horários como teste técnico de geração. Se aprovado, gerar na validação completa (14.425 horas).

- Um campo latente gaussiano independente de 70×84 por horário e membro (4 membros); cada patch recebe o recorte alinhado desse campo. O ruído nas sobreposições é compartilhado, mas as saídas dos denoisers por patch ainda podem divergir nas bordas, razão pela qual usamos mosaico por média e reportamos métricas por patches separadamente.
- Amostragem Heun, 8 passos EDM, sigma min 0,01/max 2,0, sampler FP32. Configurações são ponto de partida, **não hiperparâmetros otimizados**.
- Avaliar **regressão**, cada um dos 4 membros e **média do ensemble**, sem clipping, em `/50`.
- Duas agregações: por patch e por **pixel único** do mosaico 70×84, média aritmética das previsões nas sobreposições. Alvo e máscara têm sobreposição idêntica por contrato.
- Métricas mascaradas: MSE/RMSE/MAE/viés, erro nos pixels com/sem eco, fração negativa ou >1, POD/precisão/CSI/FAR nos eventos observados >=20/30/35/40/45 dBZ. Precisão e FAR indefinidas sem previsão positiva; não preencher com zero.
- A difusão é avaliada como **amostra de um modelo probabilístico**, não apenas como predição pontual. Métricas de membro e ensemble são reportadas separadamente.
- O resultado de validação não comprova generalização em testes bloqueados.

Validação integral exige `regression_reference_crosscheck.status=PASS`: contagens de pixels válidos e com eco e MSE da regressão devem reproduzir o diagnóstico anterior (tolerância MSE 1e-5, pois GPU e CPU podem diferir numericamente).

A avaliação é reiniciável: `progress_state.json` registra acumuladores e o último horário completo a cada 16 horas; `generation-resume` retoma dali, sem reler teste nem reescrever o checkpoint.

## 7. Exemplos espaciais

`examples/*.npz` contém, para horários predefinidos, máscara, alvo, regressão, primeiro membro gerado e média do ensemble. Os exemplos usados na análise C00 anterior (2021-11-01 15 UTC e 2021-01-03 13 UTC) são reutilizados de forma transparente; o primeiro horário da execução também é salvo para diagnóstico técnico.

```bash
python scripts/19_plot_c00_generation.py \
  --generation-dir "$HOME/corrdiff_training_runs/phase19/C00_generation_validation_full_seed42_v1"
```

A figura usa escala visual comum 0..1; **valores brutos não são clipados ao computar métricas**. Figuras não substituem avaliação numérica, podem ocultar pequenos sinais negativos.

## 8. Artefatos auditáveis

Treino completo: `C00_diffusion_full_seed42_v1/manifest.json`, `metrics.csv`, `status.json`, `latest.pt`, `best_full.pt`, `run.lock` e `.log` externo.

Validação gerativa: `C00_generation_validation_full_seed42_v1/manifest.json`, `progress_state.json`, `status.json`, `summary.json`, `examples/*.npz`, `figures/*.png` (depois de invocar plot) e `.log` externo.

Verificações: `sha256sum` dos checkpoints, IDs do PhysicsNeMo, fingerprint do dataset e nenhuma leitura de testes.

## 9. Limitações e próximos critérios científicos

Não escolher limiares operacionais definitivos, tempo de amostragem, número de passos nem hiperparâmetros com os conjuntos de teste. Comparações por dia/estação, intervalos de confiança por blocos temporais e FSS/estrutura espacial em várias escalas são análises científicas posteriores, a serem feitas somente após desempenho básico gerativo e protocolo de avaliação estabilizados. O presente pacote é um piloto completo de C00, não uma campanha C00–C10.
