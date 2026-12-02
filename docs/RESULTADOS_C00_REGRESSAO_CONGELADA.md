# Identidade e resultados do regressor C00 congelado

Checkpoint do regressor (uma época, 451.914 atualizações):

- Arquivo: `~/corrdiff_training_runs/phase19/C00_regression_full_seed42_v1/best_full.pt`
- SHA256: `6ae378efab99857e0661a9daacf5fc335a8d6eb31825a73345677c237582e31d`
- Dataset fingerprint: `76abc8c1b525f5cbd1319390a867fdf260a072a5a8bc1ae0b06f0cf2080dc8c4`
- PhysicsNeMo: `c15bd23eb56216c32bd3e30180593e5685be9bc2`
- Validação: 14.425 horários, 692.400 patches; testes principal/estresse não acessados.

## Métricas da validação integral

| Métrica | Contagem por patches | Pixels únicos |
|---|---:|---:|
| MSE do regressor | 0.003104215389 | 0.003257556303 |
| MSE baseline zero | 0.003234613629 | 0.003401175955 |
| Ganho MSE sobre zero | +4.03% | +4.22% |
| MAE do regressor | 0.01094439639 | 0.01116930896 |
| Pixels válidos | 706116268 | 84455368 |
| Pixels com eco | 9268621 | 1178803 |
| Máximo da saída observada | 0.17341949 | 0.14250247 |

AUROC por pixels únicos: 20dBZ 0.83169; 30dBZ 0.84879; 40dBZ 0.82141; 45dBZ 0.80371. Ausência de previsões >=0.4 em toda a validação; POD/CSI físicos = 0.

Essas medidas mostram informação discriminativa sem recuperação adequada de intensidade. A etapa residual é um teste de hipótese sobre esse déficit. Não apresentar melhorias da difusão antes de executar e revisar a geração sobre a validação.
