# C00 — diagnósticos complementares D01–D10

Validação: 64 horários, 374963 pixels-hora válidos, 4 membros.

## CRPS e dispersão condicionados

| Condição | N | CRPS | CRPS regressão | Spread | RMSE média |
|---|---:|---:|---:|---:|---:|
| all | 374963 | 0.012936142 | 0.010936305 | 0.027252979 | 0.056082035 |
| no_echo | 370203 | 0.0081899505 | 0.0053284551 | 0.026484543 | 0.029566474 |
| echo | 4760 | 0.38206518 | 0.44707973 | 0.062883233 | 0.42399384 |

## Arquivos

D01–D09: CSV e figuras PNG/PDF/SVG; D10_summary.json: relatório e hashes.
Resultados originais preservados em original_campaign e original_audit_figures.

## Limitações

- Observed-target stratification is diagnostic, not prospective skill
- Validation only; no independent test claims
- Empirical four-member CRPS; no fair correction
- ROC AUC and AP exact with ties grouped; exported curve points subsampled
- Maps use shared nominal scale 0–1 for fields; metrics remain raw unless stated
- No pre-mosaic predictions available; no new inference
- Nominal angular grid; masked positions excluded
- Original reports copied verbatim, including their limitations
