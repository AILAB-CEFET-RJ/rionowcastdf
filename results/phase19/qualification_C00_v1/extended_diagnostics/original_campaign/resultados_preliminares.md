# Resultados preliminares do C00 — validação

Horas com pixels válidos: 64; pixels únicos por hora agregados: 374963; membros por horário: 4.

| Modelo | MAE | RMSE | Bias | MSE em eco observado |
|---|---:|---:|---:|---:|
| regression | 0.010936305 | 0.052774158 | -0.0046126284 | 0.21124042 |
| zero | 0.0059728561 | 0.054331065 | -0.0059728561 | 0.23252942 |
| corrdiff_member0 | 0.021968159 | 0.062815113 | 0.0016423929 | 0.18171788 |
| corrdiff_mean | 0.017364409 | 0.056082035 | 0.0015633145 | 0.17977078 |
| corrdiff_members_pooled | 0.021743673 | 0.062353184 | 0.0015633145 | 0.18372508 |

CRPS empírico em código/50: 0.012936142.
Dispersão RMS do ensemble: 0.027252979.

## Limitações
- Sample of fixed equidistant validation hours, not test/generalization result
- Raw code/50 predictions, no clipping for metrics; clipping only for visual maps
- Pooled member metrics weight each pixel-hour once per member, not independent observations
- FSS uses fully valid in-domain windows and pooled numerator/denominator; undefined when denominator zero
- Masked tapered spectra exploratory; mask distorts power and mosaicking can smooth scales
- No coherent cross-patch joint diffusion; independent patch latents, overlap averaging
- Example cases selected for illustration, not independent skill evidence
- Ranks randomize exact ties with fixed seed; calibration is exploratory with few members and dependent pixel-hours

Consultar thresholds.csv, fss.csv, brier.csv, histogram.csv e spectra.csv para os resultados completos.
