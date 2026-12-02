# Fase 19 — C00: treino da difusão residual e validação gerativa

**Pacote experimental — 28/11/2026.** O arquivo `scripts/19_train_c00.py` já tinha suporte à etapa `diffusion`. Este pacote preserva esse treinador e adiciona um executor com supervisão térmica, verificação do par de checkpoints e avaliação gerativa reproduzível.

**Estado:** implementação e testes unitários CPU aprovados. Ainda requer *preflight* e *smoke test* reais no Linux/CUDA com o Zarr congelado e o checkpoint C00 completo. Nenhum treinamento ou geração real foi executado por este pacote.

## Comandos básicos (na máquina de treinamento)

Instalar sem substituir scripts existentes:

```bash
cd "$HOME/repositories/rionowcastdf"
unzip -n "$HOME/FASE19_C00_DIFUSAO_RESIDUAL_2026-11-28.zip" -d .
source "$HOME/corrdiff_reference_reproduced_cu129_v4/bin/activate"
python -m unittest discover -s tests -p 'test_phase19_c00_diffusion_generation.py' -v
bash scripts/19_run_c00_diffusion.sh preflight
bash scripts/19_run_c00_diffusion.sh smoke
```

Após obter `REHEARSAL_DONE` no smoke:

```bash
bash scripts/19_run_c00_diffusion.sh train
bash scripts/19_run_c00_diffusion.sh status
```

Após obter `COMPLETED` no treinamento de difusão:

```bash
bash scripts/19_run_c00_diffusion.sh generation-smoke
bash scripts/19_run_c00_diffusion.sh generation-full
```

Ler **primeiro** `docs/PROTOCOLO_C00_DIFUSAO_RESIDUAL.md` para entender os requisitos e a interpretação dos resultados. `docs/COMANDOS_C00_DIFUSAO.md` contém o roteiro operacional. Para validação integral, a geração será feita sobre os **14.425 horários**, usando somente `validation.zarr`.

## Arquivos acrescentados

| Caminho | Função |
|---|---|
| `scripts/19_run_c00_diffusion.sh` | Preflight, rehearsal, treino, retomada, geração e status |
| `scripts/19_guard_gpu.py` | Supervisor de temperatura NVIDIA; interrompe no limite definido |
| `scripts/19_verify_c00_diffusion_pair.py` | Verificação SHA256, fase, schema, fingerprint e vínculo entre checkpoints |
| `scripts/19_evaluate_c00_generation.py` | Geração EDM e comparação de regressão, membros e média do ensemble |
| `scripts/19_plot_c00_generation.py` | Figuras comparativas dos horários salvos |
| `adapter/reference_generation_metrics.py` | Máscara, limiares, mosaico e acumuladores de métricas |
| `tests/test_phase19_c00_diffusion_generation.py` | Testes sem GPU nem dataset |

O pacote também inclui cópias **inalteradas** do treinador, do preflight e do leitor rápido da Fase 19, para preparar a segunda máquina. Use `unzip -n` para preservar os arquivos existentes na `librae`.

## Restrições científicas e operacionais

- Nunca substituir ou reconstruir `datasets/corrdiff_reference_v1`, nem modificar `best_full.pt` da regressão.
- O checkpoint de regressão aprovado é SHA256 `6ae378efab99857e0661a9daacf5fc335a8d6eb31825a73345677c237582e31d`.
- O código exige os splits `train`/`validation`; não abre os testes principal e de estresse.
- `smoke` executa oito atualizações e **não** representa treinamento completo.
- O treino definitivo percorre a totalidade de `train.zarr` em uma época, valida integralmente `validation.zarr` ao final, grava `latest.pt` e `best_full.pt` e registra o hash do regressor congelado.
- A avaliação gerativa tem resume a partir do último snapshot de hora, para que a perda de um processo não exija reiniciar toda a validação; números do smoke não são métricas finais.
- A perda EDM de validação é um **diagnóstico de denoising**, não uma métrica direta de qualidade gerativa. A comparação meteorológica usa amostras geradas.
- A média do ensemble pode suavizar extremos; relatar também os membros individuais.
- O supervisor térmico interrompe o processo se a GPU atingir a temperatura configurada. Atualizações desde o último checkpoint de treino poderão ser perdidas; executar `resume` em seguida, após investigar a temperatura.

## Limitações atuais

Não há prova de integração CUDA para este novo avaliador neste ambiente de entrega. É obrigatório executar o `generation-smoke` antes da geração integral. Não foram implementadas probabilidades calibradas, FSS ou avaliação dos splits de teste. Nenhuma conclusão sobre a melhoria da difusão é antecipada.
