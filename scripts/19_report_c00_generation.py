#!/usr/bin/env python3
"""Compact, terminal-friendly scientific summary (pasteable into a chat)."""
import argparse
import json
from pathlib import Path


def show(report):
    print('C00 DIFFUSION RESIDUAL — VALIDATION SUMMARY')
    print('status:',report['status'],'hours:',report['validation_hours'],
          'full_validation:',report['full_validation'],'tests_accessed:',report['test_splits_accessed'])
    print('regression_reference_crosscheck:',report.get('regression_reference_crosscheck'))
    print('checkpoints:',report['checkpoints'])
    metrics=report['metrics']
    rows=[n for n in metrics if n.startswith('unique_')]
    rows.sort(key=lambda n:(0 if n=='unique_regression' else 1 if n=='unique_ensemble_mean' else 2,n))
    for name in rows:
        rec=metrics[name]
        print(f'\n{name}: valid={rec["count"]} eco={rec["echo_count"]} '
              f'MSE={rec["mse"]:.8g} RMSE={rec["rmse"]:.8g} '
              f'MAE={rec["mae"]:.8g} bias={rec["bias"]:.8g} '
              f'echo_MSE={rec["echo_mse"]:.8g} negative={rec["prediction_negative_fraction"]:.5f}')
        print('evento_dBZ   POD        Precision  CSI        FAR')
        for dbz in ('20','30','35','40','45'):
            t=rec['thresholds'][dbz]
            def fmt(v):return 'undefined' if v is None else f'{v:.6f}'
            print(f'{dbz:>8}   {fmt(t["pod"]):>9}  {fmt(t["precision"]):>9}  '
                  f'{fmt(t["csi"]):>9}  {fmt(t["far"]):>9}')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation-dir',type=Path,required=True)
    args=p.parse_args(argv)
    report=json.loads((args.generation_dir.expanduser().resolve()/'summary.json').read_text())
    if report['status']!='COMPLETED':
        raise RuntimeError('Generation not completed')
    show(report)

if __name__=='__main__':main()
