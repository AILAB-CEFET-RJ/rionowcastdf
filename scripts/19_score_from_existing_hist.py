#!/usr/bin/env python3
"""Derive 20 dBZ ROC/PR from ALREADY completed v1 C00 histogram (NO inference).

Patch-weighted only, 0.005 score bin resolution; output approximate metrics.
Does not access Zarr, checkpoints, PhysicsNeMo, GPU, or locked tests.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from adapter.reference_score_diagnostics import from_legacy_histogram,contingency_row,SCORE_THRESHOLDS


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostics-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args()
    src=a.diagnostics_dir.expanduser().resolve()
    out=a.output_dir.expanduser().resolve()
    if out.exists():p.error('Output exists; choose a NEW directory')
    if src==out or src in out.parents:p.error('Output must be outside source')
    status=json.loads((src/'diagnostic_status.json').read_text())
    summ=json.loads((src/'summary.json').read_text())
    if status.get('status')!='COMPLETED' or summ.get('scope')!='validation_only' or summ.get('test_splits_accessed') is not False:
        p.error('Source must be a completed validation-only diagnostic')
    with (src/'prediction_histogram.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    curves=from_legacy_histogram(rows)
    n=curves['positive_count']+curves['negative_count']
    orig=summ['metrics']['patch_model']['summary']
    if n!=orig['valid_pixels'] or curves['positive_count']!=orig['echo_pixels']:
        raise ValueError('Histogram totals disagree with verified source summary')
    out.parent.mkdir(parents=True,exist_ok=True);out.mkdir(exist_ok=False)
    curve_rows=[{'event_dbz':20,'aggregation':'patch','origin':'v1_existing_histogram',**r}
                for r in curves['rows']]
    write_csv(out/'roc_pr_20dbz_binned.csv',curve_rows)
    pos=np.asarray([int(r['with_echo']) for r in rows],dtype=np.int64)
    neg=np.asarray([int(r['no_echo']) for r in rows],dtype=np.int64)
    starts=np.asarray([float(r['start']) for r in rows],dtype=np.float64)
    cpos=np.cumsum(pos[::-1],dtype=np.int64)[::-1]
    cneg=np.cumsum(neg[::-1],dtype=np.int64)[::-1]
    swept=[]
    for t in SCORE_THRESHOLDS:
        i=int(np.searchsorted(starts,t,side='left'))
        tp=int(cpos[i]) if i<len(starts) else 0
        fp=int(cneg[i]) if i<len(starts) else 0
        swept.append({'aggregation':'patch','event_dbz':20,
                      **contingency_row(tp,fp,curves['positive_count'],curves['negative_count'],t)})
    write_csv(out/'score_sweep_20dbz_binned.csv',swept)
    result={'schema':'c00-legacy-histogram-scores-v1','status':'COMPLETED',
            'source_dir':str(src),'checkpoint_sha256':summ.get('checkpoint_sha256'),
            'dataset_fingerprint':summ.get('reference_fingerprint'),
            'hours_used':status.get('hours'),'full_validation':summ.get('full_validation'),
            'aggregation':'patch_only','target_event':'observed radar >=20 dBZ',
            'score':'raw regression output, NOT calibrated probability',
            'auroc_approx':curves['auroc'],
            'average_precision_approx':curves['average_precision'],
            'echo_prevalence':curves['prevalence'],'ap_lift_vs_prevalence':curves['ap_lift_vs_prevalence'],
            'positive_pixels':curves['positive_count'],'negative_pixels':curves['negative_count'],
            'histogram_score_resolution':0.005,
            'limitation':'From existing patch-only binned histogram: curves and threshold confusion are approximations; NOT unique pixels and NOT an independent validation sample',
            'test_splits_accessed':False}
    (out/'score_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    if not a.no_plots:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
            d=curves['rows']
            fpr=[r['false_positive_rate'] for r in d]
            rec=[r['pod_recall'] for r in d]
            prec=[1.0 if r['precision'] is None else r['precision'] for r in d]
            axes[0].plot(fpr,rec,label=f'AUC≈{curves["auroc"]:.4f}')
            axes[0].plot([0,1],[0,1],'--',color='gray')
            axes[0].set(xlabel='FPR',ylabel='POD/Recall',title='ROC eco ≥20 dBZ')
            axes[1].step(rec,prec,where='post',label=f'AP≈{curves["average_precision"]:.4f}')
            axes[1].axhline(curves['prevalence'],color='gray',linestyle='--',label='Prevalência')
            axes[1].set(xlabel='Recall',ylabel='Precision',title='PR eco ≥20 dBZ')
            for ax in axes:ax.grid(alpha=.2);ax.legend()
            fig.suptitle('Preliminar, por patches, limiares de ESCORE — resolução 0,005')
            fig.savefig(out/'roc_pr_20dbz.png',dpi=170);plt.close(fig)
        except ImportError as exc:
            print(f'Plots skipped: {exc}',file=sys.stderr)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
