#!/usr/bin/env python3
"""Plot only ACTUAL logged phase-19 train and validation records, no interpolation."""
import argparse
import csv
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    src=args.run_dir/'metrics.csv'
    if not src.is_file():raise FileNotFoundError(src)
    with src.open(newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('No metric records')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    args.output_dir.mkdir(parents=True,exist_ok=True)
    series={kind:[x for x in rows if x['kind']==kind] for kind in ['train','validation_sampled','validation_full']}
    fig,ax=plt.subplots(figsize=(9,4.5))
    for kind,marker in [('train','.'),('validation_sampled','o'),('validation_full','s')]:
        part=series[kind]
        if not part:continue
        steps=[int(x['update']) for x in part]
        ys=[float(x['loss']) for x in part if x['loss']]
        if len(ys)!=len(steps):raise ValueError('Unexpected missing loss')
        ax.plot(steps,ys,marker=marker,linewidth=1,markersize=4,label=kind)
    ax.set_yscale('symlog',linthresh=1e-8)
    ax.set_xlabel('Atualizações do otimizador')
    ax.set_ylabel('Loss mascarada por pixel válido')
    ax.set_title('Fase 19 — curvas reais do treinamento C00')
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(args.output_dir/'curva_c00.png',dpi=160,bbox_inches='tight')
    fig.savefig(args.output_dir/'curva_c00.svg',bbox_inches='tight')
    print(args.output_dir/'curva_c00.png')

if __name__=='__main__':main()
