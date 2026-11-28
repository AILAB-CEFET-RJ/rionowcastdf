#!/usr/bin/env python3
"""Render diagnostics already computed, without reopening Zarr or checkpoint.

Can run in a separate Python venv with numpy and matplotlib only. Never opens
training/validation tensors or any locked test split.
"""
from __future__ import annotations
import argparse,csv,json,datetime
from pathlib import Path
import numpy as np


def table(path):
    with Path(path).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def numeric(v):
    try:return float(v)
    except (ValueError,TypeError):return np.nan


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root).expanduser().resolve()
    desc=json.loads((root/'summary.json').read_text())
    if desc.get('schema')!='c00-science-diagnostics-v1' or desc.get('scope')!='validation_only':
        raise ValueError('Wrong diagnostic identity')
    out=root/'figures';out.mkdir(exist_ok=True)
    hh=table(root/'prediction_histogram.csv')
    x=np.array([(float(r['start'])+float(r['end']))/2 for r in hh])
    fig,ax=plt.subplots(figsize=(9,4))
    for col,label in [('all_valid','Pixels válidos'),('with_echo','Radar com eco'),('no_echo','Radar sem eco')]:
        ax.step(x,[int(r[col]) for r in hh],where='mid',label=label)
    ax.set(yscale='symlog',xlabel='Previsão contínua (code/50; sem clipping)',
           ylabel='Contagem por patch (escala symlog)')
    ax.legend();fig.tight_layout();fig.savefig(out/'distribuicao_previsoes.png',dpi=160);plt.close(fig)
    th=table(root/'thresholds_patch.csv')
    fig,ax=plt.subplots(figsize=(9,4))
    for col,label in [('pod_recall','POD'),('far_false_alarm_ratio','FAR'),('csi','CSI')]:
        ax.plot([int(r['threshold_dbz']) for r in th],
                [numeric(r[col]) for r in th],marker='o',label=label)
    ax.set(xlabel='Limiar (dBZ exibido)',ylabel='Métrica',ylim=(0,1.02))
    ax.legend();fig.tight_layout();fig.savefig(out/'metricas_por_limiar.png',dpi=160);plt.close(fig)
    comp=desc['comparison']['patch']
    labels=['C00','Zero'];values=[comp['model_mse'],comp['zero_mse']]
    for label,key in [('Clima. escalar','scalar_climatology_mse'),('Clima. espacial','spatial_climatology_mse')]:
        if key in comp:labels.append(label);values.append(comp[key])
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(labels,values)
    ax.set(ylabel='MSE global ponderado por patches',xlabel='Previsor')
    fig.tight_layout();fig.savefig(out/'baselines_mse.png',dpi=160);plt.close(fig)
    hours=table(root/'metrics_by_hour.csv')
    fig,ax=plt.subplots(figsize=(10,4))
    seq=np.arange(len(hours))
    ax.plot(seq,[numeric(r['unique_mse']) for r in hours],label='C00')
    ax.plot(seq,[numeric(r['unique_zero_mse']) for r in hours],label='Zero')
    ax.set(xlabel='Ordem de horários avaliados',ylabel='MSE por horário (pixels únicos)')
    ax.legend();fig.tight_layout();fig.savefig(out/'mse_por_horario.png',dpi=160);plt.close(fig)
    for path in sorted((root/'maps_data').glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            y=z['target'];p=z['prediction'];m=z['mask'];time=int(z['timestamp_utc'])
        fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
        for ax,val,name in ((axes[0],y,'Radar observado: code/50'),
                            (axes[1],p,'Regressão: saída contínua'),
                            (axes[2],np.abs(p-y),'Erro absoluto')):
            cm=plt.get_cmap('viridis').copy();cm.set_bad('white')
            a=ax.imshow(np.ma.array(val,mask=~m),origin='lower',vmin=0,vmax=1,cmap=cm)
            ax.set(title=name,xlabel='Coluna',ylabel='Linha')
            fig.colorbar(a,ax=ax,fraction=.046,pad=.04)
        stamp=datetime.datetime.fromtimestamp(time,datetime.timezone.utc)
        fig.suptitle(f'{path.stem}: {stamp:%Y-%m-%d %H:%M} UTC')
        fig.savefig(out/f'mapa_{path.stem}.png',dpi=160);plt.close(fig)
    print('FIGURAS:',out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic-dir',type=Path,required=True)
    a=p.parse_args();render(a.diagnostic_dir)

if __name__=='__main__':main()
