#!/usr/bin/env python3
"""C00 D01-D10: CPU-only diagnostics of completed validation mosaics."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DBZ = (20, 25, 30, 35, 40, 45, 50)
GRID = (70, 84)
CODES = np.array([0, .4, .5, .6, .7, .8, .9, 1], np.float32)
CONDITIONS = ('all', 'no_echo', 'echo')
CASES = (('A', 'maior_ganho', 13050), ('B', 'maior_degradacao', 0),
         ('C', 'segunda_degradacao', 7326), ('D', 'eco_alto_quase_empate', 14195),
         ('E', 'ganho_sem_superar_zero', 13279), ('F', 'sem_eco', 457))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(path, rows):
    require(bool(rows), f'Empty table: {path}')
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def save_fig(fig, path):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(path.with_suffix('.'+ext), dpi=160, bbox_inches='tight')
    plt.close(fig)


def seed_for(seed, h, m):
    return int.from_bytes(hashlib.sha256(f'{seed}:{h}:{m}'.encode()).digest()[:8], 'little') % (2**63-1)


def mean(a):
    return float(np.mean(a)) if a.size else None


def ratio(a, b):
    return float(a/b) if b else None


def crps(y, mem):
    k = len(mem)
    s = np.sort(mem, axis=0)
    return np.mean(np.abs(s-y), axis=0) - ((2*np.arange(1,k+1)-k-1)[:,None]*s).sum(0)/k**2


def load_campaign(root):
    source = root/'campaign'; old = root/'campaign_results'
    man = read_json(source/'generation_manifest.json')
    status = read_json(source/'generation_status.json')
    summary = read_json(old/'summary.json')
    hours = man['hours']; k = man['ensemble_members']
    require(man['schema']=='c00-generation-validation-v1' and man['split']=='validation' and man['test_splits_accessed'] is False, 'Not validation-only campaign')
    require(man['target']=='target_code / 50' and man['clipping']=='none', 'Unexpected target/clipping')
    require(len(hours)==64 and len(set(hours))==64 and k==4, 'Expected frozen qualification campaign 64 x 4')
    require(status['status']=='COMPLETED' and status['completed_hours']==status['total_hours']==64, 'Incomplete generation')
    require(summary['status']=='COMPLETED' and summary['generation_manifest']==man and summary['test_splits_accessed'] is False, 'Evaluation/manifest mismatch')
    paths = [source/'hours'/f'hour_{h:05d}.npz' for h in hours]
    require(set(paths)==set((source/'hours').glob('hour_*.npz')), 'Shard inventory mismatch')
    records=[]; ys=[]; rs=[]; ms=[]; ranks=[]; hourly=[]; inputs=[]
    for h,p in zip(hours,paths):
        with np.load(p, allow_pickle=False) as z:
            require(int(z['hour_index'])==h, f'Hour mismatch {p.name}')
            ts=int(z['timestamp_utc']); y=z['target']; mask=z['mask']; r=z['regression']; mem=z['members']
            require(y.shape==mask.shape==r.shape==GRID and mem.shape==(k,*GRID), f'Shape mismatch {p.name}')
            require(mask.dtype==np.bool_ and mask.any(), f'Mask invalid {p.name}')
            require(np.isin(y[mask],CODES).all() and np.isfinite(r[mask]).all() and np.isfinite(mem[:,mask]).all(), f'Invalid values {p.name}')
            yy=y[mask].astype(np.float64); rr=r[mask].astype(np.float64); mm=mem[:,mask].astype(np.float64); mu=mm.mean(0)
            rng=np.random.default_rng(seed_for(man['seed'],h,123456))
            rank=(mm<yy).sum(0)+np.floor(rng.random(len(yy))*((mm==yy).sum(0)+1)).astype(int)
            rec=dict(hour_index=h,timestamp_utc=ts,timestamp_iso_utc=datetime.fromtimestamp(ts,timezone.utc).isoformat(),valid_pixels=len(yy),echo_pixels=int((yy>0).sum()),echo_fraction=float((yy>0).mean()),regression_mse=mean((rr-yy)**2),regression_mae=mean(abs(rr-yy)),zero_mse=mean(yy**2),zero_mae=mean(abs(yy)),corrdiff_member0_mse=mean((mm[0]-yy)**2),corrdiff_member0_mae=mean(abs(mm[0]-yy)),corrdiff_mean_mse=mean((mu-yy)**2),corrdiff_mean_mae=mean(abs(mu-yy)),crps=mean(crps(yy,mm)))
            rec['delta_mse']=rec['corrdiff_mean_mse']-rec['regression_mse']; rec['delta_sse']=rec['delta_mse']*len(yy); rec['gain_pct']=100*(1-rec['corrdiff_mean_mse']/rec['regression_mse']) if rec['regression_mse'] else None
            hourly.append(rec); records.append((h,ts,y,mask,r,mem)); ys.append(yy);rs.append(rr);ms.append(mm);ranks.append(rank)
        inputs.append(dict(hour_index=h,sha256=sha(p)))
    y=np.concatenate(ys);r=np.concatenate(rs);mem=np.concatenate(ms,axis=1);rank=np.concatenate(ranks)
    require(len(y)==summary['unique_pixel_hour_count'], 'Pixel count mismatch')
    require(int((y>0).sum())==summary['models']['regression']['echo_pixels'], 'Echo count mismatch')
    for name,pred in [('regression',r),('zero',np.zeros_like(y)),('corrdiff_member0',mem[0]),('corrdiff_mean',mem.mean(0))]:
        require(np.isclose(mean((pred-y)**2),summary['models'][name]['mse'],rtol=2e-6,atol=1e-10), f'MSE mismatch {name}')
    require(np.isclose(mean(crps(y,mem)),summary['crps_code50'],rtol=2e-6,atol=1e-10), 'CRPS mismatch')
    require(np.isclose(np.sqrt(mean(mem.var(0))),summary['ensemble_rms_spread_code50'],rtol=2e-6,atol=1e-10), 'Spread mismatch')
    with (old/'metrics_by_hour.csv').open() as f: prior=list(csv.DictReader(f))
    require(len(prior)==len(hourly), 'Hourly CSV length mismatch')
    for a,b in zip(hourly,prior):
        for key in ('hour_index','timestamp_utc','valid_pixels','echo_pixels'):
            require(a[key]==int(b[key]), f'Hourly mismatch: {key}')
        for key in ('regression_mse','regression_mae','zero_mse','zero_mae','corrdiff_member0_mse','corrdiff_member0_mae','corrdiff_mean_mse','corrdiff_mean_mae','crps'):
            require(np.isclose(a[key],float(b[key]),rtol=2e-6,atol=1e-10),f'Hourly mismatch {a["hour_index"]}: {key}')
    with (old/'rank_histogram.csv').open() as f: prior_ranks=list(csv.DictReader(f))
    require([int(v['count']) for v in prior_ranks]==np.bincount(rank,minlength=k+1).tolist(),'Rank histogram mismatch')
    return man,summary,records,y,r,mem,rank,hourly,inputs


def diagnostics(out,y,r,mem,rank):
    k=len(mem); mu=mem.mean(0); c=crps(y,mem); var=mem.var(0)
    groups={'all':np.ones(len(y),bool),'no_echo':y==0,'echo':y>0}
    cr=[]; rr=[]; spreads=[]; neg=[]; clip=[]
    for label,ix in groups.items():
        yy=y[ix]; mm=mem[:,ix]; reg=r[ix]; m=mu[ix]; n=len(yy)
        require(n>0, f'Empty condition: {label}')
        cr.append(dict(condition=label,n=n,crps=mean(c[ix]),regression_crps=mean(abs(reg-yy)),zero_crps=mean(abs(yy)),clipped_crps=mean(crps(yy,np.clip(mm,0,1)))))
        hist=np.bincount(rank[ix],minlength=k+1)
        for j,v in enumerate(hist):rr.append(dict(condition=label,rank=j,count=int(v),fraction=float(v/n)))
        spread=math.sqrt(mean(var[ix])); rmse=math.sqrt(mean((m-yy)**2))
        spreads.append(dict(condition=label,n=n,rms_spread=spread,rmse_mean=rmse,spread_skill=ratio(spread,rmse),finite_k_adjusted_ratio=ratio(spread*math.sqrt((k+1)/(k-1)),rmse),below_min_fraction=mean(yy<mm.min(0)),above_max_fraction=mean(yy>mm.max(0)),inside_inclusive_fraction=mean((yy>=mm.min(0))&(yy<=mm.max(0)))))
        models={'zero':np.zeros_like(yy),'regression':reg,'corrdiff_member0':mm[0],'corrdiff_mean':m,'corrdiff_members_pooled':mm.ravel()}
        for name,p in models.items():
            tgt=np.tile(yy,k) if name.endswith('pooled') else yy
            negatives=p[p<0]; q=np.quantile(negatives,[0,.01,.5,.99]) if negatives.size else [None]*4
            neg.append(dict(condition=label,model=name,n=p.size,negative_count=negatives.size,negative_fraction=mean(p<0),above_one_fraction=mean(p>1),min=float(p.min()),max=float(p.max()),negative_mean=mean(negatives),negative_q01=q[1],negative_median=q[2],negative_q99=q[3]))
            for mode in ('raw','clip_field','clip_members_then_mean'):
                if mode=='clip_members_then_mean' and name!='corrdiff_mean':continue
                v=p if mode=='raw' else np.clip(mm,0,1).mean(0) if mode=='clip_members_then_mean' else np.clip(p,0,1)
                clip.append(dict(condition=label,model=name,mode=mode,n=v.size,mse=mean((v-tgt)**2),rmse=math.sqrt(mean((v-tgt)**2)),mae=mean(abs(v-tgt)),bias=mean(v-tgt),negative_fraction=mean(v<0),above_one_fraction=mean(v>1)))
    for name,data in [('D01_crps',cr),('D02_ranks',rr),('D03_spread',spreads),('D04_negative',neg),('D05_clipping',clip)]:csv_write(out/(name+'.csv'),data)
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(3); width=.24
    for j,(key,label) in enumerate([('regression_crps','Regressão'),('crps','CorrDiff'),('clipped_crps','CorrDiff limitado')]):ax.bar(x+(j-1)*width,[z[key] for z in cr],width,label=label)
    ax.set(xticks=x,xticklabels=['Todos','Sem eco','Com eco'],ylabel='CRPS (código/50)');ax.legend();save_fig(fig,out/'D01_crps')
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,g in zip(axes,groups):
        a=[z['fraction'] for z in rr if z['condition']==g];ax.bar(range(k+1),a);ax.axhline(1/(k+1),ls='--',color='black');ax.set(title=g,xlabel='Rank',ylim=(0,1),xticks=range(k+1))
    axes[0].set_ylabel('Fração');save_fig(fig,out/'D02_ranks')
    fig,ax=plt.subplots(figsize=(7,4));ax.bar(x-.18,[z['rms_spread'] for z in spreads],.36,label='Dispersão RMS');ax.bar(x+.18,[z['rmse_mean'] for z in spreads],.36,label='RMSE média');ax.set(xticks=x,xticklabels=['Todos','Sem eco','Com eco']);ax.legend();save_fig(fig,out/'D03_spread')
    fig,ax=plt.subplots(figsize=(8,4));
    for name,p in [('Regressão',r),('CorrDiff membros',mem.ravel()),('CorrDiff média',mu)]:
        q=p[p<0]; ax.hist(-q,bins=np.geomspace(1e-8,max(1.,float(-q.min())) if q.size else 1.,81),histtype='step',density=False,label=name)
    ax.set(xscale='log',yscale='log',xlabel='Magnitude do valor negativo',ylabel='Contagem');ax.legend();save_fig(fig,out/'D04_negative')
    fig,ax=plt.subplots(figsize=(8,4)); names=['regression','corrdiff_member0','corrdiff_mean','corrdiff_members_pooled'];xx=np.arange(len(names));
    for j,mode in enumerate(('raw','clip_field')):ax.bar(xx+(j-.5)*.36,[next(z['mse'] for z in clip if z['condition']=='all' and z['model']==n and z['mode']==mode) for n in names],.36,label=mode)
    ax.set(xticks=xx,xticklabels=['Regressão','Membro 1','Média','Agregado'],ylabel='MSE');ax.legend();save_fig(fig,out/'D05_clipping')
    return cr,rr,spreads,neg,clip


def categorical(out,y,r,mem,seed):
    k=len(mem); rows=[]; rel=[]; br=[]; rocrows=[]; points=[]
    for t in DBZ:
        th=float(np.float32(t/50)); obs=y>=th; hits=(mem>=th).sum(0); p=hits/k; q=mean(obs); n=len(y)
        reliability=resolution=0.
        for j in range(k+1):
            ix=hits==j; count=int(ix.sum()); freq=mean(obs[ix]); rel.append(dict(threshold_dbz=t,probability=j/k,n=count,events=int(obs[ix].sum()),observed_frequency=freq))
            if count:reliability+=count/n*(j/k-freq)**2;resolution+=count/n*(freq-q)**2
        bs=mean((p-obs)**2); unc=q*(1-q)
        require(np.isclose(bs,reliability-resolution+unc,atol=1e-13),'Brier decomposition mismatch')
        br.append(dict(threshold_dbz=t,brier=bs,reliability=reliability,resolution=resolution,uncertainty=unc,bss_zero=1-bs/q if q else None,bss_sample_frequency=1-bs/unc if unc else None))
        for j in range(1,k+1):
            pred=hits>=j;tp=int((pred&obs).sum());fp=int((pred&~obs).sum());fn=int((~pred&obs).sum());tn=n-tp-fp-fn
            rows.append(dict(threshold_dbz=t,min_members=j,probability_threshold=j/k,tp=tp,fp=fp,fn=fn,tn=tn,pod=ratio(tp,tp+fn),precision=ratio(tp,tp+fp),far=ratio(fp,tp+fp),csi=ratio(tp,tp+fp+fn),f1=ratio(2*tp,2*tp+fp+fn)))
        for name,score in [('regression',r),('corrdiff_mean',mem.mean(0)),('corrdiff_member0',mem[0]),('ensemble_probability',p)]:
            pos=int(obs.sum()); neg=n-pos
            if not pos or not neg:
                rocrows.append(dict(threshold_dbz=t,model=name,n=n,events=pos,roc_auc=None,average_precision=None));continue
            order=np.argsort(-score,kind='stable'); ss=score[order]; oo=obs[order]; end=np.r_[np.flatnonzero(ss[1:]!=ss[:-1]),n-1]; tp=np.cumsum(oo,dtype=np.int64)[end];fp=end+1-tp;rec=np.r_[0,tp/pos];fpr=np.r_[0,fp/neg];prec=np.r_[1,tp/(tp+fp)]
            auc=float(np.sum(np.diff(fpr)*(rec[1:]+rec[:-1])/2));ap=float(np.sum(np.diff(rec)*prec[1:]));rocrows.append(dict(threshold_dbz=t,model=name,n=n,events=pos,roc_auc=auc,average_precision=ap))
            # Exact metrics above; bounded plotting/export points, preserve endpoints.
            inds=np.unique(np.linspace(0,len(rec)-1,min(1001,len(rec)),dtype=int))
            for i in inds:points.append(dict(threshold_dbz=t,model=name,fpr=float(fpr[i]),recall=float(rec[i]),precision=float(prec[i])))
    for name,data in [('D06_voting',rows),('D06_reliability',rel),('D06_brier_decomposition',br),('D07_roc_pr_summary',rocrows),('D07_roc_pr_points',points)]:csv_write(out/(name+'.csv'),data)
    fig,axes=plt.subplots(1,2,figsize=(10,4));v=[z for z in rows if z['threshold_dbz']==20];
    for key in ('pod','precision','csi'):axes[0].plot([z['min_members'] for z in v],[z[key] for z in v],marker='o',label=key)
    axes[0].set(xlabel='Mínimo de membros',ylabel='Fração',xticks=range(1,k+1));axes[0].legend()
    axes[1].plot([0,1],[0,1],ls='--',color='black');
    for t in (20,25,30):
        a=[z for z in rel if z['threshold_dbz']==t and z['n']];axes[1].plot([z['probability'] for z in a],[z['observed_frequency'] for z in a],marker='o',label=f'{t} dBZ')
    axes[1].set(xlabel='Probabilidade prevista',ylabel='Frequência observada',xlim=(0,1),ylim=(0,1));axes[1].legend();save_fig(fig,out/'D06_voting_reliability')
    for t in (20,25,30,35,40,45):
        fig,axes=plt.subplots(1,2,figsize=(10,4)); axes[0].plot([0,1],[0,1],'--',color='gray');axes[1].axhline(mean(y>=np.float32(t/50)),ls='--',color='gray')
        for q in [z for z in rocrows if z['threshold_dbz']==t and z['roc_auc'] is not None]:
            a=[z for z in points if z['threshold_dbz']==t and z['model']==q['model']];axes[0].plot([z['fpr'] for z in a],[z['recall'] for z in a],label=f'{q["model"]} ({q["roc_auc"]:.3f})');axes[1].plot([z['recall'] for z in a],[z['precision'] for z in a],label=f'{q["model"]} ({q["average_precision"]:.3f})')
        axes[0].set(xlabel='FPR',ylabel='POD',title=f'ROC — {t} dBZ');axes[1].set(xlabel='Recall',ylabel='Precisão',title=f'PR — {t} dBZ');
        for ax in axes:ax.legend(fontsize=7);ax.set(xlim=(0,1),ylim=(0,1))
        save_fig(fig,out/f'D07_roc_pr_{t}')
    return rows,br,rocrows


def maps(out,records,hourly):
    by={rec[0]:rec for rec in records}; chosen=[]
    for label,reason,h in CASES:
        require(h in by,f'Missing selected hour {h}');_,ts,y,mask,r,mem=by[h];mu=mem.astype(float).mean(0);std=mem.astype(float).std(0);prob=(mem>=np.float32(.4)).mean(0)
        iso=datetime.fromtimestamp(ts,timezone.utc).isoformat(); chosen.append(dict(case=label,reason=reason,**next(z for z in hourly if z['hour_index']==h)))
        def draw(fields,name,ncol):
            nrow=math.ceil(len(fields)/ncol);fig,axes=plt.subplots(nrow,ncol,figsize=(3.6*ncol,3.1*nrow),layout='constrained',squeeze=False)
            for ax,(title,arr,cmap,lo,hi) in zip(axes.ravel(),fields):
                im=ax.imshow(np.ma.array(arr,mask=~mask),origin='lower',cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest',extent=(-44-1/111,-44+83*2/111+1/111,-23.5-1/111,-23.5+69*2/111+1/111));ax.set_title(title,fontsize=10);ax.set_xlabel('Longitude');ax.set_ylabel('Latitude');fig.colorbar(im,ax=ax,shrink=.72)
            for ax in axes.ravel()[len(fields):]:ax.axis('off')
            fig.suptitle(f'Caso {label} | {iso} | código/50');save_fig(fig,out/f'D08_{label}_{name}')
        fields=[('Radar',y,'viridis',0,1),('Regressão',r,'viridis',0,1),('CorrDiff média',mu,'viridis',0,1),('Dispersão RMS local',std,'magma',0,max(.01,float(std[mask].max())))]+[(f'Membro {i+1}',v,'viridis',0,1) for i,v in enumerate(mem)]
        draw(fields,'campos',4)
        delta=mu-r; limit=max(.01,float(abs(delta[mask]).max()));error_diff=abs(mu-y)-abs(r-y);el=max(.01,float(abs(error_diff[mask]).max()))
        draw([('Erro absoluto regressão',abs(r-y),'magma',0,1),('Erro absoluto CorrDiff',abs(mu-y),'magma',0,1),('CorrDiff − regressão',delta,'RdBu_r',-limit,limit),('Diferença de erro absoluto',error_diff,'RdBu_r',-el,el),('Probabilidade ≥ 20 dBZ',prob,'viridis',0,1),('Alvo ≥ 20 dBZ',y>=np.float32(.4),'viridis',0,1)],'diagnosticos',3)
    csv_write(out/'D08_cases.csv',chosen);return chosen


def hourly_plots(out,rows):
    csv_write(out/'D09_hourly.csv',rows);n=np.array([z['valid_pixels'] for z in rows]); e=np.array([z['echo_fraction'] for z in rows]);r=np.array([z['regression_mse'] for z in rows]);m=np.array([z['corrdiff_mean_mse'] for z in rows]);d=m-r;c=np.array([z['crps'] for z in rows]); groups=[('no_echo',e==0),('0_to_1pct',(e>0)&(e<.01)),('1_to_5pct',(e>=.01)&(e<.05)),('ge_5pct',e>=.05),('all',e>=0)]; table=[]
    for label,ix in groups:
        w=n[ix];a=np.average(r[ix],weights=w);b=np.average(m[ix],weights=w);table.append(dict(group=label,hours=int(ix.sum()),valid_pixels=int(w.sum()),echo_pixels=sum(z['echo_pixels'] for z,ok in zip(rows,ix) if ok),regression_mse=float(a),corrdiff_mean_mse=float(b),gain_pct=100*(1-b/a),corrdiff_wins=int((d[ix]<0).sum()),crps=float(np.average(c[ix],weights=w))))
    csv_write(out/'D09_groups.csv',table)
    sensitivity=[]; ids=np.array([z['hour_index'] for z in rows]);
    for label,excluded in [('all',[]),('without_A',[13050]),('without_B',[0]),('without_C',[7326]),('without_B_C',[0,7326])]:
        ix=~np.isin(ids,excluded);a=np.average(r[ix],weights=n[ix]);b=np.average(m[ix],weights=n[ix]);sensitivity.append(dict(scenario=label,hours=int(ix.sum()),regression_mse=float(a),corrdiff_mean_mse=float(b),increase_pct=float(100*(b/a-1))))
    csv_write(out/'D09_sensitivity.csv',sensitivity)
    fig,ax=plt.subplots(figsize=(6,5));ax.scatter(r,m,c=e,cmap='viridis',s=23);lo=min(r.min(),m.min());hi=max(r.max(),m.max());ax.plot([lo,hi],[lo,hi],'--',color='gray');ax.set(xscale='log',yscale='log',xlabel='MSE regressão',ylabel='MSE CorrDiff médio');save_fig(fig,out/'D09_mse_scatter')
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(100*e,-d*1000);ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Cobertura de eco (%)',ylabel='Redução de MSE × 1000');save_fig(fig,out/'D09_echo_gain')
    fig,ax=plt.subplots(figsize=(9,4));ax.bar(range(len(d)),d*1000);ax.axhline(0,color='black',lw=.8);ax.set(xlabel='Ordem cronológica da amostra',ylabel='Δ MSE × 1000');save_fig(fig,out/'D09_delta')
    fig,ax=plt.subplots(figsize=(9,4));data=[];labels=[]
    for label,ix in groups[:-1]:data.extend([r[ix],m[ix]]);labels.extend([label+' R',label+' C'])
    ax.boxplot(data);ax.set(yscale='log',ylabel='MSE',xticks=range(1,len(labels)+1),xticklabels=labels);ax.tick_params(axis='x',labelrotation=25);save_fig(fig,out/'D09_group_boxplot')
    return table,sensitivity


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();start=time.monotonic();root=a.campaign_root.resolve();out=a.output_dir.resolve()
    require(not out.exists(),'Output already exists: choose a new directory (no overwrite)');require(root!=out and root not in out.parents and out not in root.parents,'Output must be separate from campaign root')
    out.parent.mkdir(parents=True,exist_ok=True);tmp=Path(tempfile.mkdtemp(prefix='.c00-extended-',dir=out.parent))
    try:
        man,summary,records,y,r,mem,rank,hourly,inputs=load_campaign(root);print('INPUT AUDIT PASS — 64 hours',flush=True)
        cr,rr,spreads,neg,clip=diagnostics(tmp,y,r,mem,rank);print('D01-D05 COMPLETED',flush=True)
        votes,br,roc=categorical(tmp,y,r,mem,man['seed']);print('D06-D07 COMPLETED',flush=True)
        cases=maps(tmp,records,hourly);print('D08 COMPLETED',flush=True)
        groups,sensitivity=hourly_plots(tmp,hourly);print('D09 COMPLETED',flush=True)
        # Copy only evaluated tables/reports and figures, never NPZ/checkpoints/logs.
        for src,label,allowed in [(root/'campaign_results','original_campaign',{'.png','.pdf','.svg','.csv','.md','.json'}),(root/'audit','original_audit_figures',{'.png','.pdf','.svg'})]:
            dest=tmp/label;dest.mkdir()
            for f in sorted(src.iterdir()):
                if f.is_file() and f.suffix.lower() in allowed:shutil.copy2(f,dest/f.name)
        report=dict(schema='c00-extended-diagnostics-v1',status='COMPLETED',split='validation',test_splits_accessed=False,hours=len(hourly),valid_pixels=len(y),echo_pixels=int((y>0).sum()),members=len(mem),reference_fingerprint=man['reference_fingerprint'],checkpoint_hashes=man['checkpoint_hashes'],source_manifest_sha256=sha(root/'campaign/generation_manifest.json'),source_summary_sha256=sha(root/'campaign_results/summary.json'),script_sha256=sha(Path(__file__)),input_shards=inputs,crps=cr,spread=spreads,brier_decomposition=br,groups=groups,sensitivity=sensitivity,cases=cases,elapsed_seconds=time.monotonic()-start,limitations=['Observed-target stratification is diagnostic, not prospective skill','Validation only; no independent test claims','Empirical four-member CRPS; no fair correction','ROC AUC and AP exact with ties grouped; exported curve points subsampled','Maps use shared nominal scale 0–1 for fields; metrics remain raw unless stated','No pre-mosaic predictions available; no new inference','Nominal angular grid; masked positions excluded','Original reports copied verbatim, including their limitations'])
        (tmp/'D10_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        lines=['# C00 — diagnósticos complementares D01–D10','',f'Validação: {len(hourly)} horários, {len(y)} pixels-hora válidos, {len(mem)} membros.','', '## CRPS e dispersão condicionados','', '| Condição | N | CRPS | CRPS regressão | Spread | RMSE média |','|---|---:|---:|---:|---:|---:|']
        for a,b in zip(cr,spreads):lines.append(f'| {a["condition"]} | {a["n"]} | {a["crps"]:.8g} | {a["regression_crps"]:.8g} | {b["rms_spread"]:.8g} | {b["rmse_mean"]:.8g} |')
        lines+=['','## Arquivos','', 'D01–D09: CSV e figuras PNG/PDF/SVG; D10_summary.json: relatório e hashes.','Resultados originais preservados em original_campaign e original_audit_figures.','','## Limitações','']+['- '+v for v in report['limitations']]
        (tmp/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        csv_write(tmp/'D10_inventory.csv',[dict(path=str(f.relative_to(tmp)),bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(tmp.rglob('*')) if f.is_file()])
        tmp.rename(out);print(f'D10 COMPLETED | {out} | {time.monotonic()-start:.1f} s',flush=True)
    except BaseException:
        shutil.rmtree(tmp);raise


if __name__=='__main__':main()
