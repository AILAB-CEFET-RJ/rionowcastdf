#!/usr/bin/env python3
"""Validation-only generation and offline evaluation of full Phase 19 checkpoints."""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,os,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
# Reuse the repo's verified geometry/metrics (not the technical checkpoint loader).
from adapter.reference_regression_diagnostics import Metrics,stitch_hour,DBZ
from importlib import import_module
A=import_module('19_audit_c00')
TOTAL_H=14425; GRID=(70,84)

def now():return datetime.now(timezone.utc).isoformat()
def write_json(p,obj):
    tmp=p.with_name(p.name+'.tmp');A.dump(tmp,obj);os.replace(tmp,p)
def write_csv(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def seed_for(seed,h,m):
    return int.from_bytes(hashlib.sha256(f'{seed}:{h}:{m}'.encode()).digest()[:8],'little')%(2**63-1)
def temp(uuid,limit):
    s=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    t=int(s.strip());
    if t>=limit:raise RuntimeError(f'Thermal guard: {uuid} at {t} C >= {limit} C; cool and resume same output')
    return t

def load_models(a,device):
    import torch
    report=A.read(a.audit)
    A.check(report['status']=='PASS' and report['reference_fingerprint']==A.fingerprint(a.dataset_dir),'Audit/data mismatch')
    bpath=ROOT/'scripts/18_reference_model_smoke.py'
    spec=importlib.util.spec_from_file_location('c00_builder',bpath);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    b.check_contract(ROOT/'configs/phase18_reference_contract.json');A.check(b.check_checkout(a.physicsnemo_dir)==A.PINNED,'PhysicsNeMo mismatch')
    models=[]; hashes={}
    for stage in ('regression','diffusion'):
        r=report[stage];p=Path(r['run'])/'best_full.pt';h=A.sha(p)
        A.check(h==r['hashes']['best_full.pt'],f'{stage} checkpoint changed')
        A.check(A.sha(bpath)==r['manifest']['source_model_script_sha256'],'Builder changed since training')
        A.check(A.sha(ROOT/'adapter/reference_training_dataset.py')==r['manifest']['dataset_adapter_script_sha256'],'Adapter changed since training')
        cp=torch.load(p,map_location='cpu',weights_only=True)
        for k,v in dict(schema=A.SCHEMA,experiment='C00',stage=stage,run_kind='full',epoch_completed=True,reference_fingerprint=report['reference_fingerprint'],manifest_sha256=A.mh(r['manifest'])).items():A.check(cp.get(k)==v,f'{stage} checkpoint {k}')
        if stage=='diffusion':A.check(cp.get('regression_checkpoint_sha256')==hashes['regression'],'Diffusion regression lineage mismatch')
        mod=b.build_model(stage,12,int(cp['model_channels']));mod.load_state_dict(cp['model_state'],strict=True);mod.to(device).eval().requires_grad_(False);models.append(mod);hashes[stage]=h;del cp
    return models,hashes,report

def check_npz(p,h,members):
    with np.load(p,allow_pickle=False) as z:
        A.check(int(z['hour_index'])==h and z['target'].shape==GRID and z['mask'].shape==GRID and z['regression'].shape==GRID and z['members'].shape==(members,*GRID),f'Invalid shard: {p}')
        A.check(np.isfinite(z['regression']).all() and np.isfinite(z['members']).all(),f'Nonfinite shard: {p}')

def generate(a):
    import torch
    from src.corrdiff.diagnostics.reference_reader import ReferenceReader
    from physicsnemo.diffusion.samplers import deterministic_sampler
    import fcntl
    out=a.output_dir.resolve();protected=[a.dataset_dir.resolve()]+[Path(A.read(a.audit)[s]['run']).resolve() for s in ('regression','diffusion')]
    A.check(not any(out==x or x in out.parents or out in x.parents for x in protected),'Output overlaps data or trained runs')
    A.check(os.getenv('CUDA_VISIBLE_DEVICES')==a.gpu_uuid and a.gpu_uuid.startswith('GPU-'),'Expose exactly the physical GPU UUID via CUDA_VISIBLE_DEVICES')
    A.check(torch.cuda.is_available() and torch.cuda.device_count()==1,'Expected exactly one visible GPU')
    temp(a.gpu_uuid,a.max_temp_c)
    torch.cuda.set_device(0); device=torch.device('cuda:0');torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(a.cpu_threads)
    out.mkdir(parents=True,exist_ok=True); lock=(out/'generation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (reg,dif),hashes,report=load_models(a,device)
    hours=np.unique(np.linspace(0,TOTAL_H-1,a.hours,dtype=np.int64)).tolist()
    manifest=dict(schema='c00-generation-validation-v1',split='validation',test_splits_accessed=False,reference_fingerprint=report['reference_fingerprint'],checkpoint_hashes=hashes,hours=hours,ensemble_members=a.members,num_steps=a.steps,sigma_min=a.sigma_min,sigma_max=a.sigma_max,solver='heun',sampler='PhysicsNeMo deterministic_sampler',seed=a.seed,batch_size=a.batch_size,gpu_uuid=a.gpu_uuid,script_sha256=A.sha(Path(__file__)),mosaic='arithmetic mean of overlapping predictions per member; independent patch latents',target='target_code / 50',clipping='none')
    mp=out/'generation_manifest.json';
    if mp.exists():A.check(A.read(mp)==manifest,'Manifest differs; use new output directory')
    else:write_json(mp,manifest)
    shards=out/'hours';shards.mkdir(exist_ok=True)
    reader=ReferenceReader(a.dataset_dir,'validation',input_mode='standardized');A.check(len(reader)==692400,'Validation size mismatch')
    begin=time.monotonic(); done=0; new=0
    try:
        for h in hours:
            path=shards/f'hour_{h:05d}.npz'
            if path.exists():check_npz(path,h,a.members);done+=1;continue
            temp(a.gpu_uuid,a.max_temp_c)
            batch=reader.batch(h*48,h*48+48); y=np.asarray(batch['target'],dtype=np.float32); mask=np.asarray(batch['mask'],dtype=bool);rr=np.asarray(batch['metadata']['patch_row']);cc=np.asarray(batch['metadata']['patch_col']); ts=np.asarray(batch['metadata']['timestamps']);A.check(np.all(ts==ts[0]),'Mixed hours')
            A.check(y.shape==(48,1,32,32) and np.asarray(batch['input']).shape==(48,12,32,32),'Invalid reader shape')
            reg_patch=np.empty_like(y);pred=np.empty((a.members,*y.shape),np.float32)
            with torch.inference_mode():
                # Reuse deterministic regression for each member. Noise is independent between patches/members.
                for st in range(0,48,a.batch_size):
                    temp(a.gpu_uuid,a.max_temp_c);ed=min(48,st+a.batch_size)
                    x=torch.as_tensor(np.ascontiguousarray(batch['input'][st:ed]),device=device,dtype=torch.float32)
                    mean=reg(torch.zeros((ed-st,1,32,32),device=device),x);reg_patch[st:ed]=mean.cpu().numpy()
                    for member in range(a.members):
                        g=torch.Generator(device=device).manual_seed(seed_for(a.seed,h,member*48+st))
                        latents=torch.randn(mean.shape,generator=g,device=device,dtype=torch.float32)
                        residual=deterministic_sampler(dif,latents,img_lr=x,mean_hr=mean,num_steps=a.steps,sigma_min=a.sigma_min,sigma_max=a.sigma_max,solver='heun')
                        forecast=mean+residual
                        A.check(forecast.shape==mean.shape and torch.isfinite(forecast).all().item(),'Nonfinite/wrong-shaped sample')
                        pred[member,st:ed]=forecast.cpu().numpy()
                        temp(a.gpu_uuid,a.max_temp_c)
            st=stitch_hour(y,mask,rr,cc,reg_patch); ms=np.stack([stitch_hour(y,mask,rr,cc,p)['pred'] for p in pred]).astype(np.float32)
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,hour_index=np.int64(h),timestamp_utc=np.int64(ts[0]),target=st['target'],mask=st['mask'],regression=st['pred'].astype(np.float32),members=ms);f.flush();os.fsync(f.fileno())
            os.replace(tmp,path);done+=1;new+=1; elapsed=time.monotonic()-begin;speed=new/elapsed
            progress=dict(status='RUNNING',completed_hours=done,total_hours=len(hours),new_hours=new,elapsed_s=elapsed,hours_per_s=speed,eta_s=(len(hours)-done)/speed,temperature_c=temp(a.gpu_uuid,a.max_temp_c),updated_utc=now())
            write_json(out/'generation_status.json',progress);print(f'GEN {done}/{len(hours)} hours | new {new} | {speed*3600:.1f} hours/h | ETA {progress["eta_s"]/60:.1f} min | {progress["temperature_c"]} C',flush=True)
        write_json(out/'generation_status.json',dict(status='COMPLETED',completed_hours=len(hours),total_hours=len(hours),updated_utc=now()));print('GENERATION COMPLETED',flush=True)
    except BaseException as e:
        write_json(out/'generation_status.json',dict(status='INTERRUPTED_OR_FAILED',completed_hours=sum(1 for h in hours if (shards/f'hour_{h:05d}.npz').exists()),total_hours=len(hours),error=str(e),updated_utc=now()));raise

def window_sum(a,k):
    # Entire square neighborhoods within the domain; no padded boundary pixels.
    s=np.pad(np.asarray(a,dtype=np.float64),((1,0),(1,0))).cumsum(0).cumsum(1)
    return s[k:,k:]-s[:-k,k:]-s[k:,:-k]+s[:-k,:-k]

def fss_terms(y,p,m,threshold,k):
    valid=window_sum(m,k)==k*k
    obs=window_sum((y>=threshold)&m,k)/(k*k);pred=window_sum((p>=threshold)&m,k)/(k*k)
    return np.array([np.square(obs[valid]-pred[valid]).sum(),(np.square(obs[valid])+np.square(pred[valid])).sum(),valid.sum()],float)

def crps_ensemble(y,members):
    # Empirical CRPS of the finite ensemble, not the fair-CRPS correction.
    n=members.shape[0];s=np.sort(members.astype(np.float64),axis=0)
    weights=(2*np.arange(1,n+1)-n-1).reshape((n,)+(1,)*(s.ndim-1))
    return np.abs(s-y).mean(axis=0)-(weights*s).sum(axis=0)/(n*n)

def spectral(a,m):
    # Exploratory masked/demeaned, tapered PSD; same mask for all fields.
    win=np.outer(np.hanning(GRID[0]),np.hanning(GRID[1]));z=np.where(m,a-a[m].mean(),0)*win
    p=np.abs(np.fft.fft2(z))**2/np.sum(win**2)
    fy=np.fft.fftfreq(GRID[0]);fx=np.fft.fftfreq(GRID[1]);rad=np.sqrt(fy[:,None]**2+fx[None,:]**2);edges=np.linspace(0,.5,26)
    ids=np.digitize(rad.ravel(),edges)-1;return np.array([p.ravel()[ids==i].mean() if np.any(ids==i) else 0. for i in range(25)])

def figures(out,rows,thresholds,fss,hist,spec,examples):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    def save(fig,name):
        for ext in ('png','pdf','svg'):fig.savefig(out/f'{name}.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    names=['regression','corrdiff_member0','corrdiff_mean']; labels={'regression':'Regressão','corrdiff_member0':'CorrDiff — membro 1','corrdiff_mean':'CorrDiff — média','target':'Radar','zero':'Sem eco','corrdiff_members_pooled':'CorrDiff — membros (agrupados)'}
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for i,key in enumerate(('csi','pod_recall','far_false_alarm_ratio')):
        for name in names:
            r=[x for x in thresholds if x['model']==name];ax[i].plot([x['threshold_dbz'] for x in r],[x[key] for x in r],marker='o',label=labels[name])
        ax[i].set(xlabel='Limiar da classe (dBZ)',ylabel=key,ylim=(0,1));ax[i].grid(alpha=.25)
    ax[0].legend(fontsize=8);save(fig,'limiares')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for name in ['target']+names+['corrdiff_members_pooled']:
        r=[x for x in hist if x['model']==name];ax.step([x['bin'] for x in r],[max(x['fraction'],1e-12) for x in r],where='mid',label=labels[name])
    ax.set_yscale('log');ax.set_ylabel('Fração de pixels');ax.set_xlabel('Intervalos de código/50 (inclui valores fora da faixa)');ax.tick_params(axis='x',labelrotation=45);ax.legend(fontsize=8);save(fig,'histograma')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for name in ['target']+names:
        r=[x for x in spec if x['model']==name];ax.loglog([x['frequency_cycles_per_pixel'] for x in r],[max(x['power'],1e-20) for x in r],label=labels[name])
    ax.set(xlabel='Frequência espacial (ciclos/pixel)',ylabel='Potência média (máscara e janela)');ax.legend(fontsize=8);save(fig,'espectros_exploratorios')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for i,t in enumerate((20,35)):
        for name in names:
            r=[x for x in fss if x['model']==name and x['threshold_dbz']==t];ax[i].plot([x['window_pixels'] for x in r],[x['fss'] for x in r],marker='o',label=labels[name])
        ax[i].set(xlabel='Janela (pixels)',ylabel='FSS',title=f'Classe ≥ {t} dBZ',ylim=(0,1));ax[i].grid(alpha=.25)
    ax[0].legend(fontsize=8);save(fig,'fss')
    for label,case in examples.items():
        y,m,r,mem,ts=case; mean=mem.mean(0);cols=[y,r,mem[0],mean]; titles=['Radar','Regressão','CorrDiff — membro 1','CorrDiff — média']
        fig,axes=plt.subplots(1,4,figsize=(14,3.8),layout='constrained')
        cmap=ListedColormap(['white','#00a70c','#137a13','#045504','#c3e600','#ff7000','#e30605','#c500c5']);cmap.set_bad('#bcbcbc');norm=BoundaryNorm(np.arange(-.5,8.5),8); bounds=np.asarray(DBZ,dtype=np.float32)/np.float32(50)
        for ax,arr,title in zip(axes,cols,titles):
            im=ax.imshow(np.ma.array(np.searchsorted(bounds,np.clip(arr,0,1),side='right'),mask=~m),origin='lower',cmap=cmap,norm=norm,interpolation='nearest');ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
        cb=fig.colorbar(im,ax=axes,shrink=.75,ticks=list(range(8)));cb.ax.set_yticklabels(['<20','20','25','30','35','40','45','50']);cb.set_label('Classes/limiares de exibição')
        fig.suptitle(f'{label} — {datetime.fromtimestamp(ts,timezone.utc).isoformat()} — cinza: inválido');save(fig,f'mapa_{label}')
        n=min(8,len(mem));fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
        for j,ax in enumerate(axes.ravel()):
            ax.axis('off');
            if j<n:ax.imshow(np.ma.array(np.searchsorted(bounds,np.clip(mem[j],0,1),side='right'),mask=~m),origin='lower',cmap=cmap,norm=norm,interpolation='nearest');ax.set_title(f'Membro {j+1}')
        fig.suptitle(f'Ensemble — {label} — {datetime.fromtimestamp(ts,timezone.utc).isoformat()}');save(fig,f'ensemble_{label}')
        fig,ax=plt.subplots(figsize=(6,4),layout='constrained');im=ax.imshow(np.ma.array(mem.std(0),mask=~m),origin='lower',cmap='viridis');fig.colorbar(im,ax=ax,label='Desvio-padrão em código/50');ax.set_title(f'Dispersão — {label}');save(fig,f'dispersao_{label}')

def evaluate(a):
    source=a.generation_dir.resolve(); man=A.read(source/'generation_manifest.json');A.check(man['split']=='validation' and not man['test_splits_accessed'],'Invalid generation split')
    A.check(A.read(source/'generation_status.json')['status']=='COMPLETED','Generation not complete')
    out=a.output_dir.resolve();A.check(out!=source and source not in out.parents and out not in source.parents,'Use separate output directory');out.mkdir(parents=True,exist_ok=False)
    names=['regression','zero','corrdiff_member0','corrdiff_mean','corrdiff_members_pooled']; metrics={n:Metrics() for n in names};fss={};rows=[]; examples={}; example_scores={};probs={t:[0.,0,0] for t in DBZ};crps_sum=0.;count=0;hist={n:np.zeros(12,dtype=np.int64) for n in ['target']+names};spec={n:np.zeros(25) for n in ['target','regression','corrdiff_member0','corrdiff_mean']};nh=0; edges=np.array([-np.inf,0,*np.asarray([.1,.2,.3,.4,.5,.6,.7,.8,.9],dtype=np.float32).astype(float),np.nextafter(1.,np.inf),np.inf]); labels=['<0','0–.1','.1–.2','.2–.3','.3–.4','.4–.5','.5–.6','.6–.7','.7–.8','.8–.9','.9–1','>1'];spread_sq=0.; ensemble_n=man['ensemble_members']; reliability={t:np.zeros((ensemble_n+1,2),dtype=np.int64) for t in DBZ}; ranks=np.zeros(ensemble_n+1,dtype=np.int64); deterministic_brier={t:[0.,0.] for t in DBZ}
    for h in man['hours']:
        p=source/'hours'/f'hour_{h:05d}.npz';check_npz(p,h,man['ensemble_members'])
        with np.load(p,allow_pickle=False) as z:y=z['target'];m=z['mask'].astype(bool);r=z['regression'];mem=z['members'];ts=int(z['timestamp_utc'])
        if not m.any():continue
        mean=mem.mean(0);forecasts={'regression':r,'zero':np.zeros_like(y),'corrdiff_member0':mem[0],'corrdiff_mean':mean};n=int(m.sum());count+=n;crps=float(crps_ensemble(y[m],mem[:,m]).sum());crps_sum+=crps;spread_sq+=float(mem[:,m].var(0).sum())
        row=dict(hour_index=h,timestamp_utc=ts,timestamp_iso_utc=datetime.fromtimestamp(ts,timezone.utc).isoformat(),valid_pixels=n,echo_pixels=int(((y>=np.float32(.4))&m).sum()),crps=crps/n)
        for name,pred in forecasts.items():
            met=Metrics();met.add(y,pred,m);metrics[name].merge(met);row[name+'_mse']=met.summary()['mse'];row[name+'_mae']=met.summary()['mae']
            for t in DBZ:
                threshold=np.float32(t/50)
                for k in (1,3,5,9,17):
                    key=(name,t,k);fss[key]=fss.get(key,np.zeros(3))+fss_terms(y,pred,m,threshold,k)
            hist[name]+=np.histogram(pred[m],bins=edges)[0]
        for member in mem:metrics['corrdiff_members_pooled'].add(y,member,m)
        hist['corrdiff_members_pooled']+=np.histogram(mem[:,m],bins=edges)[0];hist['target']+=np.histogram(y[m],bins=edges)[0]
        rng=np.random.default_rng(seed_for(man['seed'],h,123456)); below=(mem[:,m]<y[m]).sum(0); tied=(mem[:,m]==y[m]).sum(0); rank=below+np.floor(rng.random(n)*(tied+1)).astype(int);ranks+=np.bincount(rank,minlength=ensemble_n+1)
        for t in DBZ:
            threshold=np.float32(t/50);obs=(y[m]>=threshold);hits=(mem[:,m]>=threshold).sum(0);prob=hits/ensemble_n;probs[t][0]+=float(np.square(prob-obs).sum());probs[t][1]+=n;probs[t][2]+=int(obs.sum())
            reliability[t][:,0]+=np.bincount(hits,minlength=ensemble_n+1);reliability[t][:,1]+=np.bincount(hits[obs],minlength=ensemble_n+1)
            deterministic_brier[t][0]+=float(np.count_nonzero((r[m]>=threshold)!=obs));deterministic_brier[t][1]+=float(obs.sum())
        for name,arr in dict(target=y,regression=r,corrdiff_member0=mem[0],corrdiff_mean=mean).items():spec[name]+=spectral(arr,m)
        nh+=1;rows.append(row)
        scores={'primeiro':-h,'maior_eco':row['echo_pixels']/n,'maior_erro_regressao':row['regression_mse']}
        if row['echo_pixels']==0:scores['sem_eco']=-h
        for label,score in scores.items():
            if label not in example_scores or score>example_scores[label]:example_scores[label]=score;examples[label]=(y.copy(),m.copy(),r.copy(),mem.copy(),ts)
    A.check(count>0,'No valid observations');thresholds=[dict(model=name,**r) for name,met in metrics.items() for r in met.thresholds()];classes=[dict(model=name,**r) for name,met in metrics.items() for r in met.classes()];frows=[dict(model=name,threshold_dbz=t,window_pixels=k,window_approx_km=2*k,windows=int(v[2]),fss=float(1-v[0]/v[1]) if v[1]>0 else None,numerator=float(v[0]),denominator=float(v[1])) for (name,t,k),v in fss.items()]
    hrows=[dict(model=name,bin=label,count=int(v),fraction=float(v/arr.sum())) for name,arr in hist.items() for label,v in zip(labels,arr)];srows=[dict(model=name,frequency_cycles_per_pixel=(i+.5)*.02,power=float(v/nh)) for name,arr in spec.items() for i,v in enumerate(arr)]
    brier=[dict(threshold_dbz=t,brier_score=v[0]/v[1],regression_brier=deterministic_brier[t][0]/v[1],zero_brier=deterministic_brier[t][1]/v[1],valid_pixels=v[1],observed_events=v[2]) for t,v in probs.items()]
    relrows=[dict(threshold_dbz=t,probability=j/ensemble_n,count=int(v[0]),observed_events=int(v[1]),observed_frequency=float(v[1]/v[0]) if v[0] else None) for t,arr in reliability.items() for j,v in enumerate(arr)]
    rankrows=[dict(rank=i,count=int(v),fraction=float(v/ranks.sum())) for i,v in enumerate(ranks)]
    summary=dict(schema='c00-qualification-evaluation-v1',status='COMPLETED',split='validation',hours_requested=len(man['hours']),hours_with_valid_pixels=nh,unique_pixel_hour_count=count,ensemble_members=man['ensemble_members'],crps_code50=crps_sum/count,ensemble_rms_spread_code50=float(np.sqrt(spread_sq/count)),models={n:m.summary() for n,m in metrics.items()},examples={k:datetime.fromtimestamp(v[-1],timezone.utc).isoformat() for k,v in examples.items()},test_splits_accessed=False,generation_manifest=man,limitations=['Sample of fixed equidistant validation hours, not test/generalization result','Raw code/50 predictions, no clipping for metrics; clipping only for visual maps','Pooled member metrics weight each pixel-hour once per member, not independent observations','FSS uses fully valid in-domain windows and pooled numerator/denominator; undefined when denominator zero','Masked tapered spectra exploratory; mask distorts power and mosaicking can smooth scales','No coherent cross-patch joint diffusion; independent patch latents, overlap averaging','Example cases selected for illustration, not independent skill evidence','Ranks randomize exact ties with fixed seed; calibration is exploratory with few members and dependent pixel-hours'])
    for name,record in [('metrics_by_hour',rows),('thresholds',thresholds),('classes',classes),('fss',frows),('histogram',hrows),('spectra',srows),('brier',brier),('reliability',relrows),('rank_histogram',rankrows),('metrics_summary',[dict(model=n,**m.summary()) for n,m in metrics.items()])]:write_csv(out/(name+'.csv'),record)
    write_json(out/'summary.json',summary)
    figures(out,rows,thresholds,frows,hrows,srows,examples)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axes[0].bar(range(ensemble_n+1),ranks/ranks.sum());axes[0].axhline(1/(ensemble_n+1),ls='--',color='black');axes[0].set(xlabel='Rank (empates aleatorizados)',ylabel='Fração de pixels',title='Histograma de ranks')
    for t in (20,30,40):
        rel=[v for v in relrows if v['threshold_dbz']==t and v['count']>0];axes[1].plot([v['probability'] for v in rel],[v['observed_frequency'] for v in rel],marker='o',label=f'{t} dBZ')
    axes[1].plot([0,1],[0,1],ls='--',color='black');axes[1].set(xlabel='Probabilidade do ensemble',ylabel='Frequência observada',title='Confiabilidade (exploratória)',xlim=(0,1),ylim=(0,1));axes[1].legend()
    for ext in ('png','pdf','svg'):fig.savefig(out/f'calibracao.{ext}',dpi=200,bbox_inches='tight')
    plt.close(fig)
    lines=['# Resultados preliminares do C00 — validação','',f'Horas com pixels válidos: {nh}; pixels únicos por hora agregados: {count}; membros por horário: {man["ensemble_members"]}.','', '| Modelo | MAE | RMSE | Bias | MSE em eco observado |','|---|---:|---:|---:|---:|']
    def fmt(v):return 'NA' if v is None else f'{v:.8g}'
    for name,met in metrics.items():
        q=met.summary();lines.append('| '+name+' | '+' | '.join(fmt(q[k]) for k in ('mae','rmse','bias','echo_mse'))+' |')
    lines+=['',f'CRPS empírico em código/50: {crps_sum/count:.8g}.',f'Dispersão RMS do ensemble: {np.sqrt(spread_sq/count):.8g}.','', '## Limitações', *['- '+x for x in summary['limitations']], '', 'Consultar thresholds.csv, fss.csv, brier.csv, histogram.csv e spectra.csv para os resultados completos.']
    (out/'resultados_preliminares.md').write_text('\n'.join(lines)+'\n')
    print('EVALUATION COMPLETED',out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True);g=sub.add_parser('generate');g.add_argument('--audit',type=Path,required=True);g.add_argument('--dataset-dir',type=Path,required=True);g.add_argument('--physicsnemo-dir',type=Path,required=True);g.add_argument('--output-dir',type=Path,required=True);g.add_argument('--gpu-uuid',required=True);g.add_argument('--hours',type=int,default=32);g.add_argument('--members',type=int,default=4);g.add_argument('--steps',type=int,default=12);g.add_argument('--sigma-min',type=float,default=.01);g.add_argument('--sigma-max',type=float,default=8.);g.add_argument('--seed',type=int,default=42);g.add_argument('--batch-size',type=int,default=4);g.add_argument('--cpu-threads',type=int,default=4);g.add_argument('--max-temp-c',type=int,default=85);e=sub.add_parser('evaluate');e.add_argument('--generation-dir',type=Path,required=True);e.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if a.action=='generate':
        A.check(1<=a.hours<=TOTAL_H and a.members>=1 and a.steps>=2 and 0<a.sigma_min<a.sigma_max and 1<=a.batch_size<=48 and 1<=a.max_temp_c<=85,'Invalid generation arguments');generate(a)
    else:evaluate(a)
if __name__=='__main__':main()
