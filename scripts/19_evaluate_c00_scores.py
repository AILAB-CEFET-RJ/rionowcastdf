#!/usr/bin/env python3
"""Scientific C00 regression plus score discrimination (validation only).

Computes patch-weighted and de-overlapped unique-grid statistics, event
contingencies (20..50 dBZ), conditional MSE, zero/train-only climatology
baselines, hour-level summaries, a month-cluster exploratory bootstrap and
illustrative observed/forecast maps. Inference is deterministic and read-only.

Default --device cpu --max-hours 64 is a bounded PRELIMINARY diagnostic.
For full validation run --max-hours 0 with a NEW --output-dir; monitor thermal
safety before using any CUDA device. Data and checkpoints are never edited.
"""
from __future__ import annotations
import argparse,csv,datetime,hashlib,importlib.util,json,math,os,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from adapter.reference_regression_diagnostics import (
    Metrics,stitch_hour,train_climatology_forecast,bootstrap_months,skill,DBZ,CODES)
from adapter.reference_score_diagnostics import ScoreAccumulator


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def trainer_reference_fingerprint(root):
    return hashlib.sha256(''.join(sha(Path(root)/n) for n in (
        'summary.json','contract.json','normalization.json')).encode()).hexdigest()


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def load_climatology(path,ds):
    if not path:return None
    path=Path(path).resolve()
    meta=path.with_suffix('.json')
    info=json.loads(meta.read_text())
    if info.get('schema')!='c00-train-only-climatology-v1' or info.get('source_split')!='train':
        raise ValueError('Climatology not train-only')
    if info.get('artifact_sha256')!=sha(path):raise ValueError('Climatology checksum mismatch')
    if info.get('data_fingerprint_sha256')!=sha(Path(ds)/'contract.json'):
        raise ValueError('Climatology dataset contract mismatch')
    with np.load(path,allow_pickle=False) as z:
        spatial=z['spatial_mean'].copy()
        scalar=float(z['scalar_mean'])
    if spatial.shape!=(70,84) or not np.isfinite(spatial).all() or not math.isfinite(scalar):
        raise ValueError('Invalid climatology')
    return {'spatial':spatial,'scalar':scalar,'metadata':info}


def read_checkpoint(path,ds,physicsnemo):
    import torch
    statusfile=path.parent/'status.json'
    if statusfile.exists():
        status=json.loads(statusfile.read_text())
        if status.get('status')!='COMPLETED' or status.get('stage')!='regression':
            raise ValueError('Only a completed regression run can be diagnosed')
    cp=torch.load(path,map_location='cpu',weights_only=True)
    expected={'schema':'c00-full-training-v1','experiment':'C00',
              'stage':'regression','run_kind':'full'}
    for k,v in expected.items():
        if cp.get(k)!=v:raise ValueError(f'Checkpoint metadata mismatch: {k}')
    if cp.get('epoch_completed') is not True:
        raise ValueError('Checkpoint is not completed')
    if cp.get('reference_fingerprint')!=trainer_reference_fingerprint(ds):
        raise ValueError('Reference fingerprint differs from checkpoint')
    model_script=ROOT/'scripts/18_reference_model_smoke.py'
    spec=importlib.util.spec_from_file_location('phase18_model_diagnostic',model_script)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.check_contract(ROOT/'configs/phase18_reference_contract.json')
    mod.check_checkout(physicsnemo)
    model=mod.build_model('regression',12,int(cp['model_channels']))
    model.load_state_dict(cp['model_state'],strict=True)
    model.eval().requires_grad_(False)
    return model,cp


def device_check(device,threshold):
    if not device.startswith('cuda:'):return None
    gpu=device.split(':',1)[1]
    if not gpu.isdigit():raise ValueError('CUDA device must be cuda:N')
    proc=subprocess.run(['nvidia-smi','-i',gpu,'--query-gpu=temperature.gpu',
                         '--format=csv,noheader,nounits'],capture_output=True,text=True)
    if proc.returncode:raise RuntimeError('Unable to monitor CUDA temperature; fail closed')
    try:temp=int(proc.stdout.strip().splitlines()[0])
    except (ValueError,IndexError) as exc:raise RuntimeError('Invalid CUDA temperature reading') from exc
    if temp>=threshold:raise RuntimeError(f'CUDA {device} at {temp} C; stop at {threshold} C')
    return temp


class Hist:
    def __init__(self):
        # Inclusive right edge; values outside are counted separately.
        self.edges=np.linspace(-1.,2.,601)
        self.valid=np.zeros(600,dtype=np.int64)
        self.echo=np.zeros(600,dtype=np.int64)
        self.dry=np.zeros(600,dtype=np.int64)
        self.out={'below_minus_one':0,'above_two':0}
        self.low=float('inf');self.high=float('-inf')

    def add(self,y,p,m):
        yy=np.asarray(y)[m].astype(np.float64)
        pp=np.asarray(p)[m].astype(np.float64)
        if pp.size==0:return
        if not np.isfinite(pp).all():raise ValueError('Nonfinite prediction')
        self.low=min(self.low,float(pp.min()));self.high=max(self.high,float(pp.max()))
        self.out['below_minus_one']+=int((pp<-1).sum())
        self.out['above_two']+=int((pp>2).sum())
        self.valid+=np.histogram(pp,bins=self.edges)[0]
        event=yy>=float(np.float32(.4))
        self.echo+=np.histogram(pp[event],bins=self.edges)[0]
        self.dry+=np.histogram(pp[~event],bins=self.edges)[0]

    def rows(self):
        return [{'start':float(self.edges[i]),'end':float(self.edges[i+1]),
                'all_valid':int(self.valid[i]),'with_echo':int(self.echo[i]),
                'no_echo':int(self.dry[i])} for i in range(len(self.valid))]

    def description(self):
        def quantiles(hist):
            n=int(hist.sum())
            if not n:return None
            idx=np.searchsorted(np.cumsum(hist),[.05*n,.25*n,.5*n,.75*n,.95*n])
            return {f'p{q}':float(self.edges[min(len(hist)-1,int(ii))])
                    for q,ii in zip((5,25,50,75,95),idx)}
        return {'min_prediction':self.low if math.isfinite(self.low) else None,
                'max_prediction':self.high if math.isfinite(self.high) else None,
                'histogram_range':[-1,2],**self.out,
                'approximate_quantiles_within_range':{
                    'all':quantiles(self.valid),'echo':quantiles(self.echo),'no_echo':quantiles(self.dry)},
                'quantile_note':'Histogram grid 0.005 code/50 units; excludes values outside [-1,2].'}


def save_plots(out,records,metrics,hist,chosen,clim_enabled):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs=out/'figures';figs.mkdir(exist_ok=True)
    # Real distribution of raw network predictions, no clipping.
    fig,ax=plt.subplots(figsize=(9,4))
    centers=(hist.edges[:-1]+hist.edges[1:])/2
    ax.step(centers,hist.valid,where='mid',label='Todos os pixels válidos')
    ax.step(centers,hist.echo,where='mid',label='Alvo com eco >=20 dBZ')
    ax.set_yscale('symlog',linthresh=1)
    ax.set_xlabel('Saída de regressão (code/50), sem clipping')
    ax.set_ylabel('Contagem de pixels dos patches (escala symlog)')
    ax.legend();fig.tight_layout();fig.savefig(figs/'distribuicao_previsoes.png',dpi=150);plt.close(fig)

    mt=metrics['patch_model'].thresholds()
    fig,ax=plt.subplots(figsize=(9,4))
    for key,label in [('pod_recall','POD/recall'),('far_false_alarm_ratio','FAR'),('csi','CSI')]:
        ax.plot(DBZ,[row[key] if row[key] is not None else np.nan for row in mt],'-o',label=label)
    ax.set(xlabel='Limiar de refletividade exibida (dBZ)',ylabel='Métrica',ylim=(0,1.02))
    ax.legend();fig.tight_layout();fig.savefig(figs/'metricas_por_limiar.png',dpi=150);plt.close(fig)

    kinds=['model','zero']+(['scalar','spatial'] if clim_enabled else [])
    fig,ax=plt.subplots(figsize=(8,4))
    mse=[metrics['patch_'+k].summary()['mse'] for k in kinds]
    ax.bar(kinds,mse)
    ax.set(xlabel='Previsor',ylabel='MSE mascarado (patch-weighted)')
    fig.tight_layout();fig.savefig(figs/'baselines_mse.png',dpi=150);plt.close(fig)

    fig,ax=plt.subplots(figsize=(10,4))
    seq=np.arange(len(records))
    ax.plot(seq,[r['unique_mse'] for r in records],label='Regressão',linewidth=.9)
    ax.plot(seq,[r['unique_zero_mse'] for r in records],label='Zero',linewidth=.9)
    ax.set(xlabel='Ordem dos horários selecionados',ylabel='MSE por horário, pixels únicos')
    ax.legend();fig.tight_layout();fig.savefig(figs/'mse_por_horario.png',dpi=150);plt.close(fig)

    for name,c in chosen.items():
        target=np.ma.array(c['target'],mask=~c['mask'])
        pred=np.ma.array(c['pred'],mask=~c['mask'])
        err=np.ma.array(np.abs(c['pred']-c['target']),mask=~c['mask'])
        fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
        for ax,data,label,vmin,vmax in (
            (axes[0],target,'Radar observado (código/50)',0,1),
            (axes[1],pred,'Regressão sem clipping (código/50)',0,1),
            (axes[2],err,'Erro absoluto',0,1)):
            cm=plt.get_cmap('viridis').copy();cm.set_bad('white')
            im=ax.imshow(data,origin='lower',vmin=vmin,vmax=vmax,cmap=cm)
            ax.set(xlabel='Coluna na grade',ylabel='Linha na grade',title=label)
            fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
        dt=datetime.datetime.fromtimestamp(c['timestamp_utc'],datetime.timezone.utc)
        fig.suptitle(f"{name}: {dt:%Y-%m-%d %H:%M} UTC | eco={c['echo_fraction']:.1%}")
        fig.savefig(figs/f'mapa_{name}.png',dpi=150);plt.close(fig)



def plot_score_diagnostics(out, score_patch, score_unique):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=out/'figures'
    figures.mkdir(exist_ok=True)
    scores={'patch':score_patch.report(),'unique':score_unique.report()}
    for dbz in (20,30,40,45):
        fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
        for weight,report in scores.items():
            d=report['event_results'][str(dbz)]
            rows=d['roc_pr_binned']
            fpr=np.array([r['false_positive_rate'] if r['false_positive_rate'] is not None else np.nan for r in rows])
            tpr=np.array([r['pod_recall'] if r['pod_recall'] is not None else np.nan for r in rows])
            recall=tpr
            precision=np.array([r['precision'] if r['precision'] is not None else 1.0 for r in rows])
            if d['auroc_binned'] is not None:
                axes[0].plot(fpr,tpr,label=f'{weight}, AUC≈{d["auroc_binned"]:.3f}')
            if d['average_precision_binned'] is not None:
                axes[1].step(recall,precision,where='post',label=f'{weight}, AP≈{d["average_precision_binned"]:.3f}')
                axes[1].axhline(d['prevalence'],linestyle=':',alpha=.5)
        axes[0].plot([0,1],[0,1],linestyle='--',color='gray',label='aleatório (AUC=0,5)')
        axes[0].set(xlabel='False positive rate',ylabel='POD / recall',title=f'ROC | eco ≥ {dbz} dBZ',xlim=(0,1),ylim=(0,1))
        axes[1].set(xlabel='Recall / POD',ylabel='Precision',title=f'PR | eco ≥ {dbz} dBZ',xlim=(0,1),ylim=(0,1))
        for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.suptitle('Escores brutos NÃO calibrados | ROC/AP aproximadas por bins')
        fig.savefig(figures/f'score_roc_pr_{dbz}dbz.png',dpi=150)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for dbz in (20,30,40,45):
        d=scores['unique']['event_results'][str(dbz)]
        r=d['score_sweep_exact']
        ax.plot([x['score_threshold'] for x in r],
                [x['csi'] if x['csi'] is not None else np.nan for x in r],
                '-o',label=f'Eco ≥ {dbz} dBZ')
    ax.set(xlabel='Limiar de escore bruto (NÃO é dBZ)',ylabel='CSI (pixels únicos)',
           title='Varredura exploratória e exata de limiares de escore')
    ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(figures/'score_csi_sweep_unique.png',dpi=150);plt.close(fig)


def run(args):
    import torch
    from src.corrdiff.diagnostics.reference_reader import ReferenceReader
    data=args.dataset_dir.expanduser().resolve()
    checkpoint=args.checkpoint.expanduser().resolve()
    out=args.output_dir.expanduser().resolve()
    if out.exists():raise FileExistsError('Output already exists; choose a new directory')
    if out==data or data in out.parents or out==checkpoint.parent or checkpoint.parent in out.parents:
        raise ValueError('Diagnostic output must not overlap dataset or checkpoints')
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    status={'schema':'c00-science-diagnostics-v1','status':'RUNNING',
            'test_splits_accessed':False}
    write_json(out/'diagnostic_status.json',status)
    try:
        torch.manual_seed(args.seed)
        torch.set_num_threads(args.cpu_threads)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        temp=device_check(args.device,args.max_temp_c)
        model,cp=read_checkpoint(checkpoint,data,args.physicsnemo_dir)
        device=torch.device(args.device)
        model.to(device)
        reader=ReferenceReader(data,'validation',input_mode='standardized')
        if len(reader)!=692400:raise ValueError('Unexpected validation split size')
        climatology=load_climatology(args.climatology,data)
        hours_total=len(reader)//48
        hours=np.arange(hours_total,dtype=np.int64) if args.max_hours==0 or args.max_hours>=hours_total else np.unique(np.linspace(0,hours_total-1,args.max_hours,dtype=np.int64))
        if not len(hours):raise ValueError('No validation hours selected')
        names=['model','zero']+(['scalar','spatial'] if climatology else [])
        metrics={f'{weight}_{name}':Metrics() for weight in ('patch','unique') for name in names}
        hist=Hist()
        score_patch=ScoreAccumulator()
        score_unique=ScoreAccumulator()
        rows=[]
        cases={}
        selection={
            'high_echo':lambda r: r['unique_echo_fraction'],
            'hard_case':lambda r: r['unique_mse'],
            'no_echo':lambda r: -r['unique_echo_pixels'] if r['unique_echo_pixels']==0 else float('-inf')
        }
        for k,h in enumerate(hours):
            batch=reader.batch(int(h*48),int(h*48+48))
            target=np.asarray(batch['target'],dtype=np.float32)
            mask=np.asarray(batch['mask'],dtype=bool)
            pred=np.empty_like(target)
            with torch.inference_mode():
                for st in range(0,48,args.batch_size):
                    ed=min(48,st+args.batch_size)
                    x=torch.as_tensor(np.ascontiguousarray(batch['input'][st:ed]),device=device,dtype=torch.float32)
                    raw=model(torch.zeros((ed-st,1,32,32),device=device,dtype=torch.float32),x)
                    pred[st:ed]=raw.detach().cpu().numpy()
            rr=np.asarray(batch['metadata']['patch_row'])
            cc=np.asarray(batch['metadata']['patch_col'])
            zeros=np.zeros_like(target)
            forecasts={'model':pred,'zero':zeros}
            if climatology:
                forecasts['scalar']=np.full_like(target,climatology['scalar'])
                forecasts['spatial']=train_climatology_forecast(climatology['spatial'],rr,cc)
            hour_patch={}
            for name,forecast in forecasts.items():
                m=Metrics();m.add(target,forecast,mask)
                metrics['patch_'+name].merge(m)
                hour_patch[name]=m
            hist.add(target,pred,mask)
            score_patch.add(target,pred,mask)
            stitched=stitch_hour(target,mask,rr,cc,pred)
            unique_target=stitched['target'];unique_mask=stitched['mask']
            score_unique.add(unique_target,stitched['pred'],unique_mask)
            unique_forecasts={'model':stitched['pred'],'zero':np.zeros((70,84),dtype=np.float32)}
            if climatology:
                unique_forecasts['scalar']=np.full((70,84),climatology['scalar'],dtype=np.float32)
                unique_forecasts['spatial']=climatology['spatial']
            hour_unique={}
            for name,forecast in unique_forecasts.items():
                m=Metrics();m.add(unique_target,forecast,unique_mask)
                metrics['unique_'+name].merge(m)
                hour_unique[name]=m
            t=int(batch['metadata']['timestamps'][0])
            if not np.all(batch['metadata']['timestamps']==t):
                raise ValueError('Mixed reference hours in a 48-patch group')
            uh=hour_unique['model'];uz=hour_unique['zero'];ph=hour_patch['model'];pz=hour_patch['zero']
            row={
                'timestamp_utc':t,
                'timestamp_iso_utc':datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat(),
                'hour_index':int(h),
                'patch_valid_pixels':int(ph.count),
                'patch_echo_pixels':int(ph.echo_n),
                'patch_mse':ph.summary()['mse'],
                'patch_zero_mse':pz.summary()['mse'],
                'patch_skill_vs_zero':skill(ph.summary()['mse'],pz.summary()['mse']),
                'patch_model_sq':ph.sq,'patch_zero_sq':pz.sq,
                'unique_valid_pixels':int(uh.count),
                'unique_echo_pixels':int(uh.echo_n),
                'unique_echo_fraction':uh.summary()['echo_fraction'],
                'unique_mse':uh.summary()['mse'],
                'unique_zero_mse':uz.summary()['mse'],
                'unique_skill_vs_zero':skill(uh.summary()['mse'],uz.summary()['mse']),
                'unique_model_sq':uh.sq,'unique_zero_sq':uz.sq,
                'unique_echo_mse':uh.summary()['echo_mse'],
                'unique_mae':uh.summary()['mae'],
            }
            if climatology:
                for name in ('scalar','spatial'):
                    row[f'patch_{name}_mse']=hour_patch[name].summary()['mse']
                    row[f'unique_{name}_mse']=hour_unique[name].summary()['mse']
            rows.append(row)
            for name,selector in selection.items():
                value=selector(row)
                if value==float('-inf'):continue
                if name not in cases or value>cases[name]['score']:
                    cases[name]={
                        'score':value,'timestamp_utc':t,'target':unique_target.copy(),
                        'pred':stitched['pred'].copy(),'mask':unique_mask.copy(),
                        'echo_fraction':row['unique_echo_fraction']}
            if (k+1)%args.log_every_hours==0 or k+1==len(hours):
                print(f'DIAGNOSTIC {k+1}/{len(hours)} hours; '
                      f'patch MSE={metrics["patch_model"].summary()["mse"]:.8g}',flush=True)
            if (k+1)%args.thermal_every_hours==0:
                device_check(args.device,args.max_temp_c)
        # Independent invariant checks: the score pass and the scientific-MSE
        # pass MUST count exactly the same valid and observed-event pixels.
        for weight, scores in (('patch',score_patch),('unique',score_unique)):
            met=metrics[f'{weight}_model']
            if scores.n!=met.count or scores.event_n[20]!=met.echo_n:
                raise ValueError(f'Score metrics disagree with masked MSE counts: {weight}')
        # On the complete split, cross-check the archived training/validation
        # receipt before accepting a new CPU/GPU diagnostic result.
        if len(hours)==hours_total:
            state_file=checkpoint.parent/'status.json'
            if state_file.exists():
                state=json.loads(state_file.read_text())
                expected=state.get('last_full_validation') or {}
                current=metrics['patch_model']
                if int(expected.get('valid_pixels',-1))!=current.count or int(expected.get('echo_pixels',-1))!=current.echo_n:
                    raise ValueError('Full validation masks/counts differ from the frozen training receipt')
                m0=float(expected['loss']);m1=current.summary()['mse']
                if abs(m1-m0)>3e-6:
                    raise ValueError(f'Full validation MSE discrepancy: {m1} vs {m0}')
                print(f'FULL_VALIDATION_CROSSCHECK PASS: MSE {m1:.10f}, valid={current.count}, echo={current.echo_n}',flush=True)
        metric_report={name:{'summary':m.summary(),'thresholds':m.thresholds(),
                             'by_target_class':m.classes()} for name,m in metrics.items()}
        compare={}
        for weight in ('patch','unique'):
            baseline=metrics[f'{weight}_model'].summary()['mse']
            compare[weight]={
                'model_mse':baseline,
                'zero_mse':metrics[f'{weight}_zero'].summary()['mse'],
                'skill_vs_zero':skill(baseline,metrics[f'{weight}_zero'].summary()['mse'])}
            if climatology:
                for name in ('scalar','spatial'):
                    bmse=metrics[f'{weight}_{name}'].summary()['mse']
                    compare[weight][f'{name}_climatology_mse']=bmse
                    compare[weight][f'skill_vs_{name}_climatology']=skill(baseline,bmse)
        result={
            'schema':'c00-science-diagnostics-v1',
            'scope':'validation_only','test_splits_accessed':False,
            'full_validation':bool(len(hours)==hours_total),
            'sample_selection':'all' if len(hours)==hours_total else 'uniformlinspace',
            'sample_warning':None if len(hours)==hours_total else
                 'PRELIMINARY systematic subset; not an unbiased full-validation estimate.',
            'validation_hours_total':hours_total,'validation_hours_used':int(len(hours)),
            'validation_patches_used':int(len(hours)*48),
            'reference_fingerprint':trainer_reference_fingerprint(data),
            'dataset_contract_sha256':sha(data/'contract.json'),
            'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
            'checkpoint_step':int(cp['global_step']),
            'model_channels':int(cp['model_channels']),
            'physicsnemo_commit':subprocess.check_output(
                ['git','-C',str(args.physicsnemo_dir),'rev-parse','HEAD'],text=True).strip(),
            'device':args.device,'max_temp_c':args.max_temp_c,
            'initial_gpu_temperature_c':temp,
            'baselines':{'zero':'prediction=0 everywhere',
                         'climatology':climatology['metadata'] if climatology else None},
            'comparison':compare,'metrics':metric_report,
            'prediction_distribution':hist.description(),
            'score_discrimination':{
                'patch':{k:v for k,v in score_patch.report().items() if k!='event_results'},
                'unique':{k:v for k,v in score_unique.report().items() if k!='event_results'},
                'files':['score_summary.csv','score_sweep_exact.csv','score_roc_pr_binned.csv',
                         'score_diagnostics.json'],
            },
            'month_block_bootstrap':{
                weight:bootstrap_months(rows,args.seed,args.bootstrap,weight)
                for weight in ('patch','unique')},
            'spatial_predictions_mosaicked_by':'arithmetic mean over overlapping patch predictions',
            'spatial_mask_and_target':'strictly identical overlaps, one weight per grid cell/hour',
            'mse_interpretation':'all predictions and targets remain code/50; no dbz conversion of continuous scores',
            'plots_selected_hours':{name:datetime.datetime.fromtimestamp(v['timestamp_utc'],datetime.timezone.utc).isoformat() for name,v in cases.items()},
            'duration_seconds':round(time.monotonic()-start,2),
        }
        write_json(out/'summary.json',result)
        write_csv(out/'metrics_by_hour.csv',rows)
        for weight in ('patch','unique'):
            write_csv(out/f'thresholds_{weight}.csv',metrics[f'{weight}_model'].thresholds())
            write_csv(out/f'classes_{weight}.csv',metrics[f'{weight}_model'].classes())
        write_csv(out/'prediction_histogram.csv',hist.rows())
        sp,wp,cp=score_patch.rows('patch')
        su,wu,cu=score_unique.rows('unique')
        write_csv(out/'score_summary.csv',sp+su)
        write_csv(out/'score_sweep_exact.csv',wp+wu)
        write_csv(out/'score_roc_pr_binned.csv',cp+cu)
        score_report={'schema':'c00-score-validation-v1','checkpoint_sha256':sha(checkpoint),
                      'dataset_fingerprint':trainer_reference_fingerprint(data),
                      'validation_hours_used':int(len(hours)),
                      'full_validation':bool(len(hours)==hours_total),
                      'test_splits_accessed':False,
                      'patch':score_patch.report(),'unique':score_unique.report()}
        write_json(out/'score_diagnostics.json',score_report)
        maps_dir=out/'maps_data';maps_dir.mkdir(exist_ok=True)
        for name,c in cases.items():
            np.savez_compressed(maps_dir/f'{name}.npz',target=c['target'],
                prediction=c['pred'],mask=c['mask'],timestamp_utc=np.int64(c['timestamp_utc']))
        if not args.no_plots:
            try:
                save_plots(out,rows,metrics,hist,cases,climatology is not None)
                plot_score_diagnostics(out,score_patch,score_unique)
            except ImportError as exc:
                result['plot_warning']=f'Matplotlib unavailable: {exc}; numeric diagnostics are valid. Use --no-plots or a separate plotting venv.'
                write_json(out/'summary.json',result)
        status.update(status='COMPLETED',hours=int(len(hours)),full_validation=result['full_validation'],
                      summary='summary.json',duration_seconds=result['duration_seconds'])
        write_json(out/'diagnostic_status.json',status)
        print(json.dumps({'status':status['status'],'output':str(out),
                          'comparison':compare,'bootstrap':result['month_block_bootstrap']},
                         indent=2,ensure_ascii=False))
    except Exception as exc:
        status.update({'status':'FAILED','error':f'{type(exc).__name__}: {exc}',
                      'traceback':traceback.format_exc()})
        write_json(out/'diagnostic_status.json',status)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--physicsnemo-dir',type=Path,default=Path.home()/'repositories/physicsnemo')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--climatology',type=Path)
    p.add_argument('--device',default='cpu',help='cpu (safe default), cuda:0 or cuda:1')
    p.add_argument('--max-hours',type=int,default=64,help='0=all 14425 validation hours')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-temp-c',type=int,default=80)
    p.add_argument('--thermal-every-hours',type=int,default=1)
    p.add_argument('--log-every-hours',type=int,default=8)
    p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args()
    if (a.max_hours<0 or a.batch_size<1 or a.max_temp_c<1 or
        a.thermal_every_hours<1 or a.log_every_hours<1 or a.cpu_threads<1 or a.bootstrap<0):
        p.error('Invalid nonnegative/integer settings')
    if a.device!='cpu' and not (a.device.startswith('cuda:') and a.device[5:].isdigit()):
        p.error('--device must be cpu or cuda:N')
    run(a)

if __name__=='__main__':main()
