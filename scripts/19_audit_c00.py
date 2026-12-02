#!/usr/bin/env python3
"""Read-only audit of completed Phase 19 C00 runs; deduplicated learning curves."""
import argparse,csv,hashlib,json,math,statistics,sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCHEMA='c00-full-training-v1'
PINNED='c15bd23eb56216c32bd3e30180593e5685be9bc2'
NTRAIN=3615312; NVAL=692400

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text())
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def fingerprint(data): return hashlib.sha256(''.join(sha(data/n) for n in ('summary.json','contract.json','normalization.json')).encode()).hexdigest()
def mh(m): return hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def audit_one(run,stage,data,doctor,expected_reg=None):
    import torch
    m=read(run/'manifest.json'); s=read(run/'status.json'); fp=fingerprint(data); manifest_hash=mh(m)
    for k,v in dict(schema=SCHEMA,stage=stage,experiment='C00',run_kind='full',target_space='target_code / 50',train_split='train',validation_split='validation',test_splits_accessed=False,requires_masked_loss=True,full_validation_at_epoch_end=True,physicsnemo_commit=PINNED,reference_fingerprint=fp,regression_checkpoint_sha256=expected_reg).items(): check(m.get(k)==v,f'{stage}: manifest {k}')
    for k,v in dict(status='COMPLETED',schema=SCHEMA,stage=stage,experiment='C00',run_kind='full',dataset_fingerprint=fp,manifest_sha256=manifest_hash,doctor_sha256=sha(doctor),locked_tests_read=False,full_training=True,completed_epochs=m['epochs'],consumed_patches_per_epoch=NTRAIN,validation_patches_per_epoch=NVAL,test_splits_accessed=False,epoch=m['epochs'],cursor=0).items(): check(s.get(k)==v,f'{stage}: status {k}')
    for key,p in [('source_model_script_sha256',ROOT/'scripts/18_reference_model_smoke.py'),('trainer_script_sha256',ROOT/'scripts/19_train_c00.py'),('dataset_adapter_script_sha256',ROOT/'adapter/reference_training_dataset.py')]: check(m.get(key)==sha(p),f'{stage}: source hash differs: {p}')
    hashes={}; cps={}; best_state=None
    for name in ('best_full.pt','latest.pt'):
        p=run/name; hashes[name]=sha(p)
        if name=='latest.pt': check(hashes[name]==s['checkpoint_sha256'],f'{stage}: latest hash mismatch')
        cp=torch.load(p,map_location='cpu',weights_only=True)
        for k,v in dict(schema=SCHEMA,stage=stage,experiment='C00',run_kind='full',epoch_completed=True,manifest_sha256=manifest_hash,reference_fingerprint=fp,model_channels=m['model_channels'],regression_checkpoint_sha256=expected_reg).items(): check(cp.get(k)==v,f'{stage}/{name}: {k}')
        check('model_state' in cp and 'optimizer_state' in cp,f'{stage}/{name}: missing weights/optimizer')
        check(all(torch.isfinite(t).all().item() for t in cp['model_state'].values() if torch.is_tensor(t) and (t.is_floating_point() or t.is_complex())),f'{stage}/{name}: nonfinite weights')
        check(math.isfinite(cp['last_full_validation_loss']),f'{stage}/{name}: nonfinite loss')
        check(cp['best_full_validation_loss']==s['best_full_validation_loss'],f'{stage}/{name}: best loss mismatch')
        if name=='latest.pt':
            check(cp['epoch']==m['epochs'] and cp['cursor']==0 and cp['global_step']==s['total_optimizer_updates']==s['global_step'],f'{stage}: final cursor/step')
            if m['epochs']==1:
                check(best_state.keys()==cp['model_state'].keys() and all(torch.equal(best_state[k],cp['model_state'][k]) for k in best_state),f'{stage}: best/latest weights differ for one epoch')
        elif m['epochs']==1:
            check(cp['epoch']==0 and cp['cursor']==NTRAIN and cp['global_step']==s['global_step'],f'{stage}: best checkpoint cursor/step')
            best_state=cp['model_state']
        cps[name]={k:cp[k] for k in ('epoch','cursor','global_step','epoch_completed','last_full_validation_loss','model_channels')}
        del cp
    with (run/'metrics.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    unique={}; duplicate=0
    for r in rows:
        key=(r['kind'],int(r['epoch']),int(r['update']))
        t=datetime.fromisoformat(r['clock_utc']); loss=float(r['loss']); check(math.isfinite(loss),f'{stage}: nonfinite log loss')
        if key in unique:
            duplicate+=1
            if t < datetime.fromisoformat(unique[key]['clock_utc']): continue
        unique[key]=r
    rows=sorted(unique.values(),key=lambda r:(int(r['update']),int(r['epoch']),r['kind']))
    full=[r for r in rows if r['kind']=='validation_full']
    check(len(full)==m['epochs'],f'{stage}: full validation records')
    check(int(full[-1]['cursor'])==NTRAIN and int(full[-1]['update'])==s['global_step'],f'{stage}: CSV final cursor/step')
    check(math.isclose(float(full[-1]['loss']),cps['latest.pt']['last_full_validation_loss'],rel_tol=1e-9),f'{stage}: CSV loss mismatch')
    check(math.isclose(min(float(r['loss']) for r in full),s['best_full_validation_loss'],rel_tol=1e-9),f'{stage}: CSV best mismatch')
    return dict(run=str(run),manifest=m,status=s,hashes=hashes,checkpoints=cps,duplicate_rows=duplicate,metrics_sha256=sha(run/'metrics.csv'),validation_full=full),rows

def audit_pair(reg,dif,data,doctor):
    check(read(doctor).get('passed') is True,'Doctor not passed')
    r,rr=audit_one(reg,'regression',data,doctor)
    d,dr=audit_one(dif,'diffusion',data,doctor,r['hashes']['best_full.pt'])
    return {'schema':'c00-final-audit-v1','status':'PASS','reference_fingerprint':fingerprint(data),'regression':r,'diffusion':d,'test_splits_accessed':False}, {'regression':rr,'diffusion':dr}

def plot(rows,stage,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    train=[r for r in rows if r['kind']=='train']; val=[r for r in rows if r['kind']=='validation_sampled']; full=[r for r in rows if r['kind']=='validation_full']
    fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True,layout='constrained')
    xx=[int(r['update']) for r in train]; yy=[float(r['loss']) for r in train]
    ax[0].scatter(xx,yy,s=3,alpha=.25,label='Batches registrados')
    # Nonoverlapping blocks of 100 logged observations, not every actual batch.
    blocks=[(xx[i+len(yy[i:i+100])//2],statistics.median(yy[i:i+100])) for i in range(0,len(yy),100)]
    if blocks: ax[0].plot(*zip(*blocks),label='Mediana por 100 registros')
    ax[0].set_yscale('symlog',linthresh=1e-8); ax[0].legend();ax[0].set_ylabel('Loss de treino')
    ax[1].plot([int(r['update']) for r in val],[float(r['loss']) for r in val],marker='.',label='Validação amostral')
    ax[1].scatter([int(r['update']) for r in full],[float(r['loss']) for r in full],marker='s',s=55,label='Validação completa')
    ax[1].set_ylabel('Loss de validação');ax[1].set_xlabel('Atualizações do otimizador');ax[1].legend()
    for a in ax: a.grid(alpha=.25)
    fig.suptitle('C00 — '+('Regressão (MSE)' if stage=='regression' else 'Difusão residual (EDM)'))
    for ext in ('png','pdf','svg'): fig.savefig(out/f'curva_{stage}.{ext}',dpi=220)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset-dir',type=Path,required=True);p.add_argument('--regression-run',type=Path,required=True);p.add_argument('--diffusion-run',type=Path,required=True);p.add_argument('--doctor-report',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    out=a.output_dir.resolve(); protected=[x.resolve() for x in (a.dataset_dir,a.regression_run,a.diffusion_run)]
    check(not any(out==x or x in out.parents or out in x.parents for x in protected),'Output overlaps protected files')
    out.mkdir(parents=True,exist_ok=False)
    try:
        result,rows=audit_pair(a.regression_run,a.diffusion_run,a.dataset_dir,a.doctor_report)
        for stage,rs in rows.items():
            with (out/f'metrics_{stage}_dedup.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
            plot(rs,stage,out)
        dump(out/'audit.json',result)
        lines=['# C00 — consolidação metodológica','',f'Fingerprint: `{result["reference_fingerprint"]}`. Alvo: código/50; zero = ausência de eco exibido, não 0 dBZ.','', '| Estágio | Épocas | Batch | Canais-base | LR | Seed | Updates | Loss final |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for stage in rows:
            r=result[stage];m=r['manifest'];s=r['status'];lines.append(f'| {stage} | {m["epochs"]} | {m["batch_size"]} | {m["model_channels"]} | {m["lr"]} | {m["seed"]} | {s["global_step"]} | {s["best_full_validation_loss"]:.10g} |')
        lines+=['','MSE da regressão e loss EDM não são diretamente comparáveis. Validação integral: 692.400 patches, 14.425 horários. Curvas usam apenas registros observados; duplicidades mantêm a última ocorrência cronológica, CSV original preservado. Testes bloqueados não abertos pela auditoria.','', 'Registrar separadamente migração física GPU 0 → GPU 1 na difusão (01/12/2026), interrupção térmica e retomada do checkpoint 902.000. Logs coincidiram na precisão impressa; não comprova igualdade bit a bit.']
        (out/'metodologia.md').write_text('\n'.join(lines)+'\n');print('AUDIT PASS',out)
    except Exception as exc:
        dump(out/'audit_failed.json',{'status':'FAIL','error':str(exc)});raise
if __name__=='__main__':main()
