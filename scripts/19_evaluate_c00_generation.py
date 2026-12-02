#!/usr/bin/env python3
"""C00 frozen-regression + diffusion generation comparison on validation only.

Streams complete hours (48 patches), evaluates regression, each generated member,
and the ensemble mean in both patch-weighted and overlap-deduplicated views.
No locked test dataset is opened. Unclipped code/50 forecasts are evaluated.
The output is resumable from atomic per-hour-boundary accumulator snapshots.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from adapter.reference_generation_metrics import RunningScores,reconstruct_hour


def atomic_json(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.writing-{os.getpid()}')
    try:
        with tmp.open('w',encoding='utf-8') as f:
            json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def verify_full_regression_reference(report):
    """Required crosscheck against independently validated F19 regression."""
    patch=report['patch_regression']
    unique=report['unique_regression']
    expected=[('patch valid',patch['count'],706116268),
              ('patch echoes',patch['echo_count'],9268621),
              ('unique valid',unique['count'],84455368),
              ('unique echoes',unique['echo_count'],1178803)]
    for label,found,wanted in expected:
        if found!=wanted:raise RuntimeError(f'F19 crosscheck {label}: {found} != {wanted}')
    for label,actual,reference in [('patch MSE',patch['mse'],0.003104215389453141),
                                   ('unique MSE',unique['mse'],0.0032575563028583673)]:
        if not math.isfinite(actual) or abs(actual-reference)>1e-5:
            raise RuntimeError(f'F19 crosscheck {label}: {actual} != {reference}')
    return dict(status='PASS',reference_validation_hours=14425,
                patch_mse=patch['mse'],unique_mse=unique['mse'])


def load_by_path(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:raise ImportError(str(path))
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'datasets/corrdiff_reference_v1')
    p.add_argument('--physicsnemo-dir',type=Path,default=Path.home()/'repositories/physicsnemo')
    p.add_argument('--regression-checkpoint',type=Path,required=True)
    p.add_argument('--diffusion-checkpoint',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--members',type=int,default=4)
    p.add_argument('--num-steps',type=int,default=8)
    p.add_argument('--sigma-min',type=float,default=0.01)
    p.add_argument('--sigma-max',type=float,default=2.0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-hours',type=int,default=0,help='0 for all 14425 validation hours')
    p.add_argument('--save-every-hours',type=int,default=16)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args(argv)
    if a.gpu<0 or not 1<=a.batch_size<=48 or not 1<=a.members<=16 or not 2<=a.num_steps<=64:
        p.error('Invalid gpu/batch-size/members/steps')
    if not 0<a.sigma_min<a.sigma_max<=80 or a.max_hours<0 or a.seed<0 or a.save_every_hours<1:
        p.error('Invalid sigma/max-hours/seed/save-every-hours')
    return a


def run(a):
    import fcntl
    import torch
    from src.corrdiff.diagnostics.reference_reader import ReferenceReader
    from physicsnemo.diffusion.samplers import deterministic_sampler
    contract=load_by_path('phase19_pair_verifier',ROOT/'scripts/19_verify_c00_diffusion_pair.py')
    builder=load_by_path('phase18_model_builder_for_generator',ROOT/'scripts/18_reference_model_smoke.py')

    data=a.dataset_dir.expanduser().resolve();out=a.output_dir.expanduser().resolve()
    if out == data or out in data.parents or data in out.parents:
        raise ValueError('Output overlaps frozen dataset')
    if out.exists() and not a.resume:
        raise FileExistsError('Use a NEW output directory, or --resume')
    if not out.exists() and a.resume:
        raise FileNotFoundError('Cannot resume absent output directory')
    pair=contract.verify(data,a.regression_checkpoint,a.diffusion_checkpoint)
    builder.check_contract(ROOT/'configs/phase18_reference_contract.json')
    if builder.check_checkout(a.physicsnemo_dir)!=contract.EXPECTED_PHYS:
        raise RuntimeError('Wrong PhysicsNeMo commit')
    if not torch.cuda.is_available() or a.gpu>=torch.cuda.device_count():
        raise RuntimeError('Requested CUDA GPU unavailable')
    fp=pair['dataset_fingerprint']
    b=dict(schema='c00-residual-generation-validation-v1',scope='validation_only',
           dataset_fingerprint=fp,regression_sha256=pair['regression_sha256'],
           diffusion_sha256=pair['diffusion_sha256'],
           model_builder_sha256=sha(ROOT/'scripts/18_reference_model_smoke.py'),
           generator_script_sha256=sha(Path(__file__)),
           metric_script_sha256=sha(ROOT/'adapter/reference_generation_metrics.py'),
           physicsnemo_commit=contract.EXPECTED_PHYS,batch_size=a.batch_size,
           members=a.members,num_steps=a.num_steps, sigma_min=a.sigma_min,
           sigma_max=a.sigma_max,sampler_dtype='float32',seed=a.seed,max_hours=a.max_hours,gpu=a.gpu,
           target_space='code/50',mask='valid radar only',test_splits_accessed=False,
           ensemble_mean_not_equal_expected_sample=True,unclipped_predictions=True,
           noise_policy='one aligned 70x84 Gaussian latent per hour/member; cropped to each patch')
    if a.resume:
        if json.loads((out/'manifest.json').read_text())!=b:
            raise RuntimeError('Manifest changed; resume denied')
    else:
        out.mkdir(parents=True,exist_ok=False)
        atomic_json(out/'manifest.json',b)
    lock=(out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic()
    state_path=out/'progress_state.json'
    if a.resume:
        if (out/'status.json').is_file() and json.loads((out/'status.json').read_text()).get('status')=='COMPLETED':
            raise RuntimeError('Generation already completed; refuse to rewrite results')
        state=json.loads(state_path.read_text())
        if state.get('schema')!='c00-residual-generation-progress-v1':
            raise ValueError('Progress schema mismatch')
        next_hour=int(state['next_hour'])
        stats=RunningScores(state['accumulators'])
    else:
        next_hour=0;stats=RunningScores()
    r=ReferenceReader(data,'validation',input_mode='physical')
    hours=r.hours
    if len(hours)!=14425 or len(r)!=692400:
        raise ValueError(f'Unexpected validation contract: {len(hours)} hours, {len(r)} patches')
    n_hours=min(len(hours),a.max_hours) if a.max_hours else len(hours)
    if next_hour>n_hours:raise ValueError('Progress exceeds requested scope')
    torch.cuda.set_device(a.gpu)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(a.seed)
    device=torch.device(f'cuda:{a.gpu}')
    reg=builder.build_model('regression',12,pair['regression_model_channels']).to(device).eval().requires_grad_(False)
    dif=builder.build_model('diffusion',12,pair['diffusion_model_channels']).to(device).eval().requires_grad_(False)
    reg_payload=torch.load(a.regression_checkpoint,map_location='cpu',weights_only=True)
    dif_payload=torch.load(a.diffusion_checkpoint,map_location='cpu',weights_only=True)
    reg.load_state_dict(reg_payload['model_state'],strict=True)
    dif.load_state_dict(dif_payload['model_state'],strict=True)
    del reg_payload,dif_payload

    def persist(index,status):
        atomic_json(state_path,dict(schema='c00-residual-generation-progress-v1',next_hour=index,
                                    accumulators=stats.data))
        atomic_json(out/'status.json',dict(status=status,validation_hours_used=index,
                                          validation_hours_total=n_hours,full_validation=(n_hours==len(hours)),
                                          test_splits_accessed=False,elapsed_seconds=round(time.monotonic()-started,2)))
    persist(next_hour,'RUNNING')
    try:
        for hour_index in range(next_hour,n_hours):
            batch=r.batch(hour_index*48,(hour_index+1)*48)
            x=np.asarray((batch['input'] - r.mean) / r.std,dtype=np.float32)
            target=np.asarray(batch['target'],dtype=np.float32)
            mask=np.asarray(batch['mask'],dtype=np.bool_)
            rows=np.asarray(batch['metadata']['patch_row'],dtype=np.int64)
            cols=np.asarray(batch['metadata']['patch_col'],dtype=np.int64)
            regression=np.zeros((48,1,32,32),dtype=np.float32)
            member_forecasts=np.zeros((a.members,48,1,32,32),dtype=np.float32)
            # One latent per full 70x84 grid gives matching noise at patch overlaps.
            # This does NOT enforce perfect agreement of independently denoised patches.
            full_latents=[]
            for member in range(a.members):
                generator=torch.Generator(device=device).manual_seed(a.seed+1000003*hour_index+1009*member)
                full_latents.append(torch.randn((1,1,70,84),device=device,dtype=torch.float32,generator=generator))
            with torch.inference_mode():
                for offset in range(0,48,a.batch_size):
                    stop=min(offset+a.batch_size,48)
                    x_t=torch.from_numpy(np.ascontiguousarray(x[offset:stop])).to(device)
                    mean=reg(torch.zeros((len(x_t),1,32,32),dtype=torch.float32,device=device),x_t)
                    if not torch.isfinite(mean).all():raise ValueError('Nonfinite regression prediction')
                    regression[offset:stop]=mean.cpu().numpy()
                    for member in range(a.members):
                        latent=torch.cat([full_latents[member][:,:,int(rows[i]):int(rows[i])+32,
                                                                  int(cols[i]):int(cols[i])+32]
                                          for i in range(offset,stop)],dim=0)
                        residual=deterministic_sampler(dif,latent,img_lr=x_t,mean_hr=mean,
                                                       num_steps=a.num_steps,sigma_min=a.sigma_min,
                                                       sigma_max=a.sigma_max,solver='heun',dtype=torch.float32)
                        generated=mean+residual
                        if generated.shape!=mean.shape or not torch.isfinite(generated).all():
                            raise ValueError('Nonfinite generation or wrong output shape')
                        member_forecasts[member,offset:stop]=generated.cpu().numpy()
            ensemble=member_forecasts.mean(axis=0)
            unique_target,target_count=reconstruct_hour(target,rows,cols,categorical=True)
            unique_mask,mask_count=reconstruct_hour(mask,rows,cols,categorical=True)
            if not np.array_equal(target_count,mask_count):
                raise RuntimeError('Inconsistent target/mask coverage')
            if np.any(unique_target[~unique_mask.astype(bool)] != 0):
                raise RuntimeError('Unknown target cells must contain zero placeholders')
            # These validation examples are predeclared; they are not selected by generated skill.
            current_time=int(hours[hour_index])
            from datetime import datetime, timezone
            display_times={
                int(datetime.fromisoformat('2021-11-01T15:00:00+00:00').timestamp()),
                int(datetime.fromisoformat('2021-01-03T13:00:00+00:00').timestamp()),
            }
            if hour_index==0 or current_time in display_times:
                example_dir=out/'examples'
                example_dir.mkdir(parents=True,exist_ok=True)
                safe=datetime.fromtimestamp(current_time,timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                np.savez_compressed(example_dir/f'{safe}.npz',
                    target_code50=unique_target.astype(np.float32),
                    mask=unique_mask.astype(bool),regression_code50=reconstruct_hour(regression,rows,cols)[0].astype(np.float32),
                    ensemble_mean_code50=reconstruct_hour(ensemble,rows,cols)[0].astype(np.float32),
                    member_00_code50=reconstruct_hour(member_forecasts[0],rows,cols)[0].astype(np.float32),
                    patch_count=target_count.astype(np.int32),
                    timestamp_utc=np.int64(current_time))
            preds={'regression':regression,'ensemble_mean':ensemble}
            for member in range(a.members):preds[f'member_{member:02d}']=member_forecasts[member]
            for name,pred in preds.items():
                stats.update('patch_'+name,pred,target,mask)
                full,count=reconstruct_hour(pred,rows,cols)
                if not np.array_equal(count,target_count):raise RuntimeError('Mosaic support mismatch')
                stats.update('unique_'+name,full,unique_target,unique_mask.astype(bool))
            if (hour_index+1)%a.save_every_hours==0 or hour_index+1==n_hours:
                persist(hour_index+1,'RUNNING')
                print(f'GENERATION {hour_index+1}/{n_hours} hours | '+
                      f'MSE_reg={stats.report()["unique_regression"]["mse"]:.8g} | '+
                      f'MSE_ensemble_mean={stats.report()["unique_ensemble_mean"]["mse"]:.8g}',flush=True)
        final_metrics=stats.report()
        crosscheck=verify_full_regression_reference(final_metrics) if n_hours==14425 else None
        report=dict(schema='c00-residual-generation-validation-v1',status='COMPLETED',
                    full_validation=n_hours==14425,validation_hours=n_hours,
                    validation_patches=n_hours*48,aggregation='patch and unique grids',
                    score_interpretation='Raw continuous code/50 predictions, not calibrated probabilities',
                    caution='Ensemble mean is not a representative stochastic realization',
                    test_splits_accessed=False,metrics=final_metrics,regression_reference_crosscheck=crosscheck,
                    checkpoints={k:pair[k] for k in ('regression_sha256','diffusion_sha256')},
                    elapsed_seconds=round(time.monotonic()-started,2))
        atomic_json(out/'summary.json',report)
        persist(n_hours,'COMPLETED')
        print(json.dumps({'status':'COMPLETED','summary':str(out/'summary.json'),
                          'validation_hours':n_hours,'full_validation':n_hours==14425},indent=2))
    except BaseException as exc:
        traceback.print_exc()
        try:
            atomic_json(out/'status.json',dict(status='FAILED',last_saved_hour=json.loads(state_path.read_text())['next_hour'],
                                             error=f'{type(exc).__name__}: {exc}',test_splits_accessed=False))
        except Exception:pass
        raise
    finally:
        lock.close()


def main(argv=None):
    args=parse_args(argv)
    run(args)

if __name__=='__main__':main()
