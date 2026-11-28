#!/usr/bin/env python3
"""Full-C00, single-GPU, masked CorrDiff training on the frozen reference.

Reproducible hour-shuffle traversal of ALL patches, checkpoint/resume at a
verified batch boundary, sampled interim validation and full epoch validation.
No locked test arrays opened. No silent rewriting of frozen data or venv.

Requires phase18 migration files (18_reference_model_smoke.py and contract) in
repository. A rehearsal is NOT a complete training run.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

PINNED = 'c15bd23eb56216c32bd3e30180593e5685be9bc2'
SCHEMA = 'c00-full-training-v1'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def reference_fingerprint(root):
    files=('summary.json','contract.json','normalization.json')
    return hashlib.sha256(''.join(digest(Path(root)/n) for n in files).encode()).hexdigest()


def model_module():
    path=ROOT/'scripts/18_reference_model_smoke.py'
    if not path.is_file():
        raise FileNotFoundError(f'Phase18 source missing: {path}')
    spec=importlib.util.spec_from_file_location('phase18_builder_for_19',path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m,path


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['regression','diffusion'],required=True)
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'datasets/corrdiff_reference_v1')
    p.add_argument('--physicsnemo-dir',type=Path,default=Path.home()/'repositories/physicsnemo')
    p.add_argument('--doctor-report',type=Path,default=Path.home()/'corrdiff_environment_bundles/doctor_reproduced_cu129_v4.json')
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--regression-checkpoint',type=Path)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--model-channels',type=int,choices=[32,64],default=64)
    p.add_argument('--lr',type=float,default=1.e-4)
    p.add_argument('--grad-clip',type=float,default=1.0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--checkpoint-every',type=int,default=2000)
    p.add_argument('--validate-every',type=int,default=5000)
    p.add_argument('--val-hours',type=int,default=64)
    p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--rehearsal-updates',type=int,default=0,
                   help='0 means FULL run. >0 permits a bounded rehearsal only in a separate run-dir')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args(argv)
    if args.epochs<1 or args.batch_size<1 or not 0<=args.workers<=8 or args.gpu<0:
        p.error('Invalid epochs/batch-size/workers/gpu')
    if args.stage=='regression' and args.regression_checkpoint is not None:
        p.error('Regression cannot receive --regression-checkpoint')
    if args.stage=='diffusion' and args.regression_checkpoint is None:
        p.error('Diffusion requires completed regression checkpoint')
    if args.rehearsal_updates<0 or args.rehearsal_updates>64:
        p.error('Rehearsal must be 1..64 updates, or 0 for an unbounded campaign')
    if args.validate_every<1 or args.checkpoint_every<1 or args.log_every<1 or args.val_hours<1:
        p.error('Validation/checkpoint/log intervals and val-hours must be positive')
    if args.lr<=0 or not math.isfinite(args.lr) or args.grad_clip<=0 or not math.isfinite(args.grad_clip):
        p.error('Invalid learning rate or gradient clipping threshold')
    return args


class EpochHourSampler:
    """Deterministic hour-first permutation, exactly 48 patch indices per hour."""
    def __init__(self, length, seed, epoch, cursor=0):
        if length<=0 or length%48 or not 0<=cursor<=length:
            raise ValueError('Sampler requires complete hours and valid cursor')
        self.length=int(length);self.seed=int(seed);self.epoch=int(epoch);self.cursor=int(cursor)
    def __len__(self):return self.length-self.cursor
    def __iter__(self):
        import numpy as np
        generator=np.random.default_rng(self.seed+self.epoch)
        hours=generator.permutation(self.length//48)
        slots=generator.permutation(48)
        # Cursor counts consumed *samples*, never optimizer updates.
        for ix in range(self.cursor,self.length):
            yield int(hours[ix//48])*48+int(slots[ix%48])


def val_indices(length,hours):
    import numpy as np
    if length<=0 or length%48:raise ValueError('Incomplete validation hour')
    available=length//48
    n=min(hours,available)
    chosen=np.unique(np.linspace(0,available-1,n,dtype=np.int64))
    return [int(h*48+s) for h in chosen for s in range(48)]


def ensure_paths(args):
    data=args.dataset_dir.expanduser().resolve()
    out=args.run_dir.expanduser().resolve()
    if out==data or data in out.parents or out in data.parents:
        raise ValueError('Run directory cannot overlap frozen data directory')
    if args.resume and not out.is_dir():raise FileNotFoundError('Missing resume run directory')
    if not args.resume and out.exists():raise FileExistsError('Use a NEW run directory; no overwrite')
    if not (data/'summary.json').is_file():raise FileNotFoundError('Dataset summary missing')
    if args.stage=='diffusion' and not args.regression_checkpoint.is_file():
        raise FileNotFoundError('Regression checkpoint unavailable')
    return data,out


def manifest(args, data, builder_path, regression_hash, reference, checkout):
    # Immutable config: intentionally excludes worker/logging/checkpoint frequency
    # from provenance? No: include all, to make resumption exact and auditable.
    return dict(schema=SCHEMA, stage=args.stage,experiment='C00',run_kind=('rehearsal' if args.rehearsal_updates else 'full'),
        epochs=args.epochs,batch_size=args.batch_size,workers=args.workers,model_channels=args.model_channels,
        lr=args.lr,grad_clip=args.grad_clip,seed=args.seed,gpu=args.gpu,
        checkpoint_every=args.checkpoint_every,validate_every=args.validate_every,
        val_hours=args.val_hours,log_every=args.log_every,rehearsal_updates=args.rehearsal_updates,
        dataset_root=str(data),reference_fingerprint=reference,
        physicsnemo_commit=checkout,source_model_script_sha256=digest(builder_path),
        trainer_script_sha256=digest(Path(__file__)),
        dataset_adapter_script_sha256=digest(ROOT/'adapter/reference_training_dataset.py'),
        regression_checkpoint_sha256=regression_hash,target_space='target_code / 50',
        train_split='train',validation_split='validation',test_splits_accessed=False,
        requires_masked_loss=True,full_validation_at_epoch_end=True)


def json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def save_atomic(path,payload):
    import torch
    p=Path(path); tmp=p.with_name(p.name+'.writing-'+str(os.getpid()))
    try:
        with tmp.open('wb') as f:
            torch.save(payload,f)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)


def read_doctor(path):
    p=Path(path)
    j=json.loads(p.read_text())
    if j.get('passed') is not True:
        raise RuntimeError('Frozen environment Doctor does not have passed=true')
    checks=j.get('checks',{})
    if isinstance(checks,dict) and (not checks or any(x is not True for x in checks.values())):
        raise RuntimeError('Doctor has incomplete checks')
    return digest(p)


def make_loader(ds, sampler, batch_size,workers,seed):
    from torch.utils.data import DataLoader
    import torch
    loader_rng=torch.Generator().manual_seed(int(seed))
    return DataLoader(ds,batch_size=batch_size,sampler=sampler,generator=loader_rng,
        pin_memory=True,num_workers=workers,persistent_workers=workers>0,
        prefetch_factor=2 if workers>0 else None,drop_last=False)


def restore_rng(torch,payload,gpu):
    torch.set_rng_state(payload['torch_cpu_rng'])
    torch.cuda.set_rng_state(payload['torch_cuda_rng'],device=gpu)
    random.setstate(payload['python_rng'])


def get_rng(torch,gpu):
    return dict(torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.cuda.get_rng_state(gpu),python_rng=random.getstate())


def append_log(path,entry):
    p=Path(path)
    fields=['clock_utc','kind','epoch','update','cursor','loss','valid_pixels','echo_pixels','echo_mse','empty_samples','duration_s']
    exists=p.exists()
    with p.open('a',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        if not exists:writer.writeheader()
        writer.writerow(entry)
        stream.flush()


def score_model(net,regression,loss_obj,stage,loader,device,seed):
    import torch
    total=0.;valid=0;echo_count=0;echo_sq=0.;empty=0;batches=0
    net.eval()
    generator=torch.Generator(device=device).manual_seed(seed+10000)
    with torch.inference_mode():
        for cpu in loader:
            batch={k:cpu[k].to(device,non_blocking=True) for k in ('input','target','mask')}
            if stage=='regression':
                # Compute regression output ONCE for loss and event diagnostics.
                from adapter.reference_masked_losses import masked_squared_error
                prediction=net(torch.zeros_like(batch['target']),batch['input'])
                res=masked_squared_error(prediction,torch.where(batch['mask'],batch['target'],0),batch['mask'])
                if res.valid_pixels:
                    events=batch['mask']&(batch['target']>=.4)
                    echo_count+=int(events.sum())
                    if events.any():echo_sq+=float((prediction[events]-batch['target'][events]).square().double().sum())
            else:
                res=loss_obj(net,regression,batch,generator=generator)
                events=batch['mask']&(batch['target']>=.4)
                echo_count+=int(events.sum())
            total+=float(res.numerator.double().item());valid+=res.valid_pixels
            empty+=res.empty_samples;batches+=1
    if not valid:raise RuntimeError('No valid validation pixels')
    return dict(loss=total/valid,valid_pixels=valid,echo_pixels=echo_count,
        echo_mse=(echo_sq/echo_count if echo_count and stage=='regression' else None),
        empty_samples=empty,batches=batches)


def run(args):
    import torch
    import numpy as np
    from datetime import datetime,timezone
    from torch.utils.data import Subset,SequentialSampler
    from adapter.reference_training_dataset import ReferenceC00TrainingDataset
    from adapter.reference_masked_losses import regression_loss,MaskedResidualEDMLoss,masked_squared_error,finite
    from adapter.reference_masked_flow import move_batch

    data,out=ensure_paths(args)
    builder,builder_path=model_module()
    builder.check_contract(ROOT/'configs/phase18_reference_contract.json')
    checkout=builder.check_checkout(args.physicsnemo_dir)
    if checkout!=PINNED:raise RuntimeError('Wrong PhysicsNeMo checkout')
    doctor_hash=read_doctor(args.doctor_report)
    if (int(os.getenv('WORLD_SIZE','1')) != 1 or
            (torch.distributed.is_available() and torch.distributed.is_initialized()
             and torch.distributed.get_world_size()!=1)):
        raise RuntimeError('Single-GPU only. Distributed training is not validated in F19')
    if not torch.cuda.is_available() or args.gpu>=torch.cuda.device_count():
        raise RuntimeError('Requested NVIDIA GPU unavailable')
    ref=reference_fingerprint(data)
    regression_hash=digest(args.regression_checkpoint) if args.regression_checkpoint else None
    fixed=manifest(args,data,builder_path,regression_hash,ref,checkout)
    fixed_hash=json_hash(fixed)
    if args.resume:
        old=json.loads((out/'manifest.json').read_text())
        if old!=fixed:raise RuntimeError('Immutable run manifest differs; cannot resume')
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/'manifest.json').write_text(json.dumps(fixed,indent=2))
    # Prevent concurrent processes writing the same checkpoint.
    import fcntl
    lock=(out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    started=time.monotonic()
    info=dict(status='RUNNING',schema=SCHEMA,run_kind=fixed['run_kind'],stage=args.stage,
              experiment='C00',dataset_fingerprint=ref,manifest_sha256=fixed_hash,
              doctor_sha256=doctor_hash,checkpoints=[],locked_tests_read=False)
    if args.resume and (out/'status.json').is_file():
        previous_status=json.loads((out/'status.json').read_text())
        if previous_status.get('status')=='COMPLETED':
            raise RuntimeError('Full run already completed; use a new identity for further training')
    (out/'status.json').write_text(json.dumps(info,indent=2))

    torch.cuda.set_device(args.gpu)
    device=torch.device('cuda:'+str(args.gpu))
    torch.manual_seed(args.seed);random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False

    train=ReferenceC00TrainingDataset(data,'train')
    validation=ReferenceC00TrainingDataset(data,'validation')
    if len(train)!=3615312 or len(validation)!=692400:
        raise RuntimeError(f'Unexpected reference samples: {len(train)}, {len(validation)}')
    subset=Subset(validation,val_indices(len(validation),args.val_hours))
    interim=make_loader(subset,SequentialSampler(subset),args.batch_size,args.workers,args.seed+900000)
    model=builder.build_model(args.stage,12,args.model_channels).to(device)
    frozen_regression=None
    if args.stage=='diffusion':
        reg_state=torch.load(args.regression_checkpoint,map_location='cpu',weights_only=True)
        if (reg_state.get('schema')!=SCHEMA or reg_state.get('stage')!='regression'
                or reg_state.get('experiment')!='C00' or reg_state.get('reference_fingerprint')!=ref
                or reg_state.get('run_kind')!='full' or not reg_state.get('epoch_completed')):
            raise RuntimeError('Diffusion requires full, validated C00 regression checkpoint')
        frozen_regression=builder.build_model('regression',12,int(reg_state['model_channels'])).to(device)
        frozen_regression.load_state_dict(reg_state['model_state'],strict=True)
        frozen_regression.eval().requires_grad_(False)

    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    objective=regression_loss if args.stage=='regression' else MaskedResidualEDMLoss(hr_mean_conditioning=True)
    # A constant LR is deliberate for phase-19 baseline; avoids wall-clock dependent schedules.
    epoch,cursor,global_step=0,0,0
    best_full=float('inf')
    if args.resume:
        ckpt=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
        if ckpt.get('manifest_sha256')!=fixed_hash or ckpt.get('schema')!=SCHEMA:
            raise RuntimeError('Resume checkpoint belongs to another run/contract')
        model.load_state_dict(ckpt['model_state'],strict=True)
        opt.load_state_dict(ckpt['optimizer_state'])
        epoch,cursor,global_step=(int(ckpt[x]) for x in ('epoch','cursor','global_step'))
        best_full=float(ckpt['best_full_validation_loss'])
        restore_rng(torch,ckpt,args.gpu)
        if epoch>=args.epochs:
            raise RuntimeError('Run already completed; do not resume completed campaign')

    def checkpoint(path,completed=False,validation_loss=None):
        payload=dict(schema=SCHEMA,experiment='C00',stage=args.stage,run_kind=fixed['run_kind'],
            model_channels=args.model_channels,reference_fingerprint=ref,manifest_sha256=fixed_hash,
            model_state=model.state_dict(),optimizer_state=opt.state_dict(),
            epoch=epoch,cursor=cursor,global_step=global_step,
            epoch_completed=completed,best_full_validation_loss=best_full,
            last_full_validation_loss=validation_loss,regression_checkpoint_sha256=regression_hash,
            **get_rng(torch,args.gpu))
        save_atomic(out/path,payload)
        info['last_checkpoint']=str(out/path)
        info['global_step']=global_step
        info['epoch']=epoch
        info['cursor']=cursor
        info['checkpoint_sha256']=digest(out/path)
        (out/'status.json').write_text(json.dumps(info,indent=2))

    if not args.resume:checkpoint('latest.pt')
    val_records=[]
    for e in range(epoch,args.epochs):
        epoch=e
        sampler=EpochHourSampler(len(train),args.seed,epoch,cursor)
        loader=make_loader(train,sampler,args.batch_size,args.workers,args.seed+epoch+100000)
        for cpu in loader:
            batch=move_batch(cpu,device)
            n=int(batch['input'].shape[0]);model.train();opt.zero_grad(set_to_none=True)
            if args.stage=='regression':res=objective(model,batch)
            else:res=objective(model,frozen_regression,batch)
            if res.loss is None:
                cursor+=n
                continue
            finite(res.loss,'training loss');res.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip,error_if_nonfinite=True)
            opt.step();global_step+=1;cursor+=n
            if global_step==1 or global_step%args.log_every==0:
                entry=dict(clock_utc=datetime.now(timezone.utc).isoformat(),kind='train',
                           epoch=epoch,update=global_step,cursor=cursor,loss=float(res.loss.detach().cpu()),
                           valid_pixels=res.valid_pixels,empty_samples=res.empty_samples,
                           duration_s=round(time.monotonic()-started,2))
                append_log(out/'metrics.csv',entry)
                print(f"{args.stage} epoch={epoch+1}/{args.epochs} update={global_step} "
                      f"consumed={cursor}/{len(train)} loss={entry['loss']:.6g} valid={res.valid_pixels}",flush=True)

            if global_step%args.validate_every==0:
                v=score_model(model,frozen_regression,objective,args.stage,interim,device,args.seed)
                v.update(epoch=epoch,step=global_step,cursor=cursor,scope=f'{len(subset)} validation patches, fixed hours')
                val_records.append(v)
                append_log(out/'metrics.csv',dict(clock_utc=datetime.now(timezone.utc).isoformat(),kind='validation_sampled',
                    epoch=epoch,update=global_step,cursor=cursor,loss=v['loss'],valid_pixels=v['valid_pixels'],
                    echo_pixels=v['echo_pixels'],echo_mse=v['echo_mse'],empty_samples=v['empty_samples'],
                    duration_s=round(time.monotonic()-started,2)))
                print(f"VALIDATION_SAMPLED epoch={epoch+1} step={global_step} loss={v['loss']:.6g}",flush=True)

            if global_step%args.checkpoint_every==0:
                checkpoint('latest.pt')

            if args.rehearsal_updates and global_step>=args.rehearsal_updates:
                checkpoint('latest.pt')
                info.update(status='REHEARSAL_DONE',full_training=False,
                            consumed_patches=cursor,total_train_patches=len(train),duration_seconds=round(time.monotonic()-started,2))
                (out/'status.json').write_text(json.dumps(info,indent=2))
                return 0
        if cursor!=len(train):raise RuntimeError('Epoch did not consume the full train split')
        # Complete, non-sampled validation at the end of every epoch. Intended
        # to remain potentially long-running; never use test splits here.
        full=make_loader(validation,SequentialSampler(validation),args.batch_size,args.workers,args.seed+999000)
        v=score_model(model,frozen_regression,objective,args.stage,full,device,args.seed)
        v.update(epoch=e,step=global_step,cursor=cursor,scope='all 692400 validation patches')
        append_log(out/'metrics.csv',dict(clock_utc=datetime.now(timezone.utc).isoformat(),kind='validation_full',
            epoch=e,update=global_step,cursor=cursor,loss=v['loss'],valid_pixels=v['valid_pixels'],
            echo_pixels=v['echo_pixels'],echo_mse=v['echo_mse'],empty_samples=v['empty_samples'],
            duration_s=round(time.monotonic()-started,2)))
        if v['loss']<best_full:
            best_full=v['loss']
            # Best full-valid checkpoint has completed=True and contains optimizer too.
            checkpoint('best_full.pt',completed=True,validation_loss=v['loss'])
        val_records.append(v)
        epoch=e+1;cursor=0
        checkpoint('latest.pt',completed=True,validation_loss=v['loss'])
        info.update(last_full_validation=v)
        (out/'status.json').write_text(json.dumps(info,indent=2))
        print(f'FULL_VALIDATION epoch={e+1} loss={v["loss"]:.8g} best={best_full:.8g}',flush=True)
    info.update(status='COMPLETED',full_training=True,completed_epochs=args.epochs,
                consumed_patches_per_epoch=len(train),validation_patches_per_epoch=len(validation),
                total_optimizer_updates=global_step,best_full_validation_loss=best_full,
                duration_seconds=round(time.monotonic()-started,2),test_splits_accessed=False)
    (out/'status.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({'status':info['status'],'best_full_checkpoint':str(out/'best_full.pt'),
        'full_validation_loss':best_full,'train_updates':global_step},indent=2),flush=True)
    return 0


def main(argv=None):
    args=parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        status=Path(args.run_dir).expanduser().resolve()/'status.json'
        if status.is_file():
            # An interrupted run retains its previous latest.pt, never delete it.
            try:
                old=json.loads(status.read_text())
                if old.get('status')=='RUNNING':
                    old.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
                    status.write_text(json.dumps(old,indent=2))
            except (OSError,ValueError):pass
        return 2

if __name__=='__main__':raise SystemExit(main())
