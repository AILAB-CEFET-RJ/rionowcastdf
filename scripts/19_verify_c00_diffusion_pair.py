#!/usr/bin/env python3
"""Verify frozen C00 regression and (when available) full diffusion checkpoints.

Read-only; runs on CPU. Never opens test Zarr arrays.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
EXPECTED_REG_SHA='6ae378efab99857e0661a9daacf5fc335a8d6eb31825a73345677c237582e31d'
EXPECTED_FP='76abc8c1b525f5cbd1319390a867fdf260a072a5a8bc1ae0b06f0cf2080dc8c4'
EXPECTED_PHYS='c15bd23eb56216c32bd3e30180593e5685be9bc2'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def reference_fingerprint(data):
    return hashlib.sha256(''.join(digest(Path(data)/x) for x in ('summary.json','contract.json','normalization.json')).encode()).hexdigest()


def load_model_state(ckpt, expected_stage, fingerprint, expected_reg_sha=None):
    import torch
    ckpt=Path(ckpt).expanduser().resolve()
    obj=torch.load(ckpt,map_location='cpu',weights_only=True)
    for k,v in dict(schema='c00-full-training-v1',experiment='C00',stage=expected_stage,
                    reference_fingerprint=fingerprint,run_kind='full',epoch_completed=True).items():
        if obj.get(k)!=v:raise ValueError(f'{expected_stage} checkpoint contract mismatch: {k}')
    if expected_stage=='diffusion' and obj.get('regression_checkpoint_sha256')!=expected_reg_sha:
        raise ValueError('Diffusion checkpoint references a different regression')
    if int(obj.get('model_channels',0)) not in (32,64) or not isinstance(obj.get('model_state'),dict):
        raise ValueError('Invalid model architecture/state')
    return obj


def verify(data,regression,diffusion=None,strict_sha=True):
    data=Path(data).expanduser().resolve()
    fp=reference_fingerprint(data)
    if fp!=EXPECTED_FP:
        raise ValueError('Reference Zarr fingerprint does not match frozen C00')
    rsha=digest(regression)
    if strict_sha and rsha!=EXPECTED_REG_SHA:
        raise ValueError('Regression checkpoint SHA256 differs from approved C00 seed42')
    r=load_model_state(regression,'regression',fp)
    out=dict(status='PASS',dataset_fingerprint=fp,regression_sha256=rsha,
             regression_step=int(r.get('global_step',-1)),regression_model_channels=int(r['model_channels']),
             regression_checkpoint=str(Path(regression).expanduser().resolve()),test_splits_accessed=False)
    if diffusion is not None:
        dsha=digest(diffusion)
        d=load_model_state(diffusion,'diffusion',fp,rsha)
        out.update(diffusion_sha256=dsha,diffusion_step=int(d.get('global_step',-1)),
                   diffusion_model_channels=int(d['model_channels']),
                   diffusion_checkpoint=str(Path(diffusion).expanduser().resolve()))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--regression-checkpoint',type=Path,required=True)
    p.add_argument('--diffusion-checkpoint',type=Path)
    p.add_argument('--allow-other-regression-hash',action='store_true',help='Non-baseline use only')
    args=p.parse_args(argv)
    print(json.dumps(verify(args.dataset_dir,args.regression_checkpoint,args.diffusion_checkpoint,
                           not args.allow_other_regression_hash),indent=2))

if __name__=='__main__':main()
