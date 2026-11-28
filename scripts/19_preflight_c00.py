#!/usr/bin/env python3
"""Read-only preflight of frozen C00 trainer against shared audited reader."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset-dir',type=Path,default=ROOT/'datasets/corrdiff_reference_v1')
    p.add_argument('--physicsnemo-dir',type=Path,default=Path.home()/'repositories/physicsnemo')
    p.add_argument('--doctor-report',type=Path,default=Path.home()/'corrdiff_environment_bundles/doctor_reproduced_cu129_v4.json')
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    spec=importlib.util.spec_from_file_location('phase19_train',ROOT/'scripts/19_train_c00.py')
    train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)
    import torch
    from src.corrdiff.diagnostics.reference_reader import ReferenceReader
    from adapter.reference_training_dataset import ReferenceC00TrainingDataset
    train.model_module()[0].check_contract(ROOT/'configs/phase18_reference_contract.json')
    commit=train.model_module()[0].check_checkout(a.physicsnemo_dir)
    doctor_sha=train.read_doctor(a.doctor_report)
    if not torch.cuda.is_available() or a.gpu>=torch.cuda.device_count():
        raise RuntimeError('Required GPU unavailable')
    checks={}
    for split,expected in [('train',3615312),('validation',692400)]:
        ds=ReferenceC00TrainingDataset(a.dataset_dir,split)
        ref=ReferenceReader(a.dataset_dir,split,input_mode='standardized')
        if len(ds)!=expected or len(ref)!=expected:raise ValueError('Split size mismatch')
        # Cover beginning, mid and end, including masked values.
        for ix in [0, min(47,len(ds)-1),len(ds)//2,len(ds)-1]:
            fast=ds[ix];orig=ref[ix]
            for key in ('input','target','mask'):
                import numpy as np
                if not np.array_equal(fast[key].numpy(),orig[key]):
                    raise ValueError(f'Fast/shared reader mismatch {split}[{ix}]: {key}')
        checks[split]=dict(patches=len(ds),sample_indices_checked=4,matching_shared_reader=True)
    vram=torch.cuda.get_device_properties(a.gpu).total_memory
    report=dict(status='PASS',schema='c00-training-preflight-v1',
        gpu=a.gpu,gpu_name=torch.cuda.get_device_name(a.gpu),gpu_total_vram_bytes=vram,
        physicsnemo_commit=commit,doctor_report_sha256=doctor_sha,
        dataset_fingerprint=train.reference_fingerprint(a.dataset_dir),
        locked_test_splits_accessed=False,checks=checks,
        note='No optimization performed; does not attest total training throughput')
    out=a.output.expanduser().resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError('Use new output path for preflight audit')
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
