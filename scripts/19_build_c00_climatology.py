#!/usr/bin/env python3
"""Train-only scalar/spatial radar-code climatology on unique 70x84 grid cells.

Run only on train.zarr. --max-hours 0 scans all 75319 training hours.
A subset is a PRELIMINARY baseline, not the exact full-train climatology.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from adapter.reference_regression_diagnostics import stitch_hour


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def build(dataset,output,max_hours):
    from src.corrdiff.diagnostics.reference_reader import ReferenceReader
    reader=ReferenceReader(dataset,'train',input_mode='physical')
    if len(reader)%48:raise ValueError('Expected complete 48-patch hours')
    n=len(reader)//48
    selected=np.arange(n,dtype=np.int64) if max_hours==0 or max_hours>=n else np.unique(np.linspace(0,n-1,max_hours,dtype=np.int64))
    total=np.zeros((70,84),dtype=np.float64)
    counts=np.zeros((70,84),dtype=np.int64)
    started=time.monotonic()
    for j,idx in enumerate(selected):
        batch=reader.batch(int(idx*48),int(idx*48+48))
        m=stitch_hour(batch['target'],batch['mask'],batch['metadata']['patch_row'],batch['metadata']['patch_col'])
        valid=m['mask']
        total[valid]+=m['target'][valid]
        counts[valid]+=1
        if (j+1)%500==0:
            print(f'TRAIN_CLIMATOLOGY {j+1}/{len(selected)} hours',flush=True)
    n_valid=int(counts.sum())
    if n_valid==0:raise ValueError('No valid training grid pixels')
    scalar=float(total.sum()/n_valid)
    spatial=np.full((70,84),scalar,dtype=np.float32)
    np.divide(total,counts,out=spatial,where=counts>0)
    output=Path(output).expanduser().resolve()
    meta=output.with_suffix('.json')
    if output.exists() or meta.exists():raise FileExistsError('Refusing to overwrite climatology')
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,spatial_mean=spatial,spatial_count=counts,
                        scalar_mean=np.float64(scalar))
    desc={
      'schema':'c00-train-only-climatology-v1',
      'source_split':'train','test_splits_accessed':False,
      'training_hours_total':int(n),'training_hours_used':int(len(selected)),
      'full_training_climatology':bool(len(selected)==n),
      'hour_selection':'all' if len(selected)==n else 'uniformlinspace',
      'valid_unique_spatial_pixels':n_valid,
      'scalar_mean_code50':scalar,
      'spatial_zero_count':int((counts==0).sum()),
      'data_fingerprint_sha256':sha(Path(dataset)/'contract.json'),
      'source_train_summary_sha256':sha(Path(dataset)/'summary.json'),
      'artifact_sha256':sha(output),
      'artifact':str(output),
      'duration_seconds':round(time.monotonic()-started,2),
    }
    meta.write_text(json.dumps(desc,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(desc,indent=2,ensure_ascii=False))
    return desc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='Output .npz file')
    p.add_argument('--max-hours',type=int,default=256,help='0=all train hours; default preliminary 256')
    a=p.parse_args()
    if a.max_hours<0: p.error('max-hours must be >=0')
    build(a.dataset_dir,a.output,a.max_hours)

if __name__=='__main__':main()
