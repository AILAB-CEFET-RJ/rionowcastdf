"""Streaming, mask-aware evaluation for C00 generated residuals (code/50).

The module is independent of PyTorch and can be tested without a GPU or Zarr.
"""
from __future__ import annotations

import math
import numpy as np

THRESHOLDS = (20, 30, 35, 40, 45)


def reconstruct_hour(patches, rows, cols, *, categorical=False):
    """Reconstruct one 70x84 field from 48 patch fields with averaging.

    patches: [48,1,32,32], row/col: 48 integer pixel anchors.
    categorical=True is for target/mask, whose overlaps must agree exactly.
    Returns [1,70,84] field and [1,70,84] support count.
    """
    p = np.asarray(patches)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    if p.shape != (48, 1, 32, 32) or rows.shape != (48,) or cols.shape != (48,):
        raise ValueError('Expected 48 B1HW patches and 48 spatial anchors')
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite patch values')
    valid_rows = {0, 8, 16, 24, 32, 38}
    valid_cols = {0, 8, 16, 24, 32, 40, 48, 52}
    if set(zip(rows.tolist(),cols.tolist())) != {(r,c) for r in valid_rows for c in valid_cols}:
        raise ValueError('Missing or repeated reference patch anchors')
    summation = np.zeros((1,70,84), dtype=np.float64)
    counts = np.zeros((1,70,84), dtype=np.int32)
    first = np.zeros((1,70,84), dtype=p.dtype)
    for k, (r,c) in enumerate(zip(rows,cols)):
        r=int(r); c=int(c)
        sl=(slice(None),slice(r,r+32),slice(c,c+32))
        if categorical:
            repeated=counts[sl]>0
            if not np.array_equal(first[sl][repeated],p[k][repeated]):
                raise ValueError('Mask/target disagrees at overlapping patches')
            first[sl]=p[k]
        summation[sl]+=p[k]
        counts[sl]+=1
    output = summation / np.maximum(counts,1)
    if categorical:
        output = first.astype(np.float64)
    return output, counts


class RunningScores:
    """Accumulators serializable to JSON to permit restart at an hour boundary."""
    def __init__(self, data=None):
        self.data=data if data is not None else {}

    def update(self, name, pred, target, mask):
        pred=np.asarray(pred,dtype=np.float64)
        target=np.asarray(target,dtype=np.float64)
        mask=np.asarray(mask,dtype=bool)
        if pred.shape != target.shape or target.shape != mask.shape:
            raise ValueError('Prediction, target and mask shapes differ')
        if not np.isfinite(pred).all() or not np.isfinite(target[mask]).all():
            raise ValueError('Nonfinite prediction/target')
        n=int(mask.sum())
        if not n:
            return
        p=pred[mask]; t=target[mask]; err=p-t
        rec=self.data.setdefault(name,dict(count=0,echo_count=0,sse=0.,sae=0.,signed_error=0.,
                                            sum_pred=0.,sum_target=0.,negative=0,above_one=0,
                                            echo_sse=0.,no_echo_sse=0., thresholds={}))
        echo=t>=np.float32(.4)
        rec['count']+=n
        rec['echo_count']+=int(echo.sum())
        rec['sse']+=float(np.dot(err,err))
        rec['sae']+=float(np.abs(err).sum())
        rec['signed_error']+=float(err.sum())
        rec['sum_pred']+=float(p.sum())
        rec['sum_target']+=float(t.sum())
        rec['negative']+=int((p<0).sum())
        rec['above_one']+=int((p>1).sum())
        rec['echo_sse']+=float(np.dot(err[echo],err[echo]))
        rec['no_echo_sse']+=float(np.dot(err[~echo],err[~echo]))
        for dbz in THRESHOLDS:
            # epsilon accounts only for float32 encoding of displayed classes.
            event=t>=float(np.float32(dbz/50)) - 1e-7
            detected=p>=float(np.float32(dbz/50))
            tp=int(np.logical_and(event,detected).sum())
            fp=int(np.logical_and(~event,detected).sum())
            fn=int(np.logical_and(event,~detected).sum())
            tn=n-tp-fp-fn
            x=rec['thresholds'].setdefault(str(dbz),dict(tp=0,fp=0,fn=0,tn=0))
            for k,v in [('tp',tp),('fp',fp),('fn',fn),('tn',tn)]: x[k]+=v

    def report(self):
        out={}
        for name,r in self.data.items():
            n=r['count']; e=r['echo_count']; no=n-e
            q={k:r[k] for k in ('count','echo_count')}
            q.update(mse=r['sse']/n if n else None,rmse=math.sqrt(r['sse']/n) if n else None,
                     mae=r['sae']/n if n else None,bias=r['signed_error']/n if n else None,
                     prediction_mean=r['sum_pred']/n if n else None,
                     target_mean=r['sum_target']/n if n else None,
                     prediction_negative_fraction=r['negative']/n if n else None,
                     prediction_above_one_fraction=r['above_one']/n if n else None,
                     echo_mse=r['echo_sse']/e if e else None,
                     no_echo_mse=r['no_echo_sse']/no if no else None)
            q['thresholds']={}
            for dbz,c in r['thresholds'].items():
                tp,fp,fn,tn=(c[k] for k in ('tp','fp','fn','tn'))
                q['thresholds'][dbz]={**c,'pod':tp/(tp+fn) if tp+fn else None,
                                     'precision':tp/(tp+fp) if tp+fp else None,
                                     'csi':tp/(tp+fp+fn) if tp+fp+fn else None,
                                     'far':fp/(tp+fp) if tp+fp else None}
            out[name]=q
        return out
