"""Pure NumPy scientific metrics for the frozen C00 code/50 radar reference.

No model, filesystem or GPU dependencies. Pixels are compared only where mask=True.
The patch aggregation matches the F19 validation denominator; the mosaic
aggregation removes spatial patch multiplicity and averages overlapping predictions.
"""
from __future__ import annotations
import numpy as np

CODES = np.array([0., .4, .5, .6, .7, .8, .9, 1.], dtype=np.float32).astype(np.float64)
DBZ = [20, 25, 30, 35, 40, 45, 50]
GRID = (70, 84)
PATCH = 32


def safe_div(a, b):
    return float(a) / float(b) if b else None


class Metrics:
    """Streaming metrics with additive counts/sums (can combine across hours)."""
    def __init__(self):
        self.count = 0
        self.sq = 0.0
        self.abs = 0.0
        self.bias_sum = 0.0
        self.target_sq = 0.0
        self.target_sum = 0.0
        self.pred_sum = 0.0
        self.echo_n = 0
        self.echo_sq = 0.0
        self.dry_n = 0
        self.dry_sq = 0.0
        self.cls_n = np.zeros(len(CODES), dtype=np.int64)
        self.cls_sq = np.zeros(len(CODES), dtype=np.float64)
        self.cls_pred_sum = np.zeros(len(CODES), dtype=np.float64)
        self.tp = np.zeros(len(DBZ), dtype=np.int64)
        self.fp = np.zeros(len(DBZ), dtype=np.int64)
        self.fn = np.zeros(len(DBZ), dtype=np.int64)
        self.tn = np.zeros(len(DBZ), dtype=np.int64)
        self.neg_n = 0
        self.above_one_n = 0
        self.pred_echo_n = 0

    def add(self, target, prediction, mask):
        y = np.asarray(target)
        p = np.asarray(prediction)
        m = np.asarray(mask, dtype=bool)
        if y.shape != p.shape or y.shape != m.shape:
            raise ValueError('target, prediction and mask must have equal shape')
        if not m.any():
            return
        yy = np.asarray(y[m], dtype=np.float64)
        pp = np.asarray(p[m], dtype=np.float64)
        if not np.isfinite(yy).all() or not np.isfinite(pp).all():
            raise ValueError('Non-finite valid prediction or target')
        if not np.isin(yy, CODES).all():
            raise ValueError('Target is not the frozen code/50 palette')
        error = pp - yy
        sq = error * error
        self.count += yy.size
        self.sq += float(sq.sum(dtype=np.float64))
        self.abs += float(np.abs(error).sum(dtype=np.float64))
        self.bias_sum += float(error.sum(dtype=np.float64))
        self.target_sum += float(yy.sum(dtype=np.float64))
        self.target_sq += float(np.dot(yy, yy))
        self.pred_sum += float(pp.sum(dtype=np.float64))
        self.neg_n += int((pp < 0).sum())
        self.above_one_n += int((pp > 1).sum())
        self.pred_echo_n += int((pp >= float(np.float32(.4))).sum())
        echo = yy >= float(np.float32(.4))
        self.echo_n += int(echo.sum())
        self.echo_sq += float(sq[echo].sum(dtype=np.float64))
        self.dry_n += int((~echo).sum())
        self.dry_sq += float(sq[~echo].sum(dtype=np.float64))
        for i, code in enumerate(CODES):
            sel = yy == code
            self.cls_n[i] += int(sel.sum())
            self.cls_sq[i] += float(sq[sel].sum(dtype=np.float64))
            self.cls_pred_sum[i] += float(pp[sel].sum(dtype=np.float64))
        for i, threshold in enumerate(DBZ):
            t = float(np.float32(threshold / 50.))
            observed = yy >= t
            forecast = pp >= t
            self.tp[i] += int((forecast & observed).sum())
            self.fp[i] += int((forecast & ~observed).sum())
            self.fn[i] += int((~forecast & observed).sum())
            self.tn[i] += int((~forecast & ~observed).sum())

    def merge(self, other):
        """Merge independent observations without averaging per-hour means."""
        scalars=('count','sq','abs','bias_sum','target_sq','target_sum',
                 'pred_sum','echo_n','echo_sq','dry_n','dry_sq',
                 'neg_n','above_one_n','pred_echo_n')
        arrays=('cls_n','cls_sq','cls_pred_sum','tp','fp','fn','tn')
        for k in scalars:
            setattr(self,k,getattr(self,k)+getattr(other,k))
        for k in arrays:
            getattr(self,k)[:] += getattr(other,k)

    def summary(self):
        mse = safe_div(self.sq, self.count)
        return {
            'valid_pixels': int(self.count), 'echo_pixels': int(self.echo_n),
            'no_echo_pixels': int(self.dry_n),
            'mse': mse, 'rmse': np.sqrt(mse).item() if mse is not None else None,
            'mae': safe_div(self.abs, self.count),
            'bias': safe_div(self.bias_sum, self.count),
            'echo_mse': safe_div(self.echo_sq, self.echo_n),
            'no_echo_mse': safe_div(self.dry_sq, self.dry_n),
            'echo_fraction': safe_div(self.echo_n, self.count),
            'prediction_mean': safe_div(self.pred_sum, self.count),
            'target_mean': safe_div(self.target_sum, self.count),
            'prediction_negative_fraction': safe_div(self.neg_n, self.count),
            'prediction_above_one_fraction': safe_div(self.above_one_n, self.count),
            'prediction_at_least_20_fraction': safe_div(self.pred_echo_n, self.count),
            'echo_fraction_of_squared_error': safe_div(self.echo_sq, self.sq)
        }

    def thresholds(self):
        result=[]
        for i,t in enumerate(DBZ):
            a,b,c,d = (int(v[i]) for v in (self.tp,self.fp,self.fn,self.tn))
            prec=safe_div(a,a+b);rec=safe_div(a,a+c)
            result.append({
                'threshold_dbz': t, 'threshold_normalized':t/50,
                'tp':a,'fp':b,'fn':c,'tn':d,
                'pod_recall':rec,
                'precision':prec,
                'far_false_alarm_ratio':safe_div(b,a+b),
                'csi':safe_div(a,a+b+c),
                'f1':safe_div(2*a,2*a+b+c),
                'frequency_bias':safe_div(a+b,a+c),
                'observed_event_count':a+c,
                'predicted_event_count':a+b,
            })
        return result

    def classes(self):
        return [{
            'code_dbz':('no_echo' if code == 0 else int(round(code*50))),
            'normalized_code':float(code),
            'valid_pixels':int(self.cls_n[i]),
            'mse':safe_div(self.cls_sq[i],self.cls_n[i]),
            'mean_prediction':safe_div(self.cls_pred_sum[i],self.cls_n[i]),
        } for i,code in enumerate(CODES)]


def stitch_hour(target, mask, rows, cols, prediction=None):
    """Reconstruct 70x84 unique map. Mean the overlapping *predictions* only.

    The reference target and observation mask must be identical on overlaps;
    otherwise fail instead of silently averaging inconsistent observations.
    """
    y=np.asarray(target)
    m=np.asarray(mask,dtype=bool)
    r=np.asarray(rows); c=np.asarray(cols)
    if y.shape != (48,1,32,32) or m.shape != y.shape or r.shape!=(48,) or c.shape!=(48,):
        raise ValueError('Expected 48 patches and matching metadata')
    if prediction is not None and np.asarray(prediction).shape!=y.shape:
        raise ValueError('Prediction patch shape mismatch')
    seen=np.zeros(GRID,dtype=np.int16)
    yy=np.zeros(GRID,dtype=np.float32)
    mm=np.zeros(GRID,dtype=bool)
    psum=np.zeros(GRID,dtype=np.float64) if prediction is not None else None
    origins=set()
    for i in range(48):
        rr,cc=int(r[i]),int(c[i])
        if not (0<=rr<=38 and 0<=cc<=52) or (rr,cc) in origins:
            raise ValueError('Invalid/duplicated patch origin')
        origins.add((rr,cc))
        sl=np.s_[rr:rr+32,cc:cc+32]
        old=seen[sl]>0
        local_y=y[i,0]; local_m=m[i,0]
        if np.any(yy[sl][old]!=local_y[old]) or np.any(mm[sl][old]!=local_m[old]):
            raise ValueError('Overlapping source targets or masks disagree')
        yy[sl]=local_y
        mm[sl]=local_m
        seen[sl]+=1
        if psum is not None:
            psum[sl]+=np.asarray(prediction)[i,0]
    if np.any(seen==0):
        raise ValueError('Frozen 48-patch geometry failed to cover 70x84')
    pred=None if psum is None else psum / seen
    return {'target':yy,'mask':mm,'pred':pred,'count':seen}


def skill(mse,baseline_mse):
    return 1.0 - mse/baseline_mse if mse is not None and baseline_mse is not None and baseline_mse>0 else None


def train_climatology_forecast(mean_map, r, c):
    result=np.empty((48,1,32,32),dtype=np.float32)
    for i,(rr,cc) in enumerate(zip(r,c)):
        result[i,0]=mean_map[int(rr):int(rr)+32,int(cc):int(cc)+32]
    return result


def bootstrap_months(per_hours, seed=42, n_replicates=1000, variant='unique'):
    """Exploratory MONTH-block bootstrap of MSE skill vs zero, not a guarantee
    of independent blocks or an exact sampling CI for a systematic subset.
    """
    import datetime
    groups={}
    for row in per_hours:
        month=datetime.datetime.fromtimestamp(row['timestamp_utc'],datetime.timezone.utc).strftime('%Y-%m')
        groups.setdefault(month,[]).append(row)
    if len(groups)<3 or n_replicates<1:
        return {'status':'insufficient_months','months':len(groups)}
    months=sorted(groups)
    # Each cluster contributes all its observed hours, preserving month variability.
    sum_pairs=[]
    for mo in months:
        rows=groups[mo]
        sum_pairs.append((sum(r[f'{variant}_model_sq'] for r in rows),
                          sum(r[f'{variant}_zero_sq'] for r in rows)))
    a=np.array(sum_pairs,dtype=np.float64)
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(n_replicates):
        idx=rng.integers(0,len(months),size=len(months))
        nom=a[idx,0].sum()
        den=a[idx,1].sum()
        if den>0:vals.append(1-nom/den)
    return {'status':'exploratory','method':'month_cluster_resampling',
            'months':len(months),'replicates':len(vals),'seed':seed,
            'skill_ci95':[float(np.quantile(vals,.025)),float(np.quantile(vals,.975))] if vals else None,
            'note':'Exploratory only: selected hours may be systematic; months may be dependent.'}
