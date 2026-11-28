"""Streaming discrimination diagnostics for radar echo occurrence from raw regression scores.

The regression output is an UNCALIBRATED SCORE (code/50 regression output),
not a calibrated echo probability or a physically meaningful dBZ conversion.
Exact predefined score-threshold contingency tables; binned (approximate) ROC
AUC and Average Precision, with explicit score-bin granularity.
No Zarr/GPU imports. No access to validation/test splits.
"""
from __future__ import annotations
import math
import numpy as np

EVENT_THRESHOLDS_DBZ = (20, 30, 40, 45)
SCORE_THRESHOLDS = (-0.02, -0.01, 0.0, 0.005, 0.01, 0.02, 0.03, 0.05,
                    0.075, 0.1, 0.15, 0.2, 0.4)
SCORE_LOWER, SCORE_UPPER, SCORE_BIN_WIDTH = -1.0, 2.0, 0.001


def ratio(a, b):
    return float(a) / float(b) if b else None


def contingency_row(tp, fp, positives, negatives, threshold):
    tp, fp, positives, negatives = map(int, (tp, fp, positives, negatives))
    fn, tn = positives - tp, negatives - fp
    if min(tp, fp, fn, tn) < 0:
        raise ValueError('Inconsistent contingency counts')
    pr = ratio(tp, tp + fp)
    pod = ratio(tp, positives)
    fpr = ratio(fp, negatives)
    return dict(score_threshold=float(threshold),tp=tp,fp=fp,fn=fn,tn=tn,
                predicted_positive=tp+fp,observed_positive=positives,
                pod_recall=pod,precision=pr,
                far_false_alarm_ratio=ratio(fp,tp+fp),
                false_positive_rate=fpr,
                csi=ratio(tp,tp+fp+fn),
                f1=ratio(2*tp,2*tp+fp+fn),
                frequency_bias=ratio(tp+fp,positives))


def curves_from_counts(pos_counts,neg_counts,lower=SCORE_LOWER,bin_width=SCORE_BIN_WIDTH):
    """Counts in ascending score bins, including merged outliers at ends.

    Binned AUC via trapezoidal ROC, Average Precision via right-continuous
    precision increments. AP of constant-score classifier equals prevalence.
    """
    pos=np.asarray(pos_counts,dtype=np.int64)
    neg=np.asarray(neg_counts,dtype=np.int64)
    if pos.shape!=neg.shape or pos.ndim!=1 or not len(pos):
        raise ValueError('Incorrect score-bin shapes')
    if np.any(pos<0) or np.any(neg<0):raise ValueError('Negative bin counts')
    p=int(pos.sum());n=int(neg.sum())
    rows=[dict(score_threshold='above_max',tp=0,fp=0,pod_recall=0.0 if p else None,
               false_positive_rate=0.0 if n else None,precision=None)]
    tp=fp=0
    ap=0.0
    auc=0.0
    old_rec=old_fpr=0.0
    for i in range(len(pos)-1,-1,-1):
        tp+=int(pos[i]);fp+=int(neg[i])
        rec=ratio(tp,p);fpr=ratio(fp,n)
        precision=ratio(tp,tp+fp)
        if rec is not None and precision is not None:
            ap+=(rec-old_rec)*precision
            old_rec=rec
        rows.append(dict(score_threshold=float(lower+i*bin_width),tp=tp,fp=fp,
                         pod_recall=rec,false_positive_rate=fpr,precision=precision))
    if p and n:
        fpr=np.array([float(r['false_positive_rate']) for r in rows],dtype=np.float64)
        tpr=np.array([float(r['pod_recall']) for r in rows],dtype=np.float64)
        auc=float(np.trapezoid(tpr,fpr)) if hasattr(np,'trapezoid') else float(np.trapz(tpr,fpr))
    else:
        auc=None
    prevalence=ratio(p,p+n)
    return dict(rows=rows,auroc=auc,average_precision=float(ap) if p else None,
                prevalence=prevalence,positive_count=p,negative_count=n,
                ap_lift_vs_prevalence=ratio(ap,prevalence) if p and prevalence else None)


class ScoreAccumulator:
    def __init__(self,event_thresholds_dbz=EVENT_THRESHOLDS_DBZ,
                 score_thresholds=SCORE_THRESHOLDS,lower=SCORE_LOWER,
                 upper=SCORE_UPPER,bin_width=SCORE_BIN_WIDTH):
        self.events=tuple(int(x) for x in event_thresholds_dbz)
        self.thresholds=np.asarray(score_thresholds,dtype=np.float64)
        # Compare using thresholds quantized to float32, matching model outputs.
        self.thresholds_comparison=self.thresholds.astype(np.float32).astype(np.float64)
        self.lower=float(lower);self.upper=float(upper);self.width=float(bin_width)
        if not self.events or not np.isfinite(self.thresholds).all() or not np.all(np.diff(self.thresholds)>0):
            raise ValueError('Invalid thresholds')
        if self.width<=0 or self.upper<=self.lower:
            raise ValueError('Invalid histogram range')
        n=(self.upper-self.lower)/self.width
        if abs(n-round(n))>1e-7:raise ValueError('Histogram width not divisible')
        self.nbins=int(round(n))
        self.total_hist=np.zeros(self.nbins,dtype=np.int64)
        self.event_hist={t:np.zeros(self.nbins,dtype=np.int64) for t in self.events}
        self.tp={t:np.zeros(len(self.thresholds),dtype=np.int64) for t in self.events}
        self.fp={t:np.zeros(len(self.thresholds),dtype=np.int64) for t in self.events}
        self.event_n={t:0 for t in self.events}
        self.n=0;self.below=0;self.above=0
        self.min_score=float('inf');self.max_score=float('-inf')

    def add(self,target,prediction,mask):
        y=np.asarray(target);p=np.asarray(prediction);m=np.asarray(mask,dtype=bool)
        if y.shape!=p.shape or y.shape!=m.shape:raise ValueError('Mismatched input shapes')
        if not m.any():return
        yy=np.asarray(y[m],dtype=np.float64)
        pp=np.asarray(p[m],dtype=np.float64)
        if not np.isfinite(yy).all() or not np.isfinite(pp).all():
            raise ValueError('Nonfinite valid inputs')
        n=pp.size
        self.n+=n
        self.min_score=min(self.min_score,float(pp.min()))
        self.max_score=max(self.max_score,float(pp.max()))
        self.below+=int(np.count_nonzero(pp<self.lower))
        self.above+=int(np.count_nonzero(pp>=self.upper))
        # Score bins are used ONLY for approximate ROC-AUC/AP, never for the
        # exact predefined score-threshold confusion counts.
        ibin=np.floor((pp-self.lower)/self.width).astype(np.int64)
        np.clip(ibin,0,self.nbins-1,out=ibin)
        total=np.bincount(ibin,minlength=self.nbins)
        self.total_hist+=total
        # Exactly compute score-threshold confusion counts for this hour.
        order=np.argsort(pp,kind='stable')
        sorted_pp=pp[order]
        inds=np.searchsorted(sorted_pp,self.thresholds_comparison,side='left')
        predicted_n=n-inds
        for t in self.events:
            event=yy>=float(np.float32(t/50))
            positives=int(event.sum())
            self.event_n[t]+=positives
            self.event_hist[t]+=np.bincount(ibin[event],minlength=self.nbins)
            # Reverse cumulative count of observed events in top-k scores.
            ev_sorted=event[order]
            rev=np.concatenate((np.array([0],dtype=np.int64),
                                np.cumsum(ev_sorted[::-1],dtype=np.int64)))
            tps=rev[predicted_n]
            self.tp[t]+=tps
            self.fp[t]+=predicted_n-tps

    def report(self):
        if self.n==0:raise ValueError('No valid pixels')
        if int(self.total_hist.sum())!=self.n:raise AssertionError('Histogram total mismatch')
        result={}
        for t in self.events:
            pos=self.event_n[t];neg=self.n-pos
            positive_hist=self.event_hist[t]
            if int(positive_hist.sum())!=pos:raise AssertionError('Positive histogram mismatch')
            curves=curves_from_counts(positive_hist,self.total_hist-positive_hist,
                                      self.lower,self.width)
            sweep=[contingency_row(self.tp[t][i],self.fp[t][i],pos,neg,x)
                   for i,x in enumerate(self.thresholds)]
            cands=[x for x in sweep if x['csi'] is not None]
            # Exploratory score cutoff, selected on validation only.
            # In ties choose highest threshold (more conservative).
            best=max(cands,key=lambda x:(x['csi'],x['score_threshold'])) if cands else None
            result[str(t)]={'event_dbz':t,'event_normalized':float(np.float32(t/50)),
                'prevalence':ratio(pos,self.n),'observed_events':pos,
                'total_valid_pixels':self.n,'auroc_binned':curves['auroc'],
                'average_precision_binned':curves['average_precision'],
                'ap_lift_vs_prevalence':curves['ap_lift_vs_prevalence'],
                'best_csi_in_predeclared_sweep':best,
                'score_sweep_exact':sweep,'roc_pr_binned':curves['rows']}
        return {'schema':'c00-regression-score-diagnostics-v1',
                'classification_target':'observed radar code >= event threshold',
                'prediction_semantics':'raw uncalibrated regression score, NOT probability or dBZ',
                'total_valid_pixels':self.n,'minimum_raw_score':self.min_score,
                'maximum_raw_score':self.max_score,
                'event_results':result,
                'sweep_counts':'exact comparisons on original float32 predictions against float32-quantized cutoff',
                'curve_counts':'binned approximations',
                'score_bin_width':self.width,'score_bin_range':[self.lower,self.upper],
                'out_of_histogram_range':{'below':self.below,'above_or_equal':self.above},
                'curve_caution':'AUC/AP approximate; scores outside range merged into boundary bins; avoid probability calibration claims',
                'threshold_selection_caution':'Best sweep threshold selected using validation; exploratory and requires protocol freeze before tests'}

    def rows(self,variant):
        r=self.report()['event_results']
        sweep=[];curve=[];summary=[]
        for label,res in r.items():
            base={'aggregation':variant,'event_dbz':int(label)}
            summary.append({**base,**{k:res[k] for k in ('observed_events','total_valid_pixels','prevalence',
                'auroc_binned','average_precision_binned','ap_lift_vs_prevalence')}})
            sweep.extend({**base,**row} for row in res['score_sweep_exact'])
            curve.extend({**base,**row} for row in res['roc_pr_binned'])
        return summary,sweep,curve


def from_legacy_histogram(rows):
    """Existing v1 CSV: 20 dBZ, patch-weighted, 0.005-wide bins.

    Approximate ONLY. Cannot reconstruct unique-grid or exact score thresholds
    from aggregated bins; no inference is performed.
    """
    rows=list(rows)
    if not rows:raise ValueError('Empty legacy histogram')
    starts=np.array([float(r['start']) for r in rows],dtype=np.float64)
    ends=np.array([float(r['end']) for r in rows],dtype=np.float64)
    if not np.allclose(ends-starts,0.005,rtol=0,atol=1e-8):
        raise ValueError('Unsupported old histogram bin width')
    if not np.allclose(starts[1:],ends[:-1]):raise ValueError('Noncontiguous bins')
    pos=np.array([int(r['with_echo']) for r in rows],dtype=np.int64)
    neg=np.array([int(r['no_echo']) for r in rows],dtype=np.int64)
    full=np.array([int(r['all_valid']) for r in rows],dtype=np.int64)
    if np.any(pos<0) or np.any(neg<0) or not np.array_equal(pos+neg,full):
        raise ValueError('Legacy histogram counts corrupted')
    return curves_from_counts(pos,neg,float(starts[0]),float(ends[0]-starts[0]))
