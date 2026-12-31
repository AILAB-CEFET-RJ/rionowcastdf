#!/usr/bin/env python3
"""Scientific figures for the SDumont C00 RD04 validation-only export."""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EVENTS = (20, 30, 40, 45)
COLORS = ("#1769aa", "#15806d", "#d17a16", "#933a70")
SOURCE_FILES = (
    "climatology/train_climatology.json", "climatology/train_climatology.npz",
    "regression_validation/summary.json", "regression_validation/crosscheck.json",
    "regression_validation/diagnostic_status.json",
    "regression_validation/classes_unique.csv",
    "regression_validation/thresholds_unique.csv",
    "regression_validation/score_summary.csv",
    "regression_validation/score_sweep_exact.csv",
    "regression_validation/score_roc_pr_binned.csv",
    "regression_validation/prediction_histogram.csv",
    "regression_validation/maps_data/high_echo.npz",
    "regression_validation/maps_data/hard_case.npz",
    "regression_validation/maps_data/no_echo.npz",
)

def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def num(row, name):
    val = row[name]
    return float(val) if val else np.nan

def verify(root):
    manifest = {}
    for line in (root / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        manifest[name.removeprefix("./")] = digest
    actual = {}
    for name in SOURCE_FILES:
        actual[name] = sha(root / name)
        if actual[name] != manifest.get(name):
            raise ValueError("Checksum mismatch: " + name)
    return actual

def save(fig, out, stem, names):
    for ext in ("png", "pdf", "svg"):
        p = out / (stem + "." + ext)
        fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
        names.append(p.name)
    plt.close(fig)

def masked(a, mask):
    return np.ma.array(a, mask=~mask)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.export_dir.resolve()
    rv = root / "regression_validation"
    out = (args.output_dir or rv / "science_figures").resolve()
    hashes = verify(root)
    desc = read_json(rv / "summary.json")
    st = read_json(rv / "diagnostic_status.json")
    ck = read_json(rv / "crosscheck.json")
    cl = read_json(root / "climatology/train_climatology.json")
    if (desc["schema"] != "c00-science-diagnostics-v1" or
        desc["scope"] != "validation_only" or desc["test_splits_accessed"] or
        not desc["full_validation"] or st["status"] != "COMPLETED" or
        st["test_splits_accessed"] or ck["result"] != "PASS" or
        ck["test_splits_accessed"] or cl["source_split"] != "train" or
        cl["test_splits_accessed"] or not cl["full_training_climatology"]):
        raise ValueError("Invalid diagnostic or climatology identity")
    if ck["checkpoint_sha256"] != desc["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
        "axes.spines.top":False, "axes.spines.right":False,
        "axes.titleweight":"bold", "axes.labelsize":10, "figure.dpi":120,
        "pdf.fonttype":42, "svg.fonttype":"none"})
    names=[]

    # Comparable aggregation units, same numerical zero origin.
    fig,axes=plt.subplots(1,2,figsize=(10.4,4),layout="constrained")
    keys=["zero_mse","scalar_climatology_mse","spatial_climatology_mse","model_mse"]
    labels=["Zero","Clim. escalar","Clim. espacial","C00"]
    for ax,ag,title in zip(axes,("patch","unique"),("Patches","Pixels únicos")):
        values=[desc["comparison"][ag][k] for k in keys]
        bars=ax.bar(labels,values,color=["#9ca3af"]*3+["#15806d"],width=.65)
        ax.bar_label(bars,labels=[f"{v:.6f}" for v in values],fontsize=8,padding=3)
        ax.set(title=title,ylabel="MSE (código/50)²",ylim=(0,max(values)*1.18))
        ax.tick_params(axis="x",rotation=18)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("C00 — comparação com referências de validação",fontsize=14)
    save(fig,out,"01_mse_baselines",names)

    rows=read_csv(rv/"classes_unique.csv")
    x=np.arange(len(rows)); labels=[r["code_dbz"].replace("no_echo","Sem eco") for r in rows]
    obs=np.array([num(r,"normalized_code") for r in rows]); pred=np.array([num(r,"mean_prediction") for r in rows])
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
    axes[0].bar(x-.18,obs,.36,label="Código observado / 50",color="#6b7280")
    axes[0].bar(x+.18,pred,.36,label="Previsão média",color=COLORS[0])
    axes[0].legend(fontsize=8);axes[0].set(xticks=x,xticklabels=labels,ylabel="Escala normalizada",title="Amplitude condicionada à classe")
    axes[1].bar(x,[num(r,"mse") for r in rows],color="#d17a16")
    axes[1].set(xticks=x,xticklabels=labels,ylabel="MSE (código/50)²",title="Erro condicionado à classe")
    for ax in axes:
        ax.tick_params(axis="x",rotation=25);ax.set_xlabel("Classe observada (dBZ ou sem eco)");ax.grid(axis="y",alpha=.2)
    fig.suptitle("C00 — diagnóstico por classe (pixels únicos)",fontsize=14)
    save(fig,out,"02_classes",names)

    hh=read_csv(rv/"prediction_histogram.csv")
    xx=np.array([(num(r,"start")+num(r,"end"))/2 for r in hh])
    fig,ax=plt.subplots(figsize=(8.8,4.7),layout="constrained")
    for col,label,color in (("with_echo","Com eco observado",COLORS[0]),("no_echo","Sem eco observado",COLORS[1])):
        counts=np.array([num(r,col) for r in hh]); freq=counts/counts.sum()
        ax.step(xx,np.where(freq>0,freq,np.nan),where="mid",label=label,color=color,lw=1.7)
    ax.axvline(.4,color="#a32436",ls="--",label="Limiar físico mínimo (0,4)")
    ax.set(xlim=(-.025,.43),yscale="log",xlabel="Saída contínua normalizada (código/50)",ylabel="Fração de pixels por classe e bin",title="Distribuição condicional dos escores — patches")
    ax.legend(fontsize=9);ax.grid(alpha=.2)
    save(fig,out,"03_histograma_condicional",names)

    summary={int(r["event_dbz"]):r for r in read_csv(rv/"score_summary.csv") if r["aggregation"]=="unique"}
    curves={e:[] for e in EVENTS}
    for r in read_csv(rv/"score_roc_pr_binned.csv"):
        if r["aggregation"]=="unique":
            curves[int(r["event_dbz"])].append(r)
    fig,ax=plt.subplots(figsize=(6.9,6),layout="constrained")
    for e,color in zip(EVENTS,COLORS):
        rr=curves[e]
        ax.plot([num(r,"false_positive_rate") for r in rr],[num(r,"pod_recall") for r in rr],color=color,
                label=f"≥ {e} dBZ · AUC {num(summary[e],'auroc_binned'):.3f}",lw=1.8)
    ax.plot([0,1],[0,1],color="#777",ls="--",label="Referência aleatória")
    ax.set(xlim=(0,1),ylim=(0,1.01),xlabel="Taxa de falsos positivos",ylabel="POD / recall",title="ROC — escores C00 (pixels únicos)")
    ax.legend(loc="lower right",fontsize=9);ax.grid(alpha=.2);ax.set_aspect("equal")
    save(fig,out,"04_roc",names)

    fig,axes=plt.subplots(2,2,figsize=(10,7.6),layout="constrained")
    for ax,e,color in zip(axes.flat,EVENTS,COLORS):
        rr=curves[e]; prev=num(summary[e],"prevalence"); ap=num(summary[e],"average_precision_binned")
        rec=np.array([num(r,"pod_recall") for r in rr])
        pre=np.array([num(r,"precision") for r in rr])
        valid=np.isfinite(pre)&(pre>0)
        ax.step(rec[valid],pre[valid],where="post",color=color,lw=1.6,label=f"AP = {ap:.4g}")
        ax.axhline(prev,ls="--",color="#555",label=f"Prevalência = {prev:.4g}")
        ax.set(xlim=(0,1),ylim=(prev/2,1),yscale="log",xlabel="Recall",ylabel="Precisão (log)",title=f"Evento ≥ {e} dBZ")
        ax.legend(fontsize=8);ax.grid(alpha=.18)
    fig.suptitle("Precision–Recall — pixels únicos; aproximação por bins",fontsize=14)
    save(fig,out,"05_precision_recall",names)

    sweep=read_csv(rv/"score_sweep_exact.csv")
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    best={}
    for ax,e,color in zip(axes.flat,EVENTS,COLORS):
        d=[r for r in sweep if r["aggregation"]=="unique" and int(r["event_dbz"])==e]
        b=max(d,key=lambda r:num(r,"csi")); best[str(e)]={k:num(b,k) for k in ("score_threshold","csi","pod_recall","precision","frequency_bias")}
        ax.plot([num(r,"score_threshold") for r in d],[num(r,"csi") for r in d],"o-",color=color,ms=3)
        ax.scatter(num(b,"score_threshold"),num(b,"csi"),s=46,color="#a32436",zorder=4)
        ax.set(xlabel="Limiar do escore contínuo",ylabel="CSI",title=f"≥ {e} dBZ | máx. {num(b,'csi'):.4g}")
        ax.grid(alpha=.2)
    fig.suptitle("Varredura exploratória na validação — não calibrada",fontsize=14)
    save(fig,out,"06_csi_limiares_exploratorios",names)

    # Identical physical-scale normalization for observation and prediction;
    # third panel deliberately zooms prediction; last shows signed residual.
    for kind, title in (("high_echo","Maior fração de eco"),("hard_case","Maior MSE único"),("no_echo","Caso sem eco")):
        with np.load(rv/"maps_data"/(kind+".npz"),allow_pickle=False) as z:
            y,p,m=z["target"],z["prediction"],z["mask"].astype(bool)
            t=dt.datetime.fromtimestamp(int(z["timestamp_utc"]),dt.timezone.utc)
        if y.shape!=(70,84) or p.shape!=y.shape or m.shape!=y.shape:
            raise ValueError("Unexpected map shape: "+kind)
        fig,axes=plt.subplots(2,2,figsize=(9.5,7.8),layout="constrained")
        cm=plt.get_cmap("viridis").copy(); cm.set_bad("#e5e7eb")
        div=plt.get_cmap("RdBu_r").copy();div.set_bad("#e5e7eb")
        # Zoomed score preserves negative values, using identical bounds across cases.
        specs=((y,"Radar observado",0,1,cm),(p,"Regressão — mesma escala",0,1,cm),
               (p,"Regressão — escala ampliada",-.02,.32,cm),(y-p,"Resíduo observado − previsão",-1,1,div))
        for ax,(v,lab,lo,hi,cmap) in zip(axes.flat,specs):
            im=ax.imshow(masked(v,m),origin="lower",vmin=lo,vmax=hi,cmap=cmap,interpolation="nearest")
            ax.set(title=lab,xlabel="Coluna da grade",ylabel="Linha da grade")
            fig.colorbar(im,ax=ax,shrink=.81,label="Código/50 ou diferença")
        fig.suptitle(f"{title} · {t:%Y-%m-%d %H:%M} UTC | pixels únicos",fontsize=14)
        save(fig,out,"07_mapa_"+kind,names)

    with np.load(root/"climatology/train_climatology.npz",allow_pickle=False) as z:
        mean, count=z["spatial_mean"],z["spatial_count"]
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.6),layout="constrained")
    for ax,val,title in zip(axes,(mean,count),("Média espacial (código/50)","Contagem de horários válidos")):
        p=ax.imshow(masked(val,count>0),origin="lower",cmap="viridis",interpolation="nearest")
        ax.set(title=title,xlabel="Coluna da grade",ylabel="Linha da grade")
        fig.colorbar(p,ax=ax,shrink=.83)
    fig.suptitle(f"Climatologia exclusiva de treino — {cl['training_hours_used']:,} horários".replace(",","."),fontsize=14)
    save(fig,out,"08_climatologia",names)

    report={"schema":"c00-rd04-science-figures-v1","scope":"validation_only",
            "test_splits_accessed":False,"checkpoint_sha256":desc["checkpoint_sha256"],
            "validation_hours":desc["validation_hours_used"],"validation_patches":desc["validation_patches_used"],
            "numpy_version":np.__version__,"matplotlib_version":matplotlib.__version__,
            "script_sha256":sha(Path(__file__)),"verified_source_sha256":hashes,
            "exploratory_max_csi_unique":best,
            "note":"Score cutoffs are validation-only, uncalibrated and not physical reflectivity thresholds.",
            "figures":{name:sha(out/name) for name in sorted(names)},"result":"PASS"}
    (out/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"PASS: {len(names)} figures in {out}")

if __name__ == "__main__":
    main()
