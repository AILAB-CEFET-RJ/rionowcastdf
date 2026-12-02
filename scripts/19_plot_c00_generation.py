#!/usr/bin/env python3
"""Render predeclared validation examples without altering training outputs.

Continuous predictions remain in code/50; no invented dBZ mapping or clipping
is applied to metrics. Display colors use fixed 0..1 limits for comparisons.
"""
import argparse
from pathlib import Path
import numpy as np


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation-dir',type=Path,required=True)
    a=p.parse_args(argv)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=a.generation_dir.expanduser().resolve()
    files=sorted((root/'examples').glob('*.npz'))
    if not files:raise FileNotFoundError(f'No saved examples under {root}/examples')
    out=root/'figures';out.mkdir(exist_ok=True)
    for file in files:
        with np.load(file,allow_pickle=False) as x:
            mask=x['mask'][0].astype(bool)
            target=x['target_code50'][0]
            fields=[('Observado (código/50)',target),('Regressão C00',x['regression_code50'][0]),
                    ('Difusão + regressão (membro 0)',x['member_00_code50'][0]),
                    ('Média do ensemble',x['ensemble_mean_code50'][0])]
            fig,axs=plt.subplots(1,4,figsize=(16,4),constrained_layout=True)
            for ax,(label,array) in zip(axs,fields):
                img=ax.imshow(np.where(mask,array,np.nan),vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
                ax.set_title(label,fontsize=10)
                ax.set_axis_off()
            fig.colorbar(img,ax=axs,shrink=0.8,label='Código de refletividade / 50 (escala visual)')
            fig.suptitle(f'C00 — validação UTC {file.stem}',fontsize=12)
            dest=out/(file.stem+'_comparison.png')
            fig.savefig(dest,dpi=160)
            plt.close(fig)
            print(dest)

if __name__=='__main__':main()
