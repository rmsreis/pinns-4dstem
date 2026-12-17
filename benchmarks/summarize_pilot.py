"""Render saved pilot artifacts without retraining or altering measurements."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('run',type=Path)
args=parser.parse_args()
results=json.loads((args.run/'results.json').read_text())
config=json.loads((args.run/'config.json').read_text())
root=Path(config['data']); raw=np.stack([np.load(root/n) for n in ['strain_exx.npy','strain_eyy.npy','strain_exy.npy']],axis=-1)
fig,axes=plt.subplots(len(results)+1,3,figsize=(13,3.5*(len(results)+1)),squeeze=False)
labels=[r'$\varepsilon_{xx}$',r'$\varepsilon_{yy}$','Stored shear channel' ]
for c in range(3):
 vmin,vmax=np.quantile(raw[:,:,c],[.01,.99])
 for row in range(len(results)+1):
  ax=axes[row,c]
  if row==0:
   data=raw[:,:,c];title='Dense reference measurement'
  else:
   result=results[row-1]; tag=f'{result["fraction"]*100:g}pct'
   data=np.load(args.run/tag/'reconstruction.npz')['prediction'][:,:,c]
   score=result['unacquired_metrics']['r2'][c]
   title=f'{tag}; unacquired R²={score:.3f}'
  image=ax.imshow(data,origin='lower',vmin=vmin,vmax=vmax,cmap='RdBu_r')
  ax.set_title(labels[c]+'\n'+title,fontsize=10)
  ax.set_xlabel('x pixel');ax.set_ylabel('y pixel');fig.colorbar(image,ax=ax,shrink=.65)
fig.suptitle('Data-only pilot: one mask and seed per fraction; shear convention unconfirmed',fontsize=14)
fig.tight_layout();fig.savefig(args.run/'reconstructions.png',dpi=180);plt.close(fig)
lines=['# Initial Mac pilot — November 2, 2026','','Data-only SIREN; three directly fitted strain channels. This run does not use physical residuals or assume a shear convention. It is a pipeline pilot, not the final benchmark or a state-of-the-art claim.','','| Acquired fraction | Fitting / validation points | Unacquired R² xx / yy / shear | Seconds |','|---|---|---|---|']
for r in results:
 scores=' / '.join(f'{x:.3f}' for x in r['unacquired_metrics']['r2'])
 lines.append(f'| {100*r["fraction"]:g}% | {r["fitting"]} / {r["validation"]} | {scores} | {r["seconds"]:.1f} |')
lines += ['','Metrics use only unacquired pixels. Each retained set is split 90% for gradient fitting and 10% for validation; channel normalization uses fitting points only. The best validation checkpoint is restored. The dense measurement is a noisy reference, not noise-free ground truth.','','The model matches the general five-sine-layer/skip design, but predicts three channels instead of the earlier four-channel fit. Differences in masks, normalization, training budget and evaluation mean these numbers are not a controlled improvement over arXiv results.','','Artifacts: `config.json` and `source.py` freeze the run; per-fraction directories hold exact split indices, normalization statistics, reconstruction, best checkpoint, metrics and epoch history. No archived output or manuscript figure was overwritten.','','Physical-loss implementation passed 24 closed-form CPU float64 checks spanning constant, affine, compatible-quadratic and incompatible fields, both shear conventions, unequal output scales, and rectangular coordinate lengths. Experimental physics training remains pending confirmation of the source convention.','','Search result: data/ contains only four arrays. Project notebooks and output JSON/text/NPZ metadata did not establish the original exporter for the three 180×400 arrays. `_legacy/strain-py4dstem.ipynb` contains a separate py4DSTEM export example, but saves different output filenames and cannot yet be linked to these arrays.']
(args.run/'PILOT-REPORT.md').write_text('\n'.join(lines)+'\n')
print(args.run/'PILOT-REPORT.md')
