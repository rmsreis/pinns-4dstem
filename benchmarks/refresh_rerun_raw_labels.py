"""Regenerate raw-data plots from notebook plotting code after label corrections."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
run=root/'outputs/tensor-shear-rerun-2026-11-02'
notebook=root/'pinns-strain-sota-adaptive-2.ipynb'
for p in [notebook,run/'notebook-executed.ipynb']:
    nb=json.loads(p.read_text())
    for c in nb['cells']:
        s=''.join(c.get('source',[]))
        if c['cell_type']=='code':
            s=s.replace('(rotation)','(principal orientation)').replace('Measurement Error','Strain Magnitude')
        c['source']=s.splitlines(keepends=True)
    p.write_text(json.dumps(nb,indent=1)+'\n')
nb=json.loads(notebook.read_text())
exx,eyy,exy=[np.load(root/'data'/n) for n in ['strain_exx.npy','strain_eyy.npy','strain_exy.npy']]
env={'np':np,'plt':plt,'Path':Path,'out_dir':run/'results','e_xx':exx,'e_yy':eyy,'e_xy':exy,
     'theta':.5*np.arctan2(2*exy,exx-eyy),'mask':np.isfinite(exx).astype(np.float32),
     'error':np.sqrt(exx**2+eyy**2+2*exy**2)}
plt.show=lambda *a,**k:plt.close('all')
for c in nb['cells']:
    s=''.join(c.get('source',[]))
    if s.startswith('# Visualize raw strain data'):
        exec(compile(s,'<raw-overview-plot>','exec'),env)
    if '# PAPER FIGURE EXPORT' in s:
        chunk=s.split('# ---- fig1b_sampling.png')[0]
        exec(compile(chunk,'<raw-publication-plot>','exec'),env)
(run/'label-refresh.json').write_text(json.dumps({'plots_regenerated':['results/00_raw_data_overview.png','publication-figures/fig1_raw_data.png'],
    'label_corrections':['rotation -> principal orientation','Measurement Error -> Strain Magnitude'],
    'training_and_metrics_changed':False},indent=2)+'\n')
