"""Render SI from saved historical predictions and moments, with no retraining."""
from pathlib import Path
import json
import os
import numpy as np
root=Path(__file__).resolve().parents[1]
run=root/'outputs/arxiv-si-reproduction-2026-11-02'
os.environ['MPLCONFIGDIR']=str(run/'matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
assert json.loads((run/'execution-status.json').read_text())['complete']
meta=json.loads((run/'run-metadata.json').read_text());metrics=json.loads((run/'all-metrics.json').read_text())
fractions=meta['config']['sampling_fractions'];dest=run/'si-figures';dest.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':17,'axes.titlesize':18,'pdf.fonttype':42,'ps.fonttype':42})
bayes=np.load(run/'arrays/bayesian-moments.npz')

def colorbar(fig,im,ax,label):
    c=fig.colorbar(im,ax=ax,location='bottom',pad=.035,shrink=.88,fraction=.055)
    c.set_label(label);c.ax.tick_params(labelsize=15)

for component,suffix,ch in [('e_yy','eyy',1),('e_xy','exy',2)]:
    ref=np.load(root/'data'/f'strain_{suffix}.npy')
    tex=rf'$\varepsilon_{{{suffix[1:]}}}$'
    # suffix eyy -> yy, exy -> xy.
    data={f:np.load(run/'arrays'/f'predictions-{f:.2f}.npz') for f in fractions}
    predictions={f:data[f][component] for f in fractions}
    low,high=np.percentile(np.concatenate([predictions[f].ravel() for f in fractions]),[2,98])
    fig,axes=plt.subplots(2,3,figsize=(16,8.5),layout='constrained')
    for i,(ax,f) in enumerate(zip(axes.flat,fractions)):
        im=ax.imshow(predictions[f],origin='lower',cmap='RdBu',vmin=low,vmax=high)
        m=metrics[str(f)][component];r2=m.get('R2',m.get('R²'))
        count=int(data[f]['acquired_mask'].sum())
        ax.set_title(f'{chr(65+i)}. {f*100:g}% ({count:,} retained positions)\n'+rf'$R^2$={r2:.3f}; RMSE={m["RMSE"]:.3f}')
        ax.set_xticks([]);ax.set_yticks([]);colorbar(fig,im,ax,tex)
    fig.savefig(dest/f'fig3_pred_{suffix}.png',dpi=300,bbox_inches='tight');plt.close(fig)
    errors={f:np.abs(predictions[f]-ref) for f in fractions}
    maximum=np.percentile(np.concatenate([e.ravel() for e in errors.values()]),98)
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for i,(ax,f) in enumerate(zip(axes.flat,fractions)):
        im=ax.imshow(errors[f],origin='lower',cmap='hot',vmin=0,vmax=maximum)
        ax.set_title(f'{chr(65+i)}. {f*100:g}%; MAE={metrics[str(f)][component]["MAE"]:.3f}')
        ax.set_xticks([]);ax.set_yticks([]);colorbar(fig,im,ax,'Absolute error')
    fig.savefig(dest/f'fig4_error_heatmaps_{suffix}.png',dpi=300,bbox_inches='tight');plt.close(fig)
    scale=meta['scalers'][component]
    mc_mean=(bayes['mcd_mean_scaled'][:,ch]*scale['std']+scale['mean']).reshape(ref.shape)
    mf_mean=(bayes['mfvi_mean_scaled'][:,ch]*scale['std']+scale['mean']).reshape(ref.shape)
    mc_std=(bayes['mcd_std_scaled'][:,ch]*scale['std']).reshape(ref.shape)
    mf_std=(bayes['mfvi_std_scaled'][:,ch]*scale['std']).reshape(ref.shape)
    assert all(np.isfinite(x).all() for x in [mc_mean,mf_mean,mc_std,mf_std])
    assert (mc_std>=0).all() and (mf_std>=0).all()
    minimum,maximum=np.percentile(np.concatenate([ref.ravel(),mc_mean.ravel(),mf_mean.ravel()]),[2,98])
    std_max=np.percentile(np.concatenate([mc_std.ravel(),mf_std.ravel()]),98)
    fig,axes=plt.subplots(2,3,figsize=(15,7.5),layout='constrained')
    panels=[(ref,'A. Reference',False),(mc_mean,'B. Monte Carlo dropout mean',False),
            (mc_std,'C. Monte Carlo dropout std',True),(ref,'D. Retained positions (10%)',False),
            (mf_mean,'E. Variational-inference mean',False),(mf_std,'F. Variational-inference std',True)]
    for i,(ax,(values,title,is_std)) in enumerate(zip(axes.flat,panels)):
        im=ax.imshow(values,origin='lower',cmap='YlOrRd' if is_std else 'RdBu',
                     vmin=0 if is_std else minimum,vmax=std_max if is_std else maximum,
                     alpha=.55 if i==3 else 1.)
        if i==3:
            overlay=np.zeros((*ref.shape,4));overlay[data[.1]['acquired_mask']>.5]=[.05,.05,.05,.85]
            ax.imshow(overlay,origin='lower',interpolation='nearest')
        else:colorbar(fig,im,ax,'Standard deviation (strain)' if is_std else tex)
        ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(dest/f'fig6_uq_{suffix}.png',dpi=300,bbox_inches='tight');plt.close(fig)
    print('Rendered reconstruction, error and uncertainty for',component,flush=True)
(dest/'rendering.json').write_text(json.dumps({'source':'saved historical-protocol prediction arrays and Bayesian moments',
    'dpi':300,'layout':'six panels, lettered A-F, compact row spacing','stochastic_passes':150,
    'training_or_prediction_values_modified':False},indent=2)+'\n')
