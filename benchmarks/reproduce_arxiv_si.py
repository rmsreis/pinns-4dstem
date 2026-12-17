"""Reproduce the archived arXiv protocol in isolation to regenerate strain SI."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
run=root/'outputs/arxiv-si-reproduction-2026-11-02'
run.mkdir(exist_ok=False)
revision='cf01ff3b43fecfdd3e8f767cd3e008a6bcfad2ce'
raw=subprocess.check_output(['git','show',revision+':pinns-strain-sota-adaptive-2.ipynb'],cwd=root)
(run/'historical-notebook.ipynb').write_bytes(raw)
nb=nbformat.reads(raw.decode(),as_version=4)
for c in nb.cells:
    if c.cell_type!='code':continue
    c.outputs=[];c.execution_count=None
    c.source=c.source.replace('"out_dir": "outputs/sota_adaptive-2"','"out_dir": "outputs/arxiv-si-reproduction-2026-11-02/results"')
    c.source=c.source.replace("paper_dir = Path('paper/Fig')","paper_dir = out_dir.parent / 'publication-figures'")
    if 'import matplotlib.pyplot as plt' in c.source:
        c.source=c.source.replace('import matplotlib.pyplot as plt','import matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt\nplt.show = lambda *args, **kwargs: plt.close("all")')
# Reuse the preserved pre-correction exporter for the two other components.
pre=json.loads((root/'outputs/tensor-shear-rerun-2026-11-02/notebook-before-fix.ipynb').read_text())
export=next(''.join(c['source']) for c in pre['cells'] if 'SUPPLEMENTARY FIGURE EXPORT' in ''.join(c.get('source',[])))
nb.cells.insert(-1,nbformat.v4.new_code_cell(export.replace('Ground Truth','Reference')))
nb.cells.insert(-1,nbformat.v4.new_code_cell('''# Archive arrays and metadata for traceable SI generation.
import json, hashlib, platform
archive = out_dir.parent / 'arrays'
archive.mkdir(exist_ok=True)
for fraction, predictions in all_predictions.items():
    np.savez_compressed(archive / f'predictions-{fraction:.2f}.npz',
        **{name: np.asarray(value) for name,value in predictions.items()},
        acquired_mask=sparse_masks[fraction].detach().cpu().numpy().reshape(H,W))
    torch.save({"state_dict": {k:v.detach().cpu() for k,v in trained_models[fraction].state_dict().items()},
                "config":config,"scalers":scalers},archive / f'model-{fraction:.2f}.pt')
np.savez_compressed(archive/'bayesian-moments.npz',
    mcd_mean_scaled=mcd_mean_s.detach().cpu().numpy(),mcd_std_scaled=mcd_std_s.detach().cpu().numpy(),
    mfvi_mean_scaled=mfvi_mean_s.detach().cpu().numpy(),mfvi_std_scaled=mfvi_std_s.detach().cpu().numpy())
for name,model in [("mcd",mcd_model),("mfvi",mfvi_model)]:
    torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                "config":config,"scalers":scalers},archive/f'{name}.pt')
meta={"protocol_revision":"cf01ff3b43fecfdd3e8f767cd3e008a6bcfad2ce","config":config,
      "scalers":scalers,"seed":SEED,"torch":torch.__version__,"numpy":np.__version__,
      "python":platform.python_version(),"device":str(device),
      "purpose":"historical arXiv protocol reproduction for SI; retains original scientific assumptions",
      "input_sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (exx_path,exy_path,eyy_path)}}
(out_dir.parent/'run-metadata.json').write_text(json.dumps(meta,indent=2))
(out_dir.parent/'all-metrics.json').write_text(json.dumps(all_metrics,indent=2,default=lambda x:x.item()))
print('Archived prediction arrays, Bayesian moments, models and protocol metadata.')
'''))
nb.cells.insert(0,nbformat.v4.new_markdown_cell('Historical arXiv protocol reproduction for supplementary figures. This intentionally retains the pre-correction model and assumptions. Outputs are isolated and do not replace the corrected notebook.'))
nbformat.write(nb,run/'execution-input.ipynb')
cache=run/'matplotlib-cache';cache.mkdir()
os.environ['MPLCONFIGDIR']=str(cache);os.environ['MPLBACKEND']='Agg';os.environ['PYTHONUNBUFFERED']='1'
start=time.time();output=run/'notebook-executed.ipynb'
def note(message):
    line=f'{time.time()-start:.1f}s {message}';print(line,flush=True)
    with (run/'execution.log').open('a') as f:f.write(line+'\n')
def beginning(cell,cell_index,**kwargs):
    if cell.cell_type=='code':note(f'START cell {cell_index}: '+cell.source.splitlines()[1][:100])
def finished(cell,cell_index,**kwargs):
    nbformat.write(nb,output)
    if cell.cell_type=='code':
        note(f'DONE cell {cell_index}')
        text=''.join(o.get('text','') for o in cell.get('outputs',[]) if o.output_type=='stream')
        lines=[l for l in text.splitlines() if l.strip() and 'it/s]' not in l and 's/it]' not in l]
        for line in lines[-4:]:note('  '+line[:220])
try:
    NotebookClient(nb,timeout=2400,kernel_name='pinns',resources={'metadata':{'path':str(root)}},
                   allow_errors=False,on_cell_start=beginning,on_cell_executed=finished).execute()
except BaseException as e:
    nbformat.write(nb,output);note(f'FAILED {type(e).__name__}: {str(e)[:500]}');raise
nbformat.write(nb,output)
(run/'execution-status.json').write_text(json.dumps({'complete':True,'seconds':time.time()-start,'revision':revision},indent=2)+'\n')
note('COMPLETE; original and corrected notebooks unchanged.')
