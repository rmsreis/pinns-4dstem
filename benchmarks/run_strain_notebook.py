"""Execute the corrected notebook with the pinns kernel; checkpoint each cell."""
import hashlib
import json
import os
from pathlib import Path
import time
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
source=root/'pinns-strain-sota-adaptive-2.ipynb'
run=root/'outputs/tensor-shear-rerun-2026-11-02'
run.mkdir(exist_ok=True)
executed=run/'notebook-executed.ipynb'
log=run/'execution.log'
start_hash=hashlib.sha256(source.read_bytes()).hexdigest()
nb=nbformat.read(source,as_version=4)
# Closing shown figures avoids accumulating figure objects in a headless rerun.
for cell in nb.cells:
    if cell.cell_type=='code' and 'import matplotlib.pyplot as plt' in cell.source:
        cell.source=cell.source.replace('import matplotlib.pyplot as plt',
            'import matplotlib\nmatplotlib.use("Agg")\nimport matplotlib.pyplot as plt\n'
            'plt.show = lambda *args, **kwargs: plt.close("all")  # headless display only')
        break
cache=run/'matplotlib-cache';cache.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(cache)
os.environ['MPLBACKEND']='Agg'
os.environ['PYTHONUNBUFFERED']='1'
started=time.time()
def note(message):
    line=f'{time.time()-started:.1f}s {message}'
    print(line,flush=True)
    with log.open('a') as handle:handle.write(line+'\n')
def save():
    nbformat.write(nb,executed)
def beginning(cell,cell_index,**kwargs):
    if cell.cell_type=='code':note(f'START cell {cell_index}: '+cell.source.splitlines()[1][:100])
def finished(cell,cell_index,**kwargs):
    save()
    if cell.cell_type=='code':
        note(f'DONE cell {cell_index}')
        text=''.join(o.get('text','') for o in cell.get('outputs',[]) if o.output_type=='stream')
        # Print bounded, readable scientific summaries without tqdm progress bars.
        lines=[l for l in text.splitlines() if l.strip() and '\r' not in l and not ('it/s]' in l or 's/it]' in l or '|          |' in l)]
        for line in lines[-5:]:note('  '+line[:220])
client=NotebookClient(nb,timeout=2400,kernel_name='pinns',
    resources={'metadata':{'path':str(root)}},allow_errors=False,
    on_cell_start=beginning,on_cell_executed=finished)
try:
    client.execute()
except BaseException as error:
    save();note(f'FAILED {type(error).__name__}: {str(error)[:700]}');raise
save()
if hashlib.sha256(source.read_bytes()).hexdigest()==start_hash:
    nbformat.write(nb,source)
    note('Updated original notebook with executed results; pre-fix backup preserved.')
else:
    note('Original changed during execution; retained executed copy without overwriting concurrent edits.')
(run/'execution-status.json').write_text(json.dumps({'complete':True,'seconds':time.time()-started,
    'executed_notebook':str(executed),'source_before_execution_sha256':start_hash},indent=2)+'\n')
note('COMPLETE')
