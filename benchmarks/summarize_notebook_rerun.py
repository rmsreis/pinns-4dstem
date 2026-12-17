"""Verify and summarize the isolated full-notebook shear/angle rerun."""
from pathlib import Path
import csv
import hashlib
import json
import math
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
run=root/'outputs/tensor-shear-rerun-2026-11-02'
status=json.loads((run/'execution-status.json').read_text())
assert status['complete']
nb_path=run/'notebook-executed.ipynb'
nb=json.loads(nb_path.read_text())
code=[c for c in nb['cells'] if c['cell_type']=='code']
assert all(c['execution_count'] is not None for c in code)
assert not any(o.get('output_type')=='error' for c in code for o in c.get('outputs',[]))
rows=list(csv.DictReader((run/'results/results_summary.csv').open()))
assert len(rows)==6
for filename in ['results_summary.csv','detailed_metrics.csv','physics_diagnostics.csv','ablation_summary.csv','baselines_summary.csv','sa_pinn_ablation_summary.csv','sa_pinn_growing_ablation_summary.csv']:
    assert (run/'results'/filename).is_file(),filename
image_files=list((run/'results').glob('*.png'))+list((run/'publication-figures').glob('*.png'))
for p in image_files:
    with Image.open(p) as im:im.verify()
metadata=json.loads((run/'run-metadata.json').read_text())
for name,want in metadata['data_sha256'].items():
    p=Path(name)
    if not p.is_absolute():p=root/p
    assert hashlib.sha256(p.read_bytes()).hexdigest()==want
checkpoints=list((run/'checkpoints').glob('*.pt'))
assert len(checkpoints)==8
rar=[]
for p in sorted((run/'checkpoints').glob('history-*.json')):
    history=json.loads(p.read_text());best=float('inf');best_epoch=None
    for epoch,val in zip(history['epoch'],history['val_loss']):
        if best-val > metadata['config']['min_delta']:
            best=val;best_epoch=epoch
    cfg=metadata['config'];events=lambda stop:len([e for e in history['epoch'] if e<=stop and e>=cfg['rar_trigger_epoch'] and e%cfg['rar_interval']==0])
    rar.append({'fraction':float(p.stem.split('-')[1]),'best_epoch':best_epoch,
                'refinement_events_before_best':events(best_epoch),'total_refinement_events':events(history['epoch'][-1])})
(run/'refinement-checkpoint-audit.json').write_text(json.dumps(rar,indent=2)+'\n')
lines=['# Tensor-shear and orientation rerun — November 2, 2026','','The entire corrected notebook completed on Apple MPS. The pre-fix notebook, its saved outputs, and the old manuscript assets were preserved.','','Corrections: sigma_xy = 2 G epsilon_xy; shear coefficient 1−nu in standard, adaptive-selection and self-adaptive residuals; principal orientation = 0.5 atan2(2 epsilon_xy, epsilon_xx−epsilon_yy). Tensor shear is the notebook-intended convention; the original export metadata remains unverified.','','| Acquired fraction | Full-grid R², epsilon_xx | Full-grid RMSE, epsilon_xx | Epochs |','|---|---|---|---|']
for row in rows:
    lines.append(f'| {row["Sampling %"]} | {row["R² (e_xx)"]} | {row["RMSE (e_xx)"]} | {row["Epochs"]} |')
baselines=list(csv.DictReader((run/'results/baselines_summary.csv').open()))
ten={r['method']:r for r in baselines if r['Sampling %']=='10%'}
if 'PINN' in ten:
    mae=float(ten['PINN']['MAE (e_xx)'])
    lines += ['','At 10% sampling, full-grid epsilon_xx MAE comparisons:']
    for method in ['CS','GP','SIREN-only']:
        if method in ten:
            base=float(ten[method]['MAE (e_xx)']);gain=100*(base-mae)/base
            lines.append(f'- Versus {method}: {gain:.2f}% MAE reduction (negative means the PINN has higher MAE).')
lines += ['','## Validation and limits','',f'All {len(code)} code cells executed without an error output. All {len(image_files)} generated PNGs passed file decoding; eight model checkpoints, exact acquired masks, histories, run configuration, normalization statistics, environment versions and input hashes were saved. Input hashes match the post-run data. This is an integrity check, not a fresh statistical validation.','','The actual notebook stress, collocation residuals, self-adaptive residuals and angle formula were checked against closed-form values before execution. Refinement activation is recorded separately for the training path and for the restored best checkpoint in `refinement-checkpoint-audit.json`.','','This run isolates the requested fixes. It retains dense-reference normalization, unit-square physics derivatives, the original four-output architecture, one seed/mask per fraction, full-grid evaluation, original baseline budgets and the original Bayesian protocol. It is not the fully corrected repeated-mask benchmark described in `submission-mam/RERUN-PLAN.md`, and does not establish state-of-the-art performance. Principal orientation is still fitted as a fourth output; values across its angular branch cut need circular treatment in a redesigned evaluation.','','Changing the shear coefficient also changes the mechanical scoring operator, so old and new mechanical residual magnitudes are not directly comparable. Manuscript tables, figures and discussion must be updated together before using these results for publication. This run did not update either manuscript or overwrite paper/Fig/.','','Artifacts: `notebook-executed.ipynb`, `notebook-before-fix.ipynb`, `results/`, `publication-figures/`, `checkpoints/`, `run-metadata.json`, `execution.log`, and `artifact-sha256.json`.']
(run/'RERUN-REPORT.md').write_text('\n'.join(lines)+'\n')
# Replace stale final conclusions with an execution-specific summary in both copies.
summary='## Corrected rerun summary — November 2, 2026\n\nTensor-shear stress and principal-orientation corrections were applied and every code cell was rerun. See `outputs/tensor-shear-rerun-2026-11-02/RERUN-REPORT.md` for all results and limitations.\n\n'+ '\n'.join(lines[6:6+8])+'\n\nThese are single-run full-grid scores. Dense-reference normalization and unit-square physics coordinates remain unchanged; this is not a state-of-the-art benchmark. Historical conclusions were preserved in notebook-before-fix.ipynb. Manuscripts and historical figures have not been refreshed from this run.\n'
for p in [nb_path,root/'pinns-strain-sota-adaptive-2.ipynb']:
    current=json.loads(p.read_text())
    if current['cells'][-1]['cell_type']=='markdown':current['cells'][-1]['source']=summary.splitlines(keepends=True)
    p.write_text(json.dumps(current,indent=1)+'\n')
manifest={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob('*') if p.is_file() and 'matplotlib-cache' not in p.parts and p.name!='artifact-sha256.json'}
(run/'artifact-sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
(run/'verification.json').write_text(json.dumps({'executed_code_cells':len(code),'png_files_verified':len(image_files),'model_checkpoints':len(checkpoints),'input_hashes_unchanged':True},indent=2)+'\n')
print('\n'.join(lines[:25]))
