"""Install validated historical-protocol supplementary figures into paper/."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
run=root/'outputs/arxiv-si-reproduction-2026-11-02'
assert json.loads((run/'execution-status.json').read_text())['complete']
original=json.loads((run/'historical-notebook.ipynb').read_text())
output=''
for c in original['cells']:
    if c['cell_type']=='code' and 'all_metrics = ' in ''.join(c.get('source',[])):
        output=''.join(''.join(o.get('text',[])) for o in c.get('outputs',[]) if o.get('output_type')=='stream')
assert output
current=json.loads((run/'all-metrics.json').read_text())
comparisons=[]
for key,start,end in [('R2','Metrics Summary (R² Score):','Metrics Summary (RMSE):'),
                       ('RMSE','Metrics Summary (RMSE):',None)]:
    section=output.split(start,1)[1]
    if end:section=section.split(end,1)[0]
    for line in section.splitlines():
        match=re.match(r'\s*(\d+)%\s+([-+.\de]+)\s+([-+.\de]+)\s+([-+.\de]+)\s+([-+.\de]+)',line)
        if not match:continue
        fraction=str(int(match[1])/100)
        for comp,want in zip(['e_xx','e_yy','e_xy','theta'],map(float,match.groups()[1:])):
            metric=current[fraction][comp]
            actual=metric.get('R2',metric.get('R²')) if key=='R2' else metric['RMSE']
            assert abs(actual-want)<=1e-6,(fraction,comp,key,want,actual)
            comparisons.append({'fraction':float(fraction),'component':comp,'metric':key,
                                'historical_printed':want,'reproduced':actual,'absolute_difference':abs(actual-want)})
assert len(comparisons)==48
mapping=[('fig3_pred_eyy.png','si_s1_pred_eyy.png','S1','reconstruction','epsilon_yy'),
         ('fig3_pred_exy.png','si_s2_pred_exy.png','S2','reconstruction','epsilon_xy'),
         ('fig4_error_heatmaps_eyy.png','si_s3_error_eyy.png','S3','absolute error','epsilon_yy'),
         ('fig4_error_heatmaps_exy.png','si_s4_error_exy.png','S4','absolute error','epsilon_xy'),
         ('fig6_uq_eyy.png','si_s5_uq_eyy.png','S5','Bayesian uncertainty','epsilon_yy'),
         ('fig6_uq_exy.png','si_s6_uq_exy.png','S6','Bayesian uncertainty','epsilon_xy')]
manifest=[]
for src,dest,label,kind,comp in mapping:
    p=run/'si-figures'/src
    with Image.open(p) as im:im.verify()
    target=root/'paper/Fig'/dest
    shutil.copy2(p,target)
    manifest.append({'figure':label,'kind':kind,'component':comp,'source':str(p.relative_to(root)),
                     'destination':str(target.relative_to(root)),'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
# Independent numeric recomputation for the two supplementary components.
refs={name:np.load(root/'data'/file) for name,file in [('e_yy','strain_eyy.npy'),('e_xy','strain_exy.npy')]}
for fraction,metrics in current.items():
    arrays=np.load(run/'arrays'/f'predictions-{float(fraction):.2f}.npz')
    for comp,ref in refs.items():
        pred=arrays[comp]
        assert pred.shape==ref.shape and np.isfinite(pred).all()
        rmse=np.sqrt(np.mean((pred-ref)**2))
        np.testing.assert_allclose(rmse,metrics[comp]['RMSE'],rtol=1e-6,atol=1e-8)
metadata=json.loads((run/'run-metadata.json').read_text())
for name,want in metadata['input_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==want
manuscript=(root/'paper/main.tex').read_text();historical=(root/'submission-mam/arxiv-v1/main-to-arxiv.tex').read_text()
assert manuscript.split('\\section*{Supplementary Material}')[0]==historical.split('\\section*{Supplementary Material}')[0]
for p in (root/'submission-mam/arxiv-v1/Fig').iterdir():
    assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256((root/'paper/Fig'/p.name).read_bytes()).digest(),p.name
(run/'arxiv-metric-checks.json').write_text(json.dumps(comparisons,indent=2)+'\n')
(root/'paper/si-figure-manifest.json').write_text(json.dumps({'protocol_revision':metadata['protocol_revision'],'figures':manifest,'historical_metric_checks':len(comparisons),'tolerance_absolute':1e-6},indent=2)+'\n')
p=root/'paper/SI-PROVENANCE.md';s=p.read_text().split('\n## Completed numerical reconciliation')[0];s+='''\n## Completed numerical reconciliation\n\nThe reproduction matches all 24 historical component R² values and all 24 RMSE values to the six-decimal precision stored in the historical notebook (absolute tolerance 1e-6). In particular, the 5% supplementary reconstruction panels now report epsilon_yy R² = 0.828 and epsilon_xy R² = 0.776. RMSE was independently recomputed from saved prediction arrays for both added components.\n\nAll six SI assets were regenerated from this isolated historical-protocol reproduction, including the original Bayesian training and 150 stochastic forward passes. The six figures were copied to uniquely named si_s1...si_s6 files; the earlier six assets and the corrected-run figures remain separate. All seven main-text figure files still match the downloaded arXiv archive byte for byte.\n\n`si-figure-manifest.json` records exact source paths and hashes. `outputs/arxiv-si-reproduction-2026-11-02/arrays/` contains saved predictions, acquired masks, Bayesian moments and checkpoints. No manual relabeling of metric values or substitution from the corrected run was used.\n''';p.write_text(s)
print('Installed all six reconciled SI figures; 48 historical metric checks and independent RMSE checks passed.')
