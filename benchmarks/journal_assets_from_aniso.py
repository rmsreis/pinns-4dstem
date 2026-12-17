"""Summary of the anisotropic GP baseline (gp_aniso.py) against GP-all and the selected PINN.

Usage (repository root):
    python benchmarks/journal_assets_from_aniso.py outputs/strain-study-2026-12-11
Writes <run>/journal/aniso-numbers.json and <run>/journal/tables/aniso.tex.
"""
import json, glob, os, sys
os.chdir(sys.argv[1])
from collections import defaultdict
import numpy as np
from scipy import stats
FR=[0.01,0.05,0.10,0.25,0.50,0.75]; CAND=[0.0,0.03,0.1,0.3,1.0,3.0]; COMP=["e_xx","e_yy","e_xy"]
rec={}
for p in sorted(glob.glob("*/records.jsonl")):
    for l in open(p):
        if l.strip():
            r=json.loads(l); rec.setdefault(r["key"],r)
def ci(v):
    v=np.asarray(v,float); n=len(v); return float(v.mean()), float(stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n))
out={}; rows=[]
for tag,ref,seeds,unit,label in [("experimental","vs_measured_unacquired",[0,1,2],1e-2,"Experimental"),("walls-noise0.03","vs_truth_unacquired",[0],1e-3,"Domain walls")]:
    net=defaultdict(dict); base=defaultdict(dict)
    for r in rec.values():
        if r["tag"]!=tag: continue
        if r["method"] in ("GP-all","GP-aniso"): base[(r["fraction"],r["mask_seed"])][r["method"]]=r
        elif "weight" in r and "best_val" in r and "train_seed" in r: net[(r["fraction"],r["mask_seed"],r["train_seed"])][r["weight"]]=r
    out[tag]={}
    for f in FR:
        sel=[]; ga=[]; gn=[]; kern=[]
        for ms in range(5):
            m=[]
            for ts in seeds:
                c=net[(f,ms,ts)]; assert all(w in c for w in CAND)
                m.append(c[min(CAND,key=lambda w:c[w]["best_val"])][ref]["mae"])
            sel.append(np.mean(m,0)); ga.append(base[(f,ms)]["GP-all"][ref]["mae"]); gn.append(base[(f,ms)]["GP-aniso"][ref]["mae"])
            kern.append(base[(f,ms)]["GP-aniso"]["kernel"])
        sel,ga,gn=map(np.array,(sel,ga,gn))
        d={"mae_selected":[ci(sel[:,i]) for i in range(3)],"mae_gp_all":[ci(ga[:,i]) for i in range(3)],"mae_gp_aniso":[ci(gn[:,i]) for i in range(3)],
           "aniso_vs_all_pct":[ci(100*(ga[:,i]-gn[:,i])/ga[:,i]) for i in range(3)],
           "selected_vs_aniso_pct":[ci(100*(gn[:,i]-sel[:,i])/gn[:,i]) for i in range(3)],
           "selected_vs_all_pct":[ci(100*(ga[:,i]-sel[:,i])/ga[:,i]) for i in range(3)],
           "theta_deg":[[k[i]["theta_deg"] for k in kern] for i in range(3)],
           "ratio_long_short":[float(np.mean([max(k[i]["lengths_px"])/min(k[i]["lengths_px"]) for k in kern])) for i in range(3)]}
        out[tag][f"{f:g}"]=d
        pm=lambda t,s="": f"${s}{t[0]:.2f}\\pm{t[1]:.2f}$"
        pp=lambda t: f"${t[0]:+.1f}\\pm{t[1]:.1f}$"
        u=lambda t:(t[0]/unit,t[1]/unit)
        rows.append(f"{label if f==FR[0] else ''} & {100*f:g}\\% & {pm(u(d['mae_gp_all'][0]))} & {pm(u(d['mae_gp_aniso'][0]))} & {pm(u(d['mae_selected'][0]))} & {pp(d['aniso_vs_all_pct'][0])} & "+" & ".join(pp(d['selected_vs_aniso_pct'][i]) for i in range(3))+" \\\\")
        print(tag,f,"all %.4f aniso %.4f sel %.4f"%(d['mae_gp_all'][0][0]/unit,d['mae_gp_aniso'][0][0]/unit,d['mae_selected'][0][0]/unit),
              "aniso_vs_all",pp(d['aniso_vs_all_pct'][0]),"sel_vs_aniso",[pp(x) for x in d['selected_vs_aniso_pct']],"theta",d["theta_deg"][0],"ratio",np.round(d["ratio_long_short"],2))
    if tag=="experimental": rows.append("\\midrule")
json.dump(out,open("journal/aniso-numbers.json","w"),indent=1)
open("journal/tables/aniso.tex","w").write("\n".join(rows)+"\n")
