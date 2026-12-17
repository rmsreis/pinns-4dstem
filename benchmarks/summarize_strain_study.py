"""Summarize strain_study.py records: mean and 95% interval across acquisition
masks (training seeds are averaged within each mask first), paired differences
between methods on the same masks, and validation-selected physics weights.

Usage (repository root):
    python benchmarks/summarize_strain_study.py outputs/strain-study-2026-12-11
"""
from pathlib import Path
import json, sys
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
records = [json.loads(l) for p in sorted(run.glob("*/records.jsonl")) for l in p.read_text().splitlines() if l.strip()]
FR = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75]
COMP = ["e_xx", "e_yy", "e_xy"]


def label(r):
    return r["method"] if r["method"] in ("CS", "GP") else f"w{r['weight']:g}"


def ci(values):
    v = np.asarray(values, float); n = len(v)
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return {"mean": float(v.mean()), "half_width_95": float(half), "n_masks": n}


def get(r, ref, metric, c):
    if metric in ("R_equil", "R_compat"):
        return r[metric]
    return r[ref][metric][c]


# per (tag, method, fraction, mask): average over training seeds
cell = defaultdict(list)
for r in records:
    cell[(r["tag"], label(r), r["fraction"], r["mask_seed"])].append(r)


def per_mask(tag, method, fraction, ref, metric, c=0, seeds=None):
    out = {}
    for (t, m, f, ms), rs in cell.items():
        if (t, m, f) == (tag, method, fraction):
            rs = [r for r in rs if seeds is None or r.get("train_seed") in seeds]
            if rs:
                out[ms] = float(np.mean([get(r, ref, metric, c) for r in rs]))
    return out


summary = {"n_records": len(records), "tags": {}}
for tag in sorted({r["tag"] for r in records}):
    ref = "vs_truth_unacquired" if tag.startswith("synthetic") else "vs_measured_unacquired"
    methods = sorted({m for (t, m, _, _) in cell if t == tag})
    T = {"reference": ref, "methods": methods, "by_fraction": {}}
    for f in FR:
        row = {}
        for m in methods:
            entry = {}
            for metric in ("r2", "mae", "rmse"):
                for ci_, c in enumerate(COMP):
                    pm = per_mask(tag, m, f, ref, metric, ci_)
                    if pm: entry[f"{metric}_{c}"] = ci(list(pm.values()))
            for metric in ("R_equil", "R_compat"):
                pm = per_mask(tag, m, f, ref, metric)
                if pm: entry[metric] = ci(list(pm.values()))
            pmf = per_mask(tag, m, f, "vs_measured_full", "r2", 0)
            if pmf: entry["r2_full_vs_measured_e_xx"] = ci(list(pmf.values()))
            if entry: row[m] = entry
        # paired MAE differences of the PINN (w1) against each alternative, per component
        paired = {}
        for other in ("w0", "CS", "GP"):
            for ci_, c in enumerate(COMP):
                a = per_mask(tag, "w1", f, ref, "mae", ci_); b = per_mask(tag, other, f, ref, "mae", ci_)
                common = sorted(set(a) & set(b))
                if len(common) > 1:
                    pct = [100 * (b[k] - a[k]) / b[k] for k in common]      # >0: PINN has lower MAE
                    paired[f"mae_reduction_pct_vs_{other}_{c}"] = ci(pct)
        # validation-selected physics weight (training seed 0, same masks)
        weights = sorted(float(m[1:]) for m in methods if m.startswith("w"))
        sel = {}
        if len(weights) > 2:
            chosen, mae_sel, mae_w0, mae_w1 = [], [], [], []
            for ms in range(5):
                cand = {}
                for w in weights:
                    rs = [r for r in cell.get((tag, f"w{w:g}", f, ms), []) if r.get("train_seed") == 0]
                    if rs: cand[w] = rs[0]
                if len(cand) == len(weights):
                    best = min(cand, key=lambda w: cand[w]["best_val"])
                    chosen.append(best); mae_sel.append(cand[best][ref]["mae"][0])
                    mae_w0.append(cand[0.0][ref]["mae"][0]); mae_w1.append(cand[1.0][ref]["mae"][0])
            if len(chosen) > 1:
                sel = {"candidate_weights": weights, "chosen_per_mask": chosen,
                       "mae_e_xx_selected": ci(mae_sel), "mae_e_xx_data_only": ci(mae_w0), "mae_e_xx_w1": ci(mae_w1),
                       "mae_reduction_pct_selected_vs_data_only": ci([100 * (b - a) / b for a, b in zip(mae_sel, mae_w0)]),
                       "mae_reduction_pct_selected_vs_w1": ci([100 * (b - a) / b for a, b in zip(mae_sel, mae_w1)]),
                       "mae_e_xx_by_weight": {f"{w:g}": ci(list(per_mask(tag, f"w{w:g}", f, ref, "mae", 0, seeds=[0]).values()))
                                              for w in weights}}
        T["by_fraction"][f"{f:g}"] = {"methods": row, "paired": paired, "weight_selection": sel}
    summary["tags"][tag] = T
(run / "summary.json").write_text(json.dumps(summary, indent=1))

# ------------------------------------------------------------- text report ---
names = {"w0": "data-only", "w1": "PINN", "CS": "CS", "GP": "GP"}
lines = []
for tag, T in summary["tags"].items():
    lines += [f"\n## {tag}  (scores at unacquired pixels against {'the noise-free truth' if 'truth' in T['reference'] else 'the measured map'})", ""]
    lines += ["| f | method | R2 exx | MAE exx | MAE eyy | MAE exy | R_equil | R_compat |", "|---|---|---|---|---|---|---|---|"]
    for f, B in T["by_fraction"].items():
        for m in ("CS", "GP", "w0", "w1"):
            e = B["methods"].get(m)
            if not e: continue
            g = lambda k, fmt: f"{e[k]['mean']:{fmt}} ± {e[k]['half_width_95']:{fmt}}"
            lines.append(f"| {float(f)*100:g}% | {names[m]} | {g('r2_e_xx','.3f')} | {g('mae_e_xx','.5f')} | {g('mae_e_yy','.5f')} | {g('mae_e_xy','.5f')} | {g('R_equil','.1f')} | {g('R_compat','.2f')} |")
    lines += ["", "MAE reduction of the PINN (w=1), percent, paired by mask (positive: PINN better):", "",
              "| f | vs data-only exx | eyy | exy | vs CS exx | vs GP exx |", "|---|---|---|---|---|---|"]
    for f, B in T["by_fraction"].items():
        p = B["paired"]; g = lambda k: f"{p[k]['mean']:+.1f} ± {p[k]['half_width_95']:.1f}" if k in p else "–"
        lines.append(f"| {float(f)*100:g}% | {g('mae_reduction_pct_vs_w0_e_xx')} | {g('mae_reduction_pct_vs_w0_e_yy')} | {g('mae_reduction_pct_vs_w0_e_xy')} | {g('mae_reduction_pct_vs_CS_e_xx')} | {g('mae_reduction_pct_vs_GP_e_xx')} |")
    if any(B["weight_selection"] for B in T["by_fraction"].values()):
        lines += ["", "Physics weight chosen by validation loss on held-out acquired points (training seed 0):", "",
                  "| f | chosen weights (5 masks) | MAE exx by weight | selected vs data-only (%) | selected vs w=1 (%) |", "|---|---|---|---|---|"]
        for f, B in T["by_fraction"].items():
            s = B["weight_selection"]
            if not s: continue
            byw = "; ".join(f"{w}: {v['mean']:.5f}" for w, v in s["mae_e_xx_by_weight"].items())
            a, b = s["mae_reduction_pct_selected_vs_data_only"], s["mae_reduction_pct_selected_vs_w1"]
            lines.append(f"| {float(f)*100:g}% | {s['chosen_per_mask']} | {byw} | {a['mean']:+.1f} ± {a['half_width_95']:.1f} | {b['mean']:+.1f} ± {b['half_width_95']:.1f} |")
(run / "SUMMARY.md").write_text("# Strain study summary\n\nMean ± 95% interval half-width across 5 acquisition masks (t distribution); training seeds averaged within mask.\n" + "\n".join(lines) + "\n")
print("\n".join(lines))

# ------------------------------------------------------------------ figure ---
tags = [t for t in ("experimental", "synthetic-noise0.03", "synthetic-noise0.3") if t in summary["tags"]]
titles = {"experimental": "Experimental map", "synthetic-noise0.03": "Synthetic field, 3% noise",
          "synthetic-noise0.3": "Synthetic field, 30% noise"}
style = {"CS": ("tab:gray", "v"), "GP": ("tab:purple", "s"), "w0": ("tab:orange", "o"), "w1": ("tab:blue", "D")}
plt.rcParams.update({"font.size": 13})
fig, axes = plt.subplots(1, len(tags), figsize=(5.6 * len(tags), 4.6), layout="constrained")
for k, (ax, tag) in enumerate(zip(np.atleast_1d(axes), tags)):
    B = summary["tags"][tag]["by_fraction"]
    for m in ("CS", "GP", "w0", "w1"):
        xs = [float(f) * 100 for f in B if m in B[f]["methods"]]
        if not xs: continue
        mu = np.array([B[f]["methods"][m]["mae_e_xx"]["mean"] for f in B if m in B[f]["methods"]])
        hw = np.array([B[f]["methods"][m]["mae_e_xx"]["half_width_95"] for f in B if m in B[f]["methods"]])
        ax.errorbar(xs, mu, yerr=hw, color=style[m][0], marker=style[m][1], lw=1.8, ms=6, capsize=3, label=names[m])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
    ax.set_xlabel("Sampling (%)"); ax.set_ylabel(r"MAE($\varepsilon_{xx}$) at unacquired pixels")
    ax.set_title(f"{'abc'[k]}. {titles[tag]}")
    if k == 0: ax.legend(fontsize=11)
fig.savefig(run / "mae_vs_sampling.png", dpi=300, bbox_inches="tight")
