"""Summary and figures for the Bayesian variants trained by bayes_study.py.

Usage (repository root):
    python benchmarks/journal_assets_from_bayes.py outputs/strain-study-2026-12-11
Writes <run>/journal/bayes-numbers.json, tables/bayes.tex, figures/uq_{exx,eyy,exy}.png.
"""
from pathlib import Path
import json, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1]); out = run / "journal"
root = Path(__file__).resolve().parents[1]
R = [json.loads(l) for l in (run / "bayes/records.jsonl").read_text().splitlines() if l.strip()]
F = 0.10


def ci(v):
    v = np.asarray(v, float); n = len(v)
    return {"mean": float(v.mean()), "hw": float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)), "n": n}


S = {"fraction": F, "methods": {}}
for name in ("MCD", "MFVI"):
    rs = sorted([r for r in R if r["method"] == name and r["fraction"] == F], key=lambda r: r["mask_seed"])
    e = {"weights": [r["weight"] for r in rs], "seconds": ci([r["seconds"] for r in rs])}
    for c, comp in enumerate(("e_xx", "e_yy", "e_xy")):
        e[f"r2_{comp}"] = ci([r["vs_measured_unacquired"]["r2"][c] for r in rs])
        e[f"mae_{comp}"] = ci([r["vs_measured_unacquired"]["mae"][c] for r in rs])
        e[f"spearman_{comp}"] = ci([r["spearman_std_abs_error"][c] for r in rs])
        e[f"coverage1_{comp}"] = ci([r["coverage_1sigma"][c] for r in rs])
        e[f"coverage2_{comp}"] = ci([r["coverage_2sigma"][c] for r in rs])
        e[f"rms_ratio_{comp}"] = ci([r["rms_error_over_rms_std"][c] for r in rs])
        for k, q in enumerate(("p05", "p50", "p95")):
            e[f"std_{q}_{comp}"] = ci([r["std_p05_p50_p95"][c][k] for r in rs])
        e[f"mae_reduction_pct_vs_deterministic_{comp}"] = ci(
            [100 * (r["deterministic_selected_mae"][c] - r["vs_measured_unacquired"]["mae"][c]) / r["deterministic_selected_mae"][c] for r in rs])
    e["deterministic_r2_e_xx"] = ci([r["deterministic_selected_r2"][0] for r in rs])
    e["R_equil"] = ci([r["R_equil"] for r in rs]); e["R_compat"] = ci([r["R_compat"] for r in rs])
    S["methods"][name] = e
(out / "bayes-numbers.json").write_text(json.dumps(S, indent=1))

pm = lambda e, k, sc=1.0, fmt=".2f": f"${e[k]['mean'] * sc:{fmt}}\\pm{e[k]['hw'] * sc:{fmt}}$"
rows = []
for name, label in (("MCD", "Monte Carlo dropout"), ("MFVI", "Variational inference")):
    e = S["methods"][name]
    for comp, sym in (("e_xx", r"$\varepsilon_{xx}$"), ("e_yy", r"$\varepsilon_{yy}$"), ("e_xy", r"$\varepsilon_{xy}$")):
        rows.append((label if comp == "e_xx" else "") + f" & {sym} & {pm(e, 'r2_' + comp, 1, '.3f')} & {pm(e, 'mae_' + comp, 100)} & "
                    f"{pm(e, 'std_p50_' + comp, 1000)} & {pm(e, 'spearman_' + comp)} & {pm(e, 'coverage1_' + comp, 100, '.0f')} & "
                    f"{pm(e, 'coverage2_' + comp, 100, '.0f')} \\\\")
    if name == "MCD": rows.append("\\midrule")
(out / "tables/bayes.tex").write_text("\n".join(rows) + "\n")

# figures (mask 0)
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "pdf.fonttype": 42, "ps.fonttype": 42})
ref = np.stack([np.load(root / f"data/strain_{k}.npy") for k in ("exx", "eyy", "exy")], -1)
H, W = ref.shape[:2]
z = {n: np.load(run / f"bayes/moments-{F:g}-{n}.npz") for n in ("MCD", "MFVI")}
mask = np.zeros(H * W, bool); mask[z["MCD"]["acquired"]] = True; mask = mask.reshape(H, W)
sym = [r"$\varepsilon_{xx}$", r"$\varepsilon_{yy}$", r"$\varepsilon_{xy}$"]


def cbar(fig, im, ax, label):
    c = fig.colorbar(im, ax=ax, location="bottom", pad=0.035, shrink=0.88, fraction=0.055)
    c.set_label(label); c.ax.tick_params(labelsize=13)
    c.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


for c, short in enumerate(("exx", "eyy", "exy")):
    mc_m, mc_s = z["MCD"]["mean"][..., c], z["MCD"]["std"][..., c]
    mf_m, mf_s = z["MFVI"]["mean"][..., c], z["MFVI"]["std"][..., c]
    lo, hi = np.percentile(np.concatenate([ref[..., c].ravel(), mc_m.ravel(), mf_m.ravel()]), [2, 98])
    smax = np.percentile(np.concatenate([mc_s.ravel(), mf_s.ravel()]), 98)
    panels = [(ref[..., c], "Reference", False), (mc_m, "Monte Carlo dropout mean", False),
              (mc_s, "Monte Carlo dropout std", True), (ref[..., c], "Retained positions (10%)", False),
              (mf_m, "Variational-inference mean", False), (mf_s, "Variational-inference std", True)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
    for i, (ax, (values, title, is_std)) in enumerate(zip(axes.flat, panels)):
        im = ax.imshow(values, origin="lower", cmap="YlOrRd" if is_std else "RdBu",
                       vmin=0 if is_std else lo, vmax=smax if is_std else hi, alpha=0.55 if i == 3 else 1.0)
        cbar(fig, im, ax, "Standard deviation (strain)" if is_std else sym[c])
        if i == 3:                       # keep the colorbar slot so the panel aligns with e and f
            rgba = np.zeros((H, W, 4)); rgba[mask] = [0.05, 0.05, 0.05, 0.85]
            ax.imshow(rgba, origin="lower", interpolation="nearest"); fig.axes[-1].set_visible(False)
        ax.set_title(f"{'abcdef'[i]}. {title}"); ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(out / f"figures/uq_{short}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
for name, e in S["methods"].items():
    g = lambda k: f"{e[k]['mean']:.4g}±{e[k]['hw']:.2g}"
    print(name, "weights", e["weights"], "| r2", g("r2_e_xx"), g("r2_e_yy"), g("r2_e_xy"), "| det r2", g("deterministic_r2_e_xx"))
    print("  mae", g("mae_e_xx"), "| vs det %", g("mae_reduction_pct_vs_deterministic_e_xx"), g("mae_reduction_pct_vs_deterministic_e_yy"), g("mae_reduction_pct_vs_deterministic_e_xy"))
    print("  rho", g("spearman_e_xx"), g("spearman_e_yy"), g("spearman_e_xy"), "| cov1", g("coverage1_e_xx"), "cov2", g("coverage2_e_xx"), "| rms ratio", g("rms_ratio_e_xx"))
    print("  std p05/p50/p95", g("std_p05_e_xx"), g("std_p50_e_xx"), g("std_p95_e_xx"), "| Req", g("R_equil"), "Rco", g("R_compat"), "| s", g("seconds"))
