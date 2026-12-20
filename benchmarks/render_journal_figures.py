"""Render the journal figures from the saved tensor-shear rerun, with lettered
panels. No training: inputs are the arrays written by
journal_assets_from_rerun.py and the rerun's own histories and summary table.

Usage (repository root, after journal_assets_from_rerun.py):
    /opt/anaconda3/envs/pinns/bin/python benchmarks/render_journal_figures.py
"""
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
run = root / "outputs/tensor-shear-rerun-2026-11-02"
assets = root / "outputs/journal-assets-2026-12-11"
dest = assets / "figures"; dest.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "pdf.fonttype": 42, "ps.fonttype": 42})

fracs = ["0.01", "0.05", "0.10", "0.25", "0.50", "0.75"]
pct = [float(f) * 100 for f in fracs]
J = json.loads((assets / "journal-numbers.json").read_text())
pred = {f: np.load(assets / f"arrays/predictions-{f}.npz") for f in fracs}
bayes = np.load(assets / "arrays/bayesian-moments.npz")
hist = {f: json.loads((run / f"checkpoints/history-{f}.json").read_text()) for f in fracs}
summary = list(csv.DictReader(open(run / "results/results_summary.csv")))
ref = {"e_xx": np.load(root / "data/strain_exx.npy"), "e_yy": np.load(root / "data/strain_eyy.npy"),
       "e_xy": np.load(root / "data/strain_exy.npy")}
sym = {"e_xx": r"$\varepsilon_{xx}$", "e_yy": r"$\varepsilon_{yy}$", "e_xy": r"$\varepsilon_{xy}$",
       "theta": r"$\theta$"}
short = {"e_xx": "exx", "e_yy": "eyy", "e_xy": "exy"}
letters = "abcdefgh"


def cbar(fig, im, ax, label):
    c = fig.colorbar(im, ax=ax, location="bottom", pad=0.035, shrink=0.88, fraction=0.055)
    c.set_label(label); c.ax.tick_params(labelsize=13)
    c.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])


def overlay(ax, mask):
    rgba = np.zeros((*mask.shape, 4)); rgba[mask] = [0.05, 0.05, 0.05, 0.85]
    ax.imshow(rgba, origin="lower", interpolation="nearest")


# ---- sampling masks and loss curves (one figure, panels a-h) ----
fig = plt.figure(figsize=(16, 12.5), layout="constrained")
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.25])
lo, hi = np.percentile(ref["e_xx"], [2, 98])
for i, f in enumerate(fracs):
    ax = fig.add_subplot(gs[i // 3, 2 * (i % 3):2 * (i % 3) + 2])
    ax.imshow(ref["e_xx"], origin="lower", cmap="RdBu", vmin=lo, vmax=hi, alpha=0.55)
    overlay(ax, pred[f]["acquired_mask"])
    ax.set_title(f"{letters[i]}. {pct[i]:g}% ({int(pred[f]['acquired_mask'].sum()):,} positions)"); bare(ax)
ax = fig.add_subplot(gs[2, 0:3])
for f, p in zip(fracs, pct):
    ax.semilogy(hist[f]["epoch"], hist[f]["loss_total"], lw=1.8, label=f"{p:g}%")
ax.set_xlabel("Epoch"); ax.set_ylabel("Total loss"); ax.grid(alpha=0.3)
ax.legend(ncol=2, fontsize=12); ax.set_title("g. Total loss")
ax = fig.add_subplot(gs[2, 3:6])
h = hist["0.50"]
ax.semilogy(h["epoch"], h["loss_data"], color="tab:green", lw=1.8, label="Data loss")
ax.semilogy(h["epoch"], h["loss_physics"], color="tab:red", lw=1.8, label="Physics loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.grid(alpha=0.3)
ax2 = ax.twinx(); ax2.plot(h["epoch"], h["lambda_phys"], "--", color="tab:blue", lw=1.5, label=r"$\lambda_{\mathrm{phys}}(t)$")
ax2.set_ylabel(r"$\lambda_{\mathrm{phys}}$", color="tab:blue"); ax2.tick_params(axis="y", colors="tab:blue")
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [l.get_label() for l in lines], fontsize=12, loc="center right")
ax.set_title("h. Loss terms at 50% sampling")
fig.savefig(dest / "sampling.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- reconstructions, errors, uncertainty per component ----
for comp in ("e_xx", "e_yy", "e_xy"):
    P = {f: pred[f][comp] for f in fracs}
    lo, hi = np.percentile(np.concatenate([P[f].ravel() for f in fracs]), [2, 98])
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    for i, (ax, f) in enumerate(zip(axes.flat, fracs)):
        im = ax.imshow(P[f], origin="lower", cmap="RdBu", vmin=lo, vmax=hi)
        m = J["deterministic"][f][comp]["full"]
        ax.set_title(f"{letters[i]}. {pct[i]:g}% ({J['deterministic'][f]['acquired']:,} positions)\n"
                     rf"$R^2$={m['R2']:.3f}; RMSE={m['RMSE']:.3f}")
        bare(ax); cbar(fig, im, ax, sym[comp])
    fig.savefig(dest / f"pred_{short[comp]}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    E = {f: np.abs(P[f] - ref[comp]) for f in fracs}
    top = np.percentile(np.concatenate([e.ravel() for e in E.values()]), 98)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for i, (ax, f) in enumerate(zip(axes.flat, fracs)):
        im = ax.imshow(E[f], origin="lower", cmap="hot", vmin=0, vmax=top)
        ax.set_title(f"{letters[i]}. {pct[i]:g}%; MAE={J['deterministic'][f][comp]['full']['MAE']:.3f}")
        bare(ax); cbar(fig, im, ax, "Absolute error")
    fig.savefig(dest / f"error_{short[comp]}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    mc_m, mc_s = bayes[f"mc_dropout_mean_{comp}"], bayes[f"mc_dropout_std_{comp}"]
    mf_m, mf_s = bayes[f"mfvi_mean_{comp}"], bayes[f"mfvi_std_{comp}"]
    lo, hi = np.percentile(np.concatenate([ref[comp].ravel(), mc_m.ravel(), mf_m.ravel()]), [2, 98])
    smax = np.percentile(np.concatenate([mc_s.ravel(), mf_s.ravel()]), 98)
    panels = [(ref[comp], "Reference", False), (mc_m, "Monte Carlo dropout mean", False),
              (mc_s, "Monte Carlo dropout std", True), (ref[comp], "Retained positions (10%)", False),
              (mf_m, "Variational-inference mean", False), (mf_s, "Variational-inference std", True)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
    for i, (ax, (values, title, is_std)) in enumerate(zip(axes.flat, panels)):
        im = ax.imshow(values, origin="lower", cmap="YlOrRd" if is_std else "RdBu",
                       vmin=0 if is_std else lo, vmax=smax if is_std else hi, alpha=0.55 if i == 3 else 1.0)
        cbar(fig, im, ax, "Standard deviation (strain)" if is_std else sym[comp])
        if i == 3:                       # keep the colorbar slot so the panel aligns with e and f
            overlay(ax, pred["0.10"]["acquired_mask"])
            fig.axes[-1].set_visible(False)
        ax.set_title(f"{letters[i]}. {title}"); bare(ax)
    fig.savefig(dest / f"uq_{short[comp]}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- metrics versus sampling fraction ----
comps = ["e_xx", "e_yy", "e_xy", "theta"]
style = {"e_xx": ("tab:blue", "o"), "e_yy": ("tab:orange", "s"), "e_xy": ("tab:green", "^"), "theta": ("tab:red", "D")}
fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
for k, (key, name) in enumerate((("R2", r"$R^2$"), ("RMSE", "RMSE"), ("MAE", "MAE"))):
    ax = axes[0, k]
    for c in comps:
        ax.plot(pct, [J["deterministic"][f][c]["full"][key] for f in fracs], color=style[c][0],
                marker=style[c][1], lw=2, ms=7, label=sym[c])
    ax.set_xscale("log"); ax.set_xlabel("Sampling (%)"); ax.set_ylabel(name); ax.grid(alpha=0.3)
    if key != "R2":
        ax.set_yscale("log")
    ax.legend(fontsize=12); ax.set_title(f"{letters[k]}. {name}")
times = [float(r["Time (s)"]) for r in summary]; epochs = [int(r["Epochs"]) for r in summary]
ax = axes[1, 0]
ax.plot(pct, [1000 * t / e for t, e in zip(times, epochs)], color="purple", marker="D", lw=2, ms=7)
ax.set_xscale("log"); ax.set_xlabel("Sampling (%)"); ax.set_ylabel("ms per epoch"); ax.grid(alpha=0.3)
ax.set_title("d. Time per epoch")
ax = axes[1, 1]
ax.bar([f"{p:g}%" for p in pct], [np.log10(hist[f]["loss_total"][-1] / hist[f]["loss_total"][0]) for f in fracs],
       color="tab:cyan", alpha=0.8)
ax.set_xlabel("Sampling"); ax.set_ylabel(r"$\log_{10}$(final / initial loss)"); ax.grid(alpha=0.3, axis="y")
ax.set_title("e. Loss reduction")
ax = axes[1, 2]
ax.loglog(pct, [J["deterministic"][f]["e_xx"]["full"]["RMSE"] for f in fracs], color="orange", marker="P", lw=2, ms=8)
ax.set_xlabel("Sampling (%)"); ax.set_ylabel(r"RMSE ($\varepsilon_{xx}$)"); ax.grid(alpha=0.3, which="both")
ax.set_title("f. Data efficiency")
fig.savefig(dest / "metrics.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print(sorted(p.name for p in dest.glob("*.png")))
