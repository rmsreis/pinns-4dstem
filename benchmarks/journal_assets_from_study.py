"""Numbers, LaTeX tables and figures for the journal article from the
repeated-mask study (strain_study.py, gp_uncapped.py).

The reported PINN chooses its physics weight per fit: of the candidates
W = {0, 0.03, 0.1, 0.3, 1, 3}, the one with the lowest validation loss on the
held-out 10% of acquired points is kept. Scores are at unacquired pixels;
training seeds are averaged within a mask and the 95% interval (t distribution)
is across masks.

Usage (repository root):
    python benchmarks/journal_assets_from_study.py outputs/strain-study-2026-12-11
Writes <run>/journal/{study-numbers.json, tables/*.tex, figures/*.png, maps/*.npz}.
"""
from pathlib import Path
import json, sys, time
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
sys.path.insert(0, str(Path(__file__).parent))
from strain_study import H, W, experimental_field, synthetic_field, split, fit, scores, grid_diagnostics

run = Path(sys.argv[1])
out = run / "journal"
for d in ("tables", "figures", "maps"):
    (out / d).mkdir(parents=True, exist_ok=True)
FR = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75]
CAND = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
COMP = ["e_xx", "e_yy", "e_xy"]
TAGS = ["experimental", "synthetic-noise0.03", "synthetic-noise0.3"]
records = [json.loads(l) for p in sorted(run.glob("*/records.jsonl")) for l in p.read_text().splitlines() if l.strip()]
seen, uniq = set(), []
for r in records:                                   # a key may only be counted once
    if r["key"] not in seen:
        seen.add(r["key"]); uniq.append(r)
records = uniq


def ci(v):
    v = np.asarray(v, float); n = len(v)
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return {"mean": float(v.mean()), "hw": float(half), "n": n}


def refkey(tag):
    return "vs_truth_unacquired" if tag.startswith("synthetic") else "vs_measured_unacquired"


def flat(r, tag):
    m = r[refkey(tag)]
    d = {f"{k}_{c}": m[k][i] for k in ("r2", "rmse", "mae") for i, c in enumerate(COMP)}
    d["R_equil"], d["R_compat"] = r["R_equil"], r["R_compat"]
    for k in ("epochs", "best_epoch", "seconds", "weight"):
        if k in r: d[k] = r[k]
    return d


net = defaultdict(dict)       # (tag, f, mask, seed) -> {weight: record}
base = defaultdict(dict)      # (tag, f, mask) -> {method: record}
for r in records:
    if r["method"] in ("CS", "GP", "GP-all", "GP-aniso"):
        base[(r["tag"], r["fraction"], r["mask_seed"])][r["method"]] = r
    elif r["method"] in ("MCD", "MFVI"):             # Bayesian fits: journal_assets_from_bayes.py
        continue
    else:
        net[(r["tag"], r["fraction"], r["mask_seed"], r["train_seed"])][r["weight"]] = r

METHODS = ["CS", "GP", "GP-all", "w0", "w1", "selected"]
PLOTTED = ["CS", "GP", "GP-all", "GP-aniso", "w0", "w1", "selected"]   # tables keep METHODS; the anisotropic GP has its own table
NAMES = {"CS": "CS", "GP": "GP (1,500 points)", "GP-all": "GP (all points)", "w0": "Data-only network",
         "w1": r"PINN, $\lambda^{\max}_{\text{phys}}=1$", "selected": r"PINN, selected $\lambda^{\max}_{\text{phys}}$"}
S = {"n_records": len(records), "candidate_weights": CAND, "tags": {}}
permask = {}                  # (tag, f, method) -> {mask: flat dict averaged over seeds}
for tag in TAGS:
    T = {}
    for f in FR:
        cells = defaultdict(lambda: defaultdict(list)); chosen = defaultdict(list); byw = defaultdict(lambda: defaultdict(list))
        for (t, ff, ms, ts), cand in net.items():
            if (t, ff) != (tag, f): continue
            if all(w in cand for w in CAND):
                best = min(CAND, key=lambda w: cand[w]["best_val"])
                chosen[ms].append(best)
                cells["selected"][ms].append(flat(cand[best], tag))
                for w in CAND:
                    byw[w][ms].append(cand[w][refkey(tag)]["mae"][0])
                for w, name in ((0.0, "w0"), (1.0, "w1")):     # same seeds as the selection
                    cells[name][ms].append(flat(cand[w], tag))
        for (t, ff, ms), meth in base.items():
            if (t, ff) == (tag, f):
                for m, r in meth.items():
                    cells[m][ms].append(flat(r, tag))
        row = {"methods": {}, "paired": {}}
        for m in PLOTTED:
            if not cells[m]: continue
            pm = {ms: {k: float(np.mean([d[k] for d in ds])) for k in ds[0]} for ms, ds in cells[m].items()}
            permask[(tag, f, m)] = pm
            row["methods"][m] = {k: ci([pm[ms][k] for ms in sorted(pm)]) for k in next(iter(pm.values()))}
        if "selected" in row["methods"]:
            sel = permask[(tag, f, "selected")]
            for other in ("w0", "w1", "CS", "GP", "GP-all"):
                o = permask.get((tag, f, other), {})
                common = sorted(set(sel) & set(o))
                if len(common) > 1:
                    for c in COMP:
                        row["paired"][f"mae_reduction_pct_vs_{other}_{c}"] = ci(
                            [100 * (o[k][f"mae_{c}"] - sel[k][f"mae_{c}"]) / o[k][f"mae_{c}"] for k in common])
            allc = [w for ms in sorted(chosen) for w in chosen[ms]]
            row["selection"] = {"chosen_per_mask": {str(ms): chosen[ms] for ms in sorted(chosen)},
                                "counts": {f"{w:g}": allc.count(w) for w in CAND}, "n_fits": len(allc),
                                "seeds_per_mask": sorted({len(v) for v in chosen.values()}),
                                "mae_e_xx_by_weight": {f"{w:g}": ci([np.mean(byw[w][ms]) for ms in sorted(byw[w])]) for w in CAND}}
        T[f"{f:g}"] = row
    S["tags"][tag] = T

# -------------------------------------------- maps of the selected model ---
dev = "mps" if torch.backends.mps.is_available() else "cpu"
yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
coords = np.stack([xx, yy], -1).reshape(-1, 2).astype("float32")
measured = experimental_field().reshape(-1, 3)
maps, S["maps"] = {}, {}
for f in FR:
    cand = net[("experimental", f, 0, 0)]
    w = min(CAND, key=lambda w: cand[w]["best_val"])
    p = out / f"maps/selected-{f:g}.npz"
    acquired, fit_idx, val_idx = split(0, f, len(measured))
    if not p.exists() or float(np.load(p)["weight"]) != w:
        t0 = time.perf_counter()
        pred, info = fit(measured, coords, fit_idx, val_idx, 0, w, dev)
        np.savez_compressed(p, prediction=pred.reshape(H, W, 3).astype("float32"), acquired=acquired, weight=w,
                            seconds=time.perf_counter() - t0, epochs=info["epochs"], best_epoch=info["best_epoch"])
    z = np.load(p); pred = z["prediction"].astype("float64").reshape(-1, 3)
    unseen = np.ones(len(measured), bool); unseen[acquired] = False
    eq, co = grid_diagnostics(pred.reshape(H, W, 3))
    maps[f] = {"pred": pred.reshape(H, W, 3), "mask": (~unseen).reshape(H, W), "weight": w,
               "unacq": scores(pred[unseen], measured[unseen]), "full": scores(pred, measured)}
    S["maps"][f"{f:g}"] = {"weight": w, "unacquired": maps[f]["unacq"], "full": maps[f]["full"], "R_equil": eq, "R_compat": co,
                           "seconds": float(z["seconds"]), "epochs": int(z["epochs"]), "best_epoch": int(z["best_epoch"]),
                           "recorded_mae_unacquired": cand[w]["vs_measured_unacquired"]["mae"]}
S["raw_diagnostics"] = dict(zip(["R_equil", "R_compat"], grid_diagnostics(measured.reshape(H, W, 3))))
truth = synthetic_field()[0]
S["synthetic_truth"] = {"std": truth.reshape(-1, 3).std(0).tolist(),
                        "diagnostics": dict(zip(["R_equil", "R_compat"], grid_diagnostics(truth)))}
(out / "study-numbers.json").write_text(json.dumps(S, indent=1))

# ------------------------------------------------------------------ tables ---
def pm(e, k, scale=1.0, fmt=".2f"):
    if e is None or k not in e: return "--"
    return f"${e[k]['mean'] * scale:{fmt}}\\pm{e[k]['hw'] * scale:{fmt}}$"


def spm(e, fmt="+.1f"):
    return "--" if e is None else f"${e['mean']:{fmt}}\\pm{e['hw']:.1f}$"


def weights_text(sel):
    return ", ".join(f"{w} ({n})" for w, n in sel["counts"].items() if n)


E = S["tags"]["experimental"]
npts = {f: int(round(f * H * W)) for f in FR}
# Table 1: the selected PINN on the experimental map
L = []
for f in FR:
    B = E[f"{f:g}"]; e = B["methods"]["selected"]; p = B["paired"]
    L.append(f"{f * 100:g}\\% & {npts[f]:,} & {weights_text(B['selection'])} & {pm(e, 'r2_e_xx', 1, '.3f')} & "
             f"{pm(e, 'mae_e_xx', 100)} & {pm(e, 'mae_e_yy', 100)} & {pm(e, 'mae_e_xy', 100)} \\\\")
(out / "tables/selected.tex").write_text("\n".join(L) + "\n")
# Table 2: MAE(e_xx) by method
L = []
for m in METHODS:
    L.append(NAMES[m] + " & " + " & ".join(pm(E[f"{f:g}"]["methods"].get(m), "mae_e_xx", 100) for f in FR) + " \\\\")
    if m == "GP-all": L.append("\\midrule")
(out / "tables/methods_mae_exx.tex").write_text("\n".join(L) + "\n")
# paired reductions of the selected PINN
L = []
for other, name in (("w0", "Data-only network"), ("w1", NAMES["w1"]), ("CS", "CS"), ("GP", NAMES["GP"]), ("GP-all", NAMES["GP-all"])):
    for c, sym in zip(COMP, (r"$\varepsilon_{xx}$", r"$\varepsilon_{yy}$", r"$\varepsilon_{xy}$")):
        L.append((name if c == "e_xx" else "") + f" & {sym} & " +
                 " & ".join(spm(E[f"{f:g}"]["paired"].get(f"mae_reduction_pct_vs_{other}_{c}")) for f in FR) + " \\\\")
    if other != "GP-all": L.append("\\midrule")
(out / "tables/paired.tex").write_text("\n".join(L) + "\n")


def full_table(tag, scale, fmt):
    L = []
    for f in FR:
        for m in METHODS:
            e = S["tags"][tag][f"{f:g}"]["methods"].get(m)
            if e is None: continue
            L.append(f"{f * 100:g}\\% & {NAMES[m]} & {pm(e, 'r2_e_xx', 1, '.3f')} & {pm(e, 'mae_e_xx', scale, fmt)} & "
                     f"{pm(e, 'mae_e_yy', scale, fmt)} & {pm(e, 'mae_e_xy', scale, fmt)} & {pm(e, 'R_equil', 1, '.1f')} & {pm(e, 'R_compat', 1, '.2f')} \\\\")
        if f != FR[-1]: L.append("\\midrule")
    return "\n".join(L) + "\n"


(out / "tables/full_experimental.tex").write_text(full_table("experimental", 100, ".2f"))
(out / "tables/full_synthetic003.tex").write_text(full_table("synthetic-noise0.03", 1e4, ".1f"))
(out / "tables/full_synthetic03.tex").write_text(full_table("synthetic-noise0.3", 1e4, ".1f"))
L = []
for tag, name in zip(TAGS, ("Experimental", "Synthetic, 3\\% noise", "Synthetic, 30\\% noise")):
    sc = 100 if tag == "experimental" else 1e4
    for f in FR:
        sel = S["tags"][tag][f"{f:g}"].get("selection")
        if not sel: continue
        L.append((name if f == FR[0] else "") + f" & {f * 100:g}\\% & " +
                 " & ".join(f"{sel['mae_e_xx_by_weight'][f'{w:g}']['mean'] * sc:.2f}" for w in CAND) + f" & {weights_text(sel)} \\\\")
    if tag != TAGS[-1]: L.append("\\midrule")
(out / "tables/weights.tex").write_text("\n".join(L) + "\n")

# ----------------------------------------------------------------- figures ---
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "pdf.fonttype": 42, "ps.fonttype": 42})
letters = "abcdefgh"
pct = [f * 100 for f in FR]
ref = measured.reshape(H, W, 3)
sym = [r"$\varepsilon_{xx}$", r"$\varepsilon_{yy}$", r"$\varepsilon_{xy}$"]
short = ["exx", "eyy", "exy"]
fig_dir = out / "figures"


def cbar(fig, im, ax, label):
    c = fig.colorbar(im, ax=ax, location="bottom", pad=0.035, shrink=0.88, fraction=0.055)
    c.set_label(label); c.ax.tick_params(labelsize=13)
    c.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])


def overlay(ax, mask):
    rgba = np.zeros((*mask.shape, 4)); rgba[mask] = [0.05, 0.05, 0.05, 0.85]
    ax.imshow(rgba, origin="lower", interpolation="nearest")


# sampling masks and weight selection
fig = plt.figure(figsize=(16, 12.5), layout="constrained")
gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.25])
lo, hi = np.percentile(ref[..., 0], [2, 98])
for i, f in enumerate(FR):
    ax = fig.add_subplot(gs[i // 3, 2 * (i % 3):2 * (i % 3) + 2])
    ax.imshow(ref[..., 0], origin="lower", cmap="RdBu", vmin=lo, vmax=hi, alpha=0.55)
    overlay(ax, maps[f]["mask"])
    ax.set_title(f"{letters[i]}. {pct[i]:g}% ({npts[f]:,} positions)"); bare(ax)
ax = fig.add_subplot(gs[2, 0:3])
xpos = np.arange(len(CAND)); colors = plt.cm.viridis(np.linspace(0, 0.9, len(FR)))
for f, col in zip(FR, colors):
    bw = E[f"{f:g}"]["selection"]["mae_e_xx_by_weight"]
    y = np.array([bw[f"{w:g}"]["mean"] for w in CAND]); e = np.array([bw[f"{w:g}"]["hw"] for w in CAND])
    ax.errorbar(xpos, y / y[0], yerr=e / y[0], color=col, marker="o", lw=1.8, ms=6, capsize=3, label=f"{f * 100:g}%")
ax.axhline(1, color="0.4", lw=1, ls=":")
ax.set_xticks(xpos); ax.set_xticklabels([f"{w:g}" for w in CAND]); ax.grid(alpha=0.3)
ax.set_xlabel(r"Physics weight $\lambda^{\max}_{\mathrm{phys}}$"); ax.set_ylabel(r"MAE($\varepsilon_{xx}$) relative to data-only")
ax.legend(ncol=2, fontsize=12, title="Sampling", title_fontsize=12); ax.set_title("g. Error versus physics weight")
ax = fig.add_subplot(gs[2, 3:6])
counts = np.array([[E[f"{f:g}"]["selection"]["counts"][f"{w:g}"] for w in CAND] for f in FR], float)
frac_sel = counts / counts.sum(1, keepdims=True)
im = ax.imshow(frac_sel.T, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(FR)):
    for j in range(len(CAND)):
        if counts[i, j]:
            ax.text(i, j, f"{int(counts[i, j])}", ha="center", va="center", fontsize=13,
                    color="white" if frac_sel[i, j] > 0.55 else "black")
ax.set_xticks(range(len(FR))); ax.set_xticklabels([f"{p:g}%" for p in pct])
ax.set_yticks(range(len(CAND))); ax.set_yticklabels([f"{w:g}" for w in CAND])
ax.set_xlabel("Sampling"); ax.set_ylabel(r"Selected $\lambda^{\max}_{\mathrm{phys}}$")
fig.colorbar(im, ax=ax, label="Fraction of fits"); ax.set_title("h. Weight selected by validation loss")
fig.savefig(fig_dir / "sampling.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# reconstructions and errors of the selected model (mask 0, training seed 0)
for c in range(3):
    P = {f: maps[f]["pred"][..., c] for f in FR}
    lo, hi = np.percentile(np.concatenate([P[f].ravel() for f in FR]), [2, 98])
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    for i, (ax, f) in enumerate(zip(axes.flat, FR)):
        im = ax.imshow(P[f], origin="lower", cmap="RdBu", vmin=lo, vmax=hi)
        m = maps[f]["unacq"]
        ax.set_title(f"{letters[i]}. {pct[i]:g}% ({npts[f]:,} positions), "
                     rf"$\lambda^{{\max}}_{{\mathrm{{phys}}}}$={maps[f]['weight']:g}" "\n"
                     rf"$R^2$={m['r2'][c]:.3f}; MAE={m['mae'][c]:.4f}")
        bare(ax); cbar(fig, im, ax, sym[c])
    fig.savefig(fig_dir / f"pred_{short[c]}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    Er = {f: np.abs(P[f] - ref[..., c]) for f in FR}
    top = np.percentile(np.concatenate([e.ravel() for e in Er.values()]), 98)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for i, (ax, f) in enumerate(zip(axes.flat, FR)):
        im = ax.imshow(Er[f], origin="lower", cmap="hot", vmin=0, vmax=top)
        ax.set_title(f"{letters[i]}. {pct[i]:g}%; MAE={maps[f]['unacq']['mae'][c]:.4f}")
        bare(ax); cbar(fig, im, ax, "Absolute error")
    fig.savefig(fig_dir / f"error_{short[c]}.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# metrics versus sampling, all methods
style = {"CS": ("tab:gray", "v", "CS"), "GP": ("plum", "s", "GP (1,500 points)"), "GP-all": ("tab:purple", "s", "GP (all points)"),
         "GP-aniso": ("tab:green", "^", "GP (all points, anisotropic)"),
         "w0": ("tab:orange", "o", "Data-only network"), "w1": ("tab:cyan", "D", r"PINN, $\lambda^{\max}_{\mathrm{phys}}=1$"),
         "selected": ("tab:blue", "D", r"PINN, selected $\lambda^{\max}_{\mathrm{phys}}$")}


def curves(ax, tag, key, methods=PLOTTED):
    B = S["tags"][tag]
    for m in methods:
        fs = [f for f in FR if m in B[f"{f:g}"]["methods"] and key in B[f"{f:g}"]["methods"][m]]
        if not fs: continue
        mu = np.array([B[f"{f:g}"]["methods"][m][key]["mean"] for f in fs])
        hw = np.nan_to_num(np.array([B[f"{f:g}"]["methods"][m][key]["hw"] for f in fs]))
        ax.errorbar([f * 100 for f in fs], mu, yerr=hw, color=style[m][0], marker=style[m][1], lw=2.4 if m == "selected" else 1.6,
                    ms=7, capsize=3, label=style[m][2], ls="--" if m in ("GP", "w1") else "-", zorder=3 if m == "selected" else 2)
    ax.set_xscale("log"); ax.set_xlabel("Sampling (%)"); ax.grid(alpha=0.3, which="both")


fig, axes = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
for k, c in enumerate(COMP):
    ax = axes[0, k]; curves(ax, "experimental", f"mae_{c}"); ax.set_yscale("log")
    ax.set_ylabel(f"MAE({sym[k]}) at unacquired pixels"); ax.set_title(f"{letters[k]}. MAE, {sym[k]}")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=13, frameon=False)
ax = axes[1, 0]; curves(ax, "experimental", "r2_e_xx"); ax.set_ylim(0, 1)
ax.set_ylabel(r"$R^2$($\varepsilon_{xx}$) at unacquired pixels"); ax.set_title(r"d. $R^2$, $\varepsilon_{xx}$")
for k, (key, lab, raw) in enumerate((("R_equil", r"$\mathcal{R}_{\mathrm{equil}}$ (GPa/µm)", "R_equil"),
                                     ("R_compat", r"$\mathcal{R}_{\mathrm{compat}}$ (µm$^{-2}$)", "R_compat"))):
    ax = axes[1, k + 1]; curves(ax, "experimental", key)
    ax.axhline(S["raw_diagnostics"][raw], color="k", ls=":", lw=1.3); ax.set_yscale("log")
    ax.text(1.05, S["raw_diagnostics"][raw] * 0.97, "measured map", fontsize=12, va="top")
    ax.set_ylabel(lab); ax.set_title(f"{letters[k + 4]}. {'Equilibrium' if k == 0 else 'Compatibility'} residual")
fig.savefig(fig_dir / "metrics.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# synthetic benchmark
fig = plt.figure(figsize=(17, 10), layout="constrained")
gs = fig.add_gridspec(2, 6)
for c in range(3):
    ax = fig.add_subplot(gs[0, 2 * c:2 * c + 2]); v = np.percentile(np.abs(truth[..., c]), 99)
    im = ax.imshow(truth[..., c], origin="lower", cmap="RdBu", vmin=-v, vmax=v)
    ax.set_title(f"{letters[c]}. Synthetic {sym[c]}"); bare(ax); cbar(fig, im, ax, sym[c])
for k, tag in enumerate(TAGS[1:]):
    ax = fig.add_subplot(gs[1, 3 * k:3 * k + 3]); curves(ax, tag, "mae_e_xx", ["CS", "GP-all", "w0", "w1", "selected"])
    ax.set_yscale("log"); ax.set_ylabel(r"MAE($\varepsilon_{xx}$) against noise-free field")
    ax.set_title(f"{letters[3 + k]}. {'3' if k == 0 else '30'}% noise")
    if k == 0: ax.legend(fontsize=12)
fig.savefig(fig_dir / "synthetic.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("records", len(records), "| figures", sorted(p.name for p in fig_dir.glob("*.png")))
for f in FR:
    m = S["maps"][f"{f:g}"]
    print(f, "w", m["weight"], "map MAE", np.round(m["unacquired"]["mae"], 5), "recorded", np.round(m["recorded_mae_unacquired"], 5),
          "epochs", m["epochs"], "s", round(m["seconds"], 1))
