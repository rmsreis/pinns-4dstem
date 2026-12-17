"""Tables and figure for the two supplementary checks of the repeated-mask study:
the synthetic field with domain walls, and the wider set of candidate physics
weights on the smooth synthetic field.

Usage (repository root):
    python benchmarks/journal_assets_from_extras.py outputs/strain-study-2026-12-11
Writes <run>/journal/extras-numbers.json, tables/{full_walls,paired_walls,weights_walls,wide}.tex,
figures/walls.png.
"""
from pathlib import Path
import json, sys
from collections import defaultdict
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from strain_study import H, W, walls_field, grid_diagnostics

run = Path(sys.argv[1]); out = run / "journal"
FR = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75]
CAND = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
WIDE = CAND + [10.0, 30.0]
COMP = ["e_xx", "e_yy", "e_xy"]
REF = "vs_truth_unacquired"
records = {}
for p in sorted(run.glob("*/records.jsonl")):
    for l in p.read_text().splitlines():
        if l.strip():
            r = json.loads(l); records.setdefault(r["key"], r)
net = defaultdict(dict); base = defaultdict(dict)
for r in records.values():
    if r["method"] in ("CS", "GP", "GP-all"):
        base[(r["tag"], r["fraction"], r["mask_seed"])][r["method"]] = r
    elif r.get("train_seed") == 0 and "weight" in r and "best_val" in r:
        net[(r["tag"], r["fraction"], r["mask_seed"])][r["weight"]] = r


def ci(v):
    v = np.asarray(v, float); n = len(v)
    return {"mean": float(v.mean()), "hw": float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)), "n": n}


def flat(r):
    d = {f"{k}_{c}": r[REF][k][i] for k in ("r2", "mae") for i, c in enumerate(COMP)}
    d["R_equil"], d["R_compat"] = r["R_equil"], r["R_compat"]
    return d


def summarize(tag, cand):
    T = {}
    for f in FR:
        per = defaultdict(dict); chosen = []
        for ms in range(5):
            c = net[(tag, f, ms)]
            assert all(w in c for w in cand), (tag, f, ms, sorted(c))
            best = min(cand, key=lambda w: c[w]["best_val"]); chosen.append(best)
            per["selected"][ms] = flat(c[best]); per["w0"][ms] = flat(c[0.0]); per["w1"][ms] = flat(c[1.0])
            for w in cand: per[f"w={w:g}"][ms] = flat(c[w])
            for m, r in base[(tag, f, ms)].items(): per[m][ms] = flat(r)
        row = {"methods": {m: {k: ci([v[ms][k] for ms in sorted(v)]) for k in next(iter(v.values()))} for m, v in per.items()},
               "counts": {f"{w:g}": chosen.count(w) for w in cand}, "paired": {}}
        for other in ("w0", "w1", "CS", "GP", "GP-all"):
            if other in per and len(per[other]) == 5:
                for c in COMP:
                    row["paired"][f"{other}_{c}"] = ci([100 * (per[other][ms][f"mae_{c}"] - per["selected"][ms][f"mae_{c}"]) / per[other][ms][f"mae_{c}"] for ms in range(5)])
        T[f"{f:g}"] = row; T[f"{f:g}"]["_per"] = per
    return T


S = {}
Wl = summarize("walls-noise0.03", CAND)
wide = {tag: (summarize(tag, CAND), summarize(tag, WIDE)) for tag in ("synthetic-noise0.03", "synthetic-noise0.3")}
strip = lambda T: {f: {k: v for k, v in row.items() if k != "_per"} for f, row in T.items()}
S["walls"] = strip(Wl)
S["wide"] = {}
for tag, (six, eight) in wide.items():
    S["wide"][tag] = {}
    for f in FR:
        k = f"{f:g}"; a, b = six[k]["_per"]["selected"], eight[k]["_per"]["selected"]; g = eight[k]["_per"]["GP-all"]
        S["wide"][tag][k] = {"counts": eight[k]["counts"], "mae_six": six[k]["methods"]["selected"]["mae_e_xx"],
                             "mae_eight": eight[k]["methods"]["selected"]["mae_e_xx"],
                             "mae_w10": eight[k]["methods"]["w=10"]["mae_e_xx"], "mae_w30": eight[k]["methods"]["w=30"]["mae_e_xx"],
                             "reduction_pct_eight_vs_six": ci([100 * (a[ms]["mae_e_xx"] - b[ms]["mae_e_xx"]) / a[ms]["mae_e_xx"] for ms in range(5)]),
                             "reduction_pct_eight_vs_gp_all": ci([100 * (g[ms]["mae_e_xx"] - b[ms]["mae_e_xx"]) / g[ms]["mae_e_xx"] for ms in range(5)]),
                             "reduction_pct_six_vs_gp_all": six[k]["paired"]["GP-all_e_xx"]}
field, parts = walls_field()
S["walls_truth"] = {"std": field.reshape(-1, 3).std(0).tolist(), "smooth_std": parts["smooth"].reshape(-1, 3).std(0).tolist(),
                    "diagnostics": dict(zip(["R_equil", "R_compat"], grid_diagnostics(field)))}
(out / "extras-numbers.json").write_text(json.dumps(S, indent=1))

# ------------------------------------------------------------------ tables ---
pm = lambda e, k, sc=1.0, fmt=".2f": "--" if e is None or k not in e else f"${e[k]['mean'] * sc:{fmt}}\\pm{e[k]['hw'] * sc:{fmt}}$"
spm = lambda e: "--" if e is None else f"${e['mean']:+.1f}\\pm{e['hw']:.1f}$"
wt = lambda counts: ", ".join(f"{w} ({n})" for w, n in counts.items() if n)
NAMES = {"CS": "CS", "GP": "GP (1,500 points)", "GP-all": "GP (all points)", "w0": "Data-only network",
         "w1": r"PINN, $\lambda^{\max}_{\text{phys}}=1$", "selected": r"PINN, selected $\lambda^{\max}_{\text{phys}}$"}
L = []
for f in FR:
    for m in NAMES:
        e = Wl[f"{f:g}"]["methods"].get(m)
        if e: L.append(f"{f * 100:g}\\% & {NAMES[m]} & {pm(e, 'r2_e_xx', 1, '.3f')} & {pm(e, 'mae_e_xx', 1e3)} & {pm(e, 'mae_e_yy', 1e3)} & "
                       f"{pm(e, 'mae_e_xy', 1e3)} & {pm(e, 'R_equil', 1, '.1f')} & {pm(e, 'R_compat', 1, '.2f')} \\\\")
    if f != FR[-1]: L.append("\\midrule")
(out / "tables/full_walls.tex").write_text("\n".join(L) + "\n")
L = []
for other in ("w0", "w1", "CS", "GP-all"):
    for c, sym in zip(COMP, (r"$\varepsilon_{xx}$", r"$\varepsilon_{yy}$", r"$\varepsilon_{xy}$")):
        L.append((NAMES[other] if c == "e_xx" else "") + f" & {sym} & " + " & ".join(spm(Wl[f"{f:g}"]["paired"].get(f"{other}_{c}")) for f in FR) + " \\\\")
    if other != "GP-all": L.append("\\midrule")
(out / "tables/paired_walls.tex").write_text("\n".join(L) + "\n")
L = [f"{f * 100:g}\\% & " + " & ".join(f"{Wl[f'{f:g}']['methods'][f'w={w:g}']['mae_e_xx']['mean'] * 1e3:.2f}" for w in CAND)
     + f" & {wt(Wl[f'{f:g}']['counts'])} \\\\" for f in FR]
(out / "tables/weights_walls.tex").write_text("\n".join(L) + "\n")
L = []
for tag, name in (("synthetic-noise0.03", "3\\%"), ("synthetic-noise0.3", "30\\%")):
    for f in FR:
        e = S["wide"][tag][f"{f:g}"]
        L.append((name if f == FR[0] else "") + f" & {f * 100:g}\\% & {e['mae_w10']['mean'] * 1e4:.2f} & {e['mae_w30']['mean'] * 1e4:.2f} & {wt(e['counts'])} & "
                 f"{pm(e, 'mae_six', 1e4)} & {pm(e, 'mae_eight', 1e4)} & {spm(e['reduction_pct_eight_vs_gp_all'])} \\\\")
    if tag.endswith("0.03"): L.append("\\midrule")
(out / "tables/wide.tex").write_text("\n".join(L) + "\n")

# ------------------------------------------------------------------ figure ---
plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "pdf.fonttype": 42, "ps.fonttype": 42})
sym = [r"$\varepsilon_{xx}$", r"$\varepsilon_{yy}$", r"$\varepsilon_{xy}$"]
fig = plt.figure(figsize=(17, 10), layout="constrained")
gs = fig.add_gridspec(2, 6)
for c in range(3):
    ax = fig.add_subplot(gs[0, 2 * c:2 * c + 2]); lo, hi = np.percentile(field[..., c], [1, 99])
    # Shown rotated by 180 degrees about the grid centre, so that the chevrons point as in the
    # experimental map. The rotation leaves the tensor components, residuals and scores unchanged.
    im = ax.imshow(field[::-1, ::-1, c], origin="lower", cmap="RdBu", vmin=lo, vmax=hi)
    ax.set_title(f"{'abc'[c]}. Synthetic {sym[c]} with domain walls"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, location="bottom", pad=0.035, shrink=0.88, fraction=0.055); cb.set_label(sym[c])
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
style = {"CS": ("tab:gray", "v", "CS", "-"), "GP-all": ("tab:purple", "s", "GP (all points)", "-"),
         "w0": ("tab:orange", "o", "Data-only network", "-"), "w1": ("tab:cyan", "D", r"PINN, $\lambda^{\max}_{\mathrm{phys}}=1$", "--"),
         "selected": ("tab:blue", "D", r"PINN, selected $\lambda^{\max}_{\mathrm{phys}}$", "-")}
ax = fig.add_subplot(gs[1, 0:2])
for m, (col, mk, lab, ls) in style.items():
    mu = np.array([Wl[f"{f:g}"]["methods"][m]["mae_e_xx"]["mean"] for f in FR]); hw = np.array([Wl[f"{f:g}"]["methods"][m]["mae_e_xx"]["hw"] for f in FR])
    ax.errorbar([f * 100 for f in FR], mu, yerr=hw, color=col, marker=mk, ls=ls, lw=2.4 if m == "selected" else 1.6, ms=7, capsize=3, label=lab)
ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both"); ax.set_xlabel("Sampling (%)")
ax.set_ylabel(r"MAE($\varepsilon_{xx}$) against noise-free field"); ax.legend(fontsize=11); ax.set_title("d. Error by method")
ax = fig.add_subplot(gs[1, 2:4]); xpos = np.arange(len(CAND))
for f, col in zip(FR, plt.cm.viridis(np.linspace(0, 0.9, len(FR)))):
    per = Wl[f"{f:g}"]["_per"]
    rel = np.array([[per[f"w={w:g}"][ms]["mae_e_xx"] / per["w=0"][ms]["mae_e_xx"] for ms in range(5)] for w in CAND])
    hw = stats.t.ppf(0.975, 4) * rel.std(1, ddof=1) / np.sqrt(5)
    ax.errorbar(xpos, rel.mean(1), yerr=hw, color=col, marker="o", lw=1.8, ms=6, capsize=3, label=f"{f * 100:g}%")
ax.axhline(1, color="0.4", lw=1, ls=":"); ax.set_xticks(xpos); ax.set_xticklabels([f"{w:g}" for w in CAND]); ax.grid(alpha=0.3)
ax.set_xlabel(r"Physics weight $\lambda^{\max}_{\mathrm{phys}}$"); ax.set_ylabel(r"MAE($\varepsilon_{xx}$) relative to data-only")
ax.legend(ncol=2, fontsize=11, title="Sampling", title_fontsize=11); ax.set_title("e. Error versus physics weight")
ax = fig.add_subplot(gs[1, 4:6])
counts = np.array([[Wl[f"{f:g}"]["counts"][f"{w:g}"] for w in CAND] for f in FR], float)
im = ax.imshow((counts / 5).T, origin="lower", cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(FR)):
    for j in range(len(CAND)):
        if counts[i, j]: ax.text(i, j, f"{int(counts[i, j])}", ha="center", va="center", fontsize=13, color="white" if counts[i, j] > 2.7 else "black")
ax.set_xticks(range(len(FR))); ax.set_xticklabels([f"{f * 100:g}%" for f in FR]); ax.set_yticks(range(len(CAND))); ax.set_yticklabels([f"{w:g}" for w in CAND])
ax.set_xlabel("Sampling"); ax.set_ylabel(r"Selected $\lambda^{\max}_{\mathrm{phys}}$"); ax.set_title("f. Selected weight (of 5 fits)")
fig.savefig(out / "figures/walls.png", dpi=300, bbox_inches="tight"); plt.close(fig)

for name in ("full_walls", "paired_walls", "weights_walls", "wide"):
    print("==", name); print((out / f"tables/{name}.tex").read_text())
print(S["walls_truth"])
for tag in S["wide"]:
    print(tag, {f: (round(e["reduction_pct_eight_vs_six"]["mean"], 1), round(e["reduction_pct_eight_vs_six"]["hw"], 1),
                    "| six vs GP", round(e["reduction_pct_six_vs_gp_all"]["mean"], 1), round(e["reduction_pct_six_vs_gp_all"]["hw"], 1)) for f, e in S["wide"][tag].items()})
