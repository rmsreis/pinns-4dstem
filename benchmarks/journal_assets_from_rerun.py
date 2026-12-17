"""Derive journal-manuscript numbers and the raw-data figure from the saved
tensor-shear rerun (outputs/tensor-shear-rerun-2026-11-02). No training.

Model and diagnostic definitions are taken from the executed rerun notebook so
that the operators are the ones the run used. Deterministic predictions are
checked against the run's own detailed_metrics.csv before anything is written.

Usage (repository root):
    /opt/anaconda3/envs/pinns/bin/python benchmarks/journal_assets_from_rerun.py
"""
from pathlib import Path
import ast, csv, json, hashlib
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.stats import spearmanr, pearsonr

root = Path(__file__).resolve().parents[1]
run = root / "outputs/tensor-shear-rerun-2026-11-02"
out = root / "outputs/journal-assets-2026-12-11"
out.mkdir(parents=True, exist_ok=True)
(out / "arrays").mkdir(exist_ok=True)

# ---- definitions from the executed notebook (classes and functions only) ----
nb = json.loads((run / "notebook-executed.ipynb").read_text())
ns = {"torch": torch, "nn": nn, "np": np, "math": __import__("math"),
      "F": torch.nn.functional, "SEED": 42, "Path": Path, "plt": plt}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    try:
        tree = ast.parse("".join(cell["source"]))
    except SyntaxError:
        continue
    keep = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    for node in keep:   # definitions that need notebook globals at definition time are skipped
        try:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook>", "exec"), ns)
        except NameError:
            pass

# ---- data, coordinates (same construction as the notebook) ----
e = {k: np.load(root / f"data/strain_{k}.npy") for k in ("exx", "eyy", "exy")}
ref = {"e_xx": e["exx"], "e_yy": e["eyy"], "e_xy": e["exy"]}
ref["theta"] = 0.5 * np.arctan2(2.0 * e["exy"], e["exx"] - e["eyy"])
H, W = e["exx"].shape
X, Y = torch.meshgrid(torch.linspace(0, 1, W), torch.linspace(0, 1, H), indexing="xy")
coords = torch.stack([X.flatten(), Y.flatten()], dim=1)
names = ["e_xx", "e_yy", "e_xy", "theta"]


def metrics(pred, true):
    err = pred - true
    return {"R2": float(1 - (err ** 2).sum() / ((true - true.mean()) ** 2).sum()),
            "RMSE": float(np.sqrt((err ** 2).mean())), "MAE": float(np.abs(err).mean())}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


# ---- deterministic PINNs: per-component metrics, full grid and unacquired ----
printed = {}
with open(run / "results/detailed_metrics.csv") as fh:
    for row in csv.DictReader(fh):
        printed[(float(row["Sampling %"]) / 100, row["Component"], row["Metric"])] = float(row["Value"])

results = {"deterministic": {}, "checks": []}
for frac in ("0.01", "0.05", "0.10", "0.25", "0.50", "0.75"):
    ck = load(run / f"checkpoints/pinn-{frac}.pt")
    cfg, sc = ck["config"], ck["scalers"]
    model = ns["create_pinn_model"](cfg["architecture"], cfg["hidden_dim"], cfg["num_layers"],
                                    cfg["skip_connections"], omega_0=cfg["omega_0"])
    model.load_state_dict(ck["state_dict"]); model.eval()
    with torch.no_grad():
        o = model(coords).numpy()
    acquired = np.load(run / f"checkpoints/split-{frac}.npz")["acquired_mask"].reshape(H, W) > 0.5
    entry = {"acquired": int(acquired.sum())}
    saved = {"acquired_mask": acquired}
    for j, n in enumerate(names):
        pred = (o[:, j] * sc[n]["std"] + sc[n]["mean"]).reshape(H, W)
        saved[n] = pred
        entry[n] = {"full": metrics(pred, ref[n]),
                    "unacquired": metrics(pred[~acquired], ref[n][~acquired])}
        for key, label in (("R2", "R²"), ("RMSE", "RMSE"), ("MAE", "MAE")):
            want = printed[(round(float(frac), 2), n, label)]
            diff = abs(entry[n]["full"][key] - want)
            assert diff < 5e-5, (frac, n, key, want, entry[n]["full"][key])
            results["checks"].append(diff)
    results["deterministic"][frac] = entry
    np.savez_compressed(out / f"arrays/predictions-{frac}.npz", **saved)
results["checks"] = {"n": len(results["checks"]), "max_abs_diff": max(results["checks"])}

# ---- physics residuals of the raw reference map (run's own operator) ----
ck = load(run / "checkpoints/pinn-0.10.pt")
cfg, sc = ck["config"], ck["scalers"]
Req, Rco = ns["grid_physics_diagnostics"](e["exx"], e["eyy"], e["exy"], np.ones((H, W)), cfg)
results["raw_map"] = {"R_equil_GPa_per_um": Req, "R_compat_per_um2": Rco}

# ---- Bayesian models at 10 %: means, spread, error correlation ----
acquired = np.load(run / "checkpoints/split-0.10.npz")["acquired_mask"].reshape(H, W) > 0.5
results["bayesian"] = {"passes": 150, "seed": 0}
moments = {}
for tag, cls in (("mc_dropout", "StrainPINN_MCDropout"), ("mfvi", "StrainPINN_MFVI")):
    bk = load(run / ("checkpoints/mc-dropout.pt" if tag == "mc_dropout" else "checkpoints/mfvi.pt"))
    m = ns[cls](hidden_dim=cfg["hidden_dim"], num_layers=cfg["num_layers"], omega_0=cfg["omega_0"])
    m.load_state_dict(bk["state_dict"])
    torch.manual_seed(0)
    mean_s, std_s = m.predict_uncertainty(coords, T=150)
    entry = {}
    for j, n in enumerate(names[:3]):
        mean = (mean_s[:, j].detach().numpy() * sc[n]["std"] + sc[n]["mean"]).reshape(H, W)
        std = (std_s[:, j].detach().numpy() * sc[n]["std"]).reshape(H, W)
        aerr = np.abs(mean - ref[n])
        moments[f"{tag}_mean_{n}"] = mean; moments[f"{tag}_std_{n}"] = std
        u = ~acquired
        entry[n] = {"full": metrics(mean, ref[n]), "unacquired": metrics(mean[u], ref[n][u]),
                    "std_p05": float(np.percentile(std, 5)), "std_median": float(np.median(std)),
                    "std_p95": float(np.percentile(std, 95)),
                    "spearman_std_abs_error_unacquired": float(spearmanr(std[u], aerr[u])[0]),
                    "pearson_std_abs_error_unacquired": float(pearsonr(std[u], aerr[u])[0])}
    results["bayesian"][tag] = entry
np.savez_compressed(out / "arrays/bayesian-moments.npz", **moments)

# ---- data description numbers ----
from scipy.ndimage import median_filter
results["data"] = {n: {"min": float(ref[n].min()), "max": float(ref[n].max()), "std": float(ref[n].std())}
                   for n in names}
results["data"]["median3x3_residual_variance_fraction"] = {
    n: float((ref[n] - median_filter(ref[n], 3)).var() / ref[n].var()) for n in names[:3]}
results["inputs_sha256"] = {k: hashlib.sha256((root / f"data/strain_{k}.npy").read_bytes()).hexdigest()
                            for k in e}
(out / "journal-numbers.json").write_text(json.dumps(results, indent=1))

# ---- Figure: reference maps, with theta from the stated formula ----
px_um = cfg["px_um"]
bar_px = 1.0 / px_um
fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
panels = [(ref["e_xx"], r"$\varepsilon_{xx}$", "RdBu", None),
          (ref["e_yy"], r"$\varepsilon_{yy}$", "RdBu", None),
          (ref["e_xy"], r"$\varepsilon_{xy}$", "RdBu", None),
          (np.degrees(ref["theta"]), r"$\theta$ (degrees)", "twilight", (-90, 90))]
for ax, (arr, label, cmap, lim), letter in zip(axes.flat, panels, "abcd"):
    vmin, vmax = lim if lim else (np.percentile(arr, 1), np.percentile(arr, 99))
    im = ax.imshow(arr, cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    ax.plot([W - 20 - bar_px, W - 20], [14, 14], color="k", lw=4, solid_capstyle="butt")
    ax.text(0.01, 1.03, f"{letter}.", transform=ax.transAxes, fontsize=14, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, location="bottom", pad=0.05, shrink=0.8)
    cb.set_label(label, fontsize=13)
    cb.ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
fig.tight_layout()
fig.savefig(out / "fig_raw_data.png", dpi=400, bbox_inches="tight")
print(json.dumps({k: results[k] for k in ("checks", "raw_map")}, indent=1))
print("scale bar: 1 um =", round(bar_px, 1), "px")
