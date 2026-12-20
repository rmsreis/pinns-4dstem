"""Anisotropic Gaussian-process baseline conditioned on every acquired point.

Same procedure as gp_uncapped.py, with the isotropic Matern-3/2 kernel replaced
by one that has two length scales along axes rotated by an angle theta. For each
theta in a fixed set, the two length scales, the signal variance and the noise
level are estimated by marginal likelihood on the 1500-point subset; the theta
with the highest marginal likelihood is kept. The posterior mean is then computed
exactly from all acquired points. Records use the method name "GP-aniso".

  python benchmarks/gp_aniso.py --dataset experimental --out outputs/RUN/gpaniso-exp
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from strain_study import H, W, load_dataset, split, evaluate

ANGLES = np.deg2rad([0, 15, 30, 45, 60, 75])      # an axis swap covers the other quadrant
ASPECT = np.array([W / H, 1.0])                   # unit-square coordinates -> isotropic pixel units


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def hyperparameters(x, y, n_cap=1500, seed=42):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    idx = np.arange(len(x))
    if len(idx) > n_cap:
        idx = np.random.RandomState(seed).choice(idx, n_cap, replace=False)
    best = None
    for theta in ANGLES:
        kernel = ConstantKernel(1.0) * Matern(length_scale=[0.1, 0.1], nu=1.5) + WhiteKernel(noise_level=1e-1)
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, alpha=1e-6).fit(x[idx] @ rot(theta).T, y[idx])
        k = gp.kernel_
        cand = (float(gp.log_marginal_likelihood_value_), float(theta), float(k.k1.k1.constant_value),
                [float(v) for v in k.k1.k2.length_scale], float(k.k2.noise_level))
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def matern32(a, b, const):
    d = torch.cdist(a, b) * 3 ** 0.5
    return const * (1 + d) * torch.exp(-d)


def gp_aniso(vals, coords, acquired):
    x = coords[acquired]; ymu, ysd = vals[acquired].mean(), vals[acquired].std()
    y = (vals[acquired] - ymu) / ysd
    lml, theta, const, lengths, noise = hyperparameters(x, y)
    A = rot(theta).T / np.array(lengths)            # whitened coordinates: unit length scale
    xt = torch.tensor(x @ A); n = len(x)
    K = torch.empty(n, n, dtype=torch.float64)
    for s in range(0, n, 4000):
        K[s:s + 4000] = matern32(xt[s:s + 4000], xt, const)
    K.diagonal().add_(noise + 1e-6)
    L = torch.linalg.cholesky(K); del K
    alpha = torch.cholesky_solve(torch.tensor(y)[:, None], L); del L
    q = torch.tensor(coords @ A)
    pred = torch.cat([matern32(q[s:s + 4000], xt, const) @ alpha for s in range(0, len(q), 4000)])
    return pred[:, 0].numpy() * ysd + ymu, {"theta_deg": float(np.rad2deg(theta)), "const": const,
                                             "lengths_px": [l * H for l in lengths], "noise": noise, "lml": lml}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["experimental", "synthetic", "walls"], required=True)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75])
    ap.add_argument("--mask-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    coords = np.stack([xx, yy], -1).reshape(-1, 2).astype("float32").astype("float64") * ASPECT
    measured, truth, tag = load_dataset(args.dataset, args.noise)
    args.out.mkdir(parents=True, exist_ok=True)
    rec_path = args.out / "records.jsonl"
    done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines() if l.strip()} if rec_path.exists() else set()
    for fraction in args.fractions:
        for ms in args.mask_seeds:
            key = f"{tag}|{fraction}|{ms}|GP-aniso"
            if key in done: continue
            acquired, _, _ = split(ms, fraction, len(measured))
            unseen = np.ones(len(measured), bool); unseen[acquired] = False
            t0 = time.perf_counter()
            out = [gp_aniso(measured[:, c], coords, acquired) for c in range(3)]
            pred = np.stack([o[0] for o in out], -1)
            rec = {"tag": tag, "fraction": fraction, "mask_seed": ms, "acquired": len(acquired), "method": "GP-aniso",
                   "seconds": time.perf_counter() - t0, "kernel": [o[1] for o in out],
                   **evaluate(pred, measured, truth, unseen), "key": key}
            with rec_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            ref = "vs_truth_unacquired" if truth is not None else "vs_measured_unacquired"
            print(f"{key}  {rec['seconds']:.0f}s  MAE={np.round(rec[ref]['mae'], 5)}  "
                  f"theta={[o[1]['theta_deg'] for o in out]}  len_px={[np.round(o[1]['lengths_px'], 1).tolist() for o in out]}", flush=True)


if __name__ == "__main__":
    main()
