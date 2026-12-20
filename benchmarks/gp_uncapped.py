"""Gaussian-process baseline conditioned on every acquired point.

The capped baseline in strain_study.py fits and predicts from at most 1500
acquired points. Here the kernel hyperparameters are still estimated by marginal
likelihood on that 1500-point subset (same subset, same kernel family), and the
posterior mean is then computed exactly from all acquired points with a dense
Cholesky factorization. Records use the method name "GP-all".

  python benchmarks/gp_uncapped.py --dataset experimental --out outputs/RUN/gpall-exp
  python benchmarks/gp_uncapped.py --dataset synthetic --noise 0.03 --out outputs/RUN/gpall-syn
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from strain_study import H, W, load_dataset, split, evaluate


def hyperparameters(x, y, n_cap=1500, seed=42):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    idx = np.arange(len(x))
    if len(idx) > n_cap:
        idx = np.random.RandomState(seed).choice(idx, n_cap, replace=False)
    kernel = ConstantKernel(1.0) * Matern(length_scale=0.1, nu=1.5) + WhiteKernel(noise_level=1e-1)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, alpha=1e-6).fit(x[idx], y[idx])
    k = gp.kernel_
    return float(k.k1.k1.constant_value), float(k.k1.k2.length_scale), float(k.k2.noise_level)


def matern32(a, b, const, length):
    d = torch.cdist(a, b) * (3 ** 0.5 / length)
    return const * (1 + d) * torch.exp(-d)


def gp_all(vals, coords, acquired):
    """Posterior mean on the full grid from all acquired points (one channel)."""
    x = coords[acquired]; ymu, ysd = vals[acquired].mean(), vals[acquired].std()
    y = (vals[acquired] - ymu) / ysd
    const, length, noise = hyperparameters(x, y)
    xt = torch.tensor(x); n = len(x)
    K = torch.empty(n, n, dtype=torch.float64)
    for s in range(0, n, 4000):
        K[s:s + 4000] = matern32(xt[s:s + 4000], xt, const, length)
    K.diagonal().add_(noise + 1e-6)
    L = torch.linalg.cholesky(K); del K
    alpha = torch.cholesky_solve(torch.tensor(y)[:, None], L); del L
    q = torch.tensor(coords)
    pred = torch.cat([matern32(q[s:s + 4000], xt, const, length) @ alpha for s in range(0, len(q), 4000)])
    return pred[:, 0].numpy() * ysd + ymu, (const, length, noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["experimental", "synthetic", "walls"], required=True)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75])
    ap.add_argument("--mask-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--save-predictions", action="store_true")
    args = ap.parse_args()
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    coords = np.stack([xx, yy], -1).reshape(-1, 2).astype("float32").astype("float64")
    measured, truth, tag = load_dataset(args.dataset, args.noise)    # same noise realization as strain_study.py
    args.out.mkdir(parents=True, exist_ok=True)
    rec_path = args.out / "records.jsonl"
    done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines() if l.strip()} if rec_path.exists() else set()
    for fraction in args.fractions:
        for ms in args.mask_seeds:
            key = f"{tag}|{fraction}|{ms}|GP-all"
            if key in done: continue
            acquired, _, _ = split(ms, fraction, len(measured))
            unseen = np.ones(len(measured), bool); unseen[acquired] = False
            t0 = time.perf_counter()
            out = [gp_all(measured[:, c], coords, acquired) for c in range(3)]
            pred = np.stack([o[0] for o in out], -1)
            rec = {"tag": tag, "fraction": fraction, "mask_seed": ms, "acquired": len(acquired), "method": "GP-all",
                   "seconds": time.perf_counter() - t0, "hyperparameters_const_length_noise": [o[1] for o in out],
                   **evaluate(pred, measured, truth, unseen), "key": key}
            with rec_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if args.save_predictions and ms == 0:
                np.savez_compressed(args.out / f"prediction-{tag}-{fraction:g}-GP-all.npz",
                                    prediction=pred.reshape(H, W, 3).astype("float32"), acquired=acquired)
            ref = "vs_truth_unacquired" if truth is not None else "vs_measured_unacquired"
            print(f"{key}  {rec['seconds']:.0f}s  R2={np.round(rec[ref]['r2'], 3)}", flush=True)


if __name__ == "__main__":
    main()
