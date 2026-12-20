"""Repeated-mask strain-reconstruction study on the experimental map and on a
synthetic field for which the elastic prior is exactly true.

Builds on strain_pilot.py: physical-unit residuals (tensor shear), normalization
from gradient-fitting points only, evaluation at unacquired pixels. Training
budget follows the manuscript (Adam 1e-3, decay 0.95/500, up to 5000 epochs,
validation patience 300, 2000 collocation points, residual scale frozen after
200 steps, exponential physics ramp with tau = 500).

One record per fit is appended to <out>/records.jsonl; finished keys are
skipped on restart, so several processes may be given disjoint job sets.

Examples (repository root):
  python benchmarks/strain_study.py --verify
  python benchmarks/strain_study.py --dataset experimental --out outputs/RUN/experimental \
      --weights 0 1 --mask-seeds 0 1 2 3 4 --train-seeds 0 1 2
  python benchmarks/strain_study.py --dataset synthetic --noise 0.03 --out outputs/RUN/synthetic \
      --weights 0 1 --mask-seeds 0 1 2 3 4 --train-seeds 0 1 2
  python benchmarks/strain_study.py --dataset experimental --out outputs/RUN/experimental --baselines
"""
from __future__ import annotations
import argparse, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from strain_pilot import Siren, residuals, self_test

ROOT = Path(__file__).resolve().parents[1]
PX_UM, NU, E_GPA = 0.017872741, 0.27, 150.0
H, W = 180, 400
LENGTHS = ((W - 1) * PX_UM, (H - 1) * PX_UM)
NAMES = ["e_xx", "e_yy", "e_xy"]


# ----------------------------------------------------------------- fields ---
def experimental_field():
    arrays = [np.load(ROOT / f"data/strain_{k}.npy") for k in ("exx", "eyy", "exy")]
    assert all(a.shape == (H, W) and np.isfinite(a).all() for a in arrays)
    return np.stack(arrays, -1)


def airy_terms(seed):
    """Random biharmonic Airy-function terms: edge-dislocation-like sources
    placed outside the field of view, and decaying harmonic plane waves."""
    rng = np.random.default_rng(seed)
    lx, ly = LENGTHS
    terms = []
    for _ in range(24):                                   # -D * eta * ln r about (x0, y0)
        side = rng.integers(4); margin = rng.uniform(0.3, 1.2)
        x0 = rng.uniform(0, lx) if side < 2 else (-margin if side == 2 else lx + margin)
        y0 = (-margin if side == 0 else ly + margin) if side < 2 else rng.uniform(0, ly)
        terms.append(("disl", x0, y0, rng.uniform(0, 2 * np.pi), rng.normal()))
    for _ in range(16):                                   # exp(k xi) cos(k eta + psi) (1 + c xi)
        wavelength = rng.uniform(0.5, 3.0)
        terms.append(("wave", 2 * np.pi / wavelength, rng.uniform(0, 2 * np.pi),
                      rng.uniform(0, 2 * np.pi), rng.normal(), rng.uniform(-0.3, 0.3)))
    return terms


def airy(x, y, terms):
    lx, ly = LENGTHS
    phi = torch.zeros_like(x)
    for t in terms:
        if t[0] == "disl":
            _, x0, y0, beta, amp = t
            dx, dy = x - x0, y - y0
            eta = -dx * math.sin(beta) + dy * math.cos(beta)
            phi = phi + amp * eta * 0.5 * torch.log(dx * dx + dy * dy)
        else:
            _, k, alpha, psi, amp, c = t
            ca, sa = math.cos(alpha), math.sin(alpha)
            xi = x * ca + y * sa; eta = -x * sa + y * ca
            corners = [0.0, lx * ca, ly * sa, lx * ca + ly * sa]
            xi = xi - max(corners)                         # exp(k xi) <= 1 in the field of view
            phi = phi + amp / k ** 2 * torch.exp(k * xi) * torch.cos(k * eta + psi) * (1 + c * xi)
    return phi


def synthetic_strain(q_unit, terms, scale=1.0):
    """Plane-stress strain from the Airy function at unit coordinates (N, 2).
    Differentiable, so the residual self-check can take further derivatives."""
    lx, ly = LENGTHS
    x, y = q_unit[:, 0] * lx, q_unit[:, 1] * ly
    phi = airy(x, y, terms)
    g = lambda v, s: torch.autograd.grad(v.sum(), s, create_graph=True)[0]
    px_, py_ = g(phi, x), g(phi, y)
    sxx, syy, sxy = g(py_, y), g(px_, x), -g(px_, y)      # stress / E
    return scale * torch.stack([sxx - NU * syy, syy - NU * sxx, (1 + NU) * sxy], 1)


def synthetic_field(seed=3, target_std=0.01):
    terms = airy_terms(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    q = torch.tensor(np.stack([xx, yy], -1).reshape(-1, 2), dtype=torch.float64, requires_grad=True)
    raw = synthetic_strain(q, terms).detach().numpy()
    scale = target_std / raw[:, 0].std()
    return (raw * scale).reshape(H, W, 3), terms, scale


def walls_field(seed=11, amplitude=0.2, wall_px=1.5):
    """Smooth Airy field plus chevron bands of a fixed uniaxial strain jump.

    The band term is amplitude * (m m^T) * s(x, y), with m = (-1, 2)/sqrt(5) and s a
    band indicator in [0, 1] that depends on phi = m_x x + m_y |y - y0|, so the band
    walls have normal m in the upper arm and its mirror image in the lower arm. The
    jump m m^T is a compatible (Hadamard) jump across walls with normal m only: the
    upper arm is compatible, the lower arm is not, and neither satisfies traction
    continuity under homogeneous Hooke's law. Band widths are random (0.1-0.5 um)
    and walls are tanh steps of width wall_px pixels. Returns (field, parts)."""
    smooth, _, _ = synthetic_field()
    rng = np.random.default_rng(seed)
    lx, ly = LENGTHS
    yy, xx = np.meshgrid(np.linspace(0, ly, H), np.linspace(0, lx, W), indexing="ij")
    m = np.array([-1.0, 2.0]) / np.sqrt(5.0)
    phi = m[0] * xx + m[1] * np.abs(yy - 0.5 * ly)
    edges = [phi.min() - 0.3]
    while edges[-1] < phi.max() + 0.3:
        edges.append(edges[-1] + rng.uniform(0.1, 0.5))
    w = wall_px * PX_UM
    s = np.zeros_like(phi)
    for k, e in enumerate(edges):                          # alternating up and down steps
        s += (1 if k % 2 == 0 else -1) * 0.5 * (1 + np.tanh((phi - e) / w))
    bands = amplitude * s[..., None] * np.array([m[0] ** 2, m[1] ** 2, m[0] * m[1]])
    return smooth + bands, {"smooth": smooth, "bands": bands, "indicator": s}


def load_dataset(name, noise):
    """(measured, truth or None, tag), each (H*W, 3); the noise realization is fixed per dataset and level."""
    if name == "experimental":
        return experimental_field().reshape(-1, 3), None, "experimental"
    if name == "synthetic":
        truth, base, tag = synthetic_field()[0].reshape(-1, 3), 991, f"synthetic-noise{noise:g}"
    else:
        truth, base, tag = walls_field()[0].reshape(-1, 3), 992, f"walls-noise{noise:g}"
    rng = np.random.default_rng(np.random.SeedSequence([base, int(round(noise * 1e5))]))
    sd = np.sqrt(noise / (1 - noise)) * truth.std(0)
    measured = truth + rng.normal(size=truth.shape) * sd
    return measured, truth, tag


def verify_synthetic(seed=3):
    """Autograd residuals of the analytic field, relative to its gradient scale."""
    field, terms, scale = synthetic_field(seed)

    class Analytic(nn.Module):
        def forward(self, pts):
            return synthetic_strain(pts, terms, scale)
    torch.manual_seed(0)
    q = torch.rand(400, 2, dtype=torch.float64)
    one, zero = torch.ones(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    ex, ey, co = residuals(Analytic(), q, zero, one, LENGTHS, NU, "tensor")
    q2 = q.clone().requires_grad_(True)
    s = synthetic_strain(q2, terms, scale)
    g1 = torch.autograd.grad(s.sum(), q2, create_graph=True)[0]
    g2 = torch.autograd.grad(g1.sum(), q2)[0]
    rel_eq = float(torch.sqrt((ex ** 2 + ey ** 2).mean()) / (g1 / torch.tensor(LENGTHS)).abs().mean())
    rel_co = float(torch.sqrt((co ** 2).mean()) / (g2 / torch.tensor(LENGTHS) ** 2).abs().mean())
    fd_eq, fd_co = grid_diagnostics(field)
    return {"relative_equilibrium_residual_autograd": rel_eq, "relative_compatibility_residual_autograd": rel_co,
            "finite_difference_R_equil_GPa_per_um": fd_eq, "finite_difference_R_compat_per_um2": fd_co,
            "std": field.reshape(-1, 3).std(0).tolist()}


# ------------------------------------------------------------ diagnostics ---
def grid_diagnostics(field):
    """Finite-difference residuals in the manuscript's units (GPa/um, 1/um^2)."""
    exx, eyy, exy = field[..., 0], field[..., 1], field[..., 2]
    f = E_GPA / (1 - NU ** 2)
    sxx, syy, sxy = f * (exx + NU * eyy), f * (eyy + NU * exx), E_GPA / (1 + NU) * exy
    sxx_y, sxx_x = np.gradient(sxx, PX_UM); syy_y, syy_x = np.gradient(syy, PX_UM)
    sxy_y, sxy_x = np.gradient(sxy, PX_UM)
    exx_yy = np.gradient(np.gradient(exx, PX_UM)[0], PX_UM)[0]
    eyy_xx = np.gradient(np.gradient(eyy, PX_UM)[1], PX_UM)[1]
    exy_xy = np.gradient(np.gradient(exy, PX_UM)[1], PX_UM)[0]
    eq = np.sqrt(np.mean((sxx_x + sxy_y) ** 2 + (sxy_x + syy_y) ** 2))
    co = np.sqrt(np.mean((exx_yy + eyy_xx - 2 * exy_xy) ** 2))
    return float(eq), float(co)


def scores(pred, ref):
    err = pred - ref
    ss = ((ref - ref.mean(0)) ** 2).sum(0)
    return {"r2": (1 - (err ** 2).sum(0) / ss).tolist(), "rmse": np.sqrt((err ** 2).mean(0)).tolist(),
            "mae": np.abs(err).mean(0).tolist()}


def evaluate(pred, measured, truth, unseen):
    out = {"vs_measured_unacquired": scores(pred[unseen], measured[unseen]),
           "vs_measured_full": scores(pred, measured)}
    if truth is not None:
        out["vs_truth_unacquired"] = scores(pred[unseen], truth[unseen])
        out["vs_truth_full"] = scores(pred, truth)
    out["R_equil"], out["R_compat"] = grid_diagnostics(pred.reshape(H, W, 3))
    return out


# ------------------------------------------------------------------ masks ---
def split(mask_seed, fraction, n):
    rng = np.random.default_rng(np.random.SeedSequence([mask_seed, int(round(fraction * 100000))]))
    acquired = rng.permutation(rng.choice(n, int(round(fraction * n)), replace=False))
    n_val = max(1, int(0.1 * len(acquired)))
    return acquired, acquired[n_val:], acquired[:n_val]


# -------------------------------------------------------------------- fit ---
def fit(measured, coords, fit_idx, val_idx, train_seed, weight, device,
        epochs=5000, patience=300, n_coll=2000):
    mean = measured[fit_idx].mean(0); sd = measured[fit_idx].std(0)
    target = torch.tensor(((measured - mean) / sd).astype("float32"), device=device)
    mu = torch.tensor(mean.astype("float32"), device=device); sig = torch.tensor(sd.astype("float32"), device=device)
    q_all = torch.tensor(coords, device=device)
    fi = torch.tensor(fit_idx, device=device); vi = torch.tensor(val_idx, device=device)
    torch.manual_seed(train_seed)
    model = Siren(128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.95)
    best, best_epoch, state, stale, ema = float("inf"), -1, None, 0, None
    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        loss = ((model(q_all[fi]) - target[fi]) ** 2).mean()
        if weight > 0:
            pts = torch.rand(n_coll, 2, device=device)
            ex, ey, co = residuals(model, pts, mu, sig, LENGTHS, NU, "tensor")
            pen = torch.stack([(ex ** 2 + ey ** 2).mean(), (co ** 2).mean()])
            vals = pen.detach()
            if ema is None: ema = vals.clone()
            elif epoch < 200: ema = 0.99 * ema + 0.01 * vals
            loss = loss + (1 - math.exp(-epoch / 500)) * weight * 0.1 * (pen / (ema + 1e-12)).sum()
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); model.eval()
        with torch.no_grad():
            val = float(((model(q_all[vi]) - target[vi]) ** 2).mean().cpu())
        if not math.isfinite(val): raise RuntimeError("nonfinite validation loss")
        if val < best - 1e-6:
            best, best_epoch, stale = val, epoch, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= patience: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        pred = np.concatenate([(model(q_all[i:i + 16384]) * sig + mu).cpu().numpy()
                               for i in range(0, len(measured), 16384)])
    return pred.astype("float64"), {"epochs": epoch + 1, "best_epoch": best_epoch, "best_val": best}


# -------------------------------------------------------------- baselines ---
def cs_reconstruct(channel_map, samp_mask_2d, n_iter=300, wavelet="db4"):
    """ISTA with soft thresholding in a 2D wavelet basis (as in the notebook)."""
    import pywt
    M = samp_mask_2d
    y = np.where(M, channel_map, 0.0).astype(np.float64)
    x = np.full_like(y, channel_map[M].mean())
    level = max(1, min(pywt.dwtn_max_level(channel_map.shape, wavelet), 4))
    arr0, _ = pywt.coeffs_to_array(pywt.wavedec2(y, wavelet, level=level))
    lam = 0.02 * np.abs(arr0).max()
    for _ in range(n_iter):
        x[M] = channel_map[M]
        arr, sl = pywt.coeffs_to_array(pywt.wavedec2(x, wavelet, level=level))
        arr = np.sign(arr) * np.maximum(np.abs(arr) - lam, 0.0)
        x = pywt.waverec2(pywt.array_to_coeffs(arr, sl, output_format="wavedec2"),
                          wavelet)[:channel_map.shape[0], :channel_map.shape[1]]
    x[M] = channel_map[M]
    return x


def gp_reconstruct(channel_map, coords, acquired, n_cap=1500, seed=42):
    """Matern-3/2 Gaussian process on unit coordinates, capped at n_cap points (as in the
    notebook, except that targets are standardized with the acquired points)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
    vals = channel_map.reshape(-1); idx = np.asarray(acquired)
    if len(idx) > n_cap:
        idx = np.random.RandomState(seed).choice(idx, n_cap, replace=False)
    ymu, ysd = vals[idx].mean(), vals[idx].std()          # standardized targets: the notebook's fixed
    kernel = ConstantKernel(1.0) * Matern(length_scale=0.1, nu=1.5) + WhiteKernel(noise_level=1e-1)  # noise prior
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, alpha=1e-6)       # assumed strain ~ 0.1
    gp.fit(coords[idx], (vals[idx] - ymu) / ysd)
    pred = np.concatenate([gp.predict(coords[s:s + 8000]) for s in range(0, len(coords), 8000)])
    return (pred * ysd + ymu).reshape(channel_map.shape)


# ------------------------------------------------------------------- main ---
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dataset", choices=["experimental", "synthetic", "walls"])
    ap.add_argument("--noise", type=float, default=0.03, help="synthetic: noise share of measured variance")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--mask-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--baselines", action="store_true", help="run CS and GP instead of the networks")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-predictions", action="store_true", help="keep maps for mask seed 0, train seed 0")
    args = ap.parse_args()

    if args.verify:
        self_test()
        raw_eq, raw_co = grid_diagnostics(experimental_field())
        assert abs(raw_eq - 334.76293) < 1e-3 and abs(raw_co - 54.30706) < 1e-3, (raw_eq, raw_co)
        print("finite-difference diagnostics match the rerun notebook on the measured map:", raw_eq, raw_co)
        v = verify_synthetic(); print(json.dumps(v, indent=1))
        assert v["relative_equilibrium_residual_autograd"] < 1e-9 and v["relative_compatibility_residual_autograd"] < 1e-9
        return

    device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    coords = np.stack([xx, yy], -1).reshape(-1, 2).astype("float32")
    measured, truth, tag = load_dataset(args.dataset, args.noise)
    args.out.mkdir(parents=True, exist_ok=True)
    rec_path = args.out / "records.jsonl"
    done = set()
    if rec_path.exists():
        done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines() if l.strip()}
    meta = {"tag": tag, "device": device, "torch": torch.__version__, "numpy": np.__version__,
            "python": platform.python_version(), "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "pilot_sha256": hashlib.sha256((Path(__file__).parent / "strain_pilot.py").read_bytes()).hexdigest(),
            "measured_sha256": hashlib.sha256(np.ascontiguousarray(measured).tobytes()).hexdigest(),
            "raw_diagnostics": dict(zip(["R_equil", "R_compat"], grid_diagnostics(measured.reshape(H, W, 3)))),
            "truth_diagnostics": None if truth is None else dict(zip(["R_equil", "R_compat"], grid_diagnostics(truth.reshape(H, W, 3))))}
    (args.out / f"meta-{tag}-{int(time.time())}.json").write_text(json.dumps(meta, indent=1))
    if truth is not None and not (args.out / f"field-{tag}.npz").exists():
        np.savez_compressed(args.out / f"field-{tag}.npz", truth=truth.reshape(H, W, 3), measured=measured.reshape(H, W, 3))

    def emit(key, rec):
        rec["key"] = key
        with rec_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    for fraction in args.fractions:
        for ms in args.mask_seeds:
            acquired, fit_idx, val_idx = split(ms, fraction, len(measured))
            unseen = np.ones(len(measured), bool); unseen[acquired] = False
            base = {"tag": tag, "fraction": fraction, "mask_seed": ms, "acquired": len(acquired)}
            if args.baselines:
                mask2d = (~unseen).reshape(H, W)
                for method in ("CS", "GP"):
                    key = f"{tag}|{fraction}|{ms}|{method}"
                    if key in done: continue
                    t0 = time.perf_counter()
                    chans = [cs_reconstruct(measured[:, c].reshape(H, W), mask2d) if method == "CS"
                             else gp_reconstruct(measured[:, c].reshape(H, W), coords.astype("float64"), acquired)
                             for c in range(3)]
                    pred = np.stack(chans, -1).reshape(-1, 3)
                    emit(key, {**base, "method": method, "seconds": time.perf_counter() - t0,
                               **evaluate(pred, measured, truth, unseen)})
                    print(key, flush=True)
                continue
            for w in args.weights:
                for ts in args.train_seeds:
                    key = f"{tag}|{fraction}|{ms}|{ts}|w{w:g}"
                    if key in done: continue
                    t0 = time.perf_counter()
                    pred, info = fit(measured, coords, fit_idx, val_idx, ts, w, device)
                    rec = {**base, "method": "data-only" if w == 0 else "PINN", "weight": w, "train_seed": ts,
                           "seconds": time.perf_counter() - t0, **info, **evaluate(pred, measured, truth, unseen)}
                    emit(key, rec)
                    if args.save_predictions and ms == 0 and ts == 0:
                        np.savez_compressed(args.out / f"prediction-{tag}-{fraction:g}-w{w:g}.npz",
                                            prediction=pred.reshape(H, W, 3).astype("float32"), acquired=acquired)
                    ref = "vs_truth_unacquired" if truth is not None else "vs_measured_unacquired"
                    print(f"{key}  {rec['seconds']:.0f}s  epochs={info['epochs']}  R2={np.round(rec[ref]['r2'], 3)}", flush=True)


if __name__ == "__main__":
    main()
