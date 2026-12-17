"""Bayesian variants (Monte Carlo dropout, mean-field variational inference)
under the repeated-mask protocol of strain_study.py.

Same masks, fit/validation split, acquired-only standardization, physical-unit
residuals, frozen residual scale and ramp as the deterministic study. The
physics weight of each Bayesian model is the one selected by validation loss
for the deterministic network on the same mask (training seed 0), read from the
study records. Training follows the notebook's Bayesian recipe: 3000 epochs,
no early stopping, KL scale 1e-6, T stochastic passes at inference.

  python benchmarks/bayes_study.py outputs/strain-study-2026-12-11 --fractions 0.10
Writes <run>/bayes/records.jsonl and, for mask 0, <run>/bayes/moments-*.npz.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy import stats
from strain_pilot import Sine, residuals
from strain_study import H, W, LENGTHS, NU, experimental_field, split, scores, grid_diagnostics

CAND = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]


class DropoutSiren(nn.Module):
    """SIREN with dropout on the hidden activations; the first sine layer is deterministic."""
    def __init__(self, width=128, p=0.05):
        super().__init__()
        self.first = Sine(2, width, first=True)
        self.hidden = nn.ModuleList([Sine(width, width) for _ in range(4)])
        self.skip = nn.Linear(width, width)
        self.head = nn.Linear(width, 3)
        self.drop = nn.Dropout(p)
        nn.init.uniform_(self.head.weight, -math.sqrt(6 / width), math.sqrt(6 / width))
        nn.init.zeros_(self.head.bias)

    def forward(self, q):
        h = self.first(q)
        for i, layer in enumerate(self.hidden):
            h = layer(h) + self.skip(h) if i == 2 else layer(h)
            h = self.drop(h)
        return self.head(h)

    def kl(self):
        return 0.0


class BayesLinear(nn.Module):
    """Independent Gaussian weights; prior and initial mean follow the SIREN weight scale."""
    def __init__(self, n_in, n_out, bound, rho0=-9.0):
        super().__init__()
        self.w_mu = nn.Parameter(torch.empty(n_out, n_in).uniform_(-bound, bound))
        self.w_rho = nn.Parameter(torch.full((n_out, n_in), rho0))
        self.b_mu = nn.Parameter(torch.zeros(n_out))
        self.b_rho = nn.Parameter(torch.full((n_out,), rho0))
        self.prior_var = bound ** 2

    def forward(self, x):
        ws, bs = nn.functional.softplus(self.w_rho), nn.functional.softplus(self.b_rho)
        return nn.functional.linear(x, self.w_mu + ws * torch.randn_like(ws), self.b_mu + bs * torch.randn_like(bs))

    def kl(self):
        out = 0.0
        for mu, rho in ((self.w_mu, self.w_rho), (self.b_mu, self.b_rho)):
            var = nn.functional.softplus(rho) ** 2
            out = out + 0.5 * ((var + mu ** 2) / self.prior_var - 1.0 - torch.log(var / self.prior_var)).sum()
        return out


class VariationalSiren(nn.Module):
    def __init__(self, width=128, omega=30.0):
        super().__init__()
        self.omega = omega
        hb = math.sqrt(6 / width) / omega
        self.first = BayesLinear(2, width, 1 / 2)
        self.hidden = nn.ModuleList([BayesLinear(width, width, hb) for _ in range(4)])
        self.skip = BayesLinear(width, width, hb)
        self.head = BayesLinear(width, 3, math.sqrt(6 / width))

    def forward(self, q):
        h = torch.sin(self.omega * self.first(q))
        for i, layer in enumerate(self.hidden):
            z = torch.sin(self.omega * layer(h))
            h = z + self.skip(h) if i == 2 else z
        return self.head(h)

    def kl(self):
        return self.first.kl() + self.skip.kl() + self.head.kl() + sum(l.kl() for l in self.hidden)


def train(model, measured, coords, fit_idx, weight, device, seed, epochs=3000, kl_scale=1e-6, n_coll=2000):
    mean = measured[fit_idx].mean(0); sd = measured[fit_idx].std(0)
    target = torch.tensor(((measured - mean) / sd).astype("float32"), device=device)
    mu = torch.tensor(mean.astype("float32"), device=device); sig = torch.tensor(sd.astype("float32"), device=device)
    q_all = torch.tensor(coords, device=device); fi = torch.tensor(fit_idx, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=500, gamma=0.95)
    ema = None
    model.train()
    for epoch in range(epochs):
        opt.zero_grad()
        loss = ((model(q_all[fi]) - target[fi]) ** 2).mean()
        if weight > 0:
            pts = torch.rand(n_coll, 2, device=device)
            ex, ey, co = residuals(model, pts, mu, sig, LENGTHS, NU, "tensor")
            pen = torch.stack([(ex ** 2 + ey ** 2).mean(), (co ** 2).mean()])
            vals = pen.detach()
            if ema is None: ema = vals.clone()
            elif epoch < 200: ema = 0.99 * ema + 0.01 * vals
            loss = loss + (1 - math.exp(-epoch / 500)) * weight * 0.1 * (pen / (ema + 1e-12)).sum()
        loss = loss + kl_scale * model.kl()
        if not torch.isfinite(loss): raise RuntimeError("nonfinite loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return mu, sig, q_all


@torch.no_grad()
def moments(model, q_all, mu, sig, T, seed):
    torch.manual_seed(seed); model.train()                 # stochastic passes
    s1 = torch.zeros(len(q_all), 3, device=q_all.device); s2 = torch.zeros_like(s1)
    for _ in range(T):
        p = torch.cat([model(q_all[i:i + 16384]) for i in range(0, len(q_all), 16384)]) * sig + mu
        s1 += p; s2 += p * p
    mean = s1 / T
    std = torch.sqrt(torch.clamp(s2 / T - mean ** 2, min=0) * T / (T - 1))
    return mean.cpu().numpy().astype("float64"), std.cpu().numpy().astype("float64")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.10])
    ap.add_argument("--mask-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--passes", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=3000)
    args = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    det = {}
    for p in args.run.glob("*/records.jsonl"):
        for l in p.read_text().splitlines():
            r = json.loads(l)
            if r.get("tag") == "experimental" and r.get("train_seed") == 0 and "weight" in r and "best_val" in r:
                det[(r["fraction"], r["mask_seed"], r["weight"])] = r
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    coords = np.stack([xx, yy], -1).reshape(-1, 2).astype("float32")
    measured = experimental_field().reshape(-1, 3)
    out = args.run / "bayes"; out.mkdir(exist_ok=True)
    rec_path = out / "records.jsonl"
    done = {json.loads(l)["key"] for l in rec_path.read_text().splitlines() if l.strip()} if rec_path.exists() else set()
    for f in args.fractions:
        for ms in args.mask_seeds:
            weight = min(CAND, key=lambda w: det[(f, ms, w)]["best_val"])
            acquired, fit_idx, _ = split(ms, f, len(measured))
            unseen = np.ones(len(measured), bool); unseen[acquired] = False
            for name, cls in (("MCD", DropoutSiren), ("MFVI", VariationalSiren)):
                key = f"experimental|{f}|{ms}|{name}"
                if key in done: continue
                torch.manual_seed(0); t0 = time.perf_counter()
                model = cls().to(device)
                mu, sig, q_all = train(model, measured, coords, fit_idx, weight, device, 0, epochs=args.epochs)
                mean, std = moments(model, q_all, mu, sig, args.passes, 0)
                err = np.abs(mean - measured)[unseen]; s = std[unseen]
                rec = {"key": key, "tag": "experimental", "fraction": f, "mask_seed": ms, "method": name, "weight": weight,
                       "epochs": args.epochs, "passes": args.passes, "seconds": time.perf_counter() - t0,
                       "vs_measured_unacquired": scores(mean[unseen], measured[unseen]),
                       "vs_measured_full": scores(mean, measured),
                       "spearman_std_abs_error": [float(stats.spearmanr(s[:, c], err[:, c]).statistic) for c in range(3)],
                       "std_p05_p50_p95": [np.percentile(s[:, c], [5, 50, 95]).tolist() for c in range(3)],
                       "coverage_1sigma": (err < s).mean(0).tolist(), "coverage_2sigma": (err < 2 * s).mean(0).tolist(),
                       "rms_error_over_rms_std": (np.sqrt((err ** 2).mean(0)) / np.sqrt((s ** 2).mean(0))).tolist(),
                       "deterministic_selected_mae": det[(f, ms, weight)]["vs_measured_unacquired"]["mae"],
                       "deterministic_selected_r2": det[(f, ms, weight)]["vs_measured_unacquired"]["r2"]}
                rec["R_equil"], rec["R_compat"] = grid_diagnostics(mean.reshape(H, W, 3))
                with rec_path.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if ms == 0:
                    np.savez_compressed(out / f"moments-{f:g}-{name}.npz", mean=mean.reshape(H, W, 3).astype("float32"),
                                        std=std.reshape(H, W, 3).astype("float32"), acquired=acquired, weight=weight)
                print(key, f"w={weight:g} {rec['seconds']:.0f}s R2={np.round(rec['vs_measured_unacquired']['r2'], 3)} "
                      f"rho={np.round(rec['spearman_std_abs_error'], 2)} cov1={np.round(rec['coverage_1sigma'], 2)}", flush=True)


if __name__ == "__main__":
    main()
