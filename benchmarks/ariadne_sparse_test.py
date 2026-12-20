"""Feasibility test: Ariadne (Lingsch et al., arXiv:2612.19893) as a zero-shot interpolator of sparse strain maps.

Each strain component at the acquired probe positions is normalised with the mean and standard deviation of those
positions, encoded by Ariadne's pretrained tokenizer (one 23-bit token per adaptive quadtree leaf built on the acquired
positions), and decoded at every pixel of the map. Scores are at unacquired pixels against the measured map, with the
masks of strain_study.py, so they compare directly with Table 2 and Supplementary Table S10.

Settings:
  quant  the encoder's tokens (Ariadne's standard reconstruction)
  cont   the encoder's continuous embedding, no quantization (upper bound of the zero-shot tokenizer)
  opt    the continuous embedding optimised through the frozen decoder (Adam, L1) to fit the network's training
         points of the mask, the step chosen by L1 on its validation points (as the networks' early stopping)
  full   sanity check: encode and decode all pixels (no interpolation), reconstruction error only

usage: python ariadne_sparse_test.py <Ariadne repo> <out.jsonl> [--fractions 0.01,0.1] [--masks 0,1,2,3,4]
                                     [--n-max 32] [--device cpu]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from strain_study import H, W, experimental_field, scores, split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("out")
ap.add_argument("--fractions", default="0.01,0.05,0.1,0.25,0.5,0.75")
ap.add_argument("--masks", default="0,1,2,3,4")
ap.add_argument("--n-max", type=int, default=32)
ap.add_argument("--device", default="cpu")
ap.add_argument("--settings", default="quant,cont")
ap.add_argument("--full-check", action="store_true")
ap.add_argument("--opt-steps", type=int, default=300)
ap.add_argument("--opt-lr", type=float, default=0.01)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve()))

from ariadne.dataloader.pointcloud_patches import canonical  # noqa: E402
from ariadne.joint.mixture import prepare  # noqa: E402
from ariadne.joint.model import build_from_checkpoint  # noqa: E402
from ariadne.joint.patch_cache import bbox, build_patch_cache  # noqa: E402
from ariadne.joint.pou_cache import leaves_geometry_cached  # noqa: E402
from ariadne.joint.windows import KNN, OVERLAP, collate_windows, finish, window_edges  # noqa: E402
from ariadne.dataloader.region_patches import pou_pairs  # noqa: E402
from ariadne.model.mixed_precision import precision_mode  # noqa: E402

dev = torch.device(a.device)
ck = torch.load(Path(a.repo) / "weights/ariadne_final.pt", map_location="cpu", weights_only=False)
model = build_from_checkpoint(ck, dev)
model.eval()
PREC = "bf16" if dev.type == "cuda" else "fp32"

yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
ALL = np.stack([xx.ravel(), yy.ravel()], -1)          # pixel coordinates (x, y), the map's own frame
measured = experimental_field().reshape(-1, 3).astype(np.float64)


def owner(Y, center, half, depth):
    """Leaf containing each query, else the leaf of smallest |y - c|_inf / h (as Ariadne's end_to_end_compression)."""
    from scipy.spatial import cKDTree
    best = np.full(len(Y), -1, np.int64)
    bd = np.full(len(Y), np.inf)
    for lev in np.unique(depth):
        sel = np.flatnonzero(depth == lev)
        h = float(half[sel].max())
        d, j = cKDTree(center[sel]).query(Y, 1, p=np.inf)
        dn = d / h
        m = dn < bd
        best[m], bd[m] = sel[j[m]], dn[m]
    return best, bd


class Coder:
    """Leaves on the carrier points; encode carrier values; decode at any query set."""

    def __init__(self, pts, n_max):
        lc = build_patch_cache(pts, (n_max,), 8, 12, KNN, key="strain")[(n_max, 0)]
        self.center, self.half = np.asarray(lc.center, np.float64), np.asarray(lc.half, np.float64)
        self.depth, self.count = np.asarray(lc.depth), np.asarray(lc.count, np.int64)
        L = len(self.center)
        lv = dict(src=np.asarray(lc.edge_src, np.int64), dst=lc.dst(), center=self.center, half=self.half)
        edges = window_edges(lv, np.arange(L), np.ones(L, bool))
        n_slots = max(int(n_max), int(self.count.max()))
        pos, mask, self.idx = canonical(pts, lc.to_cells(), n_slots, leaves=np.arange(L))
        self.geo = leaves_geometry_cached(pos, mask, self.idx, self.center, self.half, self.depth, self.count, pts,
                                          OVERLAP, KNN, pairs=None, edges=edges)
        self.extent = bbox(pts)[1]
        self.L = L

    def queries(self, Y):
        own, dn = owner(Y, self.center, self.half, self.depth)
        p_pt, p_leaf, p_u, p_own = pou_pairs(Y, self.center, self.half, self.depth, OVERLAP, own=own)
        return dict(p_pt=p_pt, p_leaf=p_leaf, p_u=p_u, p_own=p_own, q_leaf=own, q_slot=np.zeros(len(Y), np.int64),
                    q_gidx=np.zeros(len(Y), np.int64), n_q=len(Y)), float((dn > 1 + 1e-9).mean())

    def batch(self, vals, q=None):
        geo = self.geo if q is None else dict(self.geo, **q)
        w = finish(geo, self.idx, np.asarray(vals, np.float32), 0.0, dict(ds="strain", field="e"), extent=self.extent)
        return prepare(collate_windows([w]), dev)

    @torch.no_grad()
    def encode(self, vals):
        b = self.batch(vals)
        with precision_mode(PREC, dev):
            tk = model.tokens(b, use_ctx=(model.phase == "B"))
        return tk

    @torch.no_grad()
    def decode(self, z, vals, q):
        b = self.batch(vals, q)
        with precision_mode(PREC, dev):
            out, _ = model.decode_ctx(z, b, chunk=1 << 16)
        return out.double().cpu().numpy().ravel()


def continuous(tk):
    """The encoder's continuous embedding as eval_joint.py --bypass-quant feeds it to the decoder."""
    return to_latent(tk["zpre"].float())


def to_latent(z):
    import torch.nn.functional as F
    tok = model.tok

    def fsq_cont(q, v):
        return q.bound(v * q.scale) / (q._levels // 2) / q.scale
    zm, za = z[:, : tok.nm], z[:, tok.nm:]
    mq = tok.morph_q
    m = F.normalize(zm, dim=-1, eps=1e-6) / mq.scale if hasattr(mq, "embed") else fsq_cont(mq, zm)
    return torch.cat([m * tok.fsq_scale, fsq_cont(tok.amp_q, za) * tok.amp_scale], dim=-1)


def optimise(cd, z0, vals, fit_rows, val_rows, q_fit, q_val):
    """Adam on the pre-quantization code through the frozen decoder: L1 at the fit points, best step by L1 at the
    validation points. -> (latent, info)"""
    zp = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([zp], lr=a.opt_lr)
    bf, bv = cd.batch(vals, q_fit), cd.batch(vals, q_val)
    tf = torch.as_tensor(vals[fit_rows], dtype=torch.float32, device=dev)
    tv = torch.as_tensor(vals[val_rows], dtype=torch.float32, device=dev)
    best = (np.inf, 0, to_latent(zp).detach())
    for step in range(a.opt_steps + 1):
        with torch.no_grad():
            ev = float((model.decode_ctx(to_latent(zp), bv, chunk=1 << 16)[0].float() - tv).abs().mean())
        if ev < best[0]:
            best = (ev, step, to_latent(zp).detach().clone())
        if step == a.opt_steps:
            break
        opt.zero_grad()
        loss = (model.decode_ctx(to_latent(zp), bf, chunk=1 << 16)[0].float() - tf).abs().mean()
        loss.backward()
        opt.step()
    return best[2], dict(best_step=best[1], best_val=best[0])


def run(acq, settings, fit=None, val=None):
    """-> {setting: prediction (H*W, 3)}, info"""
    car = ALL[acq]
    cd = Coder(car, a.n_max)
    q, outside = cd.queries(ALL)
    pred = {s: np.zeros((H * W, 3)) for s in settings}
    info_opt = []
    if "opt" in settings:
        pos = {int(g): k for k, g in enumerate(acq)}
        fit_rows = np.array([pos[int(g)] for g in fit]); val_rows = np.array([pos[int(g)] for g in val])
        q_fit, _ = cd.queries(car[fit_rows]); q_val, _ = cd.queries(car[val_rows])
    for c in range(3):
        v = measured[acq, c]
        mu, sd = v.mean(), v.std() + 1e-12
        z = (v - mu) / sd
        tk = cd.encode(z)
        for s in settings:
            if s == "opt":
                zz, io = optimise(cd, tk["zpre"].float(), z, fit_rows, val_rows, q_fit, q_val)
                info_opt.append(io)
            else:
                zz = tk["z"].float() if s == "quant" else continuous(tk)
            if zz is None:
                raise SystemExit(f"no continuous embedding in model.tokens' output: keys {sorted(tk)}")
            pred[s][:, c] = cd.decode(zz, z, q) * sd + mu
    info = dict(leaves=cd.L, carriers=len(acq), outside=outside)
    if info_opt:
        info["opt"] = info_opt
    return pred, info


out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
settings = a.settings.split(",")
with out.open("a") as fh:
    if a.full_check:
        t0 = time.perf_counter()
        pred, info = run(np.arange(H * W), ["quant"])
        sc = scores(pred["quant"], measured)
        rel = (np.abs(pred["quant"] - measured).sum(0) / np.abs(measured - measured.mean(0)).sum(0)).tolist()
        rec = dict(setting="full", fraction=1.0, **info, scores=sc, rel_l1_centered=rel, seconds=time.perf_counter() - t0)
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        print("full", np.round(sc["mae"], 5), "r2", np.round(sc["r2"], 3), info, flush=True)
    for f in [float(x) for x in a.fractions.split(",")]:
        for ms in [int(x) for x in a.masks.split(",")]:
            acquired, fit_idx, val_idx = split(ms, f, H * W)   # the networks' training + validation points = acquired
            unseen = np.ones(H * W, bool); unseen[acquired] = False
            t0 = time.perf_counter()
            pred, info = run(np.sort(acquired), settings, fit_idx, val_idx)
            for s in settings:
                sc = scores(pred[s][unseen], measured[unseen])
                rec = dict(setting=s, fraction=f, mask_seed=ms, **info, vs_measured_unacquired=sc,
                           seconds=time.perf_counter() - t0)
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                print(f, ms, s, "MAE", np.round(sc["mae"], 5), "r2", np.round(sc["r2"], 3), info,
                      f"{time.perf_counter() - t0:.1f}s", flush=True)
            if ms == 0:
                np.savez_compressed(out.parent / f"ariadne-pred-{f:g}.npz", **{s: pred[s].reshape(H, W, 3).astype("float32")
                                                                              for s in settings}, acquired=acquired)
