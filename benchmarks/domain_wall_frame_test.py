"""Can any tensor frame make the reference strain map compatible at the band
boundaries?

Across a coherent boundary with tangent t, a strain field derived from a
continuous displacement must keep the tangential component t.E.t continuous.
The detector-to-scan rotation of this dataset was not calibrated, so the test
scans a rotation phi (and a handedness flip, which changes the sign of e_xy)
between the tensor frame and the image frame and reports, for each arm of the
chevron, the fraction of the strain jump that is tangential:

    ratio = sum w (d_n E_tt)^2 / sum w (|d_n E|_F)^2      (0 = compatible)

Usage (repository root):
    /opt/anaconda3/envs/pinns/bin/python benchmarks/domain_wall_frame_test.py
"""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import gaussian_filter as gf

root = Path(__file__).resolve().parents[1]
out = root / "outputs/journal-assets-2026-12-11"
out.mkdir(parents=True, exist_ok=True)
exx, eyy, exy = [np.load(root / f"data/strain_{k}.npy") for k in ("exx", "eyy", "exy")]


def run(smooth, rho=4.0, coherence=0.6, border=8):
    a, b, c = [gf(v, smooth) for v in (exx, eyy, exy)]
    g = {k: np.gradient(v) for k, v in dict(a=a, b=b, c=c).items()}   # (d/dy, d/dx); x = columns
    wts = (("a", 1), ("b", 1), ("c", 2))                               # Frobenius weights
    Jxx = gf(sum(w * g[k][1] ** 2 for k, w in wts), rho)
    Jyy = gf(sum(w * g[k][0] ** 2 for k, w in wts), rho)
    Jxy = gf(sum(w * g[k][1] * g[k][0] for k, w in wts), rho)
    ang = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)                         # boundary-normal angle
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-30)
    nx, ny = np.cos(ang), np.sin(ang)
    tx, ty = -ny, nx
    w = (Jxx + Jyy) * (coh > coherence)
    w[:border] = 0; w[-border:] = 0; w[:, :border] = 0; w[:, -border:] = 0
    da, db, dc = [nx * g[k][1] + ny * g[k][0] for k in "abc"]          # normal derivatives
    tot = da ** 2 + db ** 2 + 2 * dc ** 2
    arms = {"normal_positive": (w > 0) & (ang > 0), "normal_negative": (w > 0) & (ang < 0)}
    res = {"smoothing_px": smooth, "pixels": {k: int(m.sum()) for k, m in arms.items()}, "arms": {}}
    curves = {}
    for name, m in arms.items():
        wm = w[m]
        mean_normal = 0.5 * np.degrees(np.arctan2((np.sin(2 * ang[m]) * wm).sum(), (np.cos(2 * ang[m]) * wm).sum()))
        M = np.array([[(d1[m] * d2[m] * wm).sum() for d2 in (da, db, dc)] for d1 in (da, db, dc)])
        ev, evec = np.linalg.eigh(M)
        v = evec[:, -1] / np.abs(evec[:, -1]).max()
        entry = {"mean_normal_deg": float(mean_normal),
                 "dominant_jump_dexx_deyy_dexy": [float(x) for x in v],
                 "dominant_jump_explained": float(ev[-1] / ev.sum())}
        for flip in (1, -1):
            r = []
            for deg in range(180):
                p = np.radians(deg)
                u = np.cos(p) * tx + np.sin(p) * ty
                q = -np.sin(p) * tx + np.cos(p) * ty
                dtt = u * u * da + q * q * db + 2 * u * q * flip * dc
                r.append(float((dtt[m] ** 2 * wm).sum() / (tot[m] * wm).sum()))
            r = np.array(r); curves[(name, flip)] = r
            entry[f"shear_sign_{flip:+d}"] = {"as_exported_0deg": float(r[0]), "min": float(r.min()),
                                              "min_at_deg": int(r.argmin()), "max": float(r.max())}
        res["arms"][name] = entry
    res["best_single_frame"] = {}
    for flip in (1, -1):
        worst = np.maximum(curves[("normal_positive", flip)], curves[("normal_negative", flip)])
        i = int(worst.argmin())
        res["best_single_frame"][f"shear_sign_{flip:+d}"] = {
            "deg": i, "normal_positive": float(curves[("normal_positive", flip)][i]),
            "normal_negative": float(curves[("normal_negative", flip)][i])}
    return res


results = [run(s) for s in (1.0, 1.5, 2.5)]
(out / "domain-wall-frame-test.json").write_text(json.dumps(results, indent=1))
for r in results:
    print(f"smoothing {r['smoothing_px']} px, pixels {r['pixels']}")
    for name, e in r["arms"].items():
        print(f"  {name}: normal {e['mean_normal_deg']:.1f} deg, jump {np.round(e['dominant_jump_dexx_deyy_dexy'], 2)}"
              f" ({e['dominant_jump_explained']:.2f}); as exported {e['shear_sign_+1']['as_exported_0deg']:.3f}")
    print("  best single frame:", r["best_single_frame"])
