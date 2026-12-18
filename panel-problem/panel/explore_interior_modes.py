"""Exploratory (linear and static; no simulation): why do the narrow interior loads B (10 x 2) and D (2 x 10) of the fourth-evaluation draft, of equal area,
receive indicators of 1.35% and 0.40% for the universal basis? Run from panel/ with one BLAS thread.
-> results/panel/explore_fresh3/review/interior_modes.json and interior_fields.npz
For each region: the omitted modal strain share carried by modes with >= 10 half-waves along y (the direction of the measured strain), the rms
participation |phi'p| of those modes, the three dominant omitted modes with their half-waves, and the fields (transverse displacement, top-surface
e_yy of the linear mode) of the dominant omitted mode. Half-waves = median number of sign changes + 1 along grid lines where the field exceeds 20%
of its maximum, in the interior [8, 40]^2.
"""
import json

import numpy as np

import explore_review_static as es
import explore_strip_mesh as m

REG = {"A": (8, 10, 8, 10), "B": (20, 30, 16, 18), "C": (32, 38, 28, 30), "D": (24, 26, 28, 38)}


def main():
    s, asm, lam, phi, G = es.modes(400)
    f, v = asm.free, es.bases()[0]
    keep = np.zeros(400, bool); keep[v] = True
    nodes = np.asarray(s.mesh.nodes); ij = np.rint(nodes[:, :2] / nodes[:, 0].max() * 48).astype(int)

    def grid(z):
        g = np.zeros((49, 49)); g[ij[:, 0], ij[:, 1]] = z[2::5]; return g

    def counts(g):
        sc = lambda a: int((np.diff(np.sign(a[np.sign(a) != 0])) != 0).sum())
        cx = [sc(g[:, j]) for j in range(8, 41) if np.abs(g[:, j]).max() > .2 * np.abs(g).max()]
        cy = [sc(g[k, :]) for k in range(8, 41) if np.abs(g[k, :]).max() > .2 * np.abs(g).max()]
        return (int(np.median(cx)) + 1 if cx else 0), (int(np.median(cy)) + 1 if cy else 0)
    hw = np.array([counts(grid(np.r_[np.zeros(0)] if False else _full(asm, phi[:, i]))) for i in range(400)]) if False else None
    full = lambda col: (lambda z: (z.__setitem__(f, col), z)[1])(np.zeros(asm.n))
    hw = np.array([counts(grid(full(phi[:, i]))) for i in range(400)])
    # element-level top-surface e_yy of the linear mode: odd part of the strain
    em = lambda z: (lambda a, b: (a[..., 1] - b[..., 1]).mean(axis=1))(*asm.gauss_strains(z, m.ct.H))
    cen = asm.coords.mean(axis=1); eij = np.rint(cen[:, :2] / nodes[:, 0].max() * 48 - .5).astype(int)
    out, fields = {"half_waves_y_threshold": 10, "regions": {}}, {}
    for r, b in REG.items():
        p = m.load_of(s, [tuple(x / 48 for x in b)])[f]; A = G * (phi.T @ p) / lam; om = np.where(keep, 0.0, A)
        top = np.argsort(-np.abs(om))[:3]; hi = hw[:, 1] >= 10; tot = (A**2).sum(); omt = (om**2).sum()
        out["regions"][r] = {"box48": b, "indicator400": float(100 * np.sqrt(omt / tot)),
                             "omitted_share_from_modes_with_y_halfwaves_ge_10_pct": float(100 * (om[hi]**2).sum() / omt),
                             "rms_participation_hi_y_modes_41_400": float(np.sqrt(np.mean((phi[:, hi & (np.arange(400) >= 40)].T @ p)**2))),
                             "rms_participation_other_modes_41_400": float(np.sqrt(np.mean((phi[:, ~hi & (np.arange(400) >= 40)].T @ p)**2))),
                             "rms_strain_sensitivity_hi_y_modes": float(np.sqrt(np.mean(G[hi & (np.arange(400) >= 40)]**2))), "rms_strain_sensitivity_other_modes": float(np.sqrt(np.mean(G[~hi & (np.arange(400) >= 40)]**2))),
                             "top": [{"mode": int(i + 1), "contribution_pct_of_norm": float(100 * abs(A[i]) / np.sqrt(tot)), "half_waves_xy": hw[i].tolist(), "hz": float(np.sqrt(lam[i]) / 2 / np.pi),
                                      "g_phi": float(G[i]), "phi_p": float(phi[:, i] @ p)} for i in top]}
        fields[f"{r}_A"] = A; fields[f"{r}_omitted"] = keep
        z = full(phi[:, top[0]]); w = grid(z); e = np.zeros((48, 48)); e[eij[:, 0], eij[:, 1]] = (em(z) - em(-z)) / 2
        fields[f"{r}_w"] = w / np.abs(w).max(); fields[f"{r}_e"] = e / np.abs(e).max()
        print(r, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in out["regions"][r].items() if k != "top"}), [t["mode"] for t in out["regions"][r]["top"]], flush=True)
    (es.OUT / "interior_modes.json").write_text(json.dumps(out, indent=1)); np.savez(es.OUT / "interior_fields.npz", hw=hw, **fields)


if __name__ == "__main__":
    es.OUT.mkdir(parents=True, exist_ok=True); main()
