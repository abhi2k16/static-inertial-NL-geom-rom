"""Exploratory (linear; no simulation): spatial resolution of the modes that matter for the strain. Run from panel/.   python explore_mode_resolution.py
-> results/panel/explore_fresh3/review/mode_resolution.json (and modes96.npz, the transverse displacement of 450 modes on the 49 x 49 common nodes)
Modes 1-400 of the 48 x 48 mesh against modes 1-450 of the 96 x 96 mesh (the 49 x 49 nodes of the coarse mesh are nodes of the fine mesh):
  - fraction of each coarse mode's transverse displacement (on the common nodes) that lies in the span of the fine modes within +-5% of its frequency
    (a subspace comparison that does not need one-to-one matching), and the best single MAC;
  - relative frequency difference of the best-matching fine mode;
  - elements per half-wave along the direction with more half-waves, for the modes that dominate the omitted strain of the loads B, D (draft fourth
    evaluation) and R37 (load-aware basis, 200 candidate modes).
Bending, membrane and shear energy fractions are not computed here.
"""
import json
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

import explore_review_static as es
import explore_strip_mesh as m
from panel3_set import PAIRS48

OUT = es.OUT


def wgrid(asm, s, cols, n):
    nodes = np.asarray(s.mesh.nodes); ij = np.rint(nodes[:, :2] / nodes[:, 0].max() * n).astype(int)
    out = np.zeros((cols.shape[1], n + 1, n + 1))
    for k in range(cols.shape[1]):
        z = np.zeros(asm.n); z[asm.free] = cols[:, k]; out[k, ij[:, 0], ij[:, 1]] = z[2::5]
    return out


def main():
    f96 = OUT / "modes96.npz"
    s48, asm48, lam48, phi48, G48 = es.modes(400)
    w48 = wgrid(asm48, s48, phi48, 48)
    if f96.exists():
        d = np.load(f96); lam96, W96 = d["lam"], d["w"]
    else:
        s96, asm96, _ = m.setup(96)
        K = asm96.tangent(np.zeros(asm96.n))
        lam96, phi96 = eigsh(K, k=450, M=asm96.M, sigma=0.0, which="LM", ncv=540, tol=1e-9, v0=np.random.default_rng(31).normal(size=len(asm96.free)))
        o = np.argsort(lam96); lam96, phi96 = lam96[o], phi96[:, o]
        W96 = wgrid(asm96, s96, phi96, 96)[:, ::2, ::2]
        np.savez(f96, lam=lam96, w=W96)
    A = w48[:, 8:41, 8:41].reshape(400, -1); B = W96[:, 8:41, 8:41].reshape(450, -1)       # interior common nodes (clear of the clamped edges)
    A = A / np.linalg.norm(A, axis=1, keepdims=True); B = B / np.linalg.norm(B, axis=1, keepdims=True)
    mac = (A @ B.T)**2
    f48, f96h = np.sqrt(lam48) / 2 / np.pi, np.sqrt(lam96) / 2 / np.pi
    rec = {"best_mac": mac.max(axis=1).tolist(), "best_j": (mac.argmax(axis=1) + 1).tolist(), "freq_diff_pct": [], "subspace": []}
    for i in range(400):
        win = np.where(np.abs(f96h - f48[i]) < .05 * f48[i])[0]
        Q, _ = np.linalg.qr(B[win].T); rec["subspace"].append(float(np.linalg.norm(Q.T @ A[i])**2))
        j = int(mac[i].argmax()); rec["freq_diff_pct"].append(float(100 * (f96h[j] / f48[i] - 1)))
    sub, fd, bm = np.array(rec["subspace"]), np.array(rec["freq_diff_pct"]), np.array(rec["best_mac"])
    out = {"modes_48": 400, "modes_96": 450, "frequency_96_last_hz": float(f96h[-1]), "frequency_48_last_hz": float(f48[-1]),
           "groups": {f"{a}-{b}": {"n": int(b - a + 1), "median_subspace_overlap": float(np.median(sub[a - 1:b])), "min_subspace_overlap": float(sub[a - 1:b].min()),
                                   "median_best_mac": float(np.median(bm[a - 1:b])), "median_freq_diff_pct": float(np.median(fd[a - 1:b])), "max_abs_freq_diff_pct": float(np.abs(fd[a - 1:b]).max())}
                      for a, b in ((1, 40), (41, 100), (101, 200), (201, 300), (301, 400))},
           "modes_with_subspace_overlap_above_0.9": int((sub > .9).sum()), "modes_with_subspace_overlap_above_0.5": int((sub > .5).sum()), "dominant": {}}
    v, _ = es.bases(); keepv = np.zeros(400, bool); keepv[v] = True
    nodes = np.asarray(s48.mesh.nodes); ij = np.rint(nodes[:, :2] / nodes[:, 0].max() * 48).astype(int)
    def hw(i):
        g = w48[i]; sc = lambda a: int((np.diff(np.sign(a[np.sign(a) != 0])) != 0).sum())
        cx = [sc(g[:, j]) for j in range(8, 41) if np.abs(g[:, j]).max() > .2 * np.abs(g).max()]; cy = [sc(g[k, :]) for k in range(8, 41) if np.abs(g[k, :]).max() > .2 * np.abs(g).max()]
        return (int(np.median(cx)) + 1 if cx else 0), (int(np.median(cy)) + 1 if cy else 0)
    cases = {"B": ((20, 30, 16, 18), keepv), "D": ((24, 26, 28, 38), keepv), "R37 load-aware 64 from 200": (None, None)}
    A37 = np.load(es.OUT.parent / "screen_mesh" / "A_48_R37.npz"); keepL = np.zeros(400, bool); keepL[np.flatnonzero(A37["load_aware"])] = True
    for name, (b, kp) in cases.items():
        if name.startswith("R37"):
            Ai, kp = A37["A"], keepL
        else:
            p = m.load_of(s48, [tuple(x / 48 for x in b)])[asm48.free]; Ai = G48 * (phi48.T @ p) / lam48
        top = np.argsort(-np.where(kp, 0, np.abs(Ai)))[:6]
        out["dominant"][name] = [{"mode": int(i + 1), "hz": float(f48[i]), "half_waves_xy": list(hw(i)), "elements_per_half_wave": float(48 / max(hw(i))), "subspace_overlap": float(sub[i]),
                                  "best_mac": float(bm[i]), "freq_diff_pct": float(fd[i])} for i in top]
        print(name, [(d["mode"], d["half_waves_xy"], round(d["elements_per_half_wave"], 2), round(d["subspace_overlap"], 2), round(d["freq_diff_pct"], 2)) for d in out["dominant"][name]], flush=True)
    for k, g in out["groups"].items():
        print(k, {a: round(x, 3) for a, x in g.items()})
    print("above 0.9:", out["modes_with_subspace_overlap_above_0.9"], "above 0.5:", out["modes_with_subspace_overlap_above_0.5"])
    (OUT / "mode_resolution.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
