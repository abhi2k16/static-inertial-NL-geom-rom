"""EXPLORATORY (post-scoring, not part of the frozen protocol): step 2 of the static-method improvement study.

Can static/linear enrichment of Arm B's 40-mode transverse basis remove its linear span deficit (explore_linear.py: misses R4, R11-R14
have linear-history errors 1.2-2.4%, passes <= 0.67%)? Candidate directions use NO release data: higher FE modes, residual load-dependent
Ritz vectors (modal truncation augmentation) from a generic footprint library, and strain-side vectors. R1-R16 are used only to score.

    python explore_enrich.py prepare     -> results/panel/explore/enrich/prepare.npz  (200 FE modes, exact linear strain gradient g,
                                            linear static responses to the library cells)
    python explore_enrich.py candidates  -> candidates.npz (named candidate direction sets)
    python explore_enrich.py screen      -> screen.json (linear release + linear history errors of every basis variant on R1-R16)

Library: unit-resultant pressure on every 1/6-panel cell and every 1/12-panel cell (consistent nodal loads, as the releases), excluding
cells overlapping the strain patch (releases never load it). Cells are generic; none equals an R1-R16 footprint.
"""
import json
import sys
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import H
import rule_panel as rp
import condensed_rom as cr
from panel_fast import factor
from startstate_check import load_of

OUT = ct.OUT / "explore" / "enrich"
LIN = ct.OUT / "explore" / "linear"
MODEL = ct.OUT / "models" / "armB_model.npz"
N_MODES = 200


def overlaps(box, other):
    return box[0] < other[1] and other[0] < box[1] and box[2] < other[3] and other[2] < box[3]


def library_boxes():
    boxes = []
    for n in (6, 12):
        for i in range(n):
            for j in range(n):
                b = (i / n, (i + 1) / n, j / n, (j + 1) / n)
                if not overlaps(b, ct.STR):
                    boxes.append(b)
    return boxes


def strain_gradient(p, mask):
    """Exact gradient (free DOFs) of the linear part of patch e_yy: unit vectors on the DOFs of the strain-patch elements."""
    nodes = np.unique(np.concatenate([np.asarray(c) for c, m in zip(p.s.mesh.elements, mask) if m]))
    dofs_full = (5 * nodes[:, None] + np.arange(5)).ravel()
    pos = {d: i for i, d in enumerate(p.f)}
    idx = np.array([pos[d] for d in dofs_full if d in pos])
    U = np.zeros((len(idx), p.asm.n))
    U[np.arange(len(idx)), p.f[idx]] = 1.0
    jl = 0.5 * (p.asm.surface_strain(U, mask, H)[:, 1] - p.asm.surface_strain(-U, mask, H)[:, 1])
    g = np.zeros(len(p.f)); g[idx] = jl
    return g


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = rp.Panel()
    mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
    g = strain_gradient(p, mask)
    # check g against the strain routine on random fields
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, len(p.f))) * 1e-6
    U = np.zeros((3, p.asm.n)); U[:, p.f] = X
    jl = 0.5 * (p.asm.surface_strain(U, mask, H)[:, 1] - p.asm.surface_strain(-U, mask, H)[:, 1])
    g_check = float(np.max(np.abs(X @ g - jl)) / np.max(np.abs(jl)))
    c = time.process_time()
    lam, phi = eigsh(p.K, k=N_MODES, M=p.M, sigma=0.0, which="LM")
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    phi = phi * np.sign(phi[np.abs(phi).argmax(axis=0), np.arange(N_MODES)])
    cpu_eig = time.process_time() - c
    boxes = library_boxes()
    P = np.column_stack([load_of(p.s, [b])[p.f] for b in boxes])
    c = time.process_time()
    U_lib = factor(p.K).solve(P)
    cpu_lib = time.process_time() - c
    np.savez(OUT / "prepare.npz", lam=lam, phi=phi, g=g, U_lib=U_lib, P_lib=P, boxes=np.array(boxes))
    rec = {"exploratory": True, "n_modes": N_MODES, "hz_1_40_200": [float(np.sqrt(lam[i]) / 2 / np.pi) for i in (0, 39, N_MODES - 1)],
           "g_check_rel": g_check, "g_nonzero": int(np.count_nonzero(g)), "n_library": len(boxes),
           "cpu_eig_s": cpu_eig, "cpu_lib_s": cpu_lib, "cpu_total_s": time.process_time() - c0}
    (OUT / "prepare.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


class Cond:
    """Linear condensed operators in the transverse space (in-plane field slaved: a = -K_aa^-1 K_at w), as Arm B."""
    def __init__(self):
        p = rp.Panel()
        self.p = p
        d = np.load(MODEL)
        self.cm = cr.Condensed(p, d["basis"])
        self.T40 = self.cm.T
        cm = self.cm
        self.Kat = p.K[cm.ia][:, cm.it]
        self.Kta = p.K[cm.it][:, cm.ia]
        self.Ktt = p.K[cm.it][:, cm.it]
        self.Maa = p.M[cm.ia][:, cm.ia]
        self.Mtt = cm.Mtt

    def slave(self, W):
        return -self.cm.Kaa.solve(np.asarray(self.Kat @ W))

    def Kc(self, W):
        return np.asarray(self.Ktt @ W) + np.asarray(self.Kta @ self.slave(W))

    def Mc(self, W):
        A = self.slave(W)
        return np.asarray(self.Mtt @ W) - np.asarray(self.Kta @ self.cm.Kaa.solve(np.asarray(self.Maa @ A)))

    def g_c(self, g):
        return g[self.cm.it] - np.asarray(self.Kta @ self.cm.Kaa.solve(g[self.cm.ia]))

    def residual(self, W, T):
        return W - T @ (T.T @ np.asarray(self.Mtt @ W))

    def energy_pod(self, R):
        G = R.T @ self.Kc(R)
        G = 0.5 * (G + G.T)
        s, V = np.linalg.eigh(G)
        o = np.argsort(s)[::-1]
        s, V = s[o], V[:, o]
        keep = s > 1e-12 * s[0]
        return R @ (V[:, keep] / np.sqrt(s[keep])), s[keep]


def candidates():
    c0 = time.process_time()
    C = Cond()
    it = C.cm.it
    d = np.load(OUT / "prepare.npz")
    phi, g, U_lib = d["phi"], d["g"], d["U_lib"]
    M = C.p.M
    # library shapes normalized to unit linear strain energy
    U_lib = U_lib / np.sqrt(np.einsum("ij,ij->j", U_lib, np.asarray(C.p.K @ U_lib)))
    W_lib = U_lib[it]
    out = {}
    # C1: higher FE modes 41..200 in order (transverse parts)
    out["modes"] = phi[it, 40:]
    # C2: modes 41..200 ranked by library strain participation sqrt(sum_l (g.phi_i)^2 (phi_i' M u_l)^2)
    part = phi.T @ np.asarray(M @ U_lib)                                   # (200, n_lib)
    score = np.abs(g @ phi)[:, None] * np.abs(part)
    rank = 40 + np.argsort(-np.sqrt((score[40:] ** 2).sum(axis=1)))
    out["ranked"] = phi[it][:, rank]
    # C3: residual load-dependent Ritz vectors (level 1), energy POD
    R1 = C.residual(W_lib, C.T40)
    out["mta"], s1 = C.energy_pod(R1)
    # C4: levels 1 + 2 (K^-1 M applied to the slaved full field of each library shape), joint energy POD
    X = np.zeros((len(C.p.f), W_lib.shape[1])); X[it] = W_lib; X[C.cm.ia] = C.slave(W_lib)
    W2 = factor(C.p.K).solve(np.asarray(M @ X))[it]
    W2 = W2 / np.sqrt(np.einsum("ij,ij->j", W2, C.Kc(W2)))
    out["mta12"], s12 = C.energy_pod(np.hstack([R1, C.residual(W2, C.T40)]))
    # C5: strain-side (output) vectors: K^-1 g and K^-1 M K^-1 g, transverse parts, residual
    lu = factor(C.p.K)
    y1 = lu.solve(g)
    y2 = lu.solve(np.asarray(M @ y1))
    out["strain_side"], _ = C.energy_pod(C.residual(np.column_stack([y1[it], y2[it]]), C.T40))
    np.savez(OUT / "candidates.npz", **out, rank=rank)
    rec = {"exploratory": True, "sets": {k: int(v.shape[1]) for k, v in out.items()},
           "ranked_first_20_mode_numbers": (rank[:20] + 1).tolist(),
           "mta_energy_share_first_4_8_16": [float(s1[:k].sum() / s1.sum()) for k in (4, 8, 16)],
           "mta12_energy_share_first_4_8_16": [float(s12[:k].sum() / s12.sum()) for k in (4, 8, 16)],
           "cpu_s": time.process_time() - c0}
    (OUT / "candidates.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


DT, EVERY, N_STEPS = 15.625e-6 / 16, 16, 20480
CASES = [f"R{i}" for i in range(1, 17)]
MISSES = ["R4", "R11", "R12", "R13", "R14"]


def orthonormal(C, B):
    G = B.T @ np.asarray(C.Mtt @ B)
    G = 0.5 * (G + G.T)
    s, V = np.linalg.eigh(G)
    keep = s > 1e-10 * s.max()
    return B @ (V[:, keep] / np.sqrt(s[keep]))


def linear_rom(C, T, W0, gc):
    """Linear condensed ROM on basis T (M_tt-orthonormal): Newmark from rest, eta0 = T' M_tt w0; returns j (n_rec, n_cases), max Hz."""
    K = T.T @ C.Kc(T); K = 0.5 * (K + K.T)
    M = T.T @ C.Mc(T); M = 0.5 * (M + M.T)
    h = T.T @ gc
    E = T.T @ np.asarray(C.Mtt @ W0)
    c0, c1 = 4.0 / DT**2, 4.0 / DT
    Keff_inv = np.linalg.inv(K + c0 * M)
    x, v = E.copy(), np.zeros_like(E)
    a = -np.linalg.solve(M, K @ x)
    rec = [h @ x]
    for k in range(1, N_STEPS + 1):
        x_new = Keff_inv @ (M @ (c0 * x + c1 * v + a))
        a_new = c0 * (x_new - x) - c1 * v - a
        v = v + 0.5 * DT * (a + a_new)
        x, a = x_new, a_new
        if k % EVERY == 0:
            rec.append(h @ x)
    from scipy.linalg import eigh
    lam = eigh(K, M, eigvals_only=True)
    return np.array(rec), float(np.sqrt(max(lam.max(), 0)) / 2 / np.pi)


def screen():
    import panel_cases as pc
    c0 = time.process_time()
    C = Cond()
    it = C.cm.it
    d = np.load(OUT / "prepare.npz")
    cand = np.load(OUT / "candidates.npz")
    gc = C.g_c(d["g"])
    states, _ = pc.load("fresh")
    W0 = np.column_stack([states[c][C.p.f][it] for c in CASES])
    J = {c: np.load(LIN / f"lin_{c}.npz")["j_fe"] for c in CASES}
    T40 = C.T40
    # fixed-size variants: residual Ritz vectors against the first 36 / 32 base directions
    U_lib = d["U_lib"] / np.sqrt(np.einsum("ij,ij->j", d["U_lib"], np.asarray(C.p.K @ d["U_lib"])))
    fixed = {}
    for m, k in ((36, 4), (32, 8)):
        Tm = T40[:, :m]
        R, _ = C.energy_pod(C.residual(U_lib[it], Tm))
        fixed[f"M{m}+mta{k}"] = np.hstack([Tm, R[:, :k]])
    variants = {"M40 (Arm B)": T40}
    for k in (4, 8, 16, 24, 40, 60, 160):
        variants[f"M40+modes{k}"] = np.hstack([T40, cand["modes"][:, :k]])
    for k in (4, 8, 16, 24):
        variants[f"M40+ranked{k}"] = np.hstack([T40, cand["ranked"][:, :k]])
    for k in (4, 8, 16, 24, 40):
        variants[f"M40+mta{k}"] = np.hstack([T40, cand["mta"][:, :k]])
    for k in (4, 8, 16, 24):
        variants[f"M40+mta12_{k}"] = np.hstack([T40, cand["mta12"][:, :k]])
    for k in (3, 7, 15):
        variants[f"M40+strain1+mta{k}"] = np.hstack([T40, cand["strain_side"][:, :1], cand["mta"][:, :k]])
    variants.update(fixed)
    rows = {}
    for name, B in variants.items():
        c = time.process_time()
        T = orthonormal(C, B)
        j, fmax = linear_rom(C, T, W0, gc)
        per = {}
        for i, case in enumerate(CASES):
            jf = J[case]; pk = np.abs(jf).max()
            per[case] = {"hist": float(100 * np.sqrt(np.mean((j[:, i] - jf) ** 2)) / pk), "release": float(100 * (j[0, i] - jf[0]) / pk)}
        hist = [per[c]["hist"] for c in CASES]
        rows[name] = {"size": int(T.shape[1]), "max_hz": fmax, "per_release": per,
                      "misses_hist": [per[c]["hist"] for c in MISSES], "max_hist": max(hist),
                      "n_hist_below_0p5": int(sum(h < 0.5 for h in hist)), "n_hist_below_1": int(sum(h < 1.0 for h in hist)),
                      "cpu_s": time.process_time() - c}
        r = rows[name]
        print(f"{name:22} n={r['size']:3d} fmax={r['max_hz']/1e3:6.1f}kHz  misses(R4,R11-14) "
              f"{' '.join(f'{x:5.2f}' for x in r['misses_hist'])}  max {r['max_hist']:5.2f}  <0.5: {r['n_hist_below_0p5']:2d}  <1: {r['n_hist_below_1']:2d}"
              f"  ({r['cpu_s']:.0f}s)", flush=True)
    (OUT / "screen.json").write_text(json.dumps({"exploratory": True, "variants": rows, "cpu_s": time.process_time() - c0}, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    {"prepare": prepare, "candidates": candidates, "screen": screen}[sys.argv[1]]()
