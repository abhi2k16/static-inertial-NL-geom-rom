"""EXPLORATORY: step 3b, exact cubic condensed force by enforced displacements (no sampled least squares, low memory).

The exactly condensed restoring force F(eta) = T' f_t(a*(T eta), T eta) of the Marguerre panel is a cubic polynomial in eta. In scaled
coordinates eta = a * xi (a_i = 1.2 sqrt(2 x 1.5 E0 / lambda_i), the energy range of the protocol), with the exact linear part
A' = K_red diag(a), its quadratic and cubic coefficients follow exactly from F at unit enforced displacements:
  singles  F(+-e_i):            B_ii = (F+ + F-)/2,  C_iii = (F+ - F-)/2 - A'_i
  pairs    F(e_i+e_j), F(-e_i-e_j), F(e_i-e_j), minus the single-coordinate parts R:  B_ij = (R++ + R--)/2,
           S = (R++ - R--)/2 = C_iij + C_ijj,  D = R+- + B_ij = C_ijj - C_iij
  triples  F(e_i+e_j+e_k) minus single and pair parts = C_ijk
2n + 3 n(n-1)/2 + n(n-1)(n-2)/6 evaluations (= number of polynomial terms). Validated on held-out random states against F.

    python explore_cubic.py build <variant>     variant: ranked16 (56) | ranked24 (64) ... -> results/panel/explore/cubic/<variant>.npz
    python explore_cubic.py predict <variant> <case>   nonlinear run with the polynomial force (else as explore_nonlinear)
"""
import json
import sys
import time
from itertools import combinations

import numpy as np
from scipy.linalg import eigh

import check_transient as ct
import condensed_rom as cr
import explore_enrich as ee
import panel_arms as pa
import panel_cases as pc
import rule_panel as rp

OUT = ct.OUT / "explore" / "cubic"


def basis(variant):
    C = ee.Cond()
    cand = np.load(ee.OUT / "candidates.npz")
    k = int(variant.replace("ranked", ""))
    T = ee.orthonormal(C, np.hstack([C.T40, cand["ranked"][:, :k]]))
    B = np.zeros((len(C.p.f), T.shape[1])); B[C.cm.it] = T
    cm = cr.Condensed(C.p, B)
    return C.p, cm


class Cubic:
    def __init__(self, d):
        self.a, self.A = d["a"], d["A"]
        self.I2, self.J2, self.B = d["I2"], d["J2"], d["B"]
        self.I3, self.J3, self.K3, self.C = d["I3"], d["J3"], d["K3"], d["C"]

    def __call__(self, eta):
        x = eta / self.a
        return self.A @ x + self.B @ (x[self.I2] * x[self.J2]) + self.C @ (x[self.I3] * x[self.J3] * x[self.K3])


def build(variant):
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p, cm = basis(variant)
    n = cm.T.shape[1]
    lam = eigh(cm.K_red, np.eye(n) + cm.M_inplane, eigvals_only=True)
    # per-coordinate energy range (coordinates are M_tt-orthonormal; use the diagonal stiffness of each coordinate)
    a = 1.2 * np.sqrt(2 * 1.5 * rp.e0() / np.diag(cm.K_red))
    Ap = cm.K_red * a[None, :]
    F = lambda xi: cm.force(a * xi)
    E = np.eye(n)
    Bd, Cd = np.zeros((n, n)), np.zeros((n, n))       # columns: B_ii, C_iii
    for i in range(n):
        fp, fm = F(E[i]), F(-E[i])
        Bd[:, i] = 0.5 * (fp + fm)
        Cd[:, i] = 0.5 * (fp - fm) - Ap[:, i]
    single = lambda i, s: Ap[:, i] * s + Bd[:, i] * s**2 + Cd[:, i] * s**3
    pairs = list(combinations(range(n), 2))
    Bp, Ciij, Cijj = np.zeros((n, len(pairs))), np.zeros((n, len(pairs))), np.zeros((n, len(pairs)))
    for m, (i, j) in enumerate(pairs):
        R = lambda s, t: F(s * E[i] + t * E[j]) - single(i, s) - single(j, t)
        rpp, rmm, rpm = R(1, 1), R(-1, -1), R(1, -1)
        Bp[:, m] = 0.5 * (rpp + rmm)
        S, D = 0.5 * (rpp - rmm), rpm + Bp[:, m]
        Cijj[:, m], Ciij[:, m] = 0.5 * (S + D), 0.5 * (S - D)
    pidx = {pr: m for m, pr in enumerate(pairs)}
    pair_part = lambda i, j: Bp[:, pidx[(i, j)]] + Ciij[:, pidx[(i, j)]] + Cijj[:, pidx[(i, j)]]
    triples = list(combinations(range(n), 3))
    Ct = np.zeros((n, len(triples)))
    c_tr = time.process_time()
    for m, (i, j, k) in enumerate(triples):
        Ct[:, m] = (F(E[i] + E[j] + E[k]) - single(i, 1) - single(j, 1) - single(k, 1)
                    - pair_part(i, j) - pair_part(i, k) - pair_part(j, k))
    cpu_tr = time.process_time() - c_tr
    # assemble monomial lists: quadratic (i<=j), cubic (i<=j<=k)
    I2 = np.r_[np.arange(n), [i for i, j in pairs]]; J2 = np.r_[np.arange(n), [j for i, j in pairs]]
    B = np.hstack([Bd, Bp])
    I3 = np.r_[np.arange(n), [i for i, j in pairs], [i for i, j in pairs], [t[0] for t in triples]]
    J3 = np.r_[np.arange(n), [i for i, j in pairs], [j for i, j in pairs], [t[1] for t in triples]]
    K3 = np.r_[np.arange(n), [j for i, j in pairs], [j for i, j in pairs], [t[2] for t in triples]]
    C = np.hstack([Cd, Ciij, Cijj, Ct])
    model = dict(a=a, A=Ap, I2=I2, J2=J2, B=B, I3=I3, J3=J3, K3=K3, C=C, M_red=np.eye(n) + cm.M_inplane, K_red=cm.K_red)
    np.savez(OUT / f"{variant}.npz", **model)
    poly = Cubic(model)
    rng = np.random.default_rng(101)
    errs = []
    for _ in range(200):
        eta = a * (2 * rng.random(n) - 1)
        f = cm.force(eta)
        errs.append(np.linalg.norm(poly(eta) - f) / np.linalg.norm(f))
    t = time.process_time()
    for _ in range(200):
        poly(a * (2 * rng.random(n) - 1))
    eval_ms = (time.process_time() - t) / 200 * 1e3
    rec = {"exploratory": True, "variant": variant, "size": n, "terms": int(B.shape[1] + C.shape[1]),
           "evaluations": 2 * n + 3 * len(pairs) + len(triples), "heldout_rel_max": float(max(errs)),
           "heldout_rel_rms": float(np.sqrt(np.mean(np.square(errs)))), "poly_eval_ms": eval_ms,
           "cpu_triples_s": cpu_tr, "cpu_total_s": time.process_time() - c0,
           "coeff_MB": float((B.nbytes + C.nbytes) / 1e6)}
    (OUT / f"{variant}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


def predict(variant, case):
    p, cm = basis(variant)
    d = np.load(OUT / f"{variant}.npz")
    poly = Cubic(d)
    M_red = d["M_red"]
    Minv = np.linalg.inv(M_red)
    lam_all, V = eigh(d["K_red"], M_red)
    lam, P10 = lam_all[:rp.M_RET], V[:, :rp.M_RET].T @ M_red

    def guard(x, v):
        xi, vi = P10 @ x, P10 @ v
        return 0.5 * (vi @ vi + lam @ xi**2)

    states, _ = pc.load("fresh")
    q0 = cm.T.T @ (cm.Mtt @ states[case][p.f][cm.it])
    mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
    c = time.process_time()
    res = rp.simulate(lambda x, v: -(Minv @ poly(x)), q0, np.zeros_like(q0), lam, 20e-3, guard=guard)
    run_cpu = time.process_time() - c
    rec = {"exploratory": True, "variant": variant, "case": case, "status": res["status"], "evaluations": res["evaluations"], "run_cpu_s": run_cpu}
    if res["status"] == "ok":
        c = time.process_time()
        eps, _, _ = pa.outputs(p, np.array([cm.field(e) for e in res["q"]]), mask)
        rec["recovery_cpu_s"] = time.process_time() - c
        er = np.load(ct.OUT / "fresh" / "reference" / f"ref_{case}_k4.npz")["strain"][:, 1]
        pk = np.abs(er).max()
        rec["error_pct"] = float(100 * np.sqrt(np.mean((eps[:, 1] - er) ** 2)) / pk)
    (OUT / f"pred_{variant}_{case}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        predict(sys.argv[2], sys.argv[3])
