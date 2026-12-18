"""EXPLORATORY (post-scoring, not part of the frozen protocol): linear span diagnostics of Arm B on the fresh releases.

Question: are Arm B's misses (R4, R11-R14) already visible in LINEAR dynamics (a span problem of the 40-mode transverse basis), or only
in the nonlinear run (coupling / force fit)? No nonlinear transient and no fitting; static and linear operations only.

For each release start state (fresh startstates, released from rest), linear start u0 = (a = -K_aa^-1 K_at w0, w0), w0 = transverse
part of the nonlinear preload (both models start from the same transverse shape; the FE then carries in-plane inertia dynamically):
  J_lin(u)  linear part of the top-surface patch e_yy (central difference of the quadratic strain, exact).
  FE  linear history: M u'' + K u = 0, u(0) = u0, Newmark average acceleration dt = 0.9765625 us, 20 ms, output every 15.625 us.
  ROM linear history: Arm B (frozen build results/panel/models/armB_model.npz): M_red eta'' + K_red eta = 0, eta0 = T' M_tt t0 (as the
       frozen predictions), same Newmark and grid; field_lin(eta) = (a = -K_aa^-1 K_at T eta, w = T eta).
  Release transfer G(s) = J_lin((K + s^2 M)^-1 K u0) (FE) and J_lin(field_lin((K_red + s^2 M_red)^-1 K_red eta0)) (ROM), real shifts
       s = 2 pi f; G(0) = linear strain at release; G(s) characterizes the Laplace transform of the linear release history
       (J(s) = (J0 - G(s)) / s).
Errors in % of the FE linear-history peak (own-peak RMS like the protocol score). Also: FE linear vs the nonlinear k4 reference
(how linear each release is).

    python explore_linear.py run R1 R2 ...      -> results/panel/explore/linear/lin_<case>.json (+ .npz histories)
    python explore_linear.py summary            -> results/panel/explore/linear/summary.json (+ table on stdout)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import check_transient as ct
from check_transient import H
import panel_cases as pc
import rule_panel as rp
import condensed_rom as cr
from panel_fast import factor

OUT = ct.OUT / "explore" / "linear"
MODEL = ct.OUT / "models" / "armB_model.npz"
DT = 15.625e-6 / 16
EVERY = 16
N_STEPS = 20480
FREQS = [0.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
INTERVALS = [(0, 2e-3), (2e-3, 5e-3), (5e-3, 10e-3), (10e-3, 20e-3)]


class Setup:
    def __init__(self):
        p = rp.Panel()
        self.p = p
        self.mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
        d = np.load(MODEL)
        cm = cr.Condensed(p, d["basis"])
        self.cm, self.M_red, self.K_red = cm, d["M_red"], cm.K_red
        Kat = p.K[cm.ia][:, cm.it]
        self.Za = cm.Kaa.solve(np.asarray(Kat @ cm.T))          # a_lin = -Za eta

    def j_lin(self, X):
        """X: (m, n_free) -> linear part of patch e_yy, (m,)."""
        X = np.atleast_2d(X)
        U = np.zeros((len(X), self.p.asm.n)); U[:, self.p.f] = X
        return 0.5 * (self.p.asm.surface_strain(U, self.mask, H)[:, 1] - self.p.asm.surface_strain(-U, self.mask, H)[:, 1])

    def rom_field(self, E):
        E = np.atleast_2d(E)
        X = np.zeros((len(E), len(self.p.f)))
        X[:, self.cm.it] = E @ self.cm.T.T
        X[:, self.cm.ia] = -E @ self.Za.T
        return X


def newmark_linear(M, K, x0, solve_eff, n_steps, dt, every, mass_solve):
    """Average acceleration, linear, from rest. x0: (n, r). Returns states at recorded steps (n_rec, n, r)."""
    c0, c1 = 4.0 / dt**2, 4.0 / dt
    x, v = x0.copy(), np.zeros_like(x0)
    a = -mass_solve(K @ x)
    rec = [x.copy()]
    for k in range(1, n_steps + 1):
        x_new = solve_eff(M @ (c0 * x + c1 * v + a))
        a_new = c0 * (x_new - x) - c1 * v - a
        v = v + 0.5 * dt * (a + a_new)
        x, a = x_new, a_new
        if k % every == 0:
            rec.append(x.copy())
    return np.array(rec)


def run(cases):
    OUT.mkdir(parents=True, exist_ok=True)
    c_start = time.process_time()
    S = Setup()
    p, cm = S.p, S.cm
    states, _ = pc.load("fresh")
    U0 = np.column_stack([states[c][p.f] for c in cases])                  # (n_free, r)
    # consistent linear start: transverse part w0 of the nonlinear preload, in-plane field linearly slaved (linear equilibrium of the
    # in-plane block); the nonlinear in-plane part of u0 cannot be held by a linear model (smoke test: 22-25% artificial release errors)
    Kat = p.K[cm.ia][:, cm.it]
    U0[cm.ia] = -cm.Kaa.solve(np.asarray(Kat @ U0[cm.it]))
    E0 = (cm.T.T @ (cm.Mtt @ U0[cm.it]))                                   # (40, r)
    t = np.arange(N_STEPS // EVERY + 1) * DT * EVERY
    # FE linear history
    c = time.process_time()
    lu_eff, lu_m = factor(p.K + (4.0 / DT**2) * p.M), factor(p.M)
    Xfe = newmark_linear(p.M, p.K, U0, lu_eff.solve, N_STEPS, DT, EVERY, lu_m.solve)   # (n_rec, n, r)
    cpu_fe = time.process_time() - c
    # ROM linear history
    Mi = np.linalg.inv(S.M_red)
    Keff_inv = np.linalg.inv(S.K_red + (4.0 / DT**2) * S.M_red)
    Erom = newmark_linear(S.M_red, S.K_red, E0, lambda b: Keff_inv @ b, N_STEPS, DT, EVERY, lambda b: Mi @ b)
    # transfer at real shifts
    G_fe, G_rom = [], []
    for f in FREQS:
        s2 = (2 * np.pi * f) ** 2
        xs = factor(p.K + s2 * p.M).solve(np.asarray(p.K @ U0)) if f > 0 else U0
        es = np.linalg.solve(S.K_red + s2 * S.M_red, S.K_red @ E0)
        G_fe.append(S.j_lin(xs.T)); G_rom.append(S.j_lin(S.rom_field(es.T)))
    G_fe, G_rom = np.array(G_fe), np.array(G_rom)                         # (n_f, r)
    for i, case in enumerate(cases):
        jf = S.j_lin(Xfe[:, :, i])
        jr = S.j_lin(S.rom_field(Erom[:, :, i]))
        ref = np.load(ct.OUT / "fresh" / "reference" / f"ref_{case}_k4.npz")
        jn = ref["strain"][: len(jf), 1]
        pk = np.abs(jf).max()
        err = 100 * np.sqrt(np.mean((jr - jf) ** 2)) / pk
        rec = {"case": case, "exploratory": True,
               "lin_hist_err_pct": err,
               "lin_release_err_pct": 100 * (jr[0] - jf[0]) / pk,
               "lin_interval_rms_pct": [100 * np.sqrt(np.mean((jr - jf)[(t >= a) & (t <= b)] ** 2)) / pk for a, b in INTERVALS],
               "G_freqs_hz": FREQS,
               "G_err_pct_of_G0": list(100 * (G_rom[:, i] - G_fe[:, i]) / abs(G_fe[0, i])),
               "G_fe_over_G0": list(G_fe[:, i] / G_fe[0, i]),
               "fe_linear_vs_nonlinear_pct": 100 * np.sqrt(np.mean((jf - jn) ** 2)) / np.abs(jn).max(),
               "peak_ratio_lin_over_nonlin": pk / np.abs(jn).max(),
               "cpu_fe_hist_s_shared": cpu_fe}
        np.savez(OUT / f"lin_{case}.npz", t=t, j_fe=jf, j_rom=jr, j_nonlin_ref=jn, G_fe=G_fe[:, i], G_rom=G_rom[:, i])
        (OUT / f"lin_{case}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items() if not isinstance(v, list)}), flush=True)
    print("cpu total", round(time.process_time() - c_start, 1), flush=True)


def summary():
    sc = json.loads((ct.OUT / "fresh" / "score.json").read_text())["arms"]["B"]["releases"]
    rows = []
    for i in range(1, 17):
        c = f"R{i}"
        r = json.loads((OUT / f"lin_{c}.json").read_text())
        rows.append({"case": c, "B_nonlin_err_pct": sc[c]["error_pct"], "B_meets": sc[c]["meets"], "B_release_pct": sc[c]["release_pct"],
                     "lin_hist_err_pct": r["lin_hist_err_pct"], "lin_release_err_pct": r["lin_release_err_pct"],
                     "lin_interval_rms_pct": r["lin_interval_rms_pct"], "G_err_pct_of_G0": r["G_err_pct_of_G0"],
                     "fe_linear_vs_nonlinear_pct": r["fe_linear_vs_nonlinear_pct"]})
    from scipy.stats import spearmanr
    a = [r["B_nonlin_err_pct"] for r in rows]
    out = {"exploratory": True, "rows": rows,
           "spearman_lin_hist_vs_nonlin": float(spearmanr(a, [r["lin_hist_err_pct"] for r in rows])[0]),
           "spearman_abs_lin_release_vs_nonlin": float(spearmanr(a, [abs(r["lin_release_err_pct"]) for r in rows])[0])}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{'case':5} {'B_nl':>6} {'ok':>3} {'lin':>6} {'linRel':>7} {'int(0-2,2-5,5-10,10-20)':>26} {'G err @ ' + ','.join(str(int(f)) for f in FREQS) + ' Hz':>40} {'FElin~NL':>8}")
    for r in rows:
        print(f"{r['case']:5} {r['B_nonlin_err_pct']:6.2f} {'y' if r['B_meets'] else 'N':>3} {r['lin_hist_err_pct']:6.2f} {r['lin_release_err_pct']:7.2f} "
              f"{' '.join(f'{x:5.2f}' for x in r['lin_interval_rms_pct']):>26} {' '.join(f'{x:6.2f}' for x in r['G_err_pct_of_G0']):>40} {r['fe_linear_vs_nonlinear_pct']:8.1f}")
    print("Spearman lin hist vs nonlinear:", round(out["spearman_lin_hist_vs_nonlin"], 3),
          "| |lin release| vs nonlinear:", round(out["spearman_abs_lin_release_vs_nonlin"], 3))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    else:
        summary()
