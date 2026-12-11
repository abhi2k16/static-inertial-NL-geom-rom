"""Membrane-condensed reduced model of the panel (development data only; 10 Dec 2026).

    python condensed_rom.py armA     -> results/panel/condensed/armA_*.{npz,json}

Coordinates: transverse shapes only. T = transverse parts (w, betax, betay DOFs) of a given basis, modes first, M_tt-orthonormalized in
order (keep threshold 1e-3 as static_rule.md Section 3). The in-plane field is slaved exactly: a*(t) = -K_aa^-1 f_a(0, t) (Quad4Marguerre's
in-plane force is K_aa a + b(t), K_aa constant), so x(eta) = (a*(T eta), T eta) is in in-plane static equilibrium; in-plane inertia neglected.
Reduced model: M_red eta'' = -K_red eta - F_nl(eta), with T' M_tt T = I and, with inertia=True, M_red = I + Z' M_aa Z,
Z = K_aa^-1 K_at T (kinetic energy of the linearly slaved in-plane field; the quadratic part's inertia is neglected); inertia=False: M_red = I, K_red = T' (K_tt - K_ta K_aa^-1 K_at) T (exact condensed linear
stiffness), F_nl = T' f_t(x(eta)) - K_red eta fitted as in static_rule.md Section 4 (degrees 2 and 3, 2 x terms samples, seed 1, ridge 1e-8;
the condensed force is exactly cubic). Ranges: retained modes 1.2 sqrt(2 x 1.5 E0 / lambda_i), other coordinates 1.2 x the largest content
of the 30 range states (rule_dev/states.npz). Initial state: eta0 = T' M_tt t0 (transverse part of the FE start state). Integration as the
rule (DOP853, rtol 1e-10). Strain from x(eta) at every output step. Errors vs the 48 x 48 development reference (3.9 us), own-peak, 20 ms.
"""
import json
import sys
import time

import numpy as np
from scipy.sparse.linalg import splu

import check_transient as ct
from check_transient import H
from rule_panel import Panel, OUT as OUT_A, OUT_B, M_RET, FACTOR, DEGREES, RIDGE, append, rom_module, simulate, e0
from panel_fast import preload

OUT = ct.OUT / "condensed"


class Condensed:
    def __init__(self, p, basis):
        self.p = p
        comp = p.f % 5
        self.ia, self.it = np.where(comp < 2)[0], np.where(comp >= 2)[0]
        K = p.K
        self.Kaa = splu(K[self.ia][:, self.ia].tocsc())
        Mtt = p.M[self.it][:, self.it]
        T = np.zeros((len(self.it), 0))
        self.kept = []
        for j in range(basis.shape[1]):
            n0 = T.shape[1]
            T = append(Mtt, T, [basis[self.it, j]])
            if T.shape[1] > n0:
                self.kept.append(j)
        self.T, self.Mtt = T, Mtt
        Kat = K[self.ia][:, self.it]
        Z = self.Kaa.solve(np.asarray((Kat @ T)))
        self.K_red = T.T @ (K[self.it][:, self.it] @ T) - (Kat @ T).T @ Z
        self.K_red = 0.5 * (self.K_red + self.K_red.T)
        Maa = p.M[self.ia][:, self.ia]
        self.M_inplane = Z.T @ (Maa @ Z)

    def field(self, eta):
        x = np.zeros(len(self.p.f))
        x[self.it] = self.T @ eta
        x[self.ia] = -self.Kaa.solve(self.p.internal(x)[self.ia])
        return x

    def force(self, eta):
        return self.T.T @ self.p.internal(self.field(eta))[self.it]


def build(label, basis, inertia=True, out=None):
    """Condensed model on `basis` (full free-DOF vectors; transverse parts used), fitted as above; saved for scoring on any case."""
    import psutil
    R = rom_module()
    out = OUT if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    p = Panel()
    cm = Condensed(p, basis)
    r_n = cm.T.shape[1]
    st = np.load(OUT_A / "states.npz")
    eta_states = st["u"][:, cm.it] @ (cm.Mtt @ cm.T)
    ranges = FACTOR * np.abs(eta_states).max(axis=0)
    ranges[:M_RET] = FACTOR * np.sqrt(2 * 1.5 * e0() / p.lam)
    n = 2 * sum(len(i) for i in R.monomial_index(r_n, DEGREES))
    q = (2 * np.random.default_rng(1).random((n, r_n)) - 1) * ranges
    c = time.process_time()
    theta = np.array([cm.force(x) for x in q]) - q @ cm.K_red
    sample_cpu = time.process_time() - c
    c = time.process_time()
    poly = R.Polynomial(ranges, DEGREES).fit(q, theta, RIDGE)
    fit_cpu = time.process_time() - c
    qh = (2 * np.random.default_rng(101).random((500, r_n)) - 1) * ranges
    th = np.array([cm.force(x) for x in qh]) - qh @ cm.K_red
    from scipy.linalg import eigh as geigh
    M_red = np.eye(r_n) + (cm.M_inplane if inertia else 0.0)
    lam_all = geigh(cm.K_red, M_red, eigvals_only=True)
    from scipy.sparse.linalg import eigsh
    lam_fe = np.sort(eigsh(p.K, k=min(r_n, 40), M=p.M, sigma=0.0, which="LM", return_eigenvectors=False))
    np.savez(out / f"{label}_model.npz", basis=basis, coefficients=poly.coefficients, scale=poly.scale, M_red=M_red, inertia=inertia)
    rec = {"label": label, "coordinates": r_n, "terms": poly.n_terms, "samples": n, "sample_cpu_s": sample_cpu, "fit_cpu_s": fit_cpu,
           "fit_heldout_rel_rms": float(np.sqrt(np.mean((poly(qh) - th)**2)) / np.sqrt(np.mean(th**2))), "inplane_inertia": inertia,
           "peak_working_set_GB": psutil.Process().memory_info().peak_wset / 1e9,
           "reduced_hz": (np.sqrt(lam_all) / 2 / np.pi).tolist(), "fe_hz": (np.sqrt(lam_fe) / 2 / np.pi).tolist(),
           "freq_rel_err_pct_first_min_r_40": (100 * (np.sqrt(lam_all[:len(lam_fe)] / lam_fe) - 1)).tolist()}
    (out / f"{label}_model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("reduced_hz", "fe_hz")}), flush=True)


def case_data(case, p):
    if case == "dev1":
        g = ct.patch_load(p.s)
        u0 = preload(p.asm, g, g, H)[0]
        ref = dict(np.load(ct.OUT / "qualify" / "release_n48_k2.npz"))
    else:
        ref = dict(np.load(ct.OUT / "dev2" / "reference.npz"))
        u0 = ref["u0"]
    return u0[p.f], ref


def score(label, case):
    R = rom_module()
    p = Panel()
    d = np.load(OUT / f"{label}_model.npz")
    cm = Condensed(p, d["basis"])
    r_n = cm.T.shape[1]
    poly = R.Polynomial(d["scale"], DEGREES, d["coefficients"])
    Minv = np.linalg.inv(d["M_red"])
    from scipy.linalg import eigh as geigh
    lam_c = geigh(cm.K_red, d["M_red"], eigvals_only=True)[:M_RET]
    u0, ref = case_data(case, p)
    eta0 = cm.T.T @ (cm.Mtt @ u0[cm.it])
    c = time.process_time()
    out = simulate(lambda x, v: -(Minv @ (cm.K_red @ x + poly(x))), eta0, np.zeros(r_n), lam_c, 20e-3)
    rec = {"label": label, "case": case, "status": out["status"], "evaluations": out["evaluations"], "run_cpu_s": time.process_time() - c}
    if out["status"] == "ok":
        m = len(out["t"])
        X = np.array([cm.field(e) for e in out["q"]])
        Uf = np.zeros((m, p.asm.n)); Uf[:, p.f] = X
        mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
        eps = p.asm.surface_strain(Uf, mask, H)
        center = int(np.argmin(np.hypot(p.s.mesh.nodes[:, 0] - ct.LX / 2, p.s.mesh.nodes[:, 1] - ct.LY / 2)))
        own = lambda a, r_: float(100 * np.sqrt(np.mean((a - r_)**2)) / np.abs(r_).max())
        qm = X @ (p.M @ p.phi[:, :6])
        e_ref = ref["strain"][:m, 1]
        err = eps[:, 1] - e_ref
        rec.update({"e_yy_pct": own(eps[:, 1], e_ref), "e_xx_pct": own(eps[:, 0], ref["strain"][:m, 0]),
                    "g_xy_pct": own(eps[:, 2], ref["strain"][:m, 2]), "center_pct": own(-Uf[:, 5 * center + 2], ref["center"][:m]),
                    "modal_pct": [own(qm[:, i], ref["q"][:m, i]) for i in range(6)],
                    "start_e_yy_pct_of_peak": float(100 * err[0] / np.abs(e_ref).max()),
                    "e_yy_rms_by_interval_pct": {f"{a * 15.625e-3:.0f}-{b * 15.625e-3:.0f}ms": float(100 * np.sqrt(np.mean(err[a:b]**2)) / np.abs(e_ref).max())
                                                 for a, b in ((0, 128), (128, 320), (320, 640), (640, m))}})
        np.savez(OUT / f"{label}_{case}_run.npz", t=out["t"], eta=out["q"], strain=eps)
    (OUT / f"{label}_{case}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


def modes_basis(k):
    from scipy.sparse.linalg import eigsh
    p = Panel()
    lam, phi = eigsh(p.K, k=k, M=p.M, sigma=0.0, which="LM")
    o = np.argsort(lam)
    phi = phi[:, o]
    return phi * np.sign(phi[np.abs(phi).argmax(axis=0), np.arange(k)])


BASES = {"A": lambda: np.load(OUT_A / "bases.npz")["b20"], "B": lambda: np.load(OUT_B / "bases.npz")["b20"], "modes30": lambda: modes_basis(30), "modes40": lambda: modes_basis(40)}

if __name__ == "__main__":
    # python condensed_rom.py build <A|B|modes30>   |   python condensed_rom.py score <A|B|modes30> <dev1|dev2>
    if sys.argv[1] == "build":
        build(sys.argv[2], BASES[sys.argv[2]]())
    else:
        score(sys.argv[2], sys.argv[3])
