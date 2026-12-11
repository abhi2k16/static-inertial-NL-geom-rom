"""Diagnostics for the panel's local strain miss (development data only; no new FE transient). 10 Dec 2026.

    python diag_local_strain.py   -> results/panel/diag_local_strain.json

Membrane condensation (Quad4Marguerre): the in-plane internal force is f_a(a, t) = K_aa a + b(t) with the constant in-plane block K_aa of the
linear stiffness (in-plane strain rows are dN, independent of the state), so for a transverse field t = (w, betax, betay) the in-plane
static equilibrium (no in-plane load) is a*(t) = -K_aa^-1 f_a(0, t): one factorization, exact for the discrete static equations.
1. Implementation check: a*(t) from the FE development preload's own transverse field must reproduce its patch strain.
2. Projected transverse shape: start state projected on Arm A / Arm B bases (M-orthogonal as the rule, and K-orthogonal); patch e_yy
   from the projection as is, and with its in-plane part replaced by a*(t_projected).
3. Saved Arm A trajectory (base, seed 1, 20 ms): e_yy history with u = B q as is and with a*(t(B q)) at every output step; own-peak error
   vs the 48 x 48 development reference. In-plane inertia is neglected by this one-way recovery.
4. Representation limits (linear patch library, both signs implied): responses K^-1 g to unit loads on every 1/6- and 1/12-panel cell
   (36 + 144), modal part removed; (a) full field: best k shapes by energy-norm POD added to the 10 modes, K-orthogonal projection of the
   start state, k = 10, 20, 30, 60; (b) transverse only + condensation: POD of the transverse parts in the K_tt norm, K_tt-orthogonal
   projection of the start state's transverse part, membrane by a*(t). Errors in % of the 20 ms reference e_yy peak.
"""
import json

import numpy as np
from scipy.sparse.linalg import splu

import check_transient as ct
from check_transient import H
from rule_panel import Panel, OUT, OUT_B
from panel_fast import preload, factor
from startstate_check import load_of


def main():
    p = Panel()
    f = p.f
    comp = f % 5
    ia, it = np.where(comp < 2)[0], np.where(comp >= 2)[0]
    Kaa = p.K[ia][:, ia].tocsc()
    lu_aa = splu(Kaa)
    mask = np.array([ct.inside(c, p.s, ct.STR) for c in p.s.mesh.elements])
    ref = np.load(ct.OUT / "qualify" / "release_n48_k2.npz")
    peak = float(np.abs(ref["strain"][:1281, 1]).max())

    def eyy(uf):
        if uf.ndim == 2:
            return p.asm.surface_strain(_full_many(p, uf), mask, H)[:, 1]
        u = np.zeros(p.asm.n); u[f] = uf
        return p.asm.surface_strain(u, mask, H)[1]

    def recover(uf):
        x = np.array(uf, float, copy=True)
        x[ia] = 0.0
        x[ia] = -lu_aa.solve(p.internal(x)[ia])
        return x

    g = ct.patch_load(p.s)
    u0 = preload(p.asm, g, g, H)[0][f]
    e0 = float(eyy(u0))
    pct = lambda e: float(100 * (e - e0) / peak)
    out = {"setup": __doc__, "fe_start_e_yy": e0, "ref_peak_e_yy": peak}

    # 1. implementation check
    rec0 = recover(u0)
    out["1_fe_transverse_recovered"] = {"e_yy_pct_of_peak": pct(eyy(rec0)), "inplane_rel_diff": float(np.linalg.norm(rec0[ia] - u0[ia]) / np.linalg.norm(u0[ia]))}

    # 2. projected transverse shape
    out["2_projected"] = {}
    for lab, path in (("A", OUT), ("B", OUT_B)):
        B = np.load(path / "bases.npz")
        for key in ("b20", "b30"):
            b = B[key]
            qm = (p.M @ b).T @ u0
            Kb = p.K @ b
            qk = np.linalg.solve(b.T @ Kb, Kb.T @ u0)
            row = {}
            for proj, q in (("M", qm), ("K", qk)):
                up = b @ q
                row[proj] = {"as_is": pct(eyy(up)), "condensed": pct(eyy(recover(up)))}
            out["2_projected"][f"{lab}_{key}"] = row

    # 3. saved Arm A trajectory
    b = np.load(OUT / "bases.npz")["b20"]
    run = np.load(OUT / "run_dev_b20_s1.npz")
    U = run["q"] @ b.T
    e_as = eyy(U)
    e_rec = np.array([eyy(recover(x)) for x in U])
    e_ref = ref["strain"][:len(U), 1]
    own = lambda e: float(100 * np.sqrt(np.mean((e - e_ref)**2)) / np.abs(e_ref).max())
    out["3_armA_trajectory"] = {"as_is_pct": own(e_as), "condensed_pct": own(e_rec), "start_as_is_pct": pct(e_as[0]), "start_condensed_pct": pct(e_rec[0])}
    np.savez(ct.OUT / "diag_local_strain_traj.npz", t=run["t"], e_as=e_as, e_rec=e_rec, e_ref=e_ref)

    # 4. representation limits
    boxes = [(i / 6, (i + 1) / 6, j / 6, (j + 1) / 6) for i in range(6) for j in range(6)] + \
            [(i / 12, (i + 1) / 12, j / 12, (j + 1) / 12) for i in range(12) for j in range(12)]
    G = np.column_stack([load_of(p.s, [bx])[f] for bx in boxes])
    X = factor(p.K).solve(G)
    X = X - p.phi @ (p.phi.T @ (p.M @ X))
    # (a) full field, energy-norm POD
    gram = X.T @ (p.K @ X)
    w, V = np.linalg.eigh(0.5 * (gram + gram.T))
    o = np.argsort(w)[::-1]
    pod = X @ (V[:, o] / np.sqrt(w[o]))
    out["4a_full_field_limit"] = {}
    for k in (10, 20, 30, 60):
        b = np.column_stack([p.phi, pod[:, :k]])
        Kb = p.K @ b
        up = b @ np.linalg.solve(b.T @ Kb, Kb.T @ u0)
        out["4a_full_field_limit"][k] = {"e_yy_pct": pct(eyy(up)), "condensed_pct": pct(eyy(recover(up))),
                                         "energy_residual": float(np.sqrt((u0 - up) @ (p.K @ (u0 - up)) / (u0 @ (p.K @ u0))))}
    # (b) transverse only + condensation
    Ktt = p.K[it][:, it]
    T = np.vstack([p.phi[it].T, X[it].T]).T                  # modes' transverse parts + library transverse parts
    Tm, Tl = T[:, :10], T[:, 10:]
    Tl = Tl - Tm @ np.linalg.solve(Tm.T @ (Ktt @ Tm), Tm.T @ (Ktt @ Tl))
    gram = Tl.T @ (Ktt @ Tl)
    w, V = np.linalg.eigh(0.5 * (gram + gram.T))
    o = np.argsort(w)[::-1]
    podt = Tl @ (V[:, o] / np.sqrt(np.maximum(w[o], 1e-300)))
    out["4b_transverse_condensed_limit"] = {}
    for k in (0, 10, 20, 30, 60):
        bt = np.column_stack([Tm, podt[:, :k]])
        Kb = Ktt @ bt
        tp = bt @ np.linalg.solve(bt.T @ Kb, Kb.T @ u0[it])
        x = np.zeros_like(u0); x[it] = tp
        out["4b_transverse_condensed_limit"][k] = {"e_yy_pct": pct(eyy(recover(x))),
                                                    "transverse_energy_residual": float(np.sqrt((u0[it] - tp) @ (Ktt @ (u0[it] - tp)) / (u0[it] @ (Ktt @ u0[it]))))}
    (ct.OUT / "diag_local_strain.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "setup"}, indent=1))


def _full_many(p, U):
    out = np.zeros((len(U), p.asm.n)); out[:, p.f] = U
    return out


if __name__ == "__main__":
    main()
