"""Checkpoint 1 for Quad4Marguerre (no FE transients): element exactness, patch test, flat linear limit, mass.

    python check_element.py      -> results/panel/check_element.json
"""
import json
from pathlib import Path

import numpy as np

from marguerre import Quad4Marguerre, U, V, W, BX, BY
from fea_engine import (Material, D_mindlin_plate, D_plane_stress, FESystem, Quad4MindlinPlate, Quad4PlaneStress, Shell4MITC, D_shell)
from fea_engine.mesh import Mesh, rectangle_mesh

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "panel"
MAT = Material(E=204.8e9, nu=0.3, rho=7870.0)
H = 0.000787
A = H * D_plane_stress(MAT)
DB, DS = D_mindlin_plate(MAT, H)
D = (A, DB, DS)
EL = Quad4Marguerre()
rng = np.random.default_rng(0)


def element_checks():
    xy = np.array([[0.0, 0.0], [0.021, 0.001], [0.022, 0.019], [-0.001, 0.020]])        # distorted quad
    w0 = 4 * H * np.array([0.0, 0.3, 0.8, 0.4])                                          # curved, rise ~ 3 h
    coords = np.column_stack([xy, w0])
    scale = np.tile([1e-6, 1e-6, 2e-4, 1e-2, 1e-2], 4)
    u = rng.standard_normal(20) * scale
    f, k = EL.internal_force(coords, u, D), EL.tangent_stiffness(coords, u, D)
    kfd, ffd = np.zeros((20, 20)), np.zeros(20)
    for j in range(20):
        h = 1e-6 * scale[j]
        e = np.zeros(20); e[j] = h
        kfd[:, j] = (EL.internal_force(coords, u + e, D) - EL.internal_force(coords, u - e, D)) / (2 * h)
        ffd[j] = (EL.strain_energy(coords, u + e, D) - EL.strain_energy(coords, u - e, D)) / (2 * h)
    t = np.zeros(20)
    for c, a in ((U, 3e-4), (V, -2e-4), (W, 5e-4)):
        t[EL.idx(c)] = a
    return {"tangent_vs_fd_rel": float(np.abs(k - kfd).max() / np.abs(k).max()),
            "force_vs_energy_gradient_rel": float(np.abs(f - ffd).max() / np.abs(f).max()),
            "tangent_asymmetry_rel": float(np.abs(k - k.T).max() / np.abs(k).max()),
            "force_at_zero": float(np.abs(EL.internal_force(coords, np.zeros(20), D)).max()),
            "rigid_translation_force_rel": float(np.abs(EL.internal_force(coords, t, D)).max() / np.abs(f).max()),
            "translation_invariance_rel": float(np.abs(EL.internal_force(coords, u + t, D) - f).max() / np.abs(f).max())}


def system(nx, ny, Lx, Ly, w0=None, distort=False, element=None):
    m2 = rectangle_mesh(Lx, Ly, nx, ny)
    xy = m2.nodes.copy()
    if distort:
        inner = (xy[:, 0] > 1e-12) & (xy[:, 0] < Lx - 1e-12) & (xy[:, 1] > 1e-12) & (xy[:, 1] < Ly - 1e-12)
        xy[inner] += rng.uniform(-0.15, 0.15, (inner.sum(), 2)) * np.array([Lx / nx, Ly / ny])
    z = np.zeros(len(xy)) if w0 is None else w0(xy)
    mesh = Mesh(np.column_stack([xy, z]), m2.elements, dim=3)
    return FESystem(mesh, element or EL, sparse=False), xy


def patch_test():
    """Linear in-plane displacement (w = beta = 0): constant membrane strain on any mesh.
    Flat distorted mesh: every interior nodal force is zero. Curved mesh (w0 = 4h (x/L)(1 - x/L), so w0,xx = -8h/L^2): the in-plane
    interior forces are zero and the transverse interior force equals the curvature load N_xx (-w0,xx) dx dy (cylinder-pressure analogy)."""
    out = {}
    L, n = 0.03, 3
    for name, w0, distort in (("flat_distorted", None, True), ("curved", lambda p: 4 * H * (p[:, 0] / L) * (1 - p[:, 0] / L), False)):
        sys_, xy = system(n, n, L, L, w0=w0, distort=distort)
        u = np.zeros(sys_.n_dof)
        u[0::5] = 1e-5 * xy[:, 0] / L
        u[1::5] = 2e-6 * xy[:, 1] / L
        f = sys_.assemble_internal_force(u, D)
        inner = np.where((xy[:, 0] > 1e-9) & (xy[:, 0] < L - 1e-9) & (xy[:, 1] > 1e-9) & (xy[:, 1] < L - 1e-9))[0]
        inplane = np.concatenate([f[5 * k:5 * k + 2] for k in inner])
        entry = {"interior_inplane_over_max": float(np.abs(inplane).max() / np.abs(f).max())}
        if w0 is None:
            entry["interior_all_over_max"] = float(np.abs(np.concatenate([f[5 * k:5 * k + 5] for k in inner])).max() / np.abs(f).max())
        else:
            nxx = (A @ np.array([1e-5 / L, 2e-6 / L, 0.0]))[0]
            expected = nxx * (8 * H / L**2) * (L / n)**2
            entry["interior_w_over_curvature_load"] = [float(f[5 * k + W] / expected) for k in inner]
        out[name] = entry
    return out


def flat_limit():
    """Flat element at u = 0: blocks equal Quad4MindlinPlate (w, betax, betay) and h x Quad4PlaneStress (u, v); no coupling."""
    xy = np.array([[0.0, 0.0], [0.021, 0.001], [0.022, 0.019], [-0.001, 0.020]])
    k = EL.stiffness(np.column_stack([xy, np.zeros(4)]), D)
    kp = Quad4MindlinPlate().stiffness(xy, (DB, 0 * DS))                 # bending only (shear differs by design: MITC4 vs one-point)
    k = EL.stiffness(np.column_stack([xy, np.zeros(4)]), (A, DB, 0 * DS))
    km = Quad4PlaneStress().stiffness(xy, D_plane_stress(MAT), thickness=H)
    pd = np.array([5 * a + c for a in range(4) for c in (W, BX, BY)])
    md = np.array([5 * a + c for a in range(4) for c in (U, V)])
    k_full = EL.stiffness(np.column_stack([xy, np.zeros(4)]), D)
    ev = np.linalg.eigvalsh(k_full)
    ev_c = np.linalg.eigvalsh(EL.stiffness(np.column_stack([xy, 4 * H * np.array([0.0, 0.3, 0.8, 0.4])]), D))
    out = {"zero_energy_modes_flat": int((ev < 1e-9 * ev.max()).sum()), "zero_energy_modes_curved": int((ev_c < 1e-9 * ev_c.max()).sum()),
           "bending_block_rel": float(np.abs(k[np.ix_(pd, pd)] - kp).max() / np.abs(kp).max()),
           "membrane_block_rel": float(np.abs(k[np.ix_(md, md)] - km).max() / np.abs(km).max()),
           "coupling_block_max": float(np.abs(k[np.ix_(pd, md)]).max())}
    # cantilever strip (L x W), tip load: bending vs Shell4MITC, extension vs P L / (E A)
    L, Wd, P = 0.2, 0.02, 0.01
    rows = []
    for nx in (8, 16, 32, 64):
        s, xyn = system(nx, 2, L, Wd)
        left, tip = np.where(xyn[:, 0] < 1e-12)[0], np.where(xyn[:, 0] > L - 1e-12)[0]
        s.fix_dofs(left, [0, 1, 2, 3, 4])
        s.assemble_stiffness(D)
        s.add_nodal_force(tip, W, -P)
        uz = s.solve_static()[5 * tip + W].mean()
        s2, _ = system(nx, 2, L, Wd)
        s2.fix_dofs(left, [0, 1, 2, 3, 4])
        s2.assemble_stiffness(D)
        s2.add_nodal_force(tip, U, P)
        ux = s2.solve_static()[5 * tip + U].mean()
        m2 = rectangle_mesh(L, Wd, nx, 2)
        sh = FESystem(Mesh(np.column_stack([m2.nodes, np.zeros(len(m2.nodes))]), m2.elements, dim=3), Shell4MITC(), sparse=False)
        sh.assemble_stiffness(D_shell(MAT, H))
        sh.fix_dofs(left, [0, 1, 2, 3, 4, 5])
        sh.add_nodal_force(tip, 2, -P)
        uz_sh = sh.solve_static()[6 * tip + 2].mean()
        rows.append({"nx": nx, "w_tip_ratio_vs_Shell4MITC": float(uz / uz_sh), "u_tip_ratio_vs_PL_EA": float(ux / (P * L / (MAT.E * Wd * H))),
                     "w_tip_ratio_vs_beam_theory_E": float(uz / (-P * L**3 / (3 * MAT.E * Wd * H**3 / 12)))})
    out["cantilever"] = rows
    return out


def mass_check():
    s, xy = system(4, 3, 0.04, 0.03, w0=lambda p: 3 * H * np.sin(np.pi * p[:, 0] / 0.04))
    rho = np.diag([MAT.rho * H] * 3 + [MAT.rho * H**3 / 12] * 2)
    s.assemble_mass(rho)
    M = np.asarray(s.M)
    out = {}
    for c, name in ((U, "ux"), (V, "uy"), (W, "w")):
        e = np.zeros(s.n_dof); e[c::5] = 1.0
        out[f"rigid_{name}_mass_over_exact"] = float(e @ M @ e / (MAT.rho * H * 0.04 * 0.03))
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"element": element_checks(), "patch": patch_test(), "flat_limit": flat_limit(), "mass": mass_check()}
    (OUT / "check_element_mitc4.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1))
