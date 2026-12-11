"""Strain-recovery checks for Quad4Marguerre (static, linear; nu = 0 so the strip's exact solution is beam theory).

    python check_strain.py      -> results/panel/check_strain.json

Strip L = 0.2 m, b = 0.02 m, h = 0.787 mm, clamped at x = 0. Patch x in [L/4, L/2], full width (element boundaries on both meshes
8x2 and 16x4); patch average = area-weighted mean over the 2x2 Gauss points of the patch elements, component e_xx.
(i) pure bending (linear range, M = 1e-6 N m; the recovered strain includes w,x^2/2): tip moment M on betax (consistent split across the width) -> curvature M/(E I); top -(h/2) kappa, bottom +(h/2) kappa;
(ii) uniform tension: tip force P on u (consistent split) -> both surfaces P/(E b h);
(iii) unloaded curved reference (rise 4h, circular arc in x): zero strain at u = 0.
"""
import json
from pathlib import Path

import numpy as np

from marguerre import Quad4Marguerre, U, W, BX
from fea_engine import Material, D_mindlin_plate, D_plane_stress, FESystem
from fea_engine.mesh import Mesh, rectangle_mesh

OUT = Path(__file__).resolve().parent.parent / "results" / "panel"
L, B, H, E = 0.2, 0.02, 0.000787, 204.8e9
MAT = Material(E=E, nu=0.0, rho=7870.0)
D = (H * D_plane_stress(MAT), *D_mindlin_plate(MAT, H))
EL = Quad4Marguerre()


def build(nx, ny, w0=None):
    m2 = rectangle_mesh(L, B, nx, ny)
    xy = m2.nodes
    s = FESystem(Mesh(np.column_stack([xy, np.zeros(len(xy)) if w0 is None else w0(xy[:, 0])]), m2.elements, dim=3), EL, sparse=False)
    s.assemble_stiffness(D)
    s.fix_dofs(np.where(xy[:, 0] < 1e-12)[0], [0, 1, 2, 3, 4])
    tip = np.where(xy[:, 0] > L - 1e-12)[0]
    tip = tip[np.argsort(xy[tip, 1])]
    wts = np.ones(len(tip)); wts[0] = wts[-1] = 0.5; wts /= wts.sum()
    return s, tip, wts


def patch_average(s, u, comp=0):
    top = bot = area = 0.0
    for conn in s.mesh.elements:
        c = s.mesh.nodes[conn]
        cx = c[:, 0].mean()
        if not (L / 4 < cx < L / 2):
            continue
        ue = np.concatenate([u[5 * k:5 * k + 5] for k in conn])
        for wA, et, eb, _ in EL.surface_strain_points(c, ue, H):
            top += wA * et[comp]; bot += wA * eb[comp]; area += wA
    return top / area, bot / area


def main():
    rec = {"setup": __doc__}
    I = B * H**3 / 12
    for nx, ny in ((8, 2), (16, 4)):
        s, tip, wts = build(nx, ny)
        K = np.asarray(s.K); f = np.asarray(s.free_dofs)
        M_tip = 1e-6                     # linear range: the recovered strain includes w,x^2/2 (tip slope ~1e-6)
        F = np.zeros(s.n_dof); F[5 * tip + BX] = M_tip * wts
        u = np.zeros(s.n_dof); u[f] = np.linalg.solve(K[np.ix_(f, f)], F[f])
        t, b = patch_average(s, u)
        exact = 0.5 * H * M_tip / (E * I)
        P = 1e-3
        F2 = np.zeros(s.n_dof); F2[5 * tip + U] = P * wts
        u2 = np.zeros(s.n_dof); u2[f] = np.linalg.solve(K[np.ix_(f, f)], F2[f])
        t2, b2 = patch_average(s, u2)
        e2 = P / (E * B * H)
        sc, _, _ = build(nx, ny, w0=lambda x: 4 * H * (x / L) * (1 - x / L) * 4 / 4)
        t3, b3 = patch_average(sc, np.zeros(sc.n_dof))
        rec[f"{nx}x{ny}"] = {"bending_top_over_exact": t / -exact, "bending_bottom_over_exact": b / exact, "bending_top_plus_bottom_rel": (t + b) / exact,
                             "tension_top_over_exact": t2 / e2, "tension_bottom_over_exact": b2 / e2, "curved_unloaded_strain": [t3, b3]}
        print(f"{nx}x{ny}:", {k: (round(v, 8) if isinstance(v, float) else v) for k, v in rec[f'{nx}x{ny}'].items()})
    (OUT / "check_strain.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
