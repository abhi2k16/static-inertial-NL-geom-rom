"""Checkpoint 3 for Quad4Marguerre: hinged cylindrical roof (Sze, Liu & Lo 2004), h = 12.7 mm, against the digitized reference.

    python check_roof.py      -> results/panel/check_roof.json

Reference: 36 markers digitized from the Kratos wiki plot of the Sze et al. (2004) curve (digitize_roof.py; 1 px = 8.3 N, 0.056 mm), stored in
results/panel/roof_reference_digitized.json. The paper's table could not be retrieved; this is a plot-read comparison (weaker evidence).
Problem (Kratos wiki, arXiv 2005.10192, Kratos setup diagram): R = 2540 mm, half-length L = 254 mm (panel 2L long), half-angle 0.1 rad,
h = 12.7 mm, E = 3102.75 MPa, nu = 0.3; straight edges hinged (translations fixed, rotations free; in-plane restraint assumed), curved
edges free; central point load P, deflection of the load point (positive downward).
Model: quarter panel, x axial in [0, L] (x = 0 free curved edge, x = L symmetry), y circumferential (projected) in [0, R sin(theta)]
(y = 0 symmetry, y = R sin(theta) hinged); w0(y) = sqrt(R^2 - y^2) - R cos(theta). Symmetry: x = L: u = 0, betax = 0; y = 0: v = 0,
betay = 0. Load P/4 at the center node; path by displacement control of the center deflection (augmented Newton), 0 to 30 mm.
Meshes 8x8, 16x16, 32x32 (quarter).
Acceptance (fixed before running): limit load, minimum load and their deflections each within 5% of the digitized values; RMS load
error over the 36 points <= 3% of the reference limit load; limit load change 16x16 -> 32x32 <= 1%.
"""
import json
import time
from pathlib import Path

import numpy as np

from marguerre import Quad4Marguerre, U, V, W, BX, BY
from fea_engine import Material, D_mindlin_plate, D_plane_stress, FESystem
from fea_engine.mesh import Mesh, rectangle_mesh

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "panel"
R, L, THETA, H = 2.54, 0.254, 0.1, 0.0127
MAT = Material(E=3102.75e6, nu=0.3)
D = (H * D_plane_stress(MAT), *D_mindlin_plate(MAT, H))
YMAX = R * np.sin(THETA)


def model(n):
    m2 = rectangle_mesh(L, YMAX, n, n)
    xy = m2.nodes
    s = FESystem(Mesh(np.column_stack([xy, np.sqrt(R**2 - xy[:, 1]**2) - R * np.cos(THETA)]), m2.elements, dim=3), Quad4Marguerre(),
                 sparse=False)
    tol = 1e-12
    s.fix_dofs(np.where(xy[:, 1] > YMAX - tol)[0], [U, V, W])          # hinged straight edge
    s.fix_dofs(np.where(xy[:, 0] > L - tol)[0], [U, BX])               # symmetry x = L
    s.fix_dofs(np.where(xy[:, 1] < tol)[0], [V, BY])                   # symmetry y = 0
    center = int(np.where((xy[:, 0] > L - tol) & (xy[:, 1] < tol))[0][0])
    return s, 5 * center + W


def critical(s, f, u, K0, n):
    """Relative tangent eigenvalues nearest zero (K v = lam K0 v) and the checkerboard share of w in the lowest one."""
    from scipy.sparse.linalg import eigsh
    K = np.asarray(s.assemble_tangent_stiffness(u, D))[np.ix_(f, f)]
    lam, vec = eigsh(K, k=3, M=K0, sigma=0.0, which="LM")
    k = int(np.argmin(np.abs(lam)))
    full = np.zeros(s.n_dof); full[f] = vec[:, k]
    sgn = np.fromfunction(lambda i, j: (-1.0)**(i + j), (n + 1, n + 1)).ravel()
    w = full[2::5]
    return float(lam[k]), float(abs((w * sgn).sum()) / max(np.abs(w).sum(), 1e-300))


def path(n, targets):
    s, c = model(n)
    free = np.asarray(s.free_dofs)
    g = np.zeros(s.n_dof); g[c] = -0.25                                 # quarter of a downward unit load
    cvec = np.zeros(s.n_dof); cvec[c] = -1.0                            # deflection positive downward
    u, p, out = np.zeros(s.n_dof), 0.0, []
    K0 = np.asarray(s.assemble_tangent_stiffness(np.zeros(s.n_dof), D))[np.ix_(free, free)]
    eig = []
    begun = time.process_time()
    for target in targets:
        for it in range(60):
            r1 = np.asarray(s.assemble_internal_force(u, D))[free] - p * g[free]
            r2 = cvec @ u - target
            if np.linalg.norm(r1) < 1e-7 * max(1.0, abs(p)) and abs(r2) < 1e-12:
                break
            K = np.asarray(s.assemble_tangent_stiffness(u, D))[np.ix_(free, free)]
            nf = len(free)
            J = np.zeros((nf + 1, nf + 1))
            J[:nf, :nf], J[:nf, nf], J[nf, :nf] = K, -g[free], cvec[free]
            d = np.linalg.solve(J, -np.r_[r1, r2])
            u[free] += d[:nf]
            p += d[nf]
        else:
            raise RuntimeError(f"n={n}: no convergence at {target * 1e3:.2f} mm")
        out.append((target, p))
        if abs(target * 1e3 - round(target * 1e3)) < 1e-9:
            eig.append((float(target * 1e3), *critical(s, free, u, K0, n)))
    path.eig = eig
    return np.array(out), time.process_time() - begun


def main():
    ref = np.array([[x, y] for x, y, _ in json.loads((OUT / "roof_reference_digitized.json").read_text())["points_m_N"]])
    targets = np.arange(0.25e-3, 30.0e-3 + 1e-9, 0.25e-3)
    record = {"setup": __doc__, "meshes": {}}
    i_lim = np.argmax(ref[:, 1][ref[:, 0] < 0.015])
    lim_ref = ref[ref[:, 0] < 0.015][i_lim]
    sel = (ref[:, 0] > 0.015) & (ref[:, 0] < 0.025)
    min_ref = ref[sel][np.argmin(ref[sel][:, 1])]
    for n in (8, 16, 32):
        curve, cpu = path(n, targets)
        w, p = curve[:, 0], curve[:, 1]
        k_lim = np.argmax(np.where(w < 0.015, p, -np.inf))
        msel = (w > 0.015) & (w < 0.025)
        k_min = np.where(msel)[0][np.argmin(p[msel])]
        p_at_ref = np.interp(ref[:, 0], w, p)
        rec = {"cpu_s": cpu, "limit": [float(w[k_lim]), float(p[k_lim])], "minimum": [float(w[k_min]), float(p[k_min])],
               "limit_load_ratio": float(p[k_lim] / lim_ref[1]), "limit_deflection_ratio": float(w[k_lim] / lim_ref[0]),
               "minimum_load_ratio": float(p[k_min] / min_ref[1]), "minimum_deflection_ratio": float(w[k_min] / min_ref[0]),
               "rms_error_over_ref_limit": float(np.sqrt(np.mean((p_at_ref - ref[:, 1])**2)) / lim_ref[1]),
               "max_error_over_ref_limit": float(np.abs(p_at_ref - ref[:, 1]).max() / lim_ref[1]),
               "curve_mm_N": [[float(a * 1e3), float(b)] for a, b in curve],
               "critical_eig_mm_lam_checkerboard": path.eig}
        record["meshes"][n] = rec
        print(f"n={n}: limit {p[k_lim]:.1f} N at {w[k_lim] * 1e3:.2f} mm (ratio {rec['limit_load_ratio']:.4f}, {rec['limit_deflection_ratio']:.4f}); "
              f"minimum {p[k_min]:.1f} N at {w[k_min] * 1e3:.2f} mm (ratio {rec['minimum_load_ratio']:.4f}, {rec['minimum_deflection_ratio']:.4f}); "
              f"RMS {rec['rms_error_over_ref_limit']:.4f}, max {rec['max_error_over_ref_limit']:.4f}; cpu {cpu:.0f} s; "
              f"min |critical eig| {min(abs(e[1]) for e in path.eig):.4f} (checkerboard <= {max(e[2] for e in path.eig if abs(e[1]) < 0.2) if any(abs(e[1]) < 0.2 for e in path.eig) else 0:.3f} where < 0.2)", flush=True)
    m16, m32 = record["meshes"][16], record["meshes"][32]
    record["reference"] = {"limit_mm_N": [float(lim_ref[0] * 1e3), float(lim_ref[1])], "minimum_mm_N": [float(min_ref[0] * 1e3), float(min_ref[1])]}
    record["acceptance"] = {
        "limit_and_minimum_within_5pct_32": all(abs(m32[k] - 1) <= 0.05 for k in ("limit_load_ratio", "limit_deflection_ratio",
                                                                                   "minimum_load_ratio", "minimum_deflection_ratio")),
        "rms_le_3pct_32": m32["rms_error_over_ref_limit"] <= 0.03,
        "limit_change_16_32_le_1pct": abs(m32["limit"][1] / m16["limit"][1] - 1) <= 0.01}
    print(json.dumps(record["acceptance"]))
    (OUT / "check_roof_mitc4.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
