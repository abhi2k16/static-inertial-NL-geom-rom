"""Lowest eigenvalues of the constrained tangent along the patch-load path (16x16 vs 32x32), with the checkerboard share of w in each
eigenvector, to test whether the 32x32 departure is a spurious (hourglass-type) instability.   python diag_roof_tangent.py <n>"""
import json
import sys

import numpy as np
from scipy.linalg import eigh

import check_roof as C
import check_roof_patch as PP

n = int(sys.argv[1])
s, c = C.model(n)
f = np.asarray(s.free_dofs)
g = PP.patch_load(s, n)
cvec = g / (-g.sum())
sgn = np.fromfunction(lambda i, j: (-1.0)**(i + j), (n + 1, n + 1)).ravel()
u, p, out = np.zeros(s.n_dof), 0.0, []
for t in np.arange(0.25e-3, 5.0e-3 + 1e-9, 0.25e-3):
    for it in range(60):
        r1 = np.asarray(s.assemble_internal_force(u, C.D))[f] - p * g[f]
        r2 = cvec @ u - t
        if np.linalg.norm(r1) < 1e-7 * max(1.0, abs(p)) and abs(r2) < 1e-12:
            break
        K = np.asarray(s.assemble_tangent_stiffness(u, C.D))[np.ix_(f, f)]
        nf = len(f)
        J = np.zeros((nf + 1, nf + 1))
        J[:nf, :nf], J[:nf, nf], J[nf, :nf] = K, -g[f], cvec[f]
        d = np.linalg.solve(J, -np.r_[r1, r2])
        u[f] += d[:nf]
        p += d[nf]
    if round(t * 1e3, 2) in (1.0, 2.0, 3.0, 3.5, 3.75, 4.0, 4.5, 5.0):
        K = np.asarray(s.assemble_tangent_stiffness(u, C.D))[np.ix_(f, f)]
        K0 = np.asarray(s.assemble_tangent_stiffness(np.zeros(s.n_dof), C.D))[np.ix_(f, f)]
        lam, vec = eigh(K, K0, subset_by_index=[0, 3])       # tangent relative to the initial stiffness: 1 = unchanged, 0 = critical
        full = np.zeros((s.n_dof, 4)); full[f] = vec
        cb = [float(abs((full[2::5, k] * sgn).sum()) / np.abs(full[2::5, k]).sum()) for k in range(4)]
        w = full[2::5, 0]
        out.append({"patch_mm": round(t * 1e3, 2), "load_N": p, "lowest_rel_eigs": lam.tolist(), "checkerboard_share": cb})
        print(f"n={n} {t*1e3:5.2f} mm  P {p:7.1f} N  lowest K/K0 eigs {np.round(lam, 4)}  checkerboard {np.round(cb, 3)}", flush=True)
json.dump(out, open(C.OUT / f"diag_roof_tangent_{n}.json", "w"), indent=1)
