"""Mesh-convergence check of the hinged roof under a distributed patch load (convergence only; the point-load benchmark stays failed).

    python check_roof_patch.py <n>        -> results/panel/roof_patch_<n>.json   (n = 8, 16, 32; run in parallel)
    python check_roof_patch.py compare    -> results/panel/check_roof_patch.json

Same roof, quarter model and boundary conditions as check_roof.py. Load: uniform pressure on a full patch of 127 x 126.8 mm centered on C
(quarter patch x in [L - L/4, L], y in [0, YMAX/4]); its edges lie on element boundaries for n = 8, 16, 32 (2, 4, 8 elements per
direction). Consistent nodal loads (2x2 Gauss of q N_a over the patch elements); the assembled quarter resultant is checked to equal 1/4
of the total. Control: patch-averaged deflection (area-weighted with the same consistent weights, i.e. work-conjugate), 0 to 15 mm in
0.25 mm steps (past the first limit point). Recorded: load, center deflection, patch-averaged deflection, deflection profiles at fixed
distances 0, 32, 64, 96, 128, 192, 254 mm from C along both center lines (interpolated on grid lines), and CPU time.
Criteria (fixed before running): limit load change 16x16 -> 32x32 <= 1%; RMS load difference 16x16 vs 32x32 at matched patch-averaged
deflection <= 1% of the 32x32 limit load.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import check_roof as C
from marguerre import GP2, W, _shape

OUT = C.OUT
DIST = np.array([0, 32, 64, 96, 128, 192, 254]) * 1e-3
TARGETS = np.arange(0.25e-3, 15.0e-3 + 1e-9, 0.25e-3)


def patch_load(s, n):
    """Consistent nodal loads of a unit total pressure resultant (quarter share), negative z."""
    nodes = s.mesh.nodes
    x0, y1 = C.L - C.L / 4, C.YMAX / 4
    area_quarter = (C.L / 4) * (C.YMAX / 4)
    q = 1.0 / (4 * area_quarter)                      # pressure giving total resultant 1 over the full patch
    g = np.zeros(s.n_dof)
    for conn in s.mesh.elements:
        xy = nodes[conn][:, :2]
        cx, cy = xy.mean(axis=0)
        if not (cx > x0 and cy < y1):
            continue
        for p, wgt in zip(*GP2):
            N, dN = _shape(*p)
            J = dN @ xy
            g[5 * np.asarray(conn) + W] += -q * N * np.linalg.det(J) * wgt
    return g


def run(n):
    s, c = C.model(n)
    f = np.asarray(s.free_dofs)
    g = patch_load(s, n)
    resultant = -g.sum()
    cvec = g / (-g.sum())                              # patch-averaged DOWNWARD deflection: -(area-weighted mean of w)
    nodes = s.mesh.nodes
    u, p, rows = np.zeros(s.n_dof), 0.0, []
    K0 = np.asarray(s.assemble_tangent_stiffness(np.zeros(s.n_dof), C.D))[np.ix_(f, f)]
    begun = time.process_time()
    for t in TARGETS:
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
        else:
            raise RuntimeError(f"n={n}: no convergence at {t * 1e3:.2f} mm")
        Wf = -u[2::5]
        ax = np.where(np.abs(nodes[:, 1]) < 1e-12)[0]                       # y = 0 line
        ci = np.where(np.abs(nodes[:, 0] - C.L) < 1e-12)[0]                 # x = L line
        prof_ax = np.interp(DIST, np.sort(C.L - nodes[ax, 0]), Wf[ax][np.argsort(C.L - nodes[ax, 0])])
        prof_ci = np.interp(np.minimum(DIST, C.YMAX), np.sort(nodes[ci, 1]), Wf[ci][np.argsort(nodes[ci, 1])])
        crit = C.critical(s, f, u, K0, n) if abs(t * 1e3 - round(t * 1e3)) < 1e-9 else (None, None)
        rows.append({"patch_mm": float(t * 1e3), "load_N": float(p), "center_mm": float(-u[c] * 1e3), "critical_eig": crit[0],
                     "critical_checkerboard": crit[1],
                     "profile_axial_mm": (prof_ax * 1e3).tolist(), "profile_circ_mm": (prof_ci * 1e3).tolist()})
    rec = {"n": n, "quarter_resultant_of_unit_total": float(resultant), "cpu_s": time.process_time() - begun, "rows": rows}
    (OUT / f"roof_patch_{n}_mitc4.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"n={n}: quarter resultant {resultant:.12f} (expected 0.25); cpu {rec['cpu_s']:.0f} s", flush=True)


def compare():
    recs = {n: json.loads((OUT / f"roof_patch_{n}_mitc4.json").read_text()) for n in (8, 16, 32)}
    out = {"setup": __doc__, "meshes": {}}
    for n, r in recs.items():
        P = np.array([x["load_N"] for x in r["rows"]])
        k = int(np.argmax(P))
        crit = [(x["patch_mm"], x["critical_eig"], x["critical_checkerboard"]) for x in r["rows"] if x["critical_eig"] is not None]
        out.setdefault("critical", {})[n] = crit
        out["meshes"][n] = {"limit_N": float(P[k]), "limit_patch_mm": r["rows"][k]["patch_mm"], "limit_center_mm": r["rows"][k]["center_mm"],
                            "limit_is_interior": bool(0 < k < len(P) - 1), "cpu_s": r["cpu_s"],
                            "quarter_resultant": r["quarter_resultant_of_unit_total"],
                            "profile_axial_at_limit_mm": r["rows"][k]["profile_axial_mm"], "profile_circ_at_limit_mm": r["rows"][k]["profile_circ_mm"],
                            "center_over_patch_at_6mm": next(x["center_mm"] / x["patch_mm"] for x in r["rows"] if abs(x["patch_mm"] - 6.0) < 1e-9)}
    P16 = np.array([x["load_N"] for x in recs[16]["rows"]])
    P32 = np.array([x["load_N"] for x in recs[32]["rows"]])
    lim32 = out["meshes"][32]["limit_N"]
    out["criteria"] = {"limit_change_16_32": float(lim32 / out["meshes"][16]["limit_N"] - 1),
                       "rms_path_diff_16_32_over_limit": float(np.sqrt(np.mean((P16 - P32)**2)) / lim32)}
    out["criteria"]["pass"] = abs(out["criteria"]["limit_change_16_32"]) <= 0.01 and out["criteria"]["rms_path_diff_16_32_over_limit"] <= 0.01
    (OUT / "check_roof_patch_mitc4.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n, v in out["meshes"].items():
        print(n, f"limit {v['limit_N']:.1f} N at patch {v['limit_patch_mm']:.2f} mm (center {v['limit_center_mm']:.2f} mm), interior {v['limit_is_interior']}; "
                 f"center/patch at 6 mm {v['center_over_patch_at_6mm']:.4f}; axial profile at limit {np.round(v['profile_axial_at_limit_mm'], 3)}")
    for n, crit in out["critical"].items():
        print(n, "critical eig by mm:", [(m, round(l, 3), round(c, 2)) for m, l, c in crit])
    print(json.dumps(out["criteria"]))


if __name__ == "__main__":
    compare() if sys.argv[1] == "compare" else run(int(sys.argv[1]))
