"""Transient feasibility for a development panel (Quad4Marguerre, MITC4): time-step convergence, energy, critical eigenvalue, cost.

    python check_transient.py <n> <k> <window_ms>   -> results/panel/transient_n<n>_k<k>.npz/.json
    python check_transient.py compare                -> results/panel/check_transient.json

Fixed before running (9 Dec 2026). Development panel (not the production choice): plan 228.6 x 228.6 mm, h = 0.787 mm, steel
(E 204.8 GPa, nu 0.3, rho 7870), cylindrical rise 4h (circular arc across y), all four edges clamped (all DOFs).
Preload: uniform downward pressure on the patch x/L in [1/4, 1/2], y/W in [1/4, 1/2] (consistent nodal loads), solved by displacement
control to a patch-averaged downward deflection of 1.0 h; released with zero velocity, load removed, no damping.
Meshes n x n with n = 12 and 24 (patch edges on element boundaries). Newmark average acceleration (fea_engine solve_nonlinear_transient,
tol 1e-8); dt = 15.625 us / 2^k; output every 15.625 us.
Outputs: first six linear modal coordinates (M-orthogonal projection), center deflection, patch-averaged top-surface circumferential
strain e_yy on the strain patch x/L in [2/3, 5/6], y/W in [1/3, 1/2] (away from the preload edges); total energy (kinetic from the
Newmark velocity + strain energy); critical eigenvalue of the tangent relative to the initial stiffness, with the checkerboard share of its
deflection pattern, at t = 0 and every 1 ms; CPU of the preload solve, of the integration and of the eigen diagnostics separately.
Gate for time-step convergence (fixed now): own-peak RMS difference between k and k+1 below 0.1% for the patch strain and for every
non-weak modal coordinate; a coordinate is weak if sqrt(lambda_i) x peak < 1e-3 of the largest such value (reported, energy-scaled).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from marguerre import Quad4Marguerre, U, V, W, BX, BY, GP2, _shape
from fea_engine import Material, D_mindlin_plate, D_plane_stress, FESystem
from fea_engine.mesh import Mesh, rectangle_mesh
from fea_engine.nonlinear_solver import solve_nonlinear_transient

OUT = Path(__file__).resolve().parent.parent / "results" / "panel"
LX = LY = 0.2286
H, RISE = 0.000787, 4 * 0.000787
MAT = Material(E=204.8e9, nu=0.3, rho=7870.0)
D = (H * D_plane_stress(MAT), *D_mindlin_plate(MAT, H))
RHO = np.diag([MAT.rho * H] * 3 + [MAT.rho * H**3 / 12] * 2)
OUTPUT_STEP = 15.625e-6
PRE = (0.25, 0.5, 0.25, 0.5)
STR = (2 / 3, 5 / 6, 1 / 3, 0.5)
EL = Quad4Marguerre()


def arc(y):
    a = LY / 2
    r = (a**2 + RISE**2) / (2 * RISE)
    return np.sqrt(r**2 - (y - a)**2) - (r - RISE)


def build(n):
    m2 = rectangle_mesh(LX, LY, n, n)
    xy = m2.nodes
    s = FESystem(Mesh(np.column_stack([xy, arc(xy[:, 1])]), m2.elements, dim=3), EL, sparse=False)
    s.assemble_mass(RHO)
    edge = np.where((xy[:, 0] < 1e-12) | (xy[:, 0] > LX - 1e-12) | (xy[:, 1] < 1e-12) | (xy[:, 1] > LY - 1e-12))[0]
    s.fix_dofs(edge, [0, 1, 2, 3, 4])
    s.C = np.zeros_like(np.asarray(s.M))
    return s


def inside(conn, s, box):
    c = s.mesh.nodes[conn][:, :2].mean(axis=0) / np.array([LX, LY])
    return box[0] < c[0] < box[1] and box[2] < c[1] < box[3]


def patch_load(s):
    g = np.zeros(s.n_dof)
    for conn in s.mesh.elements:
        if not inside(conn, s, PRE):
            continue
        xy = s.mesh.nodes[conn][:, :2]
        for p, wgt in zip(*GP2):
            N, dN = _shape(*p)
            g[5 * np.asarray(conn) + W] -= N * np.linalg.det(dN @ xy) * wgt
    return g / -g.sum()                       # unit total downward resultant


def strain(s, u):
    top = area = 0.0
    for conn in s.mesh.elements:
        if not inside(conn, s, STR):
            continue
        ue = np.concatenate([u[5 * k:5 * k + 5] for k in conn])
        for wA, et, _, _ in EL.surface_strain_points(s.mesh.nodes[conn], ue, H):
            top += wA * et[1]; area += wA
    return top / area


def energy_strain(s, u):
    return sum(EL.strain_energy(s.mesh.nodes[c], np.concatenate([u[5 * k:5 * k + 5] for k in c]), D) for c in s.mesh.elements)


def critical(s, f, u, K0, n):
    K = np.asarray(s.assemble_tangent_stiffness(u, D))[np.ix_(f, f)]
    lam, vec = eigsh(K, k=3, M=K0, sigma=0.0, which="LM")
    k = int(np.argmin(np.abs(lam)))
    full = np.zeros(s.n_dof); full[f] = vec[:, k]
    sgn = np.fromfunction(lambda i, j: (-1.0)**(i + j), (n + 1, n + 1)).ravel()
    w = full[2::5]
    return float(lam[k]), float(abs((w * sgn).sum()) / max(np.abs(w).sum(), 1e-300))


def preload(s):
    f = np.asarray(s.free_dofs)
    g = patch_load(s)
    cvec = g.copy()        # g holds minus the patch weights (unit resultant), so c.u = -(weighted mean of w) = downward patch average
    u, p = np.zeros(s.n_dof), 0.0
    for t in np.linspace(0.1, 1.0, 10) * H:
        for it in range(60):
            r1 = np.asarray(s.assemble_internal_force(u, D))[f] - p * g[f]
            r2 = cvec @ u - t
            if np.linalg.norm(r1) < 1e-7 * max(1.0, abs(p)) and abs(r2) < 1e-14:
                break
            K = np.asarray(s.assemble_tangent_stiffness(u, D))[np.ix_(f, f)]
            nf = len(f)
            J = np.zeros((nf + 1, nf + 1))
            J[:nf, :nf], J[:nf, nf], J[nf, :nf] = K, -g[f], cvec[f]
            d = np.linalg.solve(J, -np.r_[r1, r2])
            u[f] += d[:nf]
            p += d[nf]
        else:
            raise RuntimeError("preload did not converge")
    return u, p


class NoLoad:
    def force_at(self, t, n_dof, nodes_per_node):
        return np.zeros(n_dof)


def run(n, k, window_ms):
    s = build(n)
    f = np.asarray(s.free_dofs)
    K0 = np.asarray(s.assemble_tangent_stiffness(np.zeros(s.n_dof), D))[np.ix_(f, f)]
    Mff = np.asarray(s.M)[np.ix_(f, f)]
    lam, phi = eigh(K0, Mff, subset_by_index=[0, 5])
    cpu = time.process_time()
    u0, p = preload(s)
    pre_cpu = time.process_time() - cpu
    eig_cpu = time.process_time()
    crit = [(0.0, *critical(s, f, u0, K0, n))]
    eig_cpu = time.process_time() - eig_cpu
    dt = OUTPUT_STEP / 2**k
    cpu = time.process_time()
    t, U_hist = solve_nonlinear_transient(s, D, NoLoad(), window_ms * 1e-3, dt, beta=0.25, gamma=0.5, u0=u0, v0=np.zeros(s.n_dof),
                                          tol=1e-8, max_iter=40)
    run_cpu = time.process_time() - cpu
    U_hist = np.asarray(U_hist)
    v = np.zeros_like(U_hist)
    for i in range(len(U_hist) - 1):
        v[i + 1] = 2 * (U_hist[i + 1] - U_hist[i]) / dt - v[i]
    pick = slice(None, None, 2**k)
    t, U, Vv = np.asarray(t)[pick], U_hist[pick], v[pick]
    Mfull = np.asarray(s.M)
    q = U[:, f] @ (Mff @ phi)
    center = np.argmin(np.hypot(s.mesh.nodes[:, 0] - LX / 2, s.mesh.nodes[:, 1] - LY / 2))
    e_cpu = time.process_time()
    eps = np.array([strain(s, u) for u in U])
    every = max(1, int(round(1e-3 / OUTPUT_STEP)))
    energy = np.array([0.5 * Vv[i] @ Mfull @ Vv[i] + energy_strain(s, U[i]) for i in range(0, len(U), 8)])
    post_cpu = time.process_time() - e_cpu
    c0 = time.process_time()
    for i in range(every, len(U), every):
        crit.append((float(t[i] * 1e3), *critical(s, f, U[i], K0, n)))
    eig_cpu += time.process_time() - c0
    rec = {"n": n, "k": k, "dt_us": dt * 1e6, "window_ms": window_ms, "preload_N": float(p), "n_steps": int(round(window_ms * 1e-3 / dt)),
           "cpu_s": {"preload": pre_cpu, "integration": run_cpu, "per_step": run_cpu / round(window_ms * 1e-3 / dt), "eigen_diagnostics": eig_cpu,
                     "postprocessing": post_cpu},
           "modal_hz": (np.sqrt(lam) / (2 * np.pi)).tolist(),
           "energy_max_rel_dev": float(np.abs(energy - energy[0]).max() / energy[0]), "critical": crit}
    np.savez_compressed(OUT / f"transient_n{n}_k{k}.npz", t=t, q=q, center=-U[:, 5 * center + W], strain=eps, lam=lam)
    (OUT / f"transient_n{n}_k{k}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k_: v_ for k_, v_ in rec.items() if k_ != "critical"}), "critical", [(round(a, 2), round(b, 3), round(c, 3)) for a, b, c in crit], flush=True)


def own_peak(a, ref):
    return 100 * np.sqrt(np.mean((a - ref)**2, axis=0)) / np.abs(ref).max(axis=0)


def compare():
    out = {"setup": __doc__}
    files = sorted(OUT.glob("transient_n*_k*.npz"))
    data = {f.stem: np.load(f) for f in files}
    recs = {f.stem: json.loads(f.with_suffix(".json").read_text()) for f in files}
    for n in (12, 24):
        ks = sorted(int(key.split("_k")[1]) for key in data if key.startswith(f"transient_n{n}_"))
        for k in ks[:-1]:
            a, b = data[f"transient_n{n}_k{k}"], data[f"transient_n{n}_k{k + 1}"]
            m = min(len(a["t"]), len(b["t"]))
            lam = b["lam"]
            weight = np.sqrt(lam) * np.abs(b["q"][:m]).max(axis=0)
            weak = weight < 1e-3 * weight.max()
            dq = own_peak(a["q"][:m], b["q"][:m])
            ds = float(own_peak(a["strain"][:m], b["strain"][:m]))
            out[f"n{n}_k{k}_vs_k{k + 1}"] = {"modal_own_peak_pct": dq.tolist(), "weak": weak.tolist(), "strain_own_peak_pct": ds,
                                             "center_own_peak_pct": float(own_peak(a["center"][:m], b["center"][:m])),
                                             "gate_pass": bool(ds < 0.1 and all(d < 0.1 for d, w in zip(dq, weak) if not w))}
            print(n, k, out[f"n{n}_k{k}_vs_k{k + 1}"])
    for kk in (1, 2):
        if f"transient_n12_k{kk}" in data and f"transient_n24_k{kk}" in data:
            a, b = data[f"transient_n12_k{kk}"], data[f"transient_n24_k{kk}"]
            m = min(len(a["t"]), len(b["t"]))
            out[f"mesh_12_vs_24_k{kk}"] = {"strain_own_peak_pct": float(own_peak(a["strain"][:m], b["strain"][:m])),
                                         "center_own_peak_pct": float(own_peak(a["center"][:m], b["center"][:m])),
                                         "modal_hz_12": recs[f"transient_n12_k{kk}"]["modal_hz"], "modal_hz_24": recs[f"transient_n24_k{kk}"]["modal_hz"]}
            print("mesh", kk, out[f"mesh_12_vs_24_k{kk}"])
    out["runs"] = {k: {x: v[x] for x in ("cpu_s", "energy_max_rel_dev", "preload_N", "n_steps", "dt_us")} for k, v in recs.items()}
    out["critical"] = {k: v["critical"] for k, v in recs.items()}
    (OUT / "check_transient.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    compare() if sys.argv[1] == "compare" else run(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
