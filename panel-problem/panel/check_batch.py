"""Batched Quad4Marguerre kernels + study-local assembler/Newmark driver (panel_fast.py): agreement with the per-element loop and
with fea_engine's transient solver, and a cost profile per component.

    python check_batch.py   -> results/panel/check_batch.json

1. Kernel agreement (12 x 12 and 24 x 24 development panel of check_transient.py, at a deformed state: random field of amplitude
   about 1 h in w on a sine shape, 0.05 h in u, v, rotations of matching size): max |fast - loop| / max |loop| for the internal
   force and the free-block tangent (fast = Assembler, loop = FESystem per-element assembly). Pass if below 1e-12.
2. Short transient agreement (12 x 12, the check_transient preload to 1 h, free release, dt = 7.8125 us, 1 ms = 128 steps, tol 1e-8):
   fea_engine.solve_nonlinear_transient (loop assembly, dense) vs panel_fast.newmark. Max |difference| over all steps and free DOFs
   relative to the max |u|, and the same for the patch strain of check_transient. Pass if below 1e-8 (the Newton tolerance level).
3. Profile (median of repeats, single thread) on 12, 24, 48: loop force / loop dense tangent (n <= 24), fast force, fast CSR
   tangent, SuperLU factor + solve of K_T + a0 M, dense solve (n <= 24).
"""
import json
import time

import numpy as np
import scipy.sparse.linalg as spla

import check_transient as ct
from check_transient import LX, LY, H, RHO, D, EL, arc, OUT
from panel_fast import Assembler, newmark
from fea_engine import FESystem
from fea_engine.mesh import Mesh, rectangle_mesh
from fea_engine.nonlinear_solver import solve_nonlinear_transient


def build(n, sparse):
    m2 = rectangle_mesh(LX, LY, n, n)
    xy = m2.nodes
    s = FESystem(Mesh(np.column_stack([xy, arc(xy[:, 1])]), m2.elements, dim=3), EL, sparse=sparse)
    s.assemble_mass(RHO)
    edge = np.where((xy[:, 0] < 1e-12) | (xy[:, 0] > LX - 1e-12) | (xy[:, 1] < 1e-12) | (xy[:, 1] > LY - 1e-12))[0]
    s.fix_dofs(edge, [0, 1, 2, 3, 4])
    return s


def state(s, seed=0):
    rng = np.random.default_rng(seed)
    u = np.zeros(s.n_dof)
    nodes = s.mesh.nodes
    shape = np.sin(np.pi * nodes[:, 0] / LX) * np.sin(np.pi * nodes[:, 1] / LY)
    u[2::5] = -H * shape * (1 + 0.3 * rng.standard_normal(len(nodes)))
    for c, a in ((0, 0.05 * H), (1, 0.05 * H), (3, H / LX), (4, H / LY)):
        u[c::5] = a * rng.standard_normal(len(nodes))
    u[np.setdiff1d(np.arange(s.n_dof), s.free_dofs)] = 0.0
    return u


def timed(fn, reps):
    out, ts = None, []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t)
    return out, float(np.median(ts))


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def main():
    rec = {"setup": __doc__, "kernel_agreement": {}, "profile_s": {}}
    for n in (12, 24):
        s = build(n, sparse=False)
        asm = Assembler(s, D)
        u = state(s)
        f = asm.free
        rec["kernel_agreement"][f"n{n}"] = {
            "force": rel(asm.force(u), s.assemble_internal_force(u, D)),
            "tangent": rel(asm.tangent(u).toarray(), np.asarray(s.assemble_tangent_stiffness(u, D))[np.ix_(f, f)]),
            "strain_energy": abs(asm.strain_energy(u) - ct.energy_strain(s, u)) / ct.energy_strain(s, u)}
        print(n, rec["kernel_agreement"][f"n{n}"], flush=True)
    rec["kernel_pass"] = all(v < 1e-12 for d in rec["kernel_agreement"].values() for v in d.values())

    s = ct.build(12)
    asm = Assembler(s, D)
    u0, _ = ct.preload(s)
    dt, T = 15.625e-6 / 2, 1e-3
    c = time.process_time()
    t_ref, U_ref = solve_nonlinear_transient(s, D, ct.NoLoad(), T, dt, beta=0.25, gamma=0.5, u0=u0, v0=np.zeros(s.n_dof), tol=1e-8, max_iter=40)
    cpu_ref = time.process_time() - c
    c = time.process_time()
    t_new, U_new, _, its = newmark(asm, T, dt, u0, tol=1e-8, max_iter=40)
    cpu_new = time.process_time() - c
    U_ref = np.asarray(U_ref)
    eps_ref = np.array([ct.strain(s, x) for x in U_ref[::8]])
    eps_new = np.array([ct.strain(s, x) for x in U_new[::8]])
    rec["transient_agreement"] = {"steps": int(len(its)), "u_rel": rel(U_new, U_ref), "strain_rel": rel(eps_new, eps_ref),
                                  "newton_iters_mean": float(its.mean()), "cpu_fea_engine_s": cpu_ref, "cpu_fast_s": cpu_new}
    rec["transient_pass"] = rec["transient_agreement"]["u_rel"] < 1e-8 and rec["transient_agreement"]["strain_rel"] < 1e-8
    print(rec["transient_agreement"], flush=True)

    for n in (12, 24, 48):
        s = build(n, sparse=True)
        u = state(s)
        asm = Assembler(s, D)
        a0 = 1 / (0.25 * (15.625e-6 / 2)**2)
        p, reps = {}, (5 if n < 48 else 3)
        if n <= 24:
            _, p["loop_force"] = timed(lambda: s.assemble_internal_force(u, D), reps)
            _, p["loop_tangent_dense"] = timed(lambda: s.assemble_tangent_stiffness(u, D), reps)
        asm.force(u)
        _, p["fast_force"] = timed(lambda: asm.force(u), reps)
        K, p["fast_tangent_csr"] = timed(lambda: asm.tangent(u), reps)
        Keff = (K + a0 * asm.M).tocsc()
        r = np.ones(asm.nf)
        _, p["superlu_factor_solve"] = timed(lambda: spla.splu(Keff).solve(r), reps)
        if n <= 24:
            Kd = Keff.toarray()
            _, p["dense_solve"] = timed(lambda: np.linalg.solve(Kd, r), reps)
        p["n_free"] = int(asm.nf)
        rec["profile_s"][f"n{n}"] = p
        print(n, p, flush=True)
    (OUT / "check_batch.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
