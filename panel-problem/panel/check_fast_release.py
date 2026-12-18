"""Fast preload + release (panel_fast.py) on 12, 24, 48: agreement with the loop path and cost per step.

    python check_fast_release.py   -> results/panel/check_fast_release.json

12 x 12: fast preload vs check_transient.preload (loop, dense bordered): relative difference of u and of the preload force.
         1 ms release (dt 7.8125 us) with newton="full" and "modified" vs fea_engine.solve_nonlinear_transient from the same u0:
         max |difference| / max |u| and patch-strain difference / peak. Pass: below 1e-6 (the 0.1% gate is 1e-3).
24, 48:  fast preload CPU and force; 1 ms release, full and modified Newton: CPU per step, Newton iterations and factorizations,
         and full vs modified difference.
"""
import json
import time

import numpy as np

import check_transient as ct
from check_transient import D, H, OUT
from check_batch import build
from panel_fast import Assembler, newmark, preload
from fea_engine.nonlinear_solver import solve_nonlinear_transient

DT, T = 15.625e-6 / 2, 1e-3


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def main():
    rec = {"setup": __doc__}
    for n in (12, 24, 48):
        s = build(n, sparse=True)
        asm = Assembler(s, D)
        g = ct.patch_load(s)
        c = time.process_time()
        u0, p = preload(asm, g, g, H)
        r = {"n_free": asm.nf, "preload_cpu_s": time.process_time() - c, "preload_N": float(p)}
        runs = {}
        for mode in ("full", "modified"):
            c = time.process_time()
            t, U, _, its = newmark(asm, T, DT, u0, newton=mode)
            cpu = time.process_time() - c
            runs[mode] = U
            r[mode] = {"cpu_per_step_s": cpu / len(its), "newton_iters_mean": float(its.mean())}
        r["full_vs_modified_u"] = rel(runs["modified"], runs["full"])
        if n == 12:
            sd = ct.build(12)
            u_loop, p_loop = ct.preload(sd)
            r["preload_vs_loop"] = {"u": rel(u0, u_loop), "p": abs(p - p_loop) / abs(p_loop)}
            _, U_ref = solve_nonlinear_transient(sd, D, ct.NoLoad(), T, DT, beta=0.25, gamma=0.5, u0=u0, v0=np.zeros(sd.n_dof), tol=1e-8, max_iter=40)
            U_ref = np.asarray(U_ref)
            e_ref = np.array([ct.strain(sd, x) for x in U_ref[::8]])
            for mode, U in runs.items():
                r[mode]["vs_fea_engine_u"] = rel(U, U_ref)
                r[mode]["vs_fea_engine_strain"] = rel(np.array([ct.strain(sd, x) for x in U[::8]]), e_ref)
            r["pass"] = bool(r["preload_vs_loop"]["u"] < 1e-6 and all(r[m][k] < 1e-6 for m in runs for k in ("vs_fea_engine_u", "vs_fea_engine_strain")))
        rec[f"n{n}"] = r
        print(n, json.dumps(r), flush=True)
    (OUT / "check_fast_release.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
