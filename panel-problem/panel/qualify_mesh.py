"""Mesh and time-step qualification on the development release (step 2 of the panel plan; fixed 9 Dec 2026 before running).

    python qualify_mesh.py run <n> <k> [window_ms]  -> results/panel/qualify/release_n<n>_k<k>.npz/.json   (default 40 ms)
    python qualify_mesh.py statics         -> results/panel/qualify/statics.json                 (n = 12, 24, 48, 96)
    python qualify_mesh.py compare         -> results/panel/qualify/qualify.json

Same development panel, preload patch, preload level (1.0 h patch-averaged downward deflection), strain patch and free undamped
release as check_transient.py. Solver: panel_fast (batched kernels, sparse, Newmark average acceleration, modified Newton, tol 1e-8;
agreement with fea_engine's solver checked in check_fast_release.py). dt = 15.625 us / 2^k; outputs every 15.625 us.
Runs: n = 24 and 48, k = 1 and 2, window 40 ms. A k = 3 run on the candidate mesh only if its k1 vs k2 comparison fails the gate.
Added 9 Dec after the first results (user approved): n = 48, k = 3, 40 ms (gate k2 vs k3) and n = 96, k = 2, 20 ms (48 vs 96 history
difference with the same metrics as 24 vs 48, window 20 ms only).
Statics (no transient): first six linear frequencies, preload force and the static patch strain at the preload state for
n = 12, 24, 48, 96 (Richardson-type check of the 48 x 48 error).

Recorded per run: six linear modal coordinates of that mesh (M-orthogonal projection), center deflection, top-surface patch strain
(e_xx, e_yy, g_xy; e_yy is the primary output), total energy every 8 outputs, critical tangent eigenvalue (relative to the initial
stiffness) with its checkerboard share at t = 0 and every 5 ms, CPU of preload, integration and eigen diagnostics.

Metrics (computed for the windows 0-20 ms and 0-40 ms; normalization by the peak of the reference signal over the window):
1. Time-step gate, same mesh, k1 vs k2 (k2 as reference): own-peak RMS difference of the patch strain e_yy and of every non-weak
   modal coordinate (weak: sqrt(lambda) x peak < 1e-3 of the largest); pass if all below 0.1%.
2. Mesh, 24 vs 48 at k = 2 (48 as reference), for patch strain e_yy and center deflection:
   a. total own-peak RMS difference;
   b. static difference at t = 0 (preload state), % of peak;
   c. peak-amplitude difference (max|a| - max|b|) / max|b|;
   d. drift-removed difference: minimum over a uniform time scale s in [0.95, 1.05] (step 1e-4) of the own-peak RMS of
      a(s t) - b(t) over t <= window / 1.05; report s* and the residual. The residual measures amplitude and shape; the gap to (a)
      is the part removable by a uniform frequency shift.
   Also the first six frequencies and the preload force on both meshes.
3. Window content: number of cycles of the lowest mode, f1 x window.
No acceptance threshold is set here: the production mesh, time step and window are chosen from these numbers by the user and frozen
before any prospective release.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import LX, LY, H, D, PRE, STR, OUTPUT_STEP
from check_batch import build
from panel_fast import Assembler, newmark, preload, factor

OUT = ct.OUT / "qualify"
WINDOW_MS = 40.0


def mask_of(s, box):
    return np.array([ct.inside(c, s, box) for c in s.mesh.elements])


def setup(n):
    s = build(n, sparse=True)
    asm = Assembler(s, D)
    g = ct.patch_load(s)
    return s, asm, g


def modes(asm, k=6):
    K0 = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K0, k=k, M=asm.M, sigma=0.0, which="LM")
    o = np.argsort(lam)
    lam, phi = lam[o], phi[:, o]
    phi = phi * np.sign(phi[np.abs(phi).argmax(axis=0), np.arange(k)])     # deterministic sign: largest entry positive
    return K0, lam, phi


def critical(asm, u, K0, n):
    K = asm.tangent(u)
    lam, vec = eigsh(K, k=3, M=K0, sigma=0.0, which="LM")
    j = int(np.argmin(np.abs(lam)))
    full = np.zeros(asm.n); full[asm.free] = vec[:, j]
    sgn = np.fromfunction(lambda i, jj: (-1.0)**(i + jj), (n + 1, n + 1)).ravel()
    w = full[2::5]
    return float(lam[j]), float(abs((w * sgn).sum()) / max(np.abs(w).sum(), 1e-300))


def run(n, k, window_ms=WINDOW_MS):
    OUT.mkdir(parents=True, exist_ok=True)
    s, asm, g = setup(n)
    smask = mask_of(s, STR)
    if n <= 24:                                   # vectorized strain vs the loop version of check_transient
        u_test = np.random.default_rng(0).standard_normal(asm.n) * 1e-4
        u_test[np.setdiff1d(np.arange(asm.n), asm.free)] = 0
        e_fast, e_loop = asm.surface_strain(u_test, smask, H)[1], ct.strain(s, u_test)
        assert abs(e_fast - e_loop) <= 1e-10 * abs(e_loop), (e_fast, e_loop)
    K0, lam, phi = modes(asm)
    c = time.process_time(); u0, p = preload(asm, g, g, H); pre_cpu = time.process_time() - c
    c = time.process_time(); crit = [(0.0, *critical(asm, u0, K0, n))]; eig_cpu = time.process_time() - c
    dt = OUTPUT_STEP / 2**k
    every = 2**k
    c = time.process_time()
    t, U, Vel, its = newmark(asm, window_ms * 1e-3, dt, u0, newton="modified", record_every=every)
    run_cpu = time.process_time() - c
    f = asm.free
    q = U[:, f] @ (asm.M @ phi)
    center = int(np.argmin(np.hypot(s.mesh.nodes[:, 0] - LX / 2, s.mesh.nodes[:, 1] - LY / 2)))
    eps = asm.surface_strain(U, smask, H)
    energy = np.array([0.5 * Vel[i][f] @ (asm.M @ Vel[i][f]) + asm.strain_energy(U[i]) for i in range(0, len(U), 8)])
    c = time.process_time()
    per = int(round(5e-3 / OUTPUT_STEP))
    for i in range(per, len(U), per):
        crit.append((float(t[i] * 1e3), *critical(asm, U[i], K0, n)))
    eig_cpu += time.process_time() - c
    rec = {"n": n, "k": k, "dt_us": dt * 1e6, "window_ms": window_ms, "preload_N": float(p), "n_steps": int(len(its)),
           "newton_iters_mean": float(its.mean()),
           "cpu_s": {"preload": pre_cpu, "integration": run_cpu, "per_step": run_cpu / len(its), "eigen_diagnostics": eig_cpu},
           "modal_hz": (np.sqrt(lam) / (2 * np.pi)).tolist(),
           "energy_max_rel_dev": float(np.abs(energy - energy[0]).max() / energy[0]), "critical": crit}
    np.savez_compressed(OUT / f"release_n{n}_k{k}.npz", t=t, q=q, center=-U[:, 5 * center + 2], strain=eps, lam=lam)
    (OUT / f"release_n{n}_k{k}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({a: b for a, b in rec.items() if a != "critical"}), flush=True)


def statics():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}
    for n in (12, 24, 48, 96):
        c = time.process_time()
        s, asm, g = setup(n)
        _, lam, _ = modes(asm)
        u0, p = preload(asm, g, g, H)
        eps = asm.surface_strain(u0, mask_of(s, STR), H)
        rec[f"n{n}"] = {"modal_hz": (np.sqrt(lam) / (2 * np.pi)).tolist(), "preload_N": float(p), "static_patch_strain": eps.tolist(),
                        "cpu_s": time.process_time() - c}
        print(n, rec[f"n{n}"], flush=True)
    (OUT / "statics.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


def own_peak(a, ref):
    return 100 * np.sqrt(np.mean((a - ref)**2, axis=0)) / np.abs(ref).max(axis=0)


def drift_removed(t, a, b, T):
    sel = t <= T / 1.05
    best = (np.inf, 1.0)
    for sc in np.arange(0.95, 1.05 + 5e-5, 1e-4):
        r = float(own_peak(np.interp(sc * t[sel], t, a), b[sel]))
        if r < best[0]:
            best = (r, float(sc))
    return {"residual_pct": best[0], "scale": best[1]}


def compare():
    data = {p.stem: np.load(p) for p in sorted(OUT.glob("release_n*_k*.npz"))}
    recs = {p.stem: json.loads(p.with_suffix(".json").read_text()) for p in sorted(OUT.glob("release_n*_k*.npz"))}
    out = {"setup": __doc__, "gate": {}, "mesh": {}}
    for T in (20.0, 40.0):
        for n in (24, 48):
            ks = sorted(int(key.split("_k")[1]) for key in data if key.startswith(f"release_n{n}_"))
            for k in ks[:-1]:
                a, b = data[f"release_n{n}_k{k}"], data[f"release_n{n}_k{k + 1}"]
                m = int(np.sum(b["t"] <= T * 1e-3 + 1e-12))
                w = np.sqrt(b["lam"]) * np.abs(b["q"][:m]).max(axis=0)
                weak = w < 1e-3 * w.max()
                dq = own_peak(a["q"][:m], b["q"][:m])
                ds = float(own_peak(a["strain"][:m, 1], b["strain"][:m, 1]))
                out["gate"][f"n{n}_k{k}_vs_k{k + 1}_{int(T)}ms"] = {
                    "modal_pct": dq.tolist(), "weak": weak.tolist(), "strain_eyy_pct": ds,
                    "center_pct": float(own_peak(a["center"][:m], b["center"][:m])),
                    "pass": bool(ds < 0.1 and all(d < 0.1 for d, wk in zip(dq, weak) if not wk))}
        for coarse, fine in ((24, 48), (48, 96)):
            ka, kb = f"release_n{coarse}_k2", f"release_n{fine}_k2"
            if ka not in data or kb not in data or data[kb]["t"][-1] < T * 1e-3 - 1e-9:
                continue
            a, b = data[ka], data[kb]
            m = int(np.sum(b["t"] <= T * 1e-3 + 1e-12))
            t = b["t"][:m]
            res = {}
            for name, xa, xb in (("strain_eyy", a["strain"][:m, 1], b["strain"][:m, 1]), ("center", a["center"][:m], b["center"][:m])):
                pk = np.abs(xb).max()
                res[name] = {"total_pct": float(own_peak(xa, xb)), "static_pct": float(100 * (xa[0] - xb[0]) / pk),
                             "peak_amplitude_pct": float(100 * (np.abs(xa).max() - pk) / pk), "drift_removed": drift_removed(t, xa, xb, T * 1e-3)}
            res["cycles_lowest_mode"] = recs[kb]["modal_hz"][0] * T * 1e-3
            out["mesh"][f"{coarse}_vs_{fine}_k2_{int(T)}ms"] = res
    for key in ("release_n24_k2", "release_n48_k2", "release_n96_k2"):
        if key in recs:
            out["mesh"][f"{key}_modal_hz"] = recs[key]["modal_hz"]
            out["mesh"][f"{key}_preload_N"] = recs[key]["preload_N"]
    st = OUT / "statics.json"
    if st.exists():
        out["statics"] = json.loads(st.read_text())
    out["runs"] = {k: {x: v[x] for x in ("cpu_s", "energy_max_rel_dev", "preload_N", "n_steps", "dt_us", "newton_iters_mean")} for k, v in recs.items()}
    out["critical"] = {k: v["critical"] for k, v in recs.items()}
    (OUT / "qualify.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({x: out[x] for x in ("gate", "mesh")}, indent=1))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]), int(sys.argv[3]), *(float(x) for x in sys.argv[4:5])), "statics": statics, "compare": compare}[sys.argv[1]]()
