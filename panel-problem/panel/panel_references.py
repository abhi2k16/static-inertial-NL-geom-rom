"""FE references for panel releases (protocol_panel.md Sections 1 and 6). Reads only the shared start-state file.

    python panel_references.py <set> <case> [k=3] [window_ms=20]   -> results/panel/<set>/reference/ref_<case>_k<k>.npz (+ .json)

Frozen discrete model: 48 x 48, Newmark average acceleration, dt = 15.625 us / 2^k (k = 3: 1.953125 us, primary; k = 4: 0.9765625 us
for the R4 check; k = 2 was used in development), modified Newton, tol 1e-8, free undamped release from the start state, outputs every 15.625 us.
Saved: t, top-surface patch strain (e_xx, e_yy, g_xy), center deflection (downward positive), coordinates of FE modes 1-6 (M-orthogonal
projection; modes of qualify_mesh.modes: mass-normalized, largest entry positive) and their eigenvalues; energy deviation and CPU.
A window other than 20 ms is for smoke tests only. Refuses to overwrite.
"""
import json
import sys
import time

import numpy as np

import check_transient as ct
from check_transient import H, LX, LY, OUTPUT_STEP
from check_batch import build
from panel_fast import Assembler, newmark
from qualify_mesh import modes, mask_of
import panel_cases as pc


def main(which, case, k=3, window_ms=20.0):
    if which == "fresh":
        import freeze_panel
        freeze_panel.require()

    out = pc.set_dir(which) / "reference"
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"ref_{case}_k{k}"
    if stem.with_suffix(".npz").exists():
        raise SystemExit(f"{stem}.npz exists")
    u0 = pc.load(which)[0][case]
    s = build(48, sparse=True)
    asm = Assembler(s, ct.D)
    f = asm.free
    _, lam, phi = modes(asm)
    every = 2**k
    c = time.process_time()
    t, U, Vel, its = newmark(asm, window_ms * 1e-3, OUTPUT_STEP / every, u0, newton="modified", record_every=every)
    cpu = time.process_time() - c
    eps = asm.surface_strain(U, mask_of(s, ct.STR), H)
    center = int(np.argmin(np.hypot(s.mesh.nodes[:, 0] - LX / 2, s.mesh.nodes[:, 1] - LY / 2)))
    energy = np.array([0.5 * Vel[i][f] @ (asm.M @ Vel[i][f]) + asm.strain_energy(U[i]) for i in range(0, len(U), 8)])
    np.savez_compressed(stem.with_suffix(".npz"), t=t, strain=eps, center=-U[:, 5 * center + 2], q=U[:, f] @ (asm.M @ phi), lam=lam)
    rec = {"case": case, "k": k, "dt_us": OUTPUT_STEP / every * 1e6, "window_ms": window_ms, "cpu_s": cpu, "n_steps": int(len(its)),
           "newton_iters_mean": float(its.mean()), "energy_max_rel_dev": float(np.abs(energy - energy[0]).max() / energy[0])}
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(x) for x in sys.argv[3:4]), *(float(x) for x in sys.argv[4:5]))
