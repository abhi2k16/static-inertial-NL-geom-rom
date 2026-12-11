"""Second development release (fixed 10 Dec 2026 before the 30-mode condensed model was scored; development data, never a fresh release).

    python dev2_reference.py   -> results/panel/dev2/reference.{npz,json}

Upward preload (away from the chord) on a new footprint x/L in [5/24, 11/24], y/W in [13/24, 19/24] (1/4 x 1/4 panel; equals no release
footprint R1-R16, no library patch and not the development patch; does not overlap the strain patch), energy-matched to 1.0 E0 as in
preflight.py; free undamped release; frozen discrete reference (48 x 48, dt 3.90625 us, modified Newton, tol 1e-8, 20 ms, outputs every
15.625 us). Saved: start state (full), patch strain (e_xx, e_yy, g_xy), center deflection, first six modal coordinates (sign rule of
qualify_mesh.modes), energy, CPU.
"""
import json
import time

import numpy as np

import check_transient as ct
from check_transient import H, LX, LY, OUTPUT_STEP
from check_batch import build
from panel_fast import Assembler, newmark, preload
from qualify_mesh import modes, mask_of
from startstate_check import load_of

OUT = ct.OUT / "dev2"
BOX = (5 / 24, 11 / 24, 13 / 24, 19 / 24)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = build(48, sparse=True)
    asm = Assembler(s, ct.D)
    g_dev = ct.patch_load(s)
    E0 = asm.strain_energy(preload(asm, g_dev, g_dev, H)[0])
    g = load_of(s, [BOX])
    d = 1.0 * H
    for _ in range(8):
        u0, p = preload(asm, g, g, -d)
        U = asm.strain_energy(u0)
        if abs(U / E0 - 1) < 1e-4:
            break
        d *= np.sqrt(E0 / U)
    else:
        raise RuntimeError("energy matching failed")
    K0, lam, phi = modes(asm)
    c = time.process_time()
    t, Uh, Vel, its = newmark(asm, 20e-3, OUTPUT_STEP / 4, u0, newton="modified", record_every=4)
    cpu = time.process_time() - c
    f = asm.free
    eps = asm.surface_strain(Uh, mask_of(s, ct.STR), H)
    center = int(np.argmin(np.hypot(s.mesh.nodes[:, 0] - LX / 2, s.mesh.nodes[:, 1] - LY / 2)))
    energy = np.array([0.5 * Vel[i][f] @ (asm.M @ Vel[i][f]) + asm.strain_energy(Uh[i]) for i in range(0, len(Uh), 8)])
    np.savez_compressed(OUT / "reference.npz", t=t, u0=u0, strain=eps, center=-Uh[:, 5 * center + 2], q=Uh[:, f] @ (asm.M @ phi), lam=lam)
    rec = {"setup": __doc__, "E0_J": E0, "patch_deflection_h": -d / H, "resultant_N": float(p), "cpu_s": cpu, "newton_iters_mean": float(its.mean()),
           "energy_max_rel_dev": float(np.abs(energy - energy[0]).max() / energy[0]), "peak_e_yy": float(np.abs(eps[:, 1]).max())}
    (OUT / "reference.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "setup"}), flush=True)


if __name__ == "__main__":
    main()
