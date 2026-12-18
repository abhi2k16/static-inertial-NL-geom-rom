"""Pre-freeze start-state check for candidate panel releases (no transient, no reference; inputs to the transfer protocol only).

    python startstate_check.py   -> results/panel/startstates.json

Frozen discrete model (48 x 48, see run sheet 10 Dec). E0 := strain energy of the development preload (patch x/L, y/W in [1/4, 1/2],
1.0 h patch-averaged downward deflection). For each candidate patch set and sign (+ = downward, toward the chord; - = upward), the
patch-averaged deflection is iterated (d <- d sqrt(target / U), at most 8 passes, relative energy tolerance 1e-4) so that the strain energy of
the preloaded state equals level x E0. Recorded: deflection, preload resultant along the path (monotonic or not), critical tangent eigenvalue
relative to the initial stiffness and its checkerboard share, and the share of the start state's linear strain energy u'K0u/2 captured by
the M-orthogonal projection on the lowest m linear modes, m = 6, 10, 15, 20, 30, 40, plus the largest modal index needed for 90/95/99%.
"""
import json
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import LX, LY, H
from check_batch import build
from panel_fast import Assembler, preload
from qualify_mesh import critical

N = 48
CANDIDATES = {          # boxes (x0, x1, y0, y1) as fractions of LX, LY; all on 1/48 element lines; none overlaps the strain patch
    "A_corner": [(1 / 8, 3 / 8, 1 / 8, 3 / 8)],
    "B_far_corner": [(5 / 8, 7 / 8, 5 / 8, 7 / 8)],
    "C_center": [(3 / 8, 5 / 8, 3 / 8, 5 / 8)],
    "D_strip_x": [(1 / 12, 7 / 12, 5 / 12, 7 / 12)],
    "E_strip_y": [(5 / 12, 7 / 12, 1 / 6, 5 / 6)],
    "F_small_near": [(13 / 24, 15 / 24, 3 / 8, 11 / 24)],
    "G_two_patches": [(1 / 8, 1 / 4, 5 / 8, 3 / 4), (3 / 4, 7 / 8, 5 / 8, 3 / 4)],
    "H_large": [(1 / 12, 1 / 2, 1 / 12, 11 / 12)],
}
LEVEL = 1.0
MS = (6, 10, 15, 20, 30, 40)


def load_of(s, boxes):
    g = np.zeros(s.n_dof)
    for conn in s.mesh.elements:
        if not any(ct.inside(conn, s, b) for b in boxes):
            continue
        xy = s.mesh.nodes[conn][:, :2]
        for p, wgt in zip(*ct.GP2):
            Nn, dN = ct._shape(*p)
            g[5 * np.asarray(conn) + 2] -= Nn * np.linalg.det(dN @ xy) * wgt
    return g / -g.sum()


def main():
    s = build(N, sparse=True)
    asm = Assembler(s, ct.D)
    K0 = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K0, k=max(MS), M=asm.M, sigma=0.0, which="LM")
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    f = asm.free
    g_dev = ct.patch_load(s)
    u_dev, _ = preload(asm, g_dev, g_dev, H)
    E0 = asm.strain_energy(u_dev)
    rec = {"setup": __doc__, "E0_J": E0, "modal_hz": (np.sqrt(lam) / 2 / np.pi).tolist(), "releases": {}}

    def content(u):
        q = phi.T @ (asm.M @ u[f])
        e_lin = 0.5 * u[f] @ (K0 @ u[f])
        cum = np.cumsum(0.5 * lam * q**2) / e_lin
        need = {str(x): int(np.searchsorted(cum, x / 100) + 1) if cum[-1] >= x / 100 else None for x in (90, 95, 99)}
        return {f"m{m}": float(cum[m - 1]) for m in MS}, need

    rec["releases"]["development"] = dict(zip(("share", "modes_needed"), content(u_dev)))
    for name, boxes in CANDIDATES.items():
        g = load_of(s, boxes)
        for sign in (+1, -1):
            c = time.process_time()
            d, ok = 1.0 * H, False
            for _ in range(8):
                try:
                    ps = []
                    u, p = preload(asm, g, g, sign * d, history=ps)
                except RuntimeError:
                    break
                U = asm.strain_energy(u)
                if abs(U / (LEVEL * E0) - 1) < 1e-4:
                    ok = True
                    break
                d *= np.sqrt(LEVEL * E0 / U)
            r = {"converged": ok, "patch_deflection_h": float(sign * d / H)}
            if ok:
                lam_c, cb = critical(asm, u, K0, N)
                share, need = content(u)
                r.update({"resultant_N": float(p), "monotonic": bool(np.all(np.diff(np.abs(ps)) > 0)), "critical": lam_c,
                          "checkerboard": cb, "share": share, "modes_needed": need, "energy_E0": float(asm.strain_energy(u) / E0)})
            r["cpu_s"] = time.process_time() - c
            rec["releases"][f"{name}{'+' if sign > 0 else '-'}"] = r
            print(name, sign, json.dumps(r), flush=True)
    (ct.OUT / "startstates.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
