"""Static preflight of the panel releases R1-R16 (protocol_panel.md Section 3; start states only, no transient, no reference).

    python preflight.py   -> results/panel/preflight.json

For each pair at its listed level: both signs preloaded to matched strain energy (level x E0, deflection iterated d <- d sqrt(target / U),
at most 8 passes, relative tolerance 1e-4); feasibility = converged, resultant monotonic over the 10 increments, critical tangent eigenvalue
(relative to K0) >= 0.05. If either member fails, both step down by 0.1 E0, minimum 0.4 E0. Records per release: final level, patch
deflection, resultant, critical eigenvalue, checkerboard share, energy shares in the lowest 6/10/40 modes, and every infeasible attempt.
Names the Section 5 release: smallest 10-mode share at the final level, ties to the lower release number.
"""
import json
import time

import numpy as np
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import H
from check_batch import build
from panel_fast import Assembler, preload
from qualify_mesh import critical
from startstate_check import load_of

N = 48
PAIRS = [   # (first release number, boxes, level in E0); first = downward (+), second = upward (-)
    (1, [(1 / 8, 3 / 8, 1 / 8, 3 / 8)], 0.8),
    (3, [(3 / 8, 5 / 8, 1 / 24, 5 / 24)], 1.0),
    (5, [(3 / 8, 5 / 8, 3 / 8, 5 / 8)], 1.2),
    (7, [(1 / 12, 7 / 12, 5 / 12, 7 / 12)], 1.0),
    (9, [(5 / 12, 7 / 12, 1 / 6, 5 / 6)], 1.4),
    (11, [(13 / 24, 15 / 24, 3 / 8, 11 / 24)], 0.6),
    (13, [(1 / 8, 1 / 4, 5 / 8, 3 / 4), (3 / 4, 7 / 8, 5 / 8, 3 / 4)], 1.2),
    (15, [(1 / 12, 1 / 2, 1 / 12, 11 / 12)], 1.4),
]


def main():
    s = build(N, sparse=True)
    asm = Assembler(s, ct.D)
    f = asm.free
    K0 = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K0, k=40, M=asm.M, sigma=0.0, which="LM")
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    g_dev = ct.patch_load(s)
    E0 = asm.strain_energy(preload(asm, g_dev, g_dev, H)[0])

    def attempt(g, sign, target):
        d, ps = 1.0 * H, []
        for _ in range(8):
            ps = []
            try:
                u, p = preload(asm, g, g, sign * d, history=ps)
            except RuntimeError:
                return None, {"reason": "preload not converged", "deflection_h": float(sign * d / H)}
            U = asm.strain_energy(u)
            if abs(U / target - 1) < 1e-4:
                lam_c, cb = critical(asm, u, K0, N)
                mono = bool(np.all(np.diff(np.abs(ps)) > 0))
                q = phi.T @ (asm.M @ u[f])
                cum = np.cumsum(0.5 * lam * q**2) / (0.5 * u[f] @ (K0 @ u[f]))
                r = {"deflection_h": float(sign * d / H), "resultant_N": float(p), "monotonic": mono, "critical": lam_c,
                     "checkerboard": cb, "share_m6": float(cum[5]), "share_m10": float(cum[9]), "share_m40": float(cum[39]),
                     "energy_E0": float(U / E0)}
                ok = mono and lam_c >= 0.05
                if not ok:
                    r["reason"] = "not monotonic" if not mono else "critical eigenvalue below 0.05"
                return (u if ok else None), r
            d *= np.sqrt(target / U)
        return None, {"reason": "energy matching not converged", "deflection_h": float(sign * d / H)}

    rec = {"setup": __doc__, "E0_J": E0, "releases": {}, "infeasible_attempts": []}
    for first, boxes, level in PAIRS:
        g = load_of(s, boxes)
        lev = level
        while lev >= 0.4 - 1e-9:
            c = time.process_time()
            res = [attempt(g, sign, lev * E0) for sign in (+1, -1)]
            if all(u is not None for u, _ in res):
                for i, (_, r) in enumerate(res):
                    r.update({"listed_level_E0": level, "final_level_E0": round(lev, 1), "boxes": boxes, "cpu_s": time.process_time() - c})
                    rec["releases"][f"R{first + i}"] = r
                    print(f"R{first + i}", json.dumps(r), flush=True)
                break
            rec["infeasible_attempts"].append({"pair": f"R{first}/R{first + 1}", "level_E0": round(lev, 1), "results": [r for _, r in res]})
            print("infeasible", first, lev, [r for _, r in res], flush=True)
            lev -= 0.1
        else:
            rec["releases"][f"R{first}"] = rec["releases"][f"R{first + 1}"] = {"removed": "infeasible at 0.4 E0"}
    feas = {k: v for k, v in rec["releases"].items() if "share_m10" in v}
    rec["n_feasible"] = len(feas)
    rec["threshold"] = int(np.ceil(0.875 * len(feas)))
    rec["timestep_check_release"] = min(feas, key=lambda k: (feas[k]["share_m10"], int(k[1:])))
    print("check release", rec["timestep_check_release"], "feasible", rec["n_feasible"], flush=True)
    (ct.OUT / "preflight.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
