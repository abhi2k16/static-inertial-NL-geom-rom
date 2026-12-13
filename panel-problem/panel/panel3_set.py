"""Fresh release set R33-R48 for the third panel protocol (protocol_panel3_draft.md Section 4): design check, static preflight, start states.

    python panel3_set.py check         design checks only (no FE)
    python panel3_set.py preflight     -> results/panel/preflight3.json            (before freezing; static only)
    python panel3_set.py startstates   -> results/panel/fresh3/startstates.npz (+ .json)   (after freezing; requires panel3.sha256)

Same procedure as panel2_set.py (frozen second protocol): uniform pressure on element-aligned boxes (consistent nodal loads, unit
resultant), displacement control of the patch-averaged deflection (+ downward, - upward), deflection iterated d <- d sqrt(target / U) from
1.0 h (at most 8 passes, relative energy tolerance 1e-4); feasibility = converged, monotonic resultant, critical tangent eigenvalue >= 0.05;
an infeasible pair steps down by 0.1 E0 (minimum 0.4 E0). Gate release G = smallest 10-mode share (ties: lower number).
Boxes are given in units of 1/48 of L and W.
"""
import json
import sys
import time

import numpy as np

import check_transient as ct
from check_transient import H
from panel_fast import preload
from qualify_mesh import critical
from startstate_check import load_of
import panel2_set as p2

SET = "fresh3"
PAIRS48 = [   # (first release number, boxes in 1/48 units (x0, x1, y0, y1), level in E0, group); first = downward (+), second = upward (-)
    (33, [(45, 47, 14, 30)], 1.2, "edge strip"),
    (35, [(2, 5, 12, 28)], 0.8, "edge strip"),
    (37, [(28, 44, 1, 3)], 1.0, "edge strip"),
    (39, [(24, 44, 41, 44)], 0.5, "edge strip"),
    (41, [(41, 43, 14, 30)], 1.0, "narrow near patch"),
    (43, [(28, 44, 12, 14)], 1.4, "narrow near patch"),
    (45, [(8, 18, 26, 36)], 1.6, "control"),
    (47, [(14, 24, 6, 14)], 1.2, "control"),
]
PAIRS = [(first, [tuple(x / 48 for x in b) for b in boxes], level) for first, boxes, level, _ in PAIRS48]
GROUP = {f"R{first + i}": g for first, _, _, g in PAIRS48 for i in (0, 1)}


def check_design():
    from preflight import PAIRS as P1
    old = {tuple(tuple(round(x * 48) for x in b) for b in boxes) for _, boxes, _ in P1 + p2.PAIRS}
    cells = {(i * 48 // n, (i + 1) * 48 // n, j * 48 // n, (j + 1) * 48 // n) for n in (6, 12) for i in range(n) for j in range(n)}
    strain = tuple(round(x * 48) for x in ct.STR)
    for first, boxes, _, _ in PAIRS48:
        assert tuple(boxes) not in old, f"R{first}: equals an R1-R32 footprint"
        for b in boxes:
            assert all(isinstance(x, int) and 0 <= x <= 48 for x in b) and b[0] < b[1] and b[2] < b[3], f"R{first}: bad box"
            assert not p2.overlaps(b, strain), f"R{first}: overlaps the strain patch"
            assert b not in cells, f"R{first}: equals a library cell"
    print(f"design check passed: {len(PAIRS48)} footprints")


def preflight():
    check_design()
    target_file = ct.OUT / "preflight3.json"
    if target_file.exists():
        raise SystemExit(f"{target_file} exists")
    s, asm, K0, lam, phi, E0 = p2.setup()
    f = asm.free

    def attempt(g, sign, target):
        d = 1.0 * H
        for _ in range(8):
            ps = []
            try:
                u, p = preload(asm, g, g, sign * d, history=ps)
            except RuntimeError:
                return None, {"reason": "preload not converged", "deflection_h": float(sign * d / H)}
            U = asm.strain_energy(u)
            if abs(U / target - 1) < 1e-4:
                lam_c, cb = critical(asm, u, K0, 48)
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
                    r.update({"listed_level_E0": level, "final_level_E0": round(lev, 1), "boxes": boxes,
                              "group": GROUP[f"R{first + i}"], "cpu_s": time.process_time() - c})
                    rec["releases"][f"R{first + i}"] = r
                    print(f"R{first + i}", json.dumps(r), flush=True)
                break
            rec["infeasible_attempts"].append({"pair": f"R{first}/R{first + 1}", "level_E0": round(lev, 1), "results": [r for _, r in res]})
            print("infeasible", first, round(lev, 1), [r.get("reason") for _, r in res], flush=True)
            lev -= 0.1
        else:
            rec["releases"][f"R{first}"] = rec["releases"][f"R{first + 1}"] = {"removed": "infeasible at 0.4 E0", "boxes": boxes}
    feas = {k: v for k, v in rec["releases"].items() if "share_m10" in v}
    rec["n_feasible"] = len(feas)
    rec["threshold"] = int(np.ceil(0.875 * len(feas)))
    rec["timestep_check_release"] = min(feas, key=lambda k: (feas[k]["share_m10"], int(k[1:])))
    print("gate release", rec["timestep_check_release"], "feasible", rec["n_feasible"], "threshold", rec["threshold"], flush=True)
    target_file.write_text(json.dumps(rec, indent=1), encoding="utf-8")


def cases():
    pre = json.loads((ct.OUT / "preflight3.json").read_text())["releases"]
    return {k: {"boxes": [tuple(b) for b in v["boxes"]], "sign": +1 if int(k[1:]) % 2 else -1, "level": v["final_level_E0"]}
            for k, v in sorted(pre.items(), key=lambda kv: int(kv[0][1:])) if "final_level_E0" in v}


def startstates():
    import freeze_panel3
    freeze_panel3.require()
    out = ct.OUT / SET
    out.mkdir(parents=True, exist_ok=True)
    target = out / "startstates.npz"
    if target.exists():
        raise SystemExit(f"{target} exists; start states are written once")
    c0 = time.process_time()
    s, asm, K0, lam, phi, E0 = p2.setup()
    f = asm.free
    arrays, meta = {}, {"setup": __doc__, "E0_J": E0, "cases": {}}
    for name, c in cases().items():
        g = load_of(s, c["boxes"])
        d = 1.0 * H
        for _ in range(8):
            u, p = preload(asm, g, g, c["sign"] * d)
            U = asm.strain_energy(u)
            if abs(U / (c["level"] * E0) - 1) < 1e-4:
                break
            d *= np.sqrt(c["level"] * E0 / U)
        else:
            raise RuntimeError(f"{name}: energy matching failed")
        q = phi.T @ (asm.M @ u[f])
        cum = np.cumsum(0.5 * lam * q**2) / (0.5 * u[f] @ (K0 @ u[f]))
        arrays[name] = u
        meta["cases"][name] = {**c, "energy_E0": float(U / E0), "patch_deflection_h": float(c["sign"] * d / H), "resultant_N": float(p),
                               "share_m10": float(cum[9]), "share_m40": float(cum[39]), "group": GROUP[name]}
        print(name, json.dumps(meta["cases"][name]), flush=True)
    np.savez(target, **arrays)
    meta["sha256"] = p2.sha256(target)
    meta["cpu_s"] = time.process_time() - c0
    (out / "startstates.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"preflight": preflight, "startstates": startstates, "check": check_design}[sys.argv[1]]()
