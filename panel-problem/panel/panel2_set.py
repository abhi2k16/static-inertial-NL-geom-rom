"""Fresh release set R17-R32 for the second panel protocol (protocol_panel2.md Section 4): static preflight and start states.

    python panel2_set.py preflight     -> results/panel/preflight2.json            (before freezing; static only)
    python panel2_set.py startstates   -> results/panel/fresh2/startstates.npz (+ .json)   (after freezing; requires panel2.sha256)

Same procedure as preflight.py / panel_cases.py (frozen first protocol): uniform pressure on element-aligned boxes (consistent nodal loads,
unit resultant), displacement control of the patch-averaged deflection (+ downward, - upward), deflection iterated d <- d sqrt(target / U)
from 1.0 h (at most 8 passes, relative energy tolerance 1e-4); feasibility = converged, monotonic resultant, critical tangent eigenvalue
>= 0.05; an infeasible pair steps down by 0.1 E0 (minimum 0.4 E0). The start-state file has the format of panel_cases.py, so
panel_cases.load("fresh2"), panel_references.py and panel_r4_gate.py read it unchanged.

Footprints: none equals an R1-R16 footprint or a single 1/6- or 1/12-panel library cell; none overlaps the strain patch
x/L [2/3, 5/6] x y/W [1/3, 1/2]. They cover the local-load types on which the first protocol's condensed model missed.
"""
import hashlib
import json
import sys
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
SET = "fresh2"
PAIRS = [   # (first release number, boxes, level in E0); first = downward (+), second = upward (-)
    (17, [(1 / 24, 1 / 4, 3 / 4, 23 / 24)], 0.8),                                   # corner patch near two clamped edges
    (19, [(7 / 8, 23 / 24, 1 / 12, 5 / 12)], 1.0),                                  # strip along the clamped edge x = L
    (21, [(1 / 2, 5 / 8, 5 / 24, 1 / 3)], 0.6),                                     # small patch diagonal to the strain patch
    (23, [(5 / 6, 23 / 24, 1 / 2, 2 / 3)], 0.8),                                    # patch at the strain patch's corner (x > 5/6)
    (25, [(1 / 4, 3 / 8, 1 / 8, 1 / 4), (1 / 4, 3 / 8, 3 / 4, 7 / 8)], 1.2),        # two patches, mirror pair in y
    (27, [(1 / 12, 11 / 12, 5 / 6, 23 / 24)], 1.0),                                 # strip along the clamped edge y = W
    (29, [(3 / 8, 7 / 12, 7 / 12, 5 / 6)], 1.2),                                    # mid patch, upper half
    (31, [(1 / 12, 7 / 12, 1 / 12, 7 / 12)], 1.4),                                  # large patch, lower-left quarter
]


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def check_design():
    from preflight import PAIRS as OLD
    old = {tuple(map(tuple, b)) for _, b, _ in OLD}
    cells = {(i / n, (i + 1) / n, j / n, (j + 1) / n) for n in (6, 12) for i in range(n) for j in range(n)}
    for first, boxes, _ in PAIRS:
        key = tuple(map(tuple, boxes))
        assert key not in old, f"R{first}: equals an R1-R16 footprint"
        for b in boxes:
            assert not overlaps(b, ct.STR), f"R{first}: overlaps the strain patch"
            assert not any(np.allclose(b, c) for c in cells), f"R{first}: equals a library cell"
            assert all(abs(x * 48 - round(x * 48)) < 1e-9 for x in b), f"R{first}: not element-aligned"


def setup():
    s = build(N, sparse=True)
    asm = Assembler(s, ct.D)
    K0 = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K0, k=40, M=asm.M, sigma=0.0, which="LM")
    o = np.argsort(lam)
    g_dev = ct.patch_load(s)
    E0 = asm.strain_energy(preload(asm, g_dev, g_dev, H)[0])
    return s, asm, K0, lam[o], phi[:, o], E0


def preflight():
    check_design()
    s, asm, K0, lam, phi, E0 = setup()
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
    (ct.OUT / "preflight2.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")


def cases():
    pre = json.loads((ct.OUT / "preflight2.json").read_text())["releases"]
    return {k: {"boxes": [tuple(b) for b in v["boxes"]], "sign": +1 if int(k[1:]) % 2 else -1, "level": v["final_level_E0"]}
            for k, v in sorted(pre.items(), key=lambda kv: int(kv[0][1:])) if "final_level_E0" in v}


def startstates(require=True):
    if require:
        import freeze_panel2
        freeze_panel2.require()
    out = ct.OUT / SET
    out.mkdir(parents=True, exist_ok=True)
    target = out / "startstates.npz"
    if target.exists():
        raise SystemExit(f"{target} exists; start states are written once")
    s, asm, K0, lam, phi, E0 = setup()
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
                               "share_m10": float(cum[9]), "share_m40": float(cum[39])}
        print(name, json.dumps(meta["cases"][name]), flush=True)
    np.savez(target, **arrays)
    meta["sha256"] = sha256(target)
    (out / "startstates.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"preflight": preflight, "startstates": startstates, "check": check_design}[sys.argv[1]]()
