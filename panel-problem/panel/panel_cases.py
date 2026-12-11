"""Release definitions and the shared start-state file (protocol_panel.md Section 4).

    python panel_cases.py <fresh|dev>   -> results/panel/<set>/startstates.npz (+ .json)

fresh: R1-R16 from results/panel/preflight.json (boxes, final level; odd = downward +, even = upward -). dev: the two development releases
(dev1: development patch downward; dev2: x/L [5/24, 11/24] x y/W [13/24, 19/24] upward), both 1.0 E0. Start state: preload on the boxes,
patch-averaged deflection iterated d <- d sqrt(target / U) from d = 1.0 h (at most 8 passes, relative energy tolerance 1e-4), as
preflight.py. Every consumer (both arms and the reference script) reads u0 from this file only. Also recorded: energy, deflection,
resultant, and the share of the start state's linear strain energy in the lowest 10 and 40 modes (the protocol's predictor).
"""
import hashlib
import json
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

import check_transient as ct
from check_transient import H
from check_batch import build
from panel_fast import Assembler, preload
from startstate_check import load_of

DEV = {"dev1": {"boxes": [(1 / 4, 1 / 2, 1 / 4, 1 / 2)], "sign": +1, "level": 1.0},
       "dev2": {"boxes": [(5 / 24, 11 / 24, 13 / 24, 19 / 24)], "sign": -1, "level": 1.0}}


def cases(which):
    if which == "dev":
        return DEV
    pre = json.loads((ct.OUT / "preflight.json").read_text())["releases"]
    return {k: {"boxes": [tuple(b) for b in v["boxes"]], "sign": +1 if int(k[1:]) % 2 else -1, "level": v["final_level_E0"]}
            for k, v in sorted(pre.items(), key=lambda kv: int(kv[0][1:]))}


def set_dir(which):
    return ct.OUT / which


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make(which):
    if which == "fresh":
        import freeze_panel
        freeze_panel.require()

    out = set_dir(which)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "startstates.npz"
    if target.exists():
        raise SystemExit(f"{target} exists; start states are written once")
    s = build(48, sparse=True)
    asm = Assembler(s, ct.D)
    f = asm.free
    g_dev = ct.patch_load(s)
    E0 = asm.strain_energy(preload(asm, g_dev, g_dev, H)[0])
    K0 = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K0, k=40, M=asm.M, sigma=0.0, which="LM")
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    arrays, meta = {}, {"setup": __doc__, "E0_J": E0, "cases": {}}
    for name, c in cases(which).items():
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


def load(which):
    meta = json.loads((set_dir(which) / "startstates.json").read_text())
    path = set_dir(which) / "startstates.npz"
    if sha256(path) != meta["sha256"]:
        raise SystemExit("start-state file differs from its recorded hash")
    return dict(np.load(path)), meta


if __name__ == "__main__":
    make(sys.argv[1])
