"""Prospective comparison (protocol_prospective.md, static_rule.md; frozen). Step 1: fresh references.

    python prospective.py references [workers<=5]   # F1-F16 at 1.953 us (k3, primary) and 0.977 us (k4, resolution check)

References are written to results/prospective/reference and must not be read by any arm (protocol Section 1, sealing).
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F
import freeze_prospective

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "prospective"
FRESH = {   # protocol_prospective.md Section 1: shares (modes 1, 3, 5), signs (modes 1, 3, 5), level in E0, optional velocity
    "F1": ((1.00, 0.00, 0.00), (1, 1, 1), 1.40, None),
    "F2": ((0.00, 1.00, 0.00), (1, -1, 1), 1.00, None),
    "F3": ((0.20, 0.80, 0.00), (1, -1, 1), 1.25, None),
    "F4": ((0.25, 0.75, 0.00), (-1, 1, 1), 0.90, None),
    "F5": ((0.60, 0.30, 0.10), (1, 1, -1), 1.10, None),
    "F6": ((0.45, 0.25, 0.30), (1, -1, -1), 1.30, None),
    "F7": ((0.30, 0.40, 0.30), (-1, 1, 1), 0.80, None),
    "F8": ((0.10, 0.30, 0.60), (1, 1, 1), 1.00, None),
    "F9": ((0.90, 0.05, 0.05), (1, 1, 1), 1.20, None),
    "F10": ((0.50, 0.50, 0.00), (1, 1, -1), 0.60, None),
    "F11": ((0.70, 0.30, 0.00), (1, 1, 1), 0.50, ((0.70, 0.30, 0.00), (1, -1, 1), 0.50)),
    "F12": ((0.40, 0.60, 0.00), (-1, 1, 1), 0.70, ((0.40, 0.60, 0.00), (-1, -1, 1), 0.50)),
    "F13": ((0.35, 0.35, 0.30), (-1, -1, 1), 1.40, None),
    "F14": ((0.75, 0.25, 0.00), (1, -1, 1), 1.40, None),
    "F15": ((0.55, 0.40, 0.05), (-1, 1, 1), 1.20, None),
    "F16": ((0.15, 0.60, 0.25), (1, -1, 1), 1.10, None),
}


def case(name):
    shares, signs, level, vel = FRESH[name]
    out = {"shares": shares, "signs": signs, "level": level}
    if vel:
        out["velocity"] = {"shares": vel[0], "signs": vel[1], "level": vel[2]}
    return out


def total_level(name):
    return FRESH[name][2] + (FRESH[name][3][2] if FRESH[name][3] else 0.0)


def reference_job(item):
    name, k = item
    path = OUT / "reference" / f"{name}_k{k}.npz"
    if path.exists():
        return path.stem, "kept", 0.0
    beam = F.FlatBeam()
    u0, v0 = beam.case_state(case(name))
    dt = F.OUTPUT_STEP / 2**k
    cpu = time.process_time()
    t, u, v, seconds = beam.release(u0, v0, F.WINDOW, dt)
    cpu = time.process_time() - cpu
    assert len(t) == round(F.WINDOW / dt) + 1 and np.isfinite(u).all()
    pick = slice(None, None, 2**k)
    projector = beam.M @ beam.shapes
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=t[pick], q=u[pick] @ projector, qdot=v[pick] @ projector, u=u[pick][::4], seconds=seconds, cpu_s=cpu,
                        u0=u0, v0=v0)
    return path.stem, "done", cpu


def references(workers=5):
    freeze_prospective.require()
    items = [(f, 4) for f in FRESH] + [(f, 3) for f in FRESH]
    with Pool(min(int(workers), 5)) as pool:
        for count, (name, status, cpu) in enumerate(pool.imap_unordered(reference_job, items), 1):
            print(f"[{count}/{len(items)}] {name} {status} {cpu:.0f} s CPU", flush=True)


if __name__ == "__main__":
    {"references": lambda: references(sys.argv[2] if len(sys.argv) > 2 else 5)}[sys.argv[1]]()
