"""Stage 3 of protocol.md: evaluation (only after rule.md is frozen).

    python stage3.py references [workers<=5]   # E1-E16 at 1.953 and 0.977 us, plus the unbought development candidates P7, P9-P12
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F
import freeze_protocol
import freeze_rule
import stage1 as S1

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "stage3"
EVALUATION = {   # protocol.md Section 6: shares of modes (1, 3, 5); signs of (mode 1, mode 3); mode 5 positive; level in E0
    "E1": ((0.80, 0.20, 0.0), (1, 1), 1.25), "E2": ((0.80, 0.20, 0.0), (1, -1), 1.0),
    "E3": ((0.60, 0.40, 0.0), (-1, 1), 0.75), "E4": ((0.60, 0.40, 0.0), (-1, -1), 1.0),
    "E5": ((0.40, 0.60, 0.0), (1, 1), 1.25), "E6": ((0.40, 0.60, 0.0), (1, -1), 0.75),
    "E7": ((0.30, 0.70, 0.0), (-1, 1), 1.0), "E8": ((0.30, 0.70, 0.0), (-1, -1), 1.25),
    "E9": ((0.70, 0.20, 0.10), (1, 1), 1.0), "E10": ((0.70, 0.20, 0.10), (-1, -1), 0.75),
    "E11": ((0.50, 0.30, 0.20), (1, -1), 1.0), "E12": ((0.50, 0.30, 0.20), (-1, 1), 1.25),
    "E13": ((0.40, 0.40, 0.20), (1, 1), 0.75), "E14": ((0.40, 0.40, 0.20), (-1, -1), 1.25),
    "E15": ((0.50, 0.20, 0.30), (1, -1), 0.75), "E16": ((0.50, 0.20, 0.30), (-1, 1), 1.0),
}
UNBOUGHT = ("P7", "P9", "P10", "P11", "P12")


def case(name):
    shares, signs, level = EVALUATION[name]
    return {"shares": shares, "signs": (signs[0], signs[1], 1), "level": level}


def reference_job(item):
    kind, name, k = item
    if kind == "purchase":
        return S1.buy_one(name)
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
    freeze_protocol.require()
    freeze_rule.require()
    items = [("ref", e, 4) for e in EVALUATION] + [("purchase", p, None) for p in UNBOUGHT] + [("ref", e, 3) for e in EVALUATION]
    with Pool(min(int(workers), 5)) as pool:
        for count, (name, status, cpu) in enumerate(pool.imap_unordered(reference_job, items), 1):
            print(f"[{count}/{len(items)}] {name} {status} {cpu:.0f} s CPU", flush=True)


if __name__ == "__main__":
    {"references": lambda: references(sys.argv[2] if len(sys.argv) > 2 else 5)}[sys.argv[1]]()
