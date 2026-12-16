"""Matched seven-dual study, stage M3: one direct-FE reference of a development start (D71-D74 only).

    python matched7_ref.py D71 3        step k = 3 (1.953125 us) or k = 4 (0.9765625 us)

Same call as prospective.reference_job: Newmark average acceleration, 80 ms, outputs every 1/64000 s, modal projection M @ shapes of all five
modes. Refuses G starts, refuses to overwrite. Output: results/matched7/reference/<case>_k<k>.npz
"""
import json
import sys
import time

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import check_matched7_cases as CC
import freeze_matched7_dev as L

HERE = L.HERE
OUT = HERE / "results" / "matched7" / "reference"


def main(name, k):
    L.require()
    data = json.loads((HERE / "matched7_cases.json").read_text())
    assert name in data["development"], f"{name}: stage M3 uses only the development starts D71-D74"
    k = int(k)
    assert k in (3, 4)
    path = OUT / f"{name}_k{k}.npz"
    if path.exists():
        print(json.dumps({"case": name, "k": k, "status": "kept"}))
        return
    beam = F.FlatBeam()
    u0, v0 = beam.case_state(CC.case(data["development"][name]))
    dt = F.OUTPUT_STEP / 2**k
    cpu = time.process_time()
    t, u, v, seconds = beam.release(u0, v0, F.WINDOW, dt)
    cpu = time.process_time() - cpu
    assert len(t) == round(F.WINDOW / dt) + 1 and np.isfinite(u).all()
    pick = slice(None, None, 2**k)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=t[pick], q=u[pick] @ (beam.M @ beam.shapes), cpu_s=cpu, seconds=seconds, u0=u0, v0=v0)
    print(json.dumps({"case": name, "k": k, "status": "done", "cpu_s": cpu, "n_out": int(len(t[pick]))}))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main(*sys.argv[1:3])
