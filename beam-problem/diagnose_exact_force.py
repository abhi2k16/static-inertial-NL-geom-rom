"""Post-hoc 2x2 diagnosis (9 Dec 2026, defined before scoring; no FE time integration): basis span x force representation.

    python diagnose_exact_force.py E8 [E5 ...]

Spans: the static-only M2 basis (9D: modes 1, 3, 5 + 6 duals) and the M2 + mode 7 basis (10D). Force: the exact FE internal force projected
on the basis at every right-hand-side evaluation (Galerkin, x'' = -c x' - B' f_int(B x)), or the fitted cubic (seed 1, as scored before).
Same damping operator B'CB, same initial-state projection (M-orthogonal), same window and integrator; the physical modes 1, 3, 5 are the
first three coordinates in both bases. Metrics: own-peak and common-scale errors per mode, and the share of the mode-5 error energy in
900-1010 Hz. Output: results/diagnosis/exact_force_<case>.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage0 as S0
import stage3 as S3
import stage3_m2 as M
from diagnose_mode7_sweep import band_fraction

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "diagnosis"
DATA = {"9D": HERE / "results" / "stage3" / "m2_static" / "data.npz", "10D": HERE / "results" / "stage3" / "m2_mode7" / "data.npz"}
SAMPLES = {"9D": ("q_small_1", "theta_small_1"), "10D": ("q_1", "theta_1")}


def job(item):
    case_name, span, force_kind = item
    op = M.Operators(F.FlatBeam())
    d = np.load(DATA[span])
    b = d["basis"]
    if force_kind == "exact":
        c = b.T @ op.C @ b
        m = R.Reduced(f"{span}-exact", b, op.M, lambda x, v: -(c @ v) - b.T @ op.internal(b @ x), lambda x, v: x @ b.T)
    else:
        m, _ = M.model(op, b, d["ranges"], d[SAMPLES[span][0]], d[SAMPLES[span][1]])
    case = S3.case(case_name)
    ref = np.load(S3.OUT / "reference" / f"{case_name}_k3.npz")["q"][:, S0.COLS]
    u0, v0 = op.beam.case_state(case)
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    cpu = time.process_time()
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    row = {"case": case_name, "span": span, "force": force_kind, "status": out["status"], "run_cpu_s": time.process_time() - cpu,
           "evaluations": out["evaluations"]}
    if out["status"] == "ok":
        q3 = out["q"][:, :3]
        row.update(own_peak_pct=R.own_peak_error_pct(q3, ref).tolist(),
                   common_scale_pct=R.common_scale_error_pct(q3, ref, op.beam.lam, case["level"] * F.E0).tolist(),
                   mode5_band_960_fraction=band_fraction(q3[:, 2] - ref[:, 2], F.OUTPUT_STEP))
    return row


def main():
    cases = [a for a in sys.argv[1:] if a.startswith("E")] or ["E8"]
    items = [(c, s, f) for c in cases for s in ("9D", "10D") for f in ("exact", "cubic")]
    begun = time.time()
    with Pool(min(len(items), 5)) as pool:
        rows = pool.map(job, items)
    OUT.mkdir(parents=True, exist_ok=True)
    for c in cases:
        rs = [r for r in rows if r["case"] == c]
        (OUT / f"exact_force_{c}.json").write_text(json.dumps({"definition": __doc__, "rows": rs}, indent=1), encoding="utf-8")
        for r in rs:
            if r["status"] != "ok":
                print(c, r["span"], r["force"], r["status"])
                continue
            print(c, r["span"], r["force"], "own-peak", np.round(r["own_peak_pct"], 3), "common", np.round(r["common_scale_pct"], 4),
                  "band960", round(r["mode5_band_960_fraction"], 2), f"cpu {r['run_cpu_s']:.0f} s, {r['evaluations']} evals")
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
