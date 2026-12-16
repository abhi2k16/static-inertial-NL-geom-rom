"""Matched seven-dual study, stage M2: calibrate C7 on P4 and apply the P4 gate (protocol_matched7_draft.md, Draft 2, sections 3-4).

    python matched7_m2.py        (requires the development lock, freeze_matched7_dev.py)

P4 is regenerated once serially with the original k = 3 integration (the purchase, charged in full) and must agree with its archived modal
histories to 1e-8 of each mode's peak. Each seed 1-5 then runs one calibration (eight rollouts, X.calibrate). Gate: every seed finite, within
the authority limit and with every rollout successful; the corrected maximum of the three P4 own-peak errors no larger than the baseline for
every seed, strictly smaller for seed 1, and a nonzero update for seed 1. Nothing else is computed: no D, F or G history is read or run.
Output: results/matched7/m2_record.json.
"""
import json
import platform
import time

import numpy as np
import scipy

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import freeze_matched7_dev as L
import matched7_model as X
import stage1 as S1
import stage3_m2 as M

OUT = X.OUT
TOLERANCE = 1e-8


def main():
    L.require()
    path = OUT / "m2_record.json"
    assert not path.exists(), f"{path} exists"
    beam = F.FlatBeam()
    op = M.Operators(beam)
    shares, signs, level = S1.PURCHASES["P4"]
    start = {"shares": shares, "signs": (signs[0], signs[1], 1), "level": level}
    u0, v0 = beam.case_state(start)
    cpu = time.process_time()
    _, u, _, _ = beam.release(u0, v0, F.WINDOW, F.OUTPUT_STEP / 8)
    purchase = time.process_time() - cpu
    q_all = u[::8] @ (beam.M @ beam.shapes)
    archived = np.load(S1.OUT / "purchase" / "P4.npz")["q"]
    agreement = float((np.abs(q_all - archived).max(axis=0) / np.abs(archived).max(axis=0)).max())
    print(f"P4 regenerated in {purchase:.1f} CPU-s; max abs difference / archived peak {agreement:.2e}", flush=True)
    record = {"lock": L.lock_summary(), "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
              "purchase_cpu_s": purchase, "p4_agreement_with_archive": agreement, "seeds": {}}
    if not agreement <= TOLERANCE:
        record["gate_passed"], record["reasons"] = False, [f"P4 does not reproduce its archived histories ({agreement:.2e})"]
        with path.open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        raise SystemExit("P4 reproduction failed: stop")
    q_fe = q_all[:, M.S0.COLS]
    reasons = []
    for seed in M.SEEDS:
        cal = X.calibrate(X.load_a7(seed, op), start, q_fe, F.WINDOW, beam, op)
        record["seeds"][str(seed)] = cal
        if cal["status"] != "ok":
            reasons.append(f"seed {seed}: {cal['status']}")
            print(f"seed {seed}: {cal['status']}", flush=True)
            continue
        before, after = max(cal["own_peak_pct_before"]), max(cal["own_peak_pct_after"])
        cal["max_own_peak_before"], cal["max_own_peak_after"] = before, after
        if not np.all(np.isfinite(cal["theta"])):
            reasons.append(f"seed {seed}: nonfinite coefficients")
        if not after <= before:
            reasons.append(f"seed {seed}: corrected maximum {after:.6g} exceeds baseline {before:.6g}")
        if seed == 1 and not after < before:
            reasons.append("seed 1: no strict improvement")
        if seed == 1 and not np.any(np.array(cal["theta"]) != 0):
            reasons.append("seed 1: zero update")
        print(f"seed {seed}: theta {np.round(cal['theta'], 6).tolist()} |b|inf {cal['b_inf']:.3g}; max own-peak {before:.5f}% -> {after:.5f}%; "
              f"modes before {np.round(cal['own_peak_pct_before'], 5).tolist()} after {np.round(cal['own_peak_pct_after'], 5).tolist()}; "
              f"condition {cal['condition']:.3g}; calibration {cal['cpu_s']:.1f} CPU-s", flush=True)
    record["gate_passed"], record["reasons"] = not reasons, reasons
    with path.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=1, default=float)
    print("P4 GATE:", "PASSED" if not reasons else "FAILED " + "; ".join(reasons))


if __name__ == "__main__":
    main()
