"""Development screen of the unbought candidates P7, P9-P12 (no full-order runs; no candidate FE history exists).

Same coverage measure as stage2_first_batch.py: signed reach of each target's static-plus-inertia rollout (start state included) against
the anchor data P1 plus the candidate's predicted states (its static-plus-inertia rollout). Reports, per candidate, how many releases land
in the disputed band (2, 9], where the first batch has no observed outcome, and how many are clearly covered (<= 2) or clearly not (> 9).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import flatbeam as F
import freeze_protocol
import stage1 as S1
import stage2_first_batch as B

OUT = Path(__file__).resolve().parent / "results" / "stage2_screen"
CANDIDATES = ("P7", "P9", "P10", "P11", "P12")
BAND = (2.0, 9.0)


def main():
    freeze_protocol.require()
    bought = [n for n in CANDIDATES if (S1.OUT / "purchase" / f"{n}.npz").exists()]
    if bought:
        raise SystemExit(f"already bought: {bought}; the screen must precede any purchase")
    start = time.process_time()
    beam, base, rollouts, _ = B.context()
    p1 = S1.purchased("P1", beam)
    cloud = B.features(p1["q"], p1["qdot"])
    before = {case: B.assess(B.states(run), cloud, BAND[0]) for case, run in rollouts.items()}
    rows = {}
    for candidate in CANDIDATES:
        shares, signs, level = S1.PURCHASES[candidate]
        u, v = beam.case_state({"shares": shares, "signs": (*signs, 1), "level": level})
        q0, v0 = base.initial(u[beam.free], v[beam.free])
        run = base.simulate(q0, v0, beam.lam, F.WINDOW)
        if run["status"] != "ok":
            rows[candidate] = {"status": run["status"]}
            continue
        expanded = np.vstack((cloud, B.features(run["q"], run["v"])))
        after = {case: B.assess(B.states(target), expanded, BAND[0]) for case, target in rollouts.items()}
        reach = {case: max(a["reach"]) for case, a in after.items()}
        rows[candidate] = {"status": "ok", "shares": shares, "signs": signs, "level": level,
                           "max_reach": reach, "limiting": {c: a["limiting_coordinate"] for c, a in after.items()},
                           "in_band": [c for c, r in reach.items() if BAND[0] < r <= BAND[1]],
                           "covered": [c for c, r in reach.items() if r <= BAND[0]],
                           "uncovered": [c for c, r in reach.items() if r > BAND[1]], "cases": after}
    record = {"scope": "development screen; P1 anchor; no candidate FE histories exist", "band": BAND,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "P1_alone_max_reach": {c: max(a["reach"]) for c, a in before.items()}, "candidates": rows,
              "screen_cpu_s": time.process_time() - start}
    B.dump(OUT / "predictions.json", record)
    print("P1 alone, max reach:", {c: round(r, 2) for c, r in record["P1_alone_max_reach"].items()})
    print(f"\ncandidate  shares (m1, m3, m5)  signs  level | max reach per release (P1 + candidate)                      | in band (2, 9] | covered <= 2 | > 9")
    for c, r in rows.items():
        if r["status"] != "ok":
            print(c, r["status"])
            continue
        reach = "  ".join(f"{k} {v:.2f}" for k, v in r["max_reach"].items())
        print(f"{c:4s}  {str(r['shares']):18s}  {str(r['signs']):7s} {r['level']:4.2f} | {reach} | {r['in_band']} | {len(r['covered'])}/7 | {r['uncovered']}")
        if r["in_band"]:
            print("      limiting coordinates in band:", {k: r["limiting"][k] for k in r["in_band"]})
    print(f"\nscreen CPU {record['screen_cpu_s']:.0f} s")


if __name__ == "__main__":
    main()
