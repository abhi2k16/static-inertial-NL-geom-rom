"""Post-hoc, exploratory (13 Dec 2026): coverage decisions of the frozen trajectory rule with candidates withheld, and the F2 reach by coordinate.

    python posthoc_coverage.py

Only the coverage logic of rule.md is replayed (it uses S0+I rollouts and purchased states, never corrected runs or references), so the
purchase order is what the frozen rule would have chosen from the reduced pool. No accuracy is scored. Frozen files and results are not
modified. Output: results/posthoc/coverage.json.
"""
import json
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import prospective as P
import rom as R
import stage1 as S1
import stage2_first_batch as B
import stage3 as S3

HERE = Path(__file__).resolve().parent
POOL = tuple(f"P{i}" for i in range(1, 13))
CUTOFFS = (3.0, 2.0)
COORDS = ("q1", "q3", "q5", "v1", "v3", "v5")


def rollout(beam, model, case):
    u0, v0 = beam.case_state(case)
    q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
    out = model.simulate(q0, qd0, beam.lam, F.WINDOW)
    assert out["status"] == "ok", out["status"]
    return out


def replay(states, pred, cloud_of, pool, cutoff):
    bought, steps = [], []
    while True:
        cloud = np.vstack([cloud_of[n] for n in bought]) if bought else np.zeros((0, 6))
        now = {n: (max(B.assess(s, cloud, cutoff)["reach"]) if bought else np.inf) for n, s in states.items()}
        covered = [n for n in states if now[n] <= cutoff]
        candidates = [k for k in pool if k not in bought]
        preds = {}
        for k in candidates:
            expanded = np.vstack([cloud, pred[k]]) if len(cloud) else pred[k]
            after = {n: max(B.assess(s, expanded, cutoff)["reach"]) for n, s in states.items()}
            newly = sum(now[n] > cutoff >= after[n] for n in states)
            drop = sum(np.log(max(1.0, min(now[n], 100.0) / cutoff)) - np.log(max(1.0, min(after[n], 100.0) / cutoff)) for n in states)
            preds[k] = (newly, float(drop))
        steps.append({"bought": list(bought), "covered": len(covered)})
        if len(covered) == len(states):
            stop = "all targets covered"
        elif not candidates or max(p[0] for p in preds.values()) == 0:
            stop = "no candidate predicted to close a coverage gap"
        else:
            # rule.md Section 8: equal estimated cost, so gain, then excess reduction, then candidate number
            bought.append(max(candidates, key=lambda k: (preds[k][0], preds[k][1], -POOL.index(k))))
            continue
        return {"bought": bought, "stop": stop, "covered_by_step": [s["covered"] for s in steps],
                "uncovered": [n for n in states if n not in covered]}


def main():
    beam = F.FlatBeam()
    base = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY).model(True)
    sets = {"E": {n: S3.case(n) for n in S3.EVALUATION}, "F": {n: P.case(n) for n in P.FRESH}}
    states = {k: {n: B.states(rollout(beam, base, c)) for n, c in v.items()} for k, v in sets.items()}
    pred = {}
    for k in POOL:
        shares, signs, level = S1.PURCHASES[k]
        out = rollout(beam, base, {"shares": shares, "signs": (*signs, 1), "level": level})
        pred[k] = B.features(out["q"], out["v"])
    cloud_of = {k: R.discrepancy_samples([S1.purchased(k, beam)], base.acceleration)[0] for k in POOL}
    mode5 = tuple(k for k in POOL if S1.PURCHASES[k][0][2] > 0)
    pools = {"full": POOL, "without P4": tuple(k for k in POOL if k != "P4"),
             "without the mode-5 candidates": tuple(k for k in POOL if k not in mode5)}
    record = {"mode5_candidates": mode5, "replays": {}}
    for tag in sets:
        for pool_name, pool in pools.items():
            for cutoff in CUTOFFS:
                r = replay(states[tag], pred, cloud_of, pool, cutoff)
                record["replays"][f"{tag} | {pool_name} | cutoff {cutoff}"] = r
                print(f"{tag} | {pool_name} | {cutoff}: bought {r['bought']}, covered {r['covered_by_step']}, {r['stop']}; uncovered {r['uncovered']}")
    f2 = states["F"]["F2"]
    record["F2_reach_by_coordinate"] = {k: dict(zip(COORDS, map(float, B.assess(f2, cloud_of[k], 3.0)["reach"]))) for k in ("P4", "P5")}
    print("F2 reach", {k: {c: round(x, 3) for c, x in v.items()} for k, v in record["F2_reach_by_coordinate"].items()})
    print("mode-5 candidates", mode5)
    out = HERE / "results" / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
