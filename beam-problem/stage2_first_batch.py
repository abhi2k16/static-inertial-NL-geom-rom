"""Development-only coverage predictions and P1 + one-candidate comparisons."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import flatbeam as F
import freeze_protocol
import rom as R
import stage0 as S0
import stage1 as S1


OUT = Path(__file__).resolve().parent / "results" / "stage2_first_batch"
CASES = S1.H1_RELEASES + S1.REPORTED
CANDIDATES = ("P4", "P5", "P6", "P8")
CUTOFFS = (2.0, 3.0)
COORDINATES = ("q1", "q3", "q5", "v1", "v3", "v5")


def states(run):
    return np.column_stack((run["q"], run["v"]))


def features(q, v):
    return np.column_stack((q, v))[4:-2:4]


def assess(rollout, cloud, cutoff):
    reach = np.maximum(S1.signed_reach(rollout[::4], cloud), S1.signed_reach(rollout[:1], cloud))
    covered = bool(np.all(reach <= cutoff))
    excess = float(np.log(np.maximum(1.0, np.minimum(reach, 100.0) / cutoff)).sum())
    return {"reach": reach.tolist(), "covered": covered, "excess": excess,
            "limiting_coordinate": COORDINATES[int(np.argmax(reach))]}


def dump(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def context():
    beam = F.FlatBeam()
    start = time.process_time()
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    base = rom.model(True)
    base_cpu = time.process_time() - start
    rollouts = {case: S1.run(beam, base, case) for case in CASES}
    assert all(run["status"] == "ok" for run in rollouts.values())
    return beam, base, rollouts, base_cpu


def predict():
    """Use P1 data and base-model rollouts only, including for cached candidates."""
    if any((S1.OUT / "purchase" / f"{n}.npz").exists() for n in ("P5", "P6", "P8")):
        raise SystemExit("Require unpurchased P5, P6 and P8 before prediction.")
    start = time.process_time()
    beam, base, rollouts, _ = context()
    p1 = S1.purchased("P1", beam)
    cloud = features(p1["q"], p1["qdot"])
    before = {case: assess(states(run), cloud, CUTOFFS[0]) for case, run in rollouts.items()}
    rows = {}
    for candidate in CANDIDATES:
        shares, signs, level = S1.PURCHASES[candidate]
        u, v = beam.case_state({"shares": shares, "signs": (*signs, 1), "level": level})
        q0, v0 = base.initial(u[beam.free], v[beam.free])
        run = base.simulate(q0, v0, beam.lam, F.WINDOW)
        if run["status"] != "ok":
            rows[candidate] = {"status": run["status"], "priority": None}
            continue
        expanded = np.vstack((cloud, features(run["q"], run["v"])))
        after = {case: assess(states(target), expanded, CUTOFFS[0]) for case, target in rollouts.items()}
        newly = [case for case in CASES if after[case]["covered"] and not before[case]["covered"]]
        gain = sum(before[c]["excess"] - after[c]["excess"] for c in CASES)
        scale = np.maximum(np.abs(cloud).max(axis=0), np.abs(expanded).max(axis=0))
        target_extent = np.abs(np.vstack([states(target) for target in rollouts.values()])).max(axis=0)
        excess_span = float((np.maximum(0, np.abs(expanded).max(axis=0) - target_extent) / scale).sum())
        # All candidate trajectories have the same estimated price before purchase.
        rows[candidate] = {"status": "ok", "estimated_purchase_cpu_s": p1["cpu_s"],
                           "newly_covered": newly, "excess_reduction": gain,
                           "overshoot": excess_span, "cases": after}
    ranking = sorted((c for c in rows if rows[c]["status"] == "ok"),
                     key=lambda c: (-len(rows[c]["newly_covered"]), -rows[c]["excess_reduction"],
                                    rows[c]["overshoot"], c))
    record = {"scope": "development only; P4 outcomes previously known; no candidate FE histories read",
              "meaning": "newly covered predicts a usable correction opportunity, not a numerical error estimate",
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "cutoff": CUTOFFS[0], "coordinates": COORDINATES, "P1": before, "ranking": ranking,
              "predicted": rows, "prediction_cpu_s": time.process_time() - start}
    dump(OUT / "predictions.json", record)
    print("Ranking:", ranking)
    for candidate in ranking:
        row = rows[candidate]
        print(candidate, "newly covered", row["newly_covered"], "excess reduction", round(row["excess_reduction"], 3))


def meets(result):
    return result["status"] == "ok" and max(result["own_pct"]) < 1.0


def score():
    predictions = json.loads((OUT / "predictions.json").read_text(encoding="utf-8"))
    assert predictions["script_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    beam, base, rollouts, base_cpu = context()
    p1 = S1.purchased("P1", beam)
    refs = {case: np.load(S0.OUT / "reference" / f"{case}_k3.npz")["q"][:, S0.COLS] for case in CASES}
    fallback = {case: S1.measures(run, refs[case]) for case, run in rollouts.items()}
    results = {}
    p1_scores = {}
    fit_start = time.process_time()
    group_1 = R.discrepancy_samples([p1], base.acceleration)
    p1_model = R.corrected_model(base, R.fit_discrepancy(*group_1, S1.FIRST_RIDGE), "S0+I+D")
    p1_fit_cpu = time.process_time() - fit_start
    for case in CASES:
        p1_scores[case] = S1.measures(S1.run(beam, p1_model, case), refs[case])
    p1_eval_cpu = sum(row["cpu_s"] for row in p1_scores.values())
    for candidate in CANDIDATES:
        extra = S1.purchased(candidate, beam)
        start = time.process_time()
        groups = [group_1, R.discrepancy_samples([extra], base.acceleration)]
        ridge, _ = R.loro_ridge(groups, S1.RIDGES)
        x, y = (np.vstack([group[i] for group in groups]) for i in (0, 1))
        model = R.corrected_model(base, R.fit_discrepancy(x, y, ridge), "S0+I+D")
        fit_cpu = time.process_time() - start
        rows = {}
        for case in CASES:
            corrected = S1.measures(S1.run(beam, model, case), refs[case])
            guards = {str(cutoff): assess(states(rollouts[case]), x, cutoff) for cutoff in CUTOFFS}
            rows[case] = {"P1": p1_scores[case], "fallback": fallback[case], "corrected": corrected, "guard": guards}
        coverage = {}
        for cutoff in CUTOFFS:
            key = str(cutoff)
            accepted = [c for c, r in rows.items() if r["guard"][key]["covered"]]
            coverage[key] = {"accepted": accepted,
                             "below_tolerance": [c for c, r in rows.items() if meets(r["corrected"] if c in accepted else r["fallback"])],
                             "helpful_rejected": [c for c, r in rows.items() if c not in accepted and meets(r["corrected"]) and not meets(r["fallback"])],
                             "harmful_accepted": [c for c in accepted if meets(rows[c]["fallback"]) and not meets(rows[c]["corrected"])]}
        corrected_pass = [c for c, r in rows.items() if meets(r["corrected"])]
        crossed = [c for c in corrected_pass if not meets(p1_scores[c])]
        direct_cpu = (base_cpu + p1["cpu_s"] + extra["cpu_s"] + fit_cpu
                      + sum(r["cpu_s"] for r in fallback.values()) + sum(r["corrected"]["cpu_s"] for r in rows.values()))
        results[candidate] = {"ridge": ridge, "cases": rows, "corrected_below_tolerance": corrected_pass,
                              "crossed_vs_P1": crossed, "lost_vs_P1": [c for c in CASES if meets(p1_scores[c]) and c not in corrected_pass],
                              "guarded": coverage, "pair_cpu_s": direct_cpu,
                              "sequential_cpu_s": direct_cpu + p1_fit_cpu + p1_eval_cpu + predictions["prediction_cpu_s"]}
        print(f"{candidate}: {len(corrected_pass)}/7, new below 1% {crossed}, guarded {len(coverage['2.0']['below_tolerance'])}/7; {direct_cpu/3600:.3f} CPU-h")
    dump(OUT / "scores.json", results)


if __name__ == "__main__":
    freeze_protocol.require()
    {"predict": predict, "score": score}[sys.argv[1]]()
