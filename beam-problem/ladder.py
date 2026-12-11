"""Stage 1 fixed-strategy ladder (stage1_rules.md, addendum 2) and the exploratory P1 + P4 comparison.

    python ladder.py            # all arms, checkpoints 0.03, 0.1, 0.3, 1, 3 CPU-hours; results/stage1/ladder.json
"""
import json
import time

import numpy as np

import flatbeam as F
import freeze_protocol
import rom as R
import stage0 as S0
import stage1 as S1

CHECKPOINTS_H = (0.03, 0.1, 0.3, 1.0, 3.0)
CASES = S1.H1_RELEASES + S1.REPORTED
PURCHASE_ORDER = ("P1", "P2", "P3", "P4")
STATIC_CAP = 600


def references():
    return {c: np.load(S0.OUT / "reference" / f"{c}_k3.npz")["q"][:, S0.COLS] for c in CASES}


REFS = references()


def predict(beam, model, guard_states=None):
    """Predictions of the seven development releases; returns errors, failures and the CPU of the reduced runs."""
    cpu, rows = 0.0, {}
    for case in CASES:
        out = S1.run(beam, model, case)
        cpu += out["cpu_s"]
        rows[case] = None if out["status"] != "ok" else R.own_peak_error_pct(out["q"], REFS[case]).tolist()
    return rows, cpu


def summary(rows):
    ok = [v for v in rows.values() if v is not None]
    return {"worst_pct": max(max(v) for v in ok) if ok else None, "below_1pct": sum(max(v) < 1.0 for v in ok),
            "failed": [c for c, v in rows.items() if v is None]}


def static_steps(beam, inertia):
    """Yield (build_cpu, model, label) for S or SIS."""
    cpu = time.process_time()
    data = R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
    build = time.process_time() - cpu
    seed = 2
    while True:
        cpu = time.process_time()
        rom = R.Condensation(beam, data, S1.ENERGY)
        build += time.process_time() - cpu
        yield build, rom.model(inertia), f"{len(data['q'])} static solves" + (" + inertia" if inertia else "")
        if len(data["q"]) >= STATIC_CAP:
            return
        cpu = time.process_time()
        data = R.merge_samples(data, R.condensation_samples(beam, 10, seed, S1.ENERGY))
        build += time.process_time() - cpu
        seed += 1


def d_steps(beam):
    """Yield (build_cpu, model, label) for the pure trajectory regression."""
    yield 0.0, R.m0(beam), "M0 (no purchase)"
    free = beam.free
    build, releases = 0.0, []
    for name in PURCHASE_ORDER:
        r = S1.purchased(name, beam)
        with np.load(S1.OUT / "purchase" / f"{name}.npz") as d:
            r["u"] = d["u"]                   # full DOFs: fit_m3 selects the free ones itself
        build += r["cpu_s"]
        releases.append(r)
        cpu = time.process_time()
        if len(releases) == 1:
            ridge = 1e-8
        else:
            ridge = loro_m3(beam, releases)
        model = R.fit_m3(releases, beam.phi[free], beam.M[np.ix_(free, free)], free, 5, 0.0, ridge)
        build += time.process_time() - cpu
        yield build, model, f"M3 on {'+'.join(PURCHASE_ORDER[:len(releases)])} (ridge {ridge:g})"


def loro_m3(beam, releases):
    free = beam.free
    scores = {}
    for ridge in S1.RIDGES:
        err = []
        for i in range(len(releases)):
            train = [r for j, r in enumerate(releases) if j != i]
            m = R.fit_m3(train, beam.phi[free], beam.M[np.ix_(free, free)], free, 5, 0.0, ridge)
            q, v, a, _ = R.samples([releases[i]], 0.0)
            pred = np.array([m.acceleration(qi, vi) for qi, vi in zip(q, v)])
            err.append(np.mean((pred - a)**2) / np.mean(a**2))
        scores[ridge] = float(np.mean(err))
    return min(scores, key=scores.get)


def sid_steps(beam, order=PURCHASE_ORDER):
    """Yield (build_cpu, model, label, guard_data) for S0, S0 + I, then the discrepancy on growing purchase sets."""
    cpu = time.process_time()
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    build = time.process_time() - cpu
    yield build, rom.model(False), "S0", None
    base = rom.model(True)
    yield build, base, "S0 + I", None
    groups = []
    for k, name in enumerate(order):
        r = S1.purchased(name, beam)
        build += r["cpu_s"]
        cpu = time.process_time()
        groups.append(R.discrepancy_samples([r], base.acceleration))
        ridge = S1.FIRST_RIDGE if len(groups) == 1 else R.loro_ridge(groups, S1.RIDGES)[0]
        x, target = np.vstack([g[0] for g in groups]), np.vstack([g[1] for g in groups])
        model = R.corrected_model(base, R.fit_discrepancy(x, target, ridge), "S0+I+D")
        build += time.process_time() - cpu
        yield build, model, f"S0 + I + D on {'+'.join(order[:k + 1])} (ridge {ridge:g})", (base, x)


def guarded(beam, base, x, model):
    """Coverage guard of stage1_rules.md: per release, D if the S0 + I rollout's signed reach <= 1.1 on all coordinates, else S0 + I."""
    rows, cpu = {}, 0.0
    for case in CASES:
        b = S1.run(beam, base, case)
        cpu += b["cpu_s"]
        reach = S1.signed_reach(np.hstack([b["q"], b["v"]])[::4], x) if b["status"] == "ok" else np.full(6, np.inf)
        if np.all(reach <= 1.1):
            out = S1.run(beam, model, case)
            cpu += out["cpu_s"]
        else:
            out = b
        rows[case] = None if out["status"] != "ok" else R.own_peak_error_pct(out["q"], REFS[case]).tolist()
    return rows, cpu


def evaluate(beam, arm, step, cache):
    key = (arm, step[2])
    if key not in cache:
        build, model, label = step[:3]
        rows, run_cpu = predict(beam, model)
        entry = {"label": label, "build_cpu_s": build, "prediction_cpu_s": run_cpu, "cost_h": (build + run_cpu) / 3600, "rows": rows,
                 **summary(rows)}
        if arm.startswith("SID") and len(step) > 3 and step[3] is not None:
            g_rows, g_cpu = guarded(beam, step[3][0], step[3][1], model)
            entry["guarded"] = {"rows": g_rows, "cost_h": (build + g_cpu) / 3600, **summary(g_rows)}
        cache[key] = entry
        print(f"{arm:3s} {label:40s} cost {entry['cost_h']:.4f} h  worst {entry['worst_pct']}  below 1%: {entry['below_1pct']}/7  failed {entry['failed']}"
              + (f"  | guarded worst {entry['guarded']['worst_pct']:.3f} below {entry['guarded']['below_1pct']}/7" if "guarded" in entry else ""),
              flush=True)
    return cache[key]


def main():
    freeze_protocol.require()
    beam = F.FlatBeam()
    sequences = {"S": list(static_steps(beam, False)), "SIS": list(static_steps(beam, True)), "D": list(d_steps(beam)), "SID": list(sid_steps(beam))}
    for arm, steps in sequences.items():
        print(f"{arm}: {len(steps)} steps, build cost of the last {steps[-1][0] / 3600:.4f} h ({steps[-1][2]})", flush=True)
    cache, table = {}, {}
    for arm, steps in sequences.items():
        table[arm] = {}
        for h in CHECKPOINTS_H:
            chosen = None
            for step in reversed([s for s in steps if s[0] <= h * 3600]):
                entry = evaluate(beam, arm, step, cache)
                if entry["cost_h"] <= h:
                    chosen = entry
                    break
            table[arm][h] = None if chosen is None else {k: chosen[k] for k in ("label", "cost_h", "worst_pct", "below_1pct", "failed")}
            if chosen is not None and "guarded" in chosen:
                table[arm][h]["guarded"] = {k: chosen["guarded"][k] for k in ("worst_pct", "below_1pct", "failed", "cost_h")}
    # every SID step (few) for the full curve
    for step in sequences["SID"]:
        evaluate(beam, "SID", step, cache)
    explore = None
    for step in sid_steps(beam, ("P1", "P4")):
        if step[2].startswith("S0 + I + D on P1+P4"):
            explore = evaluate(beam, "SID-P1P4", step, cache)
    json.dump({"checkpoints": table, "scored": {f"{k[0]} | {k[1]}": v for k, v in cache.items()}, "exploratory_P1_P4": explore},
              open(S1.OUT / "ladder.json", "w"), indent=1)
    print()
    print("checkpoint table (worst own-peak %, releases below 1% of 7, model):")
    for h in CHECKPOINTS_H:
        cells = []
        for arm in sequences:
            c = table[arm][h]
            if c is None:
                cells.append(f"{arm}: no model")
            else:
                g = f"; guarded {c['guarded']['worst_pct']:.3f}% {c['guarded']['below_1pct']}/7" if "guarded" in c else ""
                cells.append(f"{arm}: {c['worst_pct']:.3f}% {c['below_1pct']}/7 [{c['label']}, {c['cost_h']:.3f} h{g}]")
        print(f"{h:4.2f} h | " + " | ".join(cells))
    print()
    print(f"exploratory {explore['label']}: cost {explore['cost_h']:.3f} h, worst {explore['worst_pct']:.3f}%, below 1% {explore['below_1pct']}/7, "
          f"T6 {np.round(explore['rows']['T6'], 3).tolist() if explore['rows']['T6'] else 'failed'}"
          + (f"; guarded worst {explore['guarded']['worst_pct']:.3f}% below {explore['guarded']['below_1pct']}/7" if "guarded" in explore else ""))


if __name__ == "__main__":
    main()
