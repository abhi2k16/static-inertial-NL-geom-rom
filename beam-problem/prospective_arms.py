"""Prospective comparison, step 2: predictions of Arms A and B on F1-F16 (protocol_prospective.md, static_rule.md, rule.md; frozen).

    python prospective_arms.py A [workers<=5]
    python prospective_arms.py B [workers<=5]

Sealing: this script never opens results/prospective/reference. It uses start states (FlatBeam.case_state), static solves, the frozen
purchase pool P1-P12 and the reduced models only. Each arm writes results/prospective/predictions/<arm>*.npz and <arm>_record.json and
refuses to overwrite. Costs are process CPU seconds of this process plus the workers' measured runs.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import freeze_prospective
import freeze_protocol
import freeze_rule
import prospective as P
import rom as R
import stage1 as S1
import stage2_first_batch as B
import stage3_m2 as M
import stage3_m2_duals as D
import robustness_duals as RB

HERE = Path(__file__).resolve().parent
PRED = HERE / "results" / "prospective" / "predictions"
NAMES = tuple(P.FRESH)
POOL_NAMES = tuple(f"P{i}" for i in range(1, 13))
CUTOFFS = (3.0, 2.0)
CAP_H = 3.0
_w = {}


def sealed():
    freeze_prospective.require()
    if (HERE / "results" / "prospective" / "manifest.json").exists():
        raise SystemExit("manifest exists: predictions are sealed")


def save(arm, arrays, record):
    PRED.mkdir(parents=True, exist_ok=True)
    path = PRED / f"{arm}.npz"
    if path.exists():
        raise SystemExit(f"{path} exists")
    np.savez_compressed(path, **arrays)
    with (PRED / f"{arm}_record.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=1)


def run(model, beam, case):
    u0, v0 = beam.case_state(case)
    q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
    cpu = time.process_time()
    out = model.simulate(q0, qd0, beam.lam, F.WINDOW)
    out["cpu_s"] = time.process_time() - cpu
    return out


# ---------------------------------------------------------------- Arm A (static_rule.md)
def a_init():
    op = M.Operators(F.FlatBeam())
    d = np.load(PRED / "A_basis.npz")
    _w.update(op=op, b=d["b"], r=d["r"])


def a_job(item):
    seed, name = item
    op = _w["op"]
    m, _, _, _, _ = D.fit(op, _w["b"], _w["r"], seed)
    out = run(m, op.beam, P.case(name))
    return seed, name, out["status"], (out["q"][:, :3] if out["status"] == "ok" else None), out["cpu_s"]


def arm_a(workers):
    op = M.Operators(F.FlatBeam())
    cpu = time.process_time()
    cands, res = RB.candidates(op, "original")
    bases, log = RB.bases_for(op, cands)
    rs = {n: D.ranges(op, b) for n, b in bases.items()}
    table, chosen, _ = D.validate(op, bases, rs)
    offline = time.process_time() - cpu
    np.savez(PRED / "A_basis.npz", b=bases[chosen], r=rs[chosen])
    print(f"Arm A: candidates {len(cands)}, sizes {sorted(bases)}, validation", {n: round(v['metric'], 5) for n, v in table.items()},
          f"-> {chosen} duals; offline {offline:.0f} s", flush=True)
    items = [(s, n) for s in M.SEEDS for n in NAMES]
    with Pool(workers, initializer=a_init) as pool:
        rows = pool.map(a_job, items)
    arrays, record = {}, {"chosen_duals": chosen, "validation": table, "extras": log, "residual_max": max(res), "offline_cpu_s": offline,
                          "runs": {}}
    for seed, name, status, q, c in rows:
        record["runs"][f"seed{seed}_{name}"] = {"status": status, "cpu_s": c}
        if q is not None:
            arrays[f"seed{seed}_{name}"] = q
    seed1 = sum(record["runs"][f"seed1_{n}"]["cpu_s"] for n in NAMES)
    record["cost_s"] = {"offline": offline, "per_prediction_total_seed1": seed1, "total_charged": offline + seed1,
                        "sensitivity_seeds2to5_not_charged": sum(v["cpu_s"] for k, v in record["runs"].items() if not k.startswith("seed1_"))}
    save("A", arrays, record)
    print("Arm A:", json.dumps(record["cost_s"]), "| failures seed 1:", [n for n in NAMES if record["runs"][f"seed1_{n}"]["status"] != "ok"])


# ---------------------------------------------------------------- Arm B (rule.md with Amendment 1)
def b_init():
    beam = F.FlatBeam()
    cpu = time.process_time()
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    _w.update(beam=beam, base=rom.model(True), base_cpu=time.process_time() - cpu)


def b_rollout(name):
    out = run(_w["base"], _w["beam"], P.case(name))
    return name, out


def b_candidate(name):
    shares, signs, level = S1.PURCHASES[name]
    out = run(_w["base"], _w["beam"], {"shares": shares, "signs": (*signs, 1), "level": level})
    return name, B.features(out["q"], out["v"]), out["cpu_s"]


def b_group(name):
    cpu = time.process_time()
    x, y = R.discrepancy_samples([S1.purchased(name, _w["beam"])], _w["base"].acceleration)
    return name, x, y, time.process_time() - cpu


def b_corrected(item):
    names, ridge, name = item
    groups = _w.setdefault("groups", {})
    for n in names:
        if n not in groups:
            groups[n] = b_group(n)[1:]
    x, y = np.vstack([groups[n][0] for n in names]), np.vstack([groups[n][1] for n in names])
    model = R.corrected_model(_w["base"], R.fit_discrepancy(x, y, ridge), "S0+I+D")
    out = run(model, _w["beam"], P.case(name))
    return name, out


def arm_b(workers):
    beam = F.FlatBeam()
    cpu = time.process_time()
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    base_cpu = time.process_time() - cpu
    purchase_cpu = {n: float(np.load(S1.OUT / "purchase" / f"{n}.npz")["cpu_s"]) for n in POOL_NAMES}
    pool = Pool(workers, initializer=b_init)
    rollouts = dict(pool.map(b_rollout, NAMES))
    pred = {n: (s, c) for n, s, c in pool.map(b_candidate, POOL_NAMES)}
    groups = {n: (x, y, c) for n, x, y, c in pool.map(b_group, POOL_NAMES)}
    base_cost = base_cpu + sum(o["cpu_s"] for o in rollouts.values()) + sum(c for _, c in pred.values())
    states = {n: B.states(rollouts[n]) for n in NAMES}
    arrays, record = {}, {"base_cpu_s": base_cpu, "rollout_failures": [n for n in NAMES if rollouts[n]["status"] != "ok"], "cutoffs": {}}
    for n in NAMES:
        if rollouts[n]["status"] == "ok":
            arrays[f"S0I_{n}"] = rollouts[n]["q"][:, :3]
    for cutoff in CUTOFFS:
        bought, cost, steps, stop = [], base_cost, [], None
        while True:
            cloud = np.vstack([groups[n][0] for n in bought]) if bought else np.zeros((0, 6))
            reach_now = {n: (max(B.assess(states[n], cloud, cutoff)["reach"]) if bought else np.inf) for n in NAMES}
            covered = {n: r <= cutoff for n, r in reach_now.items()}
            candidates = [k for k in POOL_NAMES if k not in bought]
            mean_cost = float(np.mean([purchase_cpu[k] for k in bought])) if bought else 466.0
            preds = {}
            for k in candidates:
                expanded = np.vstack([cloud, pred[k][0]]) if len(cloud) else pred[k][0]
                after = {n: max(B.assess(states[n], expanded, cutoff)["reach"]) for n in NAMES}
                newly = [n for n in NAMES if not covered[n] and after[n] <= cutoff]
                drop = sum(np.log(max(1.0, min(reach_now[n], 100.0) / cutoff)) - np.log(max(1.0, min(after[n], 100.0) / cutoff)) for n in NAMES)
                preds[k] = {"newly_covered": newly, "predicted_gain": len(newly), "per_cpu_s": len(newly) / mean_cost, "excess_reduction": float(drop)}
            steps.append({"bought": list(bought), "cost_h": cost / 3600, "covered": [n for n in NAMES if covered[n]],
                          "reach": {n: (None if not np.isfinite(r) else float(r)) for n, r in reach_now.items()}, "candidates": preds})
            print(f"[B, cutoff {cutoff}] bought {bought or '-'}: {cost / 3600:.3f} h, covered {sum(covered.values())}/16", flush=True)
            if all(covered.values()):
                stop = "all targets covered"
                break
            if cost / 3600 >= CAP_H:
                stop = "budget"
                break
            if not candidates or max(p["predicted_gain"] for p in preds.values()) == 0:
                stop = "no candidate predicted to close a coverage gap"
                break
            # rule.md Section 8 tie-break: gain per estimated CPU-s, excess reduction, estimated cost (equal for all), candidate number
            best = max(candidates, key=lambda k: (preds[k]["per_cpu_s"], preds[k]["excess_reduction"], -POOL_NAMES.index(k)))
            bought.append(best)
            c0 = time.process_time()
            ridge = S1.FIRST_RIDGE if len(bought) == 1 else R.loro_ridge([groups[n][:2] for n in bought], S1.RIDGES)[0]
            R.fit_discrepancy(np.vstack([groups[n][0] for n in bought]), np.vstack([groups[n][1] for n in bought]), ridge)
            fit_cpu = sum(groups[n][2] for n in bought) + time.process_time() - c0
            outs = dict(pool.map(b_corrected, [(tuple(bought), ridge, n) for n in NAMES]))
            cost += purchase_cpu[best] + fit_cpu + sum(o["cpu_s"] for o in outs.values())
            steps[-1]["chosen"], steps[-1]["ridge"] = best, ridge
            corrected = outs
        steps[-1]["stop"] = stop
        final, per_prediction = {}, 0.0
        for n in NAMES:
            r = reach_now[n]
            if not bought:
                use, reason = False, "no purchase"
            elif r > cutoff:
                use, reason = False, f"coverage guard (reach {r:.2f} > {cutoff})"
            elif corrected[n]["status"] != "ok":
                use, reason = False, f"corrected run failed ({corrected[n]['status']})"
            else:
                use, reason = True, "corrected"
            out = corrected[n] if use else rollouts[n]
            per_prediction += out["cpu_s"]
            final[n] = {"uses_D": use, "reason": reason, "status": out["status"]}
            if out["status"] == "ok":
                arrays[f"cut{cutoff}_{n}"] = out["q"][:, :3]
        record["cutoffs"][str(cutoff)] = {"bought": bought, "stop": stop, "steps": steps, "final": final,
                                          "cost_s": {"total_charged": cost, "per_prediction_total": per_prediction,
                                                     "offline": cost - per_prediction}}
        print(f"[B, cutoff {cutoff}] stop: {stop}; bought {bought}; total {cost / 3600:.3f} h; fallbacks",
              {n: v["reason"] for n, v in final.items() if not v["uses_D"]}, flush=True)
    pool.close()
    save("B", arrays, record)


if __name__ == "__main__":
    sealed()
    freeze_protocol.require()
    freeze_rule.require()
    workers = min(int(sys.argv[2]) if len(sys.argv) > 2 else 5, 5)
    PRED.mkdir(parents=True, exist_ok=True)
    {"A": arm_a, "B": arm_b}[sys.argv[1]](workers)
