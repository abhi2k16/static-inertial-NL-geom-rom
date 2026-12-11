"""Stage 3 evaluation (protocol.md Sections 6-9, rule.md as frozen with Amendment 1). Run after `stage3.py references`.

    python stage3_evaluate.py [workers<=5] [--targets dev]    # --targets dev: smoke test on the development releases (no decision)

Targets E1-E16 (references at 1.953 us; the 0.977 us runs give the resolution labels). Candidate pool for purchases: the development grid
P1-P12 (all integrated). Everything the rule decides is computed from start states, static solves and purchased trajectories only; the
evaluation references are read only to score.

Outputs results/stage3/evaluation.json: the rule's run, the fixed arms on the cost ladder, the amended H3 on evaluation and the decision rule.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import freeze_protocol
import freeze_rule
import rom as R
import stage0 as S0
import stage1 as S1
import stage2_first_batch as B
import stage3 as S3

HERE = Path(__file__).resolve().parent
POOL_NAMES = tuple(f"P{i}" for i in range(1, 13))
CUTOFF, SENSITIVITY_CUTOFF = 3.0, 2.0
TOL = 1.0
CHECKPOINTS_H = (0.03, 0.1, 0.3, 1.0, 3.0)
CAP_H = 3.0
STATIC_CAP = 600
_w = {}


# ---------------------------------------------------------------- targets
def targets(kind):
    if kind == "dev":
        names = S1.H1_RELEASES + S1.REPORTED
        cases = {n: S0.CASES[n] for n in names}
        refs = {n: np.load(S0.OUT / "reference" / f"{n}_k3.npz")["q"][:, S0.COLS] for n in names}
        fine = {n: np.load(S0.OUT / "reference" / f"{n}_k4.npz")["q"][:, S0.COLS] for n in names}
    else:
        names = tuple(S3.EVALUATION)
        cases = {n: S3.case(n) for n in names}
        refs = {n: np.load(S3.OUT / "reference" / f"{n}_k3.npz")["q"][:, S0.COLS] for n in names}
        fine = {n: np.load(S3.OUT / "reference" / f"{n}_k4.npz")["q"][:, S0.COLS] for n in names}
    delta = {n: R.own_peak_error_pct(refs[n], fine[n]) for n in names}
    return names, cases, refs, delta


def run_case(beam, model, case):
    u0, v0 = beam.case_state(case)
    q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
    cpu = time.process_time()
    out = model.simulate(q0, qd0, beam.lam, F.WINDOW)
    out["cpu_s"] = time.process_time() - cpu
    return out


def init(kind):
    beam = F.FlatBeam()
    cpu = time.process_time()
    data = R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
    rom = R.Condensation(beam, data, S1.ENERGY)
    base_cpu = time.process_time() - cpu
    names, cases, refs, delta = targets(kind)
    base = rom.model(True)
    rollouts = {n: run_case(beam, base, cases[n]) for n in names}
    _w.update(beam=beam, base=base, s0=rom.model(False), base_cpu=base_cpu, names=names, cases=cases, refs=refs, delta=delta,
              rollouts=rollouts, groups={}, kind=kind)


def errors(out, name):
    return None if out["status"] != "ok" else R.own_peak_error_pct(out["q"], _w["refs"][name]).tolist()


def group(name):
    g = _w["groups"]
    if name not in g:
        cpu = time.process_time()
        x, y = R.discrepancy_samples([S1.purchased(name, _w["beam"])], _w["base"].acceleration)
        g[name] = (x, y, time.process_time() - cpu)
    return g[name]


def predicted_states(name):
    shares, signs, level = S1.PURCHASES[name]
    beam, base = _w["beam"], _w["base"]
    out = run_case(beam, base, {"shares": shares, "signs": (*signs, 1), "level": level})
    return name, B.features(out["q"], out["v"]), out["cpu_s"]


def reach(name, cloud):
    return max(B.assess(B.states(_w["rollouts"][name]), cloud, CUTOFF)["reach"])


# ---------------------------------------------------------------- rule (guarded correction on a purchase set)
def evaluate_set(names):
    names = tuple(sorted(names))
    beam, base = _w["beam"], _w["base"]
    groups = [group(n) for n in names]
    cpu = time.process_time()
    ridge = S1.FIRST_RIDGE if len(groups) == 1 else R.loro_ridge([g[:2] for g in groups], S1.RIDGES)[0]
    x, y = np.vstack([g[0] for g in groups]), np.vstack([g[1] for g in groups])
    model = R.corrected_model(base, R.fit_discrepancy(x, y, ridge), "S0+I+D")
    fit_cpu = time.process_time() - cpu + sum(g[2] for g in groups)
    rows, run_cpu = {}, 0.0
    for n in _w["names"]:
        out = run_case(beam, model, _w["cases"][n])
        run_cpu += out["cpu_s"]
        rows[n] = {"reach": reach(n, x), "corrected": errors(out, n)}
    return {"names": names, "ridge": ridge, "fit_cpu_s": fit_cpu, "run_cpu_s": run_cpu, "rows": rows}


def fallback_errors():
    return {n: errors(_w["rollouts"][n], n) for n in _w["names"]}


def guarded(evaluation, fallback, cutoff):
    out = {}
    for n, row in evaluation["rows"].items():
        use = row["reach"] <= cutoff and row["corrected"] is not None
        out[n] = {"errors": row["corrected"] if use else fallback[n], "uses_D": bool(use)}
    return out


def meets(err):
    return err is not None and max(err) < TOL


# ---------------------------------------------------------------- fixed arms
def arm_steps(arm):
    """Build costs and models of a fixed arm in order: list of (build_cpu, label, model)."""
    beam = _w["beam"]
    steps = []
    if arm in ("S", "SIS"):
        cpu = time.process_time()
        data = R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
        build, seed = time.process_time() - cpu, 2
        while True:
            cpu = time.process_time()
            rom = R.Condensation(beam, data, S1.ENERGY)
            build += time.process_time() - cpu
            steps.append((build, f"{len(data['q'])} static solves" + (" + inertia" if arm == "SIS" else ""), rom.model(arm == "SIS")))
            if len(data["q"]) >= STATIC_CAP:
                return steps
            cpu = time.process_time()
            data = R.merge_samples(data, R.condensation_samples(beam, 10, seed, S1.ENERGY))
            build += time.process_time() - cpu
            seed += 1
    if arm == "D":
        steps.append((0.0, "M0", R.m0(beam)))
        free, build, releases = beam.free, 0.0, []
        for name in POOL_NAMES:
            r = S1.purchased(name, beam)
            with np.load(S1.OUT / "purchase" / f"{name}.npz") as d:
                r["u"] = d["u"]
            build += r["cpu_s"]
            releases.append(r)
            if build > CAP_H * 3600:
                break
            cpu = time.process_time()
            ridge = 1e-8 if len(releases) == 1 else _loro_m3(releases)
            model = R.fit_m3(releases, beam.phi[free], beam.M[np.ix_(free, free)], free, 5, 0.0, ridge)
            build += time.process_time() - cpu
            steps.append((build, f"M3 on P1-P{len(releases) if len(releases) < 6 else POOL_NAMES[len(releases) - 1][1:]} ({len(releases)} releases)", model))
        return steps
    if arm == "SID":
        base = _w["base"]
        build = _w["base_cpu"]
        steps.append((build, "S0 + I", base))
        gs = []
        for name in POOL_NAMES:
            g = group(name)
            build += S1.purchased(name, beam)["cpu_s"]
            if build > CAP_H * 3600:
                break
            gs.append(g)
            cpu = time.process_time()
            ridge = S1.FIRST_RIDGE if len(gs) == 1 else R.loro_ridge([q[:2] for q in gs], S1.RIDGES)[0]
            x, y = np.vstack([q[0] for q in gs]), np.vstack([q[1] for q in gs])
            model = R.corrected_model(base, R.fit_discrepancy(x, y, ridge), "S0+I+D")
            build += time.process_time() - cpu + g[2]
            steps.append((build, f"S0 + I + D on {len(gs)} purchases", model))
        return steps
    raise ValueError(arm)


def _loro_m3(releases):
    beam = _w["beam"]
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


def arm_job(arm):
    """Score the last model within each checkpoint (charged: build + prediction runs of all targets)."""
    steps = arm_steps(arm)
    scored, table = {}, {}

    def score(i):
        if i not in scored:
            build, label, model = steps[i]
            rows, run_cpu = {}, 0.0
            for n in _w["names"]:
                out = run_case(_w["beam"], model, _w["cases"][n])
                run_cpu += out["cpu_s"]
                rows[n] = errors(out, n)
            scored[i] = {"label": label, "cost_h": (build + run_cpu) / 3600, "rows": rows,
                         "below_tol": sum(meets(e) for e in rows.values()), "failed": [n for n, e in rows.items() if e is None]}
        return scored[i]

    for h in CHECKPOINTS_H:
        chosen = None
        for i in reversed([i for i, s in enumerate(steps) if s[0] <= h * 3600]):
            entry = score(i)
            if entry["cost_h"] <= h:
                chosen = entry
                break
        table[str(h)] = chosen
    full_curve = [score(i) for i in range(len(steps)) if arm in ("D", "SID")]
    return arm, table, full_curve


# ---------------------------------------------------------------- driver
def main(workers=5, kind="evaluation"):
    freeze_protocol.require()
    freeze_rule.require()
    workers = min(int(workers), 5)
    init(kind)
    names = _w["names"]
    pool = Pool(workers, initializer=init, initargs=(kind,))
    fallback = fallback_errors()
    s0_rows = {n: errors(run_case(_w["beam"], _w["s0"], _w["cases"][n]), n) for n in names}
    purchase_cpu = {n: float(np.load(S1.OUT / "purchase" / f"{n}.npz")["cpu_s"]) for n in POOL_NAMES}
    pred = {n: (s, c) for n, s, c in pool.map(predicted_states, POOL_NAMES)}
    base_cost = _w["base_cpu"] + sum(r["cpu_s"] for r in _w["rollouts"].values()) + sum(c for _, c in pred.values())
    cache = {}

    def ensure(sets):
        todo = [s for s in {tuple(sorted(s)) for s in sets} if s and s not in cache]
        for result in pool.imap_unordered(evaluate_set, todo):
            cache[result["names"]] = result

    record = {"kind": kind, "protocol_sha256": freeze_protocol.digest(), "rule_sha256": freeze_rule.digest(),
              "resolution_delta_pct": {n: d.tolist() for n, d in _w["delta"].items()}, "S0": s0_rows, "S0+I": fallback, "rule": {}}

    for cutoff in (CUTOFF, SENSITIVITY_CUTOFF):
        bought, steps, cost, stop = [], [], base_cost, None
        while True:
            cloud = np.vstack([group(n)[0] for n in bought]) if bought else np.zeros((0, 6))
            reach_now = {n: (reach(n, cloud) if bought else np.inf) for n in names}
            covered = {n: r <= cutoff for n, r in reach_now.items()}
            candidates = [k for k in POOL_NAMES if k not in bought]
            mean_cost = float(np.mean([purchase_cpu[k] for k in bought])) if bought else 466.0
            preds = {}
            for k in candidates:
                expanded = np.vstack([cloud, pred[k][0]]) if len(cloud) else pred[k][0]
                after = {n: max(B.assess(B.states(_w["rollouts"][n]), expanded, cutoff)["reach"]) for n in names}
                newly = [n for n in names if not covered[n] and after[n] <= cutoff]
                drop = sum(np.log(max(1.0, min(reach_now[n], 100.0) / cutoff)) - np.log(max(1.0, min(after[n], 100.0) / cutoff)) for n in names)
                preds[k] = {"newly_covered": newly, "predicted_gain": len(newly), "per_cpu_s": len(newly) / mean_cost, "excess_reduction": float(drop)}
            ensure([bought + [k] for k in candidates] + ([bought] if bought else []))
            now = {n: g["errors"] for n, g in guarded(cache[tuple(sorted(bought))], fallback, cutoff).items()} if bought else dict(fallback)

            def total(e):
                return sum(100.0 if v is None else max(v) for v in e.values())

            for k in candidates:
                after = {n: g["errors"] for n, g in guarded(cache[tuple(sorted(bought + [k]))], fallback, cutoff).items()}
                preds[k]["realized_gain"] = total(now) - total(after)
                preds[k]["crossed_below_tol"] = [n for n in names if meets(after[n]) and not meets(now[n])]
                preds[k]["made_worse"] = [n for n in names if (after[n] is None) or (now[n] is not None and max(after[n]) > max(now[n]) + 1e-9)]
            step = {"bought": list(bought), "cost_h": cost / 3600, "covered": [n for n in names if covered[n]], "errors": now,
                    "below_tol": sum(meets(e) for e in now.values()), "failed": [n for n, e in now.items() if e is None], "candidates": preds}
            steps.append(step)
            print(f"[rule, cutoff {cutoff}] bought {bought or '-'}: {cost / 3600:.3f} h, covered {len(step['covered'])}/{len(names)}, "
                  f"below 1% {step['below_tol']}/{len(names)}", flush=True)
            if all(covered.values()):
                stop = "all targets covered"
                break
            if cost / 3600 >= CAP_H:
                stop = "budget"
                break
            if not candidates or max(p["predicted_gain"] for p in preds.values()) == 0:
                stop = "no candidate predicted to close a coverage gap"
                break
            best = max(candidates, key=lambda k: (preds[k]["per_cpu_s"], preds[k]["excess_reduction"], -purchase_cpu[k], -POOL_NAMES.index(k)))
            e = cache[tuple(sorted(bought + [best]))]
            cost += purchase_cpu[best] + e["fit_cpu_s"] + e["run_cpu_s"]
            bought.append(best)
        steps[-1]["stop"] = stop
        pairs = [(p["predicted_gain"], p["realized_gain"]) for s in steps for p in s["candidates"].values()]
        pooled = spearmanr(*zip(*pairs)).correlation if len(pairs) > 2 else None
        within = []
        for s in steps:
            p = [c["predicted_gain"] for c in s["candidates"].values()]
            g = [c["realized_gain"] for c in s["candidates"].values()]
            within.append(spearmanr(p, g).correlation if len(set(p)) > 1 else None)
        record["rule"][str(cutoff)] = {"steps": steps, "bought": bought, "stop": stop, "final": steps[-1], "h3_pooled": pooled,
                                       "h3_within_step": within}

    arms = {}
    for arm, table, curve in pool.imap_unordered(arm_job, ("S", "SIS", "D", "SID")):
        arms[arm] = {"checkpoints": table, "curve": curve}
        print(f"[arm {arm}] " + " | ".join(f"{h} h: {t['below_tol'] if t else '-'} ({t['label'] if t else 'no model'})" for h, t in table.items()), flush=True)
    pool.close()
    record["arms"] = arms

    # decision rule (protocol Section 9, with Amendment 1)
    final = record["rule"][str(CUTOFF)]["final"]
    rule_cost, rule_cov = final["cost_h"], final["below_tol"]
    informative = [n for n in names if s0_rows[n] is not None
                   and any(e >= TOL and e >= 5 * d for e, d in zip(s0_rows[n], _w["delta"][n]))]

    def arm_cost_to(arm, coverage):
        points = []
        for t in arms[arm]["checkpoints"].values():
            if t is not None:
                points.append((t["cost_h"], t["below_tol"]))
        for t in arms[arm]["curve"]:
            points.append((t["cost_h"], t["below_tol"]))
        hits = [c for c, b in points if b >= coverage]
        return min(hits) if hits else None

    fixed_costs = {a: arm_cost_to(a, rule_cov) for a in arms}
    cheapest = min((c for c in fixed_costs.values() if c is not None), default=None)
    best_fixed_failures = min(len(t["failed"]) for a in arms.values() for t in a["checkpoints"].values() if t is not None)
    h3 = record["rule"][str(CUTOFF)]["h3_pooled"]
    checks = {
        "1_coverage_at_least_14_of_16": {"value": rule_cov, "pass": rule_cov >= 14},
        "2_cost_at_most_half_cheapest_fixed": {"rule_h": rule_cost, "fixed_h": fixed_costs, "cheapest_h": cheapest,
                                               "pass": cheapest is None or rule_cost <= 0.5 * cheapest},
        "3_failures_not_above_best_fixed": {"rule": len(final["failed"]), "best_fixed": best_fixed_failures,
                                            "pass": len(final["failed"]) <= best_fixed_failures},
        "4_amended_h3_spearman_at_least_0.6": {"pooled": h3, "within_step": record["rule"][str(CUTOFF)]["h3_within_step"],
                                               "pass": bool(h3 is not None and h3 >= 0.6)},
        "5_at_least_8_informative": {"informative": informative, "pass": len(informative) >= 8},
    }
    record["decision"] = {"checks": checks, "success": all(c["pass"] for c in checks.values())}
    out = (S3.OUT if kind != "dev" else S3.OUT.parent / "stage3_smoke") / ("evaluation.json" if kind != "dev" else "smoke.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "within_step"} for k, v in checks.items()}, indent=1, default=float))
    print("SUCCESS" if record["decision"]["success"] else "NOT MET", "(dev smoke test: no decision)" if kind == "dev" else "")


if __name__ == "__main__":
    args = sys.argv[1:]
    kind = "dev" if "--targets" in args and args[args.index("--targets") + 1] == "dev" else "evaluation"
    nums = [a for a in args if a.isdigit()]
    main(nums[0] if nums else 5, kind)
