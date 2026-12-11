"""Development replay of the selection rule (rule.md, Sections 6 and 8; Amendment 1). No full-order time integration: the pool is the saved development
purchases P1-P6 and P8; a candidate's FE history is read only after the replay buys it (or, for the realized-gain check, after its
prediction has been recorded).

    python stage2_replay.py [workers<=5]

Results: results/stage2_replay/.
"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.stats import spearmanr

import flatbeam as F
import freeze_protocol
import rom as R
import stage0 as S0
import stage1 as S1
import stage2_first_batch as B

OUT = Path(__file__).resolve().parent / "results" / "stage2_replay"
POOL = ("P1", "P2", "P3", "P4", "P5", "P6", "P8")
CASES = S1.H1_RELEASES + S1.REPORTED
CUTOFFS = (3.0, 2.0)
TOL, R4_FLOOR = 1.0, 0.05
STRIDE = 4
N_RANDOM, RANDOM_SEED = 20, 7
CAP_H = 3.0
_w = {}


# ---------------------------------------------------------------- R4 (rule.md Section 3), written for this study
def r4(beam, model, run):
    """Projected, propagated FE residual of a reduced run: estimate of each retained mode's own-peak error (%)."""
    free = beam.free
    q, v = run["q"], run["v"]
    u = np.array([model.field(qi, vi) for qi, vi in zip(q, v)])            # free DOFs, every output step
    h = F.OUTPUT_STEP
    vel = (-u[4:] + 8 * u[3:-1] - 8 * u[1:-3] + u[:-4]) / (12 * h)           # rows 2 .. n-3
    acc = (-u[4:] + 16 * u[3:-1] - 30 * u[2:-2] + 16 * u[1:-3] - u[:-4]) / (12 * h * h)
    rows = np.arange(2, len(u) - 2, STRIDE)
    mass, damp = beam.M[np.ix_(free, free)], beam.C[np.ix_(free, free)]
    basis = beam.phi[free]
    rho = []
    for k in rows:
        full = np.zeros(beam.n_dof)
        full[free] = u[k]
        r = mass @ acc[k - 2] + damp @ vel[k - 2] + beam.internal_force(full)[free]
        rho.append(basis.T @ r)
    rho, t = np.array(rho), rows * h
    c = np.diag(basis.T @ damp @ basis)
    spline = CubicSpline(t, rho, axis=0)

    def rhs(tt, y):
        e, ed = y[:3], y[3:]
        return np.concatenate([ed, -spline(tt) - c * ed - beam.lam * e])

    sol = solve_ivp(rhs, (t[0], t[-1]), np.zeros(6), t_eval=t, rtol=1e-8, atol=1e-16, method="DOP853")
    e = sol.y[:3].T
    return (100 * np.sqrt(np.mean(e**2, axis=0)) / np.abs(q).max(axis=0)).tolist(), len(rows)


def own_per_frequency():
    """Damped-oscillator factor c_i: own-peak RMS error (%) per 1% frequency offset over 80 ms, for each retained mode."""
    beam = F.FlatBeam()
    free = beam.free
    c = np.diag(beam.phi[free].T @ beam.C[np.ix_(free, free)] @ beam.phi[free])
    t = np.arange(round(F.WINDOW / F.OUTPUT_STEP) + 1) * F.OUTPUT_STEP
    out = []
    for lam, ci in zip(beam.lam, c):
        w, zeta = np.sqrt(lam), ci / (2 * np.sqrt(lam))
        y = lambda ww: np.exp(-zeta * w * t) * np.cos(ww * t)
        out.append(float(100 * np.sqrt(np.mean((y(w * 1.0001) - y(w))**2)) / 0.01))
    return out


# ---------------------------------------------------------------- worker state
def init():
    beam, base, rollouts, base_cpu = B.context()
    refs = {c: np.load(S0.OUT / "reference" / f"{c}_k3.npz")["q"][:, S0.COLS] for c in CASES}
    _w.update(beam=beam, base=base, rollouts=rollouts, refs=refs, groups={}, base_cpu=base_cpu)


def group(name):
    """Discrepancy samples of a purchased release (FE data read here: only after its prediction is recorded)."""
    g = _w["groups"]
    if name not in g:
        cpu = time.process_time()
        x, y = R.discrepancy_samples([S1.purchased(name, _w["beam"])], _w["base"].acceleration)
        g[name] = (x, y, time.process_time() - cpu)
    return g[name]


def evaluate(names):
    """Fit on the purchase set; corrected and fallback errors per target, reach per target. Returns a dict (cached by caller)."""
    names = tuple(sorted(names))
    beam, base = _w["beam"], _w["base"]
    groups = [group(n) for n in names]
    cpu = time.process_time()
    ridge = S1.FIRST_RIDGE if len(groups) == 1 else R.loro_ridge([g[:2] for g in groups], S1.RIDGES)[0]
    x, y = np.vstack([g[0] for g in groups]), np.vstack([g[1] for g in groups])
    model = R.corrected_model(base, R.fit_discrepancy(x, y, ridge), "S0+I+D")
    fit_cpu = time.process_time() - cpu + sum(g[2] for g in groups)
    rows, run_cpu = {}, 0.0
    for case in CASES:
        out = S1.run(beam, model, case)
        run_cpu += out["cpu_s"]
        reach = max(B.assess(B.states(_w["rollouts"][case]), x, CUTOFFS[0])["reach"])
        rows[case] = {"reach": reach, "corrected_worst": max(R.own_peak_error_pct(out["q"], _w["refs"][case])) if out["status"] == "ok" else None,
                      "status": out["status"]}
    return {"names": names, "ridge": ridge, "fit_cpu_s": fit_cpu, "run_cpu_s": run_cpu, "rows": rows}


def r4_job(item):
    """R4 of the guarded model for each target of a purchase set (or of S0 + I when names is empty)."""
    names, cutoff = item
    beam, base = _w["beam"], _w["base"]
    cpu = time.process_time()
    if names:
        groups = [group(n) for n in names]
        ridge = S1.FIRST_RIDGE if len(groups) == 1 else R.loro_ridge([g[:2] for g in groups], S1.RIDGES)[0]
        x, y = np.vstack([g[0] for g in groups]), np.vstack([g[1] for g in groups])
        model = R.corrected_model(base, R.fit_discrepancy(x, y, ridge), "S0+I+D")
    out = {}
    for case in CASES:
        use_d = bool(names) and max(B.assess(B.states(_w["rollouts"][case]), x, cutoff)["reach"]) <= cutoff
        m = model if use_d else base
        run = S1.run(beam, m, case)
        est, evaluations = r4(beam, m, run) if run["status"] == "ok" else ([np.inf] * 3, 0)
        out[case] = {"uses_D": use_d, "r4": est, "force_evaluations": evaluations}
    return tuple(names), cutoff, out, time.process_time() - cpu


def predicted_states(name):
    shares, signs, level = S1.PURCHASES[name]
    beam, base = _w["beam"], _w["base"]
    u, v = beam.case_state({"shares": shares, "signs": (*signs, 1), "level": level})
    q0, v0 = base.initial(u[beam.free], v[beam.free])
    run = base.simulate(q0, v0, beam.lam, F.WINDOW)
    return B.features(run["q"], run["v"])


def prediction_job(name):
    return name, predicted_states(name)


def s_prediction(beam, c_factor):
    """Predicted gain of 10 more static solves (rule.md Section 4): leave-one-out restoring-force error of the 30-solve fit, converted to a
    frequency error 1/2 rms(dg_i) / (lambda_i rms(q_i)), then to own-peak error with c_i; the reduction from 30 to 40 samples is taken as the
    factor 1 - sqrt(30/40). Summed over the seven targets (same estimate for each). Also returns the measured CPU of 10 solves."""
    cpu = time.process_time()
    data = R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
    per_solve = (time.process_time() - cpu) / S1.N_STATIC
    scale = np.sqrt(2 * S1.ENERGY / beam.lam)
    poly = R.Polynomial(scale, (2, 3))
    a = R.monomials(data["q"] / scale, poly.index)
    hat = np.einsum("ij,ji->i", a, np.linalg.pinv(a))
    y = data["g"] - data["q"] * beam.lam
    resid = y - a @ np.linalg.lstsq(a, y, rcond=None)[0]
    loo = resid / (1 - hat)[:, None]
    freq_pct = 100 * 0.5 * np.sqrt(np.mean(loo**2, axis=0)) / (beam.lam * np.sqrt(np.mean(data["q"]**2, axis=0)))
    own = float(max(np.asarray(c_factor) * freq_pct))
    gain = len(CASES) * own * (1 - np.sqrt(30 / 40))
    return {"loo_frequency_pct": freq_pct.tolist(), "own_peak_estimate_pct": own, "predicted_gain": gain, "cpu_s_10_solves": 10 * per_solve}


# ---------------------------------------------------------------- replay driver
def guarded_worst(evaluation, fallback, cutoff):
    out = {}
    for case, row in evaluation["rows"].items():
        use_d = row["reach"] <= cutoff and row["corrected_worst"] is not None
        out[case] = row["corrected_worst"] if use_d else fallback[case]
    return out


def excess(reach, cutoff):
    return float(np.log(np.maximum(1.0, np.minimum(np.asarray(reach), 100.0) / cutoff)).sum())


def main(workers=5):
    """Amendment 1 (rule.md Section 8): coverage decides purchases and the use of the correction; R4 is logged only."""
    freeze_protocol.require()
    workers = min(int(workers), 5)
    init()
    beam = _w["beam"]
    fallback = {c: max(S1.measures(run, _w["refs"][c])["own_pct"]) for c, run in _w["rollouts"].items()}
    fallback_cpu = sum(run["cpu_s"] for run in _w["rollouts"].values())          # the guard rollouts of the targets
    purchase_cpu = {n: float(np.load(S1.OUT / "purchase" / f"{n}.npz")["cpu_s"]) for n in POOL}
    cache = {}
    pool = Pool(workers, initializer=init)

    def ensure(sets):
        todo = [s for s in {tuple(sorted(s)) for s in sets} if s and s not in cache]
        for result in pool.imap_unordered(evaluate, todo):
            cache[result["names"]] = result

    cpu = time.process_time()
    pred_states = dict(pool.map(prediction_job, POOL))                         # start states only; no FE history read
    prediction_cpu = time.process_time() - cpu + 7 * 1.0                       # parent bookkeeping; rollouts run in workers (about 1 s each)
    base_cost = _w["base_cpu"] + fallback_cpu + prediction_cpu
    record = {"amendment": "deviations.md entry 1", "fallback_worst": fallback, "purchase_cpu_s": purchase_cpu, "base_cost_h": base_cost / 3600,
              "replays": {}}

    def reach_of(case, cloud):
        return B.assess(B.states(_w["rollouts"][case]), cloud, 3.0)["reach"]

    for cutoff in CUTOFFS:
        r4_log = {}
        bought, steps, cost, stop = [], [], base_cost, None
        while True:
            cloud = np.vstack([group(n)[0] for n in bought]) if bought else np.zeros((0, 6))
            reach_now = {c: (reach_of(c, cloud) if bought else [np.inf] * 6) for c in CASES}
            covered_now = {c: max(r) <= cutoff for c, r in reach_now.items()}
            candidates = [n for n in POOL if n not in bought]
            mean_cost = float(np.mean([purchase_cpu[n] for n in bought])) if bought else 466.0
            preds = {}
            for k in candidates:
                expanded = np.vstack([cloud, pred_states[k]]) if len(cloud) else pred_states[k]
                after = {c: reach_of(c, expanded) for c in CASES}
                newly = [c for c in CASES if not covered_now[c] and max(after[c]) <= cutoff]
                excess_drop = sum(excess(reach_now[c], cutoff) - excess(after[c], cutoff) for c in CASES) if bought else -sum(
                    excess(after[c], cutoff) for c in CASES)
                preds[k] = {"newly_covered": newly, "predicted_gain": len(newly), "per_cpu_s": len(newly) / mean_cost,
                            "excess_reduction": excess_drop, "estimated_cpu_s": mean_cost}
            # R4 diagnostic (logged, not charged, enters no decision)
            key = tuple(sorted(bought))
            if key not in r4_log:
                r4_log[key] = pool.apply(r4_job, ((key, cutoff),))[2]
            # realized gains, computed after the predictions above were recorded
            ensure([bought + [k] for k in candidates] + ([bought] if bought else []))
            now = guarded_worst(cache[key], fallback, cutoff) if bought else dict(fallback)
            for k in candidates:
                after = guarded_worst(cache[tuple(sorted(bought + [k]))], fallback, cutoff)
                preds[k]["realized_gain"] = sum(now.values()) - sum(after.values())
                preds[k]["crossed_below_1pct"] = [c for c in CASES if after[c] < TOL <= now[c]]
                preds[k]["made_worse"] = [c for c in CASES if after[c] > now[c] + 1e-9]
            step = {"bought": list(bought), "cost_h": cost / 3600, "covered": [c for c in CASES if covered_now[c]], "guarded_worst": now,
                    "below_1pct": sum(v < TOL for v in now.values()), "r4_diagnostic": {c: max(v["r4"]) for c, v in r4_log[key].items()},
                    "candidates": preds}
            steps.append(step)
            print(f"[cutoff {cutoff}] bought {bought or '-'}: cost {cost / 3600:.3f} h, covered {len(step['covered'])}/7, below 1% "
                  f"{step['below_1pct']}/7, worst {max(now.values()):.3f}% | " + ", ".join(
                      f"{k}: +{p['predicted_gain']} cov, gain {p['realized_gain']:.2f}" for k, p in preds.items()), flush=True)
            if all(covered_now.values()):
                stop = "all targets covered"
                break
            if cost / 3600 >= CAP_H:
                stop = "budget"
                break
            if not candidates or max(p["predicted_gain"] for p in preds.values()) == 0:
                stop = "no candidate predicted to close a coverage gap"
                break
            best = max(candidates, key=lambda k: (preds[k]["per_cpu_s"], preds[k]["excess_reduction"], -purchase_cpu[k], -POOL.index(k)))
            e = cache[tuple(sorted(bought + [best]))]
            cost += purchase_cpu[best] + e["fit_cpu_s"] + e["run_cpu_s"]
            bought.append(best)
        steps[-1]["stop"] = stop
        pairs = [(p["predicted_gain"], p["realized_gain"]) for s in steps for p in s["candidates"].values()]
        rho = spearmanr([a for a, _ in pairs], [b for _, b in pairs]).correlation if len(pairs) > 2 else None

        def order_curve(order):
            curve, c, bt = [{"bought": [], "cost_h": base_cost / 3600, "below_1pct": sum(v < TOL for v in fallback.values()),
                             "covered": 0, "worst": max(fallback.values())}], base_cost, []
            for n in order:
                bt.append(n)
                ensure([bt])
                e = cache[tuple(sorted(bt))]
                c += purchase_cpu[n] + e["fit_cpu_s"] + e["run_cpu_s"]
                g = guarded_worst(e, fallback, cutoff)
                curve.append({"bought": list(bt), "cost_h": c / 3600, "below_1pct": sum(v < TOL for v in g.values()),
                              "covered": sum(r["reach"] <= cutoff for r in e["rows"].values()), "worst": max(g.values())})
            return curve

        def first(curve, test):
            hits = [p["cost_h"] for p in curve if test(p)]
            return hits[0] if hits else None

        fixed = order_curve(POOL)
        rng = np.random.default_rng(RANDOM_SEED)
        randoms = [order_curve(list(rng.permutation(POOL))) for _ in range(N_RANDOM)]
        final = steps[-1]
        rule_full = next((s["cost_h"] for s in steps if s["below_1pct"] == 7), None)
        rand_full = [first(c, lambda p: p["below_1pct"] == 7) for c in randoms]
        rr = {"rule_steps": steps, "rule_bought": bought, "stop": stop, "rule_final_cost_h": final["cost_h"],
              "rule_final_below_1pct": final["below_1pct"], "rule_final_worst": max(final["guarded_worst"].values()),
              "rule_cost_to_7of7_h": rule_full, "amended_h3_spearman": rho, "amended_h3_passes": rho is not None and rho >= 0.6,
              "pairs": len(pairs), "fixed_order": fixed, "fixed_cost_to_7of7_h": first(fixed, lambda p: p["below_1pct"] == 7),
              "random_orders": randoms, "random_cost_to_7of7_h": rand_full,
              "random_median_cost_to_7of7_h": float(np.median([c for c in rand_full if c is not None])) if any(rand_full) else None,
              "random_reached_7of7": sum(c is not None for c in rand_full), "r4_diagnostic_log": {"+".join(k) or "none": v for k, v in r4_log.items()}}
        record["replays"][str(cutoff)] = rr
        print(f"[cutoff {cutoff}] rule bought {bought}, stopped: {stop}; final {final['below_1pct']}/7 below 1%, worst "
              f"{rr['rule_final_worst']:.3f}% at {final['cost_h']:.3f} h | cost to 7/7: rule {rule_full}, fixed {rr['fixed_cost_to_7of7_h']}, "
              f"random median {rr['random_median_cost_to_7of7_h']} ({rr['random_reached_7of7']}/{N_RANDOM}) | amended H3 Spearman {rho} over "
              f"{len(pairs)} pairs", flush=True)
    pool.close()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replay.json").write_text(json.dumps(record, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else 5)
