"""Archived-style M2 (dual-mode basis, enforced-displacement cubic force fit) as the extra baseline of protocol.md Section 11 item 5.

    python stage3_m2.py [workers<=5] [--ranges static]

--ranges static (post-hoc variant, defined 8 Dec 2026 before scoring): no dynamic data. Mode ranges = the prescribed S0 energy envelope,
1.2 sqrt(2 x 1.5 E0 / lambda_i) (each mode alone at the envelope edge); dual ranges = 1.2 x the largest dual-mode content of the 30 S0
condensed static states (seed 1). Basis, sample counts, seeds, degrees and ridge unchanged. Output results/stage3/m2_static.json.

Configuration as selected in the archived mixture benchmark (results/stage1/selection.json there): modes 1, 3, 5 plus 6 dual modes from
rom_engine.dual_modes (dominant mode 1; response amplitudes 0.1, 0.5, 1.0 x thickness), quadratic plus cubic force in the 9 coordinates,
ridge 1e-8, samples uniform in the archived ranges, 2 x terms (small) or 4 x terms (large), seeds 1-5. No archive code is imported; the
archive's data files are read only to obtain the sampling ranges and to check that basis and samples are reproduced.

Step 1 rebuilds basis and samples and compares them with the archive. Step 2 scores the 10 models unchanged on the archive's original free
cases T1-T6 (with T5a) against the archived per-case results, and on E1-E16 against the saved Stage 3 references. M2 is reported only; it does
not enter the decision rule. Output: results/stage3/m2.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
from rom_engine.dual_modes import dual_modes

import freeze_protocol
import freeze_rule
import rom as R
import stage0 as S0
import stage3 as S3

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "benchmarks" / "mixture-benchmark" / "results"
STATIC_RANGES = "--ranges" in sys.argv and sys.argv[sys.argv.index("--ranges") + 1] == "static"
OUT = HERE / "results" / "stage3" / ("m2_static" if STATIC_RANGES else "m2")
N_DUAL, AMPLITUDES, DEGREES, RIDGE, FACTOR = 6, (0.1, 0.5, 1.0), (2, 3), 1e-8, 1.2
BUDGETS, SEEDS = {"small": 2, "large": 4}, (1, 2, 3, 4, 5)
ORIGINAL = ("T1", "T2", "T3", "T4", "T5a", "T5b", "T6")
TOL = 1.0
_w = {}


class Operators:
    def __init__(self, beam):
        free = beam.free
        self.beam, self.free = beam, free
        self.M = beam.M[np.ix_(free, free)]
        self.C = beam.C[np.ix_(free, free)]
        self.K = beam.K[np.ix_(free, free)]
        self.phi = beam.phi[free]

    def internal(self, u_free):
        u = np.zeros(self.beam.n_dof)
        u[self.free] = u_free
        return self.beam.internal_force(u)[self.free]


# ---------------------------------------------------------------- step 1: basis, ranges, samples
def basis(op):
    cpu = time.process_time()
    b, info = dual_modes(op.K, op.M, op.phi, op.beam.static_load, [a * F.THICK for a in AMPLITUDES], dominant=0, n_dual=N_DUAL)
    assert b.shape[1] == 3 + N_DUAL and np.allclose(b.T @ op.M @ b, np.eye(b.shape[1]), atol=1e-8)
    return b, {"static_solves": int(info["n_solves"]), "cpu_s": time.process_time() - cpu}


def ranges(op, b):
    """1.2 x the largest values in the archive's training data: modes from A, B (0.4 s) and V (80 ms); duals from A, B fields."""
    train = [np.load(ARCHIVE / "stage1" / "data" / f"set1_{n}.npz") for n in ("A", "B")]
    v = np.load(ARCHIVE / "stage0" / "runs" / "V_n40_k3_w80_damped_tol1e-05.npz")
    bending = FACTOR * np.max([np.abs(d["q"][:, S0.COLS]).max(axis=0) for d in train] + [np.abs(v["q"][:, S0.COLS]).max(axis=0)], axis=0)
    projector = op.M @ b
    duals = FACTOR * np.max([np.abs(d["u"][:, op.free] @ projector).max(axis=0) for d in train], axis=0)[3:]
    return np.r_[bending, duals]


def static_ranges(op, b):
    """Variant: ranges from the S0 energy envelope and the S0 condensed static states only (no dynamic data)."""
    import stage1 as S1
    cpu = time.process_time()
    data = R.condensation_samples(op.beam, S1.N_STATIC, S1.SEED, S1.ENERGY)
    bending = FACTOR * np.sqrt(2 * S1.ENERGY / op.beam.lam)
    duals = FACTOR * np.abs(data["u"] @ (op.M @ b)).max(axis=0)[3:]
    return np.r_[bending, duals], {"static_solves": S1.N_STATIC, "cpu_s": time.process_time() - cpu}


def samples(op, b, r, budget, seed):
    n = BUDGETS[budget] * sum(len(i) for i in R.monomial_index(b.shape[1], DEGREES))
    cpu = time.process_time()
    q = (2 * np.random.default_rng(seed).random((n, b.shape[1])) - 1) * r
    k = b.T @ op.K @ b
    theta = np.array([b.T @ op.internal(b @ x) for x in q]) - q @ k
    return q, theta, time.process_time() - cpu


def model(op, b, r, q, theta):
    cpu = time.process_time()
    force = R.Polynomial(r, DEGREES).fit(q, theta, RIDGE)
    c, k = b.T @ op.C @ b, b.T @ op.K @ b
    m = R.Reduced("M2", b, op.M, lambda x, v: -(c @ v) - k @ x - force(x), lambda x, v: x @ b.T)
    return m, time.process_time() - cpu


def build():
    """Main process: basis and samples, saved for the workers, with the reproduction check against the archive."""
    OUT.mkdir(parents=True, exist_ok=True)
    op = Operators(F.FlatBeam())
    b, cost = basis(op)
    r = ranges(op, b)
    old = np.load(ARCHIVE / "stage1" / "static" / f"m2_basis_{N_DUAL}.npz")
    check = {"basis_max_abs_diff_rel": float(np.abs(b - old["basis"]).max() / np.abs(old["basis"]).max()),
             "ranges_max_rel_diff": float(np.max(np.abs(r / old["ranges"] - 1))), "samples": {}}
    if STATIC_RANGES:
        r, range_cost = static_ranges(op, b)
        check["static_ranges"] = {"ranges": r.tolist(), "over_archived": (r / old["ranges"]).tolist(), **range_cost}
        cost = {"static_solves": cost["static_solves"] + range_cost["static_solves"], "cpu_s": cost["cpu_s"] + range_cost["cpu_s"]}
    store = {"basis": b, "ranges": r}
    for budget in BUDGETS:
        for seed in SEEDS:
            q, theta, cpu = samples(op, b, r, budget, seed)
            a = np.load(ARCHIVE / "stage1" / "static" / f"m2_{N_DUAL}_{budget}_{seed}.npz")
            if STATIC_RANGES:
                check["samples"][f"{budget}_{seed}"] = {"n": len(q), "cpu_s": cpu}
                store[f"q_{budget}_{seed}"], store[f"theta_{budget}_{seed}"] = q, theta
                continue
            check["samples"][f"{budget}_{seed}"] = {"n": len(q), "cpu_s": cpu,
                                                     "q_max_rel_diff": float(np.abs(q - a["q"]).max() / np.abs(a["q"]).max()),
                                                     "theta_max_rel_diff": float(np.abs(theta - a["theta"]).max() / np.abs(a["theta"]).max())}
            store[f"q_{budget}_{seed}"], store[f"theta_{budget}_{seed}"] = q, theta
    np.savez(OUT / "data.npz", **store)
    return cost, check


# ---------------------------------------------------------------- step 2: prediction runs
def init():
    op = Operators(F.FlatBeam())
    d = np.load(OUT / "data.npz")
    models = {}
    for budget in BUDGETS:
        for seed in SEEDS:
            m, cpu = model(op, d["basis"], d["ranges"], d[f"q_{budget}_{seed}"], d[f"theta_{budget}_{seed}"])
            models[(budget, seed)] = (m, cpu)
    _w.update(op=op, models=models, ranges=d["ranges"])


def job(item):
    budget, seed, name = item
    op, (m, fit_cpu) = _w["op"], _w["models"][(budget, seed)]
    case = S0.CASES[name] if name in S0.CASES else S3.case(name)
    ref = np.load((S0.OUT if name in S0.CASES else S3.OUT) / "reference" / f"{name}_k3.npz")["q"][:, S0.COLS]
    u0, v0 = op.beam.case_state(case)
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    cpu = time.process_time()
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    run_cpu = time.process_time() - cpu
    err = R.own_peak_error_pct(out["q"][:, :3], ref).tolist() if out["status"] == "ok" else None
    return {"budget": budget, "seed": seed, "case": name, "status": out["status"], "errors": err, "run_cpu_s": run_cpu,
            "fit_cpu_s": fit_cpu, "evaluations": out["evaluations"], "start_over_range": (np.abs(q0) / _w["ranges"]).tolist()}


def summarise(rows, names):
    out = {}
    for budget in BUDGETS:
        for name in names:
            rs = [r for r in rows if r["budget"] == budget and r["case"] == name]
            ok = [r["errors"] for r in rs if r["errors"] is not None]
            out.setdefault(budget, {})[name] = {
                "median": np.median(ok, axis=0).tolist() if len(ok) == len(rs) else None,
                "min_worst": float(min(max(e) for e in ok)) if ok else None, "max_worst": float(max(max(e) for e in ok)) if ok else None,
                "failures": [f"{r['seed']}: {r['status']}" for r in rs if r["errors"] is None],
                "below_1pct_replicates": sum(max(e) < TOL for e in ok),
                "run_cpu_s_median": float(np.median([r["run_cpu_s"] for r in rs])),
                "start_over_range_max": float(max(max(r["start_over_range"]) for r in rs))}
    return out


def archived(names):
    a = json.loads((ARCHIVE / "stage2" / "results.json").read_text(encoding="utf-8"))["cases"]
    out = {}
    for budget in BUDGETS:
        for n in names:
            g = a[n]["groups"][f"M2_{budget}"]
            out.setdefault(budget, {})[n] = {"median": [x["median"] for x in g["measures"]["history"]], "failures": len(g["failures"])}
    return out


def main():
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5, 5)
    freeze_protocol.require()
    freeze_rule.require()
    begun = time.time()
    cost, check = build()
    print("basis and samples:", json.dumps({"cost": cost, **{k: v for k, v in check.items() if k != "samples"},
                                            "samples_worst_theta": max(s.get("theta_max_rel_diff", 0) for s in check["samples"].values())}),
          flush=True)
    evaluation = tuple(S3.EVALUATION)
    items = [(b, s, n) for b in BUDGETS for s in SEEDS for n in ORIGINAL + evaluation]
    rows = []
    with Pool(workers, initializer=init) as pool:
        for i, row in enumerate(pool.imap_unordered(job, items), 1):
            rows.append(row)
            if i % 10 == 0 or i == len(items):
                print(f"[{i}/{len(items)}] {time.time() - begun:.0f} s", flush=True)
    original, evaluated = summarise(rows, ORIGINAL), summarise(rows, evaluation)
    old = archived(ORIGINAL)
    reproduction = {b: {n: {"archived": old[b][n], "now": original[b][n]["median"], "failures_now": len(original[b][n]["failures"]),
                            "max_abs_diff_pct_points": (None if original[b][n]["median"] is None or old[b][n]["failures"]
                                                        else float(np.max(np.abs(np.subtract(original[b][n]["median"], old[b][n]["median"])))))}
                        for n in ORIGINAL} for b in BUDGETS}
    construction = {b: {"static_solves": cost["static_solves"], "force_evaluations": check["samples"][f"{b}_1"]["n"],
                        "cpu_s_median": float(cost["cpu_s"] + np.median([check["samples"][f"{b}_{s}"]["cpu_s"] for s in SEEDS])
                                              + np.median([r["fit_cpu_s"] for r in rows if r["budget"] == b]))} for b in BUDGETS}
    record = {"ranges": "static (S0 envelope and condensed states)" if STATIC_RANGES else "archived (dynamic data)", "configuration": {"n_dual": N_DUAL, "amplitudes_over_thickness": AMPLITUDES, "degrees": DEGREES, "ridge": RIDGE,
                                "budgets_times_terms": BUDGETS, "seeds": SEEDS},
              "reproduction_check": check, "reproduction_on_original_cases": reproduction, "construction": construction,
              "evaluation": evaluated, "rows": rows,
              "summary": {b: {"releases_all_replicates_below_1pct": sum(v["below_1pct_replicates"] == len(SEEDS) for v in evaluated[b].values()),
                              "releases_median_below_1pct": sum(v["median"] is not None and max(v["median"]) < TOL for v in evaluated[b].values()),
                              "releases_with_failures": sum(bool(v["failures"]) for v in evaluated[b].values())} for b in BUDGETS}}
    (HERE / "results" / "stage3" / ("m2_static.json" if STATIC_RANGES else "m2.json")).write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps({"reproduction": reproduction, "construction": construction, "summary": record["summary"]}, indent=1))
    for b in BUDGETS:
        print(b, {n: (None if v["median"] is None else [round(x, 3) for x in v["median"]], len(v["failures"])) for n, v in evaluated[b].items()})
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
