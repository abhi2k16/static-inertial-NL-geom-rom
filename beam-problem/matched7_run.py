"""Matched seven-dual study, stages M0 and M1 (protocol_matched7_draft.md, Draft 2). Development code, not frozen; no fitting to any FE decay.

    python matched7_run.py m0     rebuild the seven-dual model once, serialize five seeds, reproduce the archived seed-1 F predictions
    python matched7_run.py m1     numerical consistency tests of the correction and the calibration code (synthetic targets only)

Run from beam-problem with one BLAS thread. M0 writes results/matched7/{A7_seed*.npz, m0_record.json}; M1 writes m1_record.json.
Neither reads results/prospective/reference, the P4 purchase or any F/G FE history.
"""
import json
import platform
import sys
import time

import numpy as np
import scipy

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import matched7_model as X
import prospective as P
import prospective_arms as PA
import robustness_duals as RB
import stage1 as S1
import stage3_m2 as M
import stage3_m2_duals as D

OUT = X.OUT
P4 = {"shares": S1.PURCHASES["P4"][0], "signs": (*S1.PURCHASES["P4"][1], 1), "level": S1.PURCHASES["P4"][2]}


def m0():
    record_path = OUT / "m0_record.json"
    assert not record_path.exists(), f"{record_path} exists"
    OUT.mkdir(parents=True, exist_ok=True)
    beam = F.FlatBeam()
    op = M.Operators(beam)
    t = time.process_time()
    cands, residuals = RB.candidates(op, "original")
    bases, log = RB.bases_for(op, cands)
    rs = {n: D.ranges(op, b) for n, b in bases.items()}
    table, chosen, _ = D.validate(op, bases, rs)
    offline = time.process_time() - t
    assert chosen == 7 and bases[chosen].shape[1] == 10, f"rule selected {chosen} duals"
    b, r = bases[chosen], rs[chosen]
    archived = np.load(PA.PRED / "A_basis.npz")
    rec = {"offline_cpu_s": offline, "chosen_duals": chosen, "validation_metric": {str(n): v["metric"] for n, v in table.items()},
           "basis_vs_archive_max_abs": float(np.abs(b - archived["b"]).max()), "ranges_vs_archive_max_abs": float(np.abs(r - archived["r"]).max()),
           "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
           "shared_hashes": X.shared_hashes(op), "seeds": {}}
    for seed in M.SEEDS:
        _, force, k, cpu, n = D.fit(op, b, r, seed)
        path, digest = X.save_a7(seed, op, b, r, force)
        rec["seeds"][str(seed)] = {"file": path.name, "sha256": digest, "fit_cpu_s": cpu, "samples": int(n)}
        print(f"seed {seed}: {path.name} {digest[:16]}", flush=True)
    # the serialized model is the one that is used: it must equal the freshly fitted one, bitwise
    fresh = D.fit(op, b, r, 1)[0]
    loaded = X.load_a7(1, op)
    gen = np.random.default_rng(0)
    diff = 0.0
    for _ in range(50):
        x = gen.uniform(-1, 1, 10) * r
        v = gen.normal(size=10) * 1e-3
        diff = max(diff, float(np.abs(fresh.acceleration(x, v) - loaded.acceleration(x, v)).max()))
    rec["serialized_vs_fresh_acceleration_max_abs"] = diff
    assert diff == 0.0
    # reproduction of the archived seed-1 F histories
    saved = np.load(PA.PRED / "A.npz")
    worst, cpus = 0.0, {}
    for name in PA.NAMES:
        out = X.run(loaded, beam, P.case(name), F.WINDOW)
        assert out["status"] == "ok"
        ref = saved[f"seed1_{name}"]
        worst = max(worst, float((np.abs(out["q"][:, :3] - ref).max(axis=0) / np.abs(ref).max(axis=0)).max()))
        cpus[name] = out["cpu_s"]
        print(f"{name}: max abs difference / archived peak {worst:.2e}", flush=True)
    rec["f_reproduction_max_abs_over_peak"] = worst
    rec["f_prediction_cpu_s"] = cpus
    rec["gate_passed"] = bool(worst <= 1e-8 and rec["basis_vs_archive_max_abs"] <= 1e-8 * np.abs(archived["b"]).max())
    with record_path.open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("offline_cpu_s", "chosen_duals", "basis_vs_archive_max_abs", "ranges_vs_archive_max_abs",
                                         "f_reproduction_max_abs_over_peak", "gate_passed")}, indent=1))


def m1():
    record_path = OUT / "m1_record.json"
    assert not record_path.exists(), f"{record_path} exists"
    beam = F.FlatBeam()
    op = M.Operators(beam)
    lam = beam.lam
    a7 = X.load_a7(1, op)
    r = a7.parts["ranges"]
    gen = np.random.default_rng(1)
    rec = {}

    # 1. the analytic force is the gradient of the potential; the dual rows are untouched
    theta = np.array([3e-3, -2e-3, 1e-3])
    worst = 0.0
    for _ in range(20):
        x = gen.uniform(-1, 1, 10) * r
        f = X.increment_force(x, theta, lam, r)
        num = np.zeros(10)
        for i in range(3):
            h = 1e-5 * r[i]
            e = np.zeros(10)
            e[i] = h
            num[i] = (X.increment_potential(x + e, theta, lam, r) - X.increment_potential(x - e, theta, lam, r)) / (2 * h)
        worst = max(worst, float(np.abs(f[:3] - num[:3]).max() / np.abs(f[:3]).max()))
        assert np.all(f[3:] == 0)
    rec["gradient_vs_potential_max_rel"] = worst
    assert worst < 1e-7

    # 2. reflection: the increment is odd in the bending coordinates (S = diag(-1, -1, -1, +1, ...)) and ignores the dual coordinates
    s = np.r_[-np.ones(3), np.ones(7)]
    odd = 0.0
    for _ in range(20):
        x = gen.uniform(-1, 1, 10) * r
        odd = max(odd, float(np.abs(X.increment_force(s * x, theta, lam, r) - s * X.increment_force(x, theta, lam, r)).max()))
    rec["reflection_max_abs"] = odd
    assert odd == 0.0

    # 3. the tangent at the origin is unchanged (numerical Jacobians of the accelerations)
    c7 = X.make_c7(a7, theta, lam, op)
    jac = lambda model: np.column_stack([(model.acceleration(h * e, np.zeros(10)) - model.acceleration(-h * e, np.zeros(10))) / (2 * h)
                                         for e, h in ((np.eye(10)[i], 1e-3 * r[i]) for i in range(10))])
    ja, jc = jac(a7), jac(c7)
    rec["tangent_difference_rel"] = float(np.abs(ja - jc).max() / np.abs(ja).max())
    assert rec["tangent_difference_rel"] < 1e-5      # cubic increment: the difference is O(theta h^2), not zero in a finite difference

    # 4. zero correction reproduces A7 bitwise (accelerations and a 10 ms rollout from the P4 start)
    c0 = X.make_c7(a7, np.zeros(3), lam, op)
    same = all(np.array_equal(a7.acceleration(x, v), c0.acceleration(x, v))
               for x, v in ((gen.uniform(-1, 1, 10) * r, gen.normal(size=10) * 1e-3) for _ in range(50)))
    qa, qc = X.run(a7, beam, P4, 0.01), X.run(c0, beam, P4, 0.01)
    rec["zero_correction_bitwise"] = bool(same and np.array_equal(qa["q"], qc["q"]) and np.array_equal(qa["v"], qc["v"]))
    assert rec["zero_correction_bitwise"]

    # 5. dimensions and time indexing
    full = X.run(a7, beam, P4, F.WINDOW)
    rec["full_window"] = {"status": full["status"], "shape": list(full["q"].shape), "cpu_s": full["cpu_s"]}
    assert full["q"].shape == (5121, 10) and len(X.residual(full["q"], full["q"] * 1.001)) == 3 * 5121

    # 6. synthetic recovery: the target is a C7 rollout with known coefficients (20 ms); the calibration must recover them
    window = 0.02
    truth = np.array([2e-3, -1e-3, 5e-4])
    target = X.run(X.make_c7(a7, truth, lam, op), beam, P4, window)
    assert target["status"] == "ok"
    cal = X.calibrate(a7, P4, target["q"], window, beam, op)
    rec["synthetic_recovery"] = {"truth": truth.tolist(), "calibration": cal}
    err = np.abs(np.array(cal["theta"]) - truth) / np.abs(truth).max()
    rec["synthetic_recovery"]["max_error_over_max_truth"] = float(err.max())
    assert cal["status"] == "ok" and err.max() < 0.05, (cal["status"], err)
    assert cal["own_peak_pct_after"] and max(cal["own_peak_pct_after"]) < 1e-3 * max(cal["own_peak_pct_before"]) + 1e-6

    # 7. authority limit: a target needing coefficients beyond 0.01 fails the calibration and applies nothing
    big = X.run(X.make_c7(a7, np.array([3e-2, 3e-2, 3e-2]), lam, op), beam, P4, window)
    lim = X.calibrate(a7, P4, big["q"], window, beam, op) if big["status"] == "ok" else {"status": "target failed"}
    rec["authority_limit"] = {"status": lim["status"], "b_inf": lim.get("b_inf"), "theta": lim.get("theta")}
    assert lim["status"] == "limit" and lim["theta"] is None

    # 8. failure handling: a runaway softening correction fails the rollout, scores infinity, and fails the calibration instead of raising
    wild = X.run(X.make_c7(a7, np.array([-50.0, -50.0, -50.0]), lam, op), beam, P4, window)
    rec["failed_rollout"] = {"status": wild["status"], "score": X.score_value(wild["status"], [0.0, 0.0, 0.0])}
    assert wild["status"] != "ok" and rec["failed_rollout"]["score"] == np.inf
    zero_peak = X.calibrate(a7, P4, np.zeros_like(target["q"]), window, beam, op)
    rec["zero_peak_target"] = zero_peak["status"]
    assert str(zero_peak["status"]).startswith("failed")
    with record_path.open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in rec.items() if k != "synthetic_recovery"}, indent=1, default=float))
    print("synthetic recovery:", json.dumps({k: rec["synthetic_recovery"]["calibration"][k] for k in ("status", "theta", "condition", "b_inf")}),
          "max error / max truth", rec["synthetic_recovery"]["max_error_over_max_truth"])


if __name__ == "__main__":
    {"m0": m0, "m1": m1}[sys.argv[1]]()
