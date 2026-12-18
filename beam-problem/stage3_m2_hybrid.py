"""Post-hoc diagnostic (9 Dec 2026): static-only M2 (small budget) plus a P4 discrepancy correction on modes 1, 3, 5.

    python stage3_m2_hybrid.py [workers<=5] [--labels static]

--labels static (variant defined 9 Dec 2026 after the projected-label run failed, before scoring): the dual coordinates in the labels are
M2's own static equilibrium for the FE bending state (dual rows k_dd q_d + f_d(q_b, q_d) = 0, Newton), instead of the FE field projected on
the duals. Gate before scoring E1-E16: for every seed, the corrected model must not raise the worst-mode error on its training release P4
above M2 alone; if it does, the run stops and nothing is scored. Success criteria unchanged. Output results/stage3/m2_hybrid_static.json.

Model: all nine M2 coordinates are integrated; a degree 1-3 polynomial in (q_1,3,5, q'_1,3,5), ridge 1e-8 (the frozen one-release D
setting), is added to the three bending equations only. Labels: FE acceleration of modes 1, 3, 5 (fourth-order differences of the saved
modal velocities, every 4th output step) minus M2's bending acceleration at the projected P4 state (full field projected on the M2 basis;
dual velocities set to zero, which is exact when the damping and stiffness blocks coupling duals into the bending rows vanish; checked).
Scored on E1-E16 for seeds 1-5 against the saved Stage 3 references, beside static-only M2 alone (results/stage3/m2_static.json).
Success: E5 and E8 below 1%, the other 14 kept below 1%, no failures. Cost charged: static build, P4 purchase, correction fit, prediction runs.
Output: results/stage3/m2_hybrid.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage1 as S1
import stage3 as S3
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
DATA = HERE / "results" / "stage3" / "m2_static" / "data.npz"
BUDGET, PURCHASE = "small", "P4"
STATIC_LABELS = "--labels" in sys.argv and sys.argv[sys.argv.index("--labels") + 1] == "static"
TAG = "m2_hybrid_static" if STATIC_LABELS else "m2_hybrid"
_w = {}


def coupling(op, b):
    c, k = b.T @ op.C @ b, b.T @ op.K @ b
    return {"damping": float(np.abs(c[:3, 3:]).max() / np.abs(np.diag(c)[:3]).max()),
            "stiffness": float(np.abs(k[:3, 3:]).max() / np.abs(np.diag(k)[:3]).max())}


def dual_equilibrium(op, b, r, q, theta, qb, start):
    """M2's dual coordinates in static equilibrium with the bending coordinates qb (Newton, finite-difference Jacobian)."""
    force = R.Polynomial(r, M.DEGREES).fit(q, theta, M.RIDGE)
    k = (b.T @ op.K @ b)[3:, 3:]
    out, worst = [], 0.0
    for x, d in zip(qb, start):
        d = d.copy()
        for _ in range(30):
            g = k @ d + force(np.r_[x, d])[3:]
            h = 1e-6 * r[3:]
            jac = np.column_stack([(k @ (d + h[j] * e) + force(np.r_[x, d + h[j] * e])[3:] - g) / h[j]
                                   for j, e in enumerate(np.eye(len(d)))])
            step = np.linalg.solve(jac, -g)
            d += step
            if np.all(np.abs(step) < 1e-10 * r[3:]):
                break
        worst = max(worst, float(np.abs(k @ d + force(np.r_[x, d])[3:]).max() / np.abs(k @ d).max()))
        out.append(d)
    return np.array(out), worst


def hybrid(op, b, r, q, theta):
    base, fit_base = M.model(op, b, r, q, theta)
    p = S1.purchased(PURCHASE, op.beam)
    cpu = time.process_time()
    qb, vb, a, u = R.samples([p], 0.0)
    q9 = u @ (op.M @ b)
    projected_duals = q9[:, 3:].copy()
    if STATIC_LABELS:
        q9[:, 3:], residual = dual_equilibrium(op, b, r, q, theta, q9[:, :3], q9[:, 3:])
    v9 = np.hstack([vb, np.zeros((len(vb), b.shape[1] - 3))])
    m2 = np.array([base.acceleration(x, v)[:3] for x, v in zip(q9, v9)])
    x = np.hstack([q9[:, :3], vb])
    correction = R.fit_discrepancy(x, a - m2, S1.FIRST_RIDGE)
    fit_cpu = time.process_time() - cpu

    def acceleration(x9, v9_):
        out = base.acceleration(x9, v9_)
        out[:3] += correction(np.concatenate([x9[:3], v9_[:3]]))
        return out
    model = R.Reduced("M2+D", b, op.M, acceleration, base.field)
    check = {"projected_bending_vs_saved_q": float(np.abs(q9[:, :3] - qb).max() / np.abs(qb).max()),
             "label_rms_over_fe_rms": (np.sqrt(np.mean((a - m2)**2, axis=0)) / np.sqrt(np.mean(a**2, axis=0))).tolist(),
             "samples": len(x)}
    if STATIC_LABELS:
        check["equilibrium_residual_rel"] = residual
        check["static_vs_projected_duals_rms_rel"] = (np.sqrt(np.mean((q9[:, 3:] - projected_duals)**2, axis=0))
                                                      / np.sqrt(np.mean(projected_duals**2, axis=0))).tolist()
    return model, fit_base + fit_cpu, p["cpu_s"], check


def gate(op, b, r, d):
    """Training-release check: worst-mode P4 error of corrected vs M2 alone, per seed."""
    p = S1.purchased(PURCHASE, op.beam)
    q0, v0 = p["u"][0] @ (op.M @ b), np.r_[p["qdot"][0], np.zeros(b.shape[1] - 3)]
    out = {}
    for s in M.SEEDS:
        base, _ = M.model(op, b, r, d[f"q_{BUDGET}_{s}"], d[f"theta_{BUDGET}_{s}"])
        hyb = hybrid(op, b, r, d[f"q_{BUDGET}_{s}"], d[f"theta_{BUDGET}_{s}"])[0]
        e = {}
        for name, m in (("m2", base), ("corrected", hyb)):
            o = m.simulate(q0, v0, op.beam.lam, F.WINDOW)
            e[name] = None if o["status"] != "ok" else R.own_peak_error_pct(o["q"][:, :3], p["q"][:len(o["q"])]).tolist()
        e["pass"] = e["corrected"] is not None and max(e["corrected"]) <= max(e["m2"])
        out[s] = e
    return out


def init():
    op = M.Operators(F.FlatBeam())
    d = np.load(DATA)
    _w.update(op=op, models={s: hybrid(op, d["basis"], d["ranges"], d[f"q_{BUDGET}_{s}"], d[f"theta_{BUDGET}_{s}"]) for s in M.SEEDS})


def job(item):
    seed, name = item
    op, (m, fit_cpu, _, _) = _w["op"], _w["models"][seed]
    ref = np.load(S3.OUT / "reference" / f"{name}_k3.npz")["q"][:, M.S0.COLS]
    u0, v0 = op.beam.case_state(S3.case(name))
    q0, qd0 = m.initial(u0[op.free], v0[op.free])
    cpu = time.process_time()
    out = m.simulate(q0, qd0, op.beam.lam, F.WINDOW)
    run_cpu = time.process_time() - cpu
    err = R.own_peak_error_pct(out["q"][:, :3], ref).tolist() if out["status"] == "ok" else None
    return {"seed": seed, "case": name, "status": out["status"], "errors": err, "run_cpu_s": run_cpu, "fit_cpu_s": fit_cpu}


def main():
    workers = min(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 5, 5)
    begun = time.time()
    op = M.Operators(F.FlatBeam())
    d = np.load(DATA)
    cpl = coupling(op, d["basis"])
    _, _, p4_cpu, check = hybrid(op, d["basis"], d["ranges"], d[f"q_{BUDGET}_1"], d[f"theta_{BUDGET}_1"])
    print("coupling", cpl, "check", check, flush=True)
    assert cpl["damping"] < 1e-8 and cpl["stiffness"] < 1e-8, cpl
    p4_gate = gate(op, d["basis"], d["ranges"], d) if STATIC_LABELS else None
    if p4_gate is not None:
        print("P4 gate", json.dumps(p4_gate), flush=True)
        if not all(g["pass"] for g in p4_gate.values()):
            (HERE / "results" / "stage3" / f"{TAG}.json").write_text(json.dumps({"label_check": check, "p4_gate": p4_gate,
                                                                               "stopped": "P4 gate failed; E1-E16 not scored"}, indent=1))
            print("P4 gate failed: E1-E16 not scored")
            return
    names = tuple(S3.EVALUATION)
    items = [(s, n) for s in M.SEEDS for n in names]
    rows = []
    with Pool(workers, initializer=init) as pool:
        for i, row in enumerate(pool.imap_unordered(job, items), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"[{i}/{len(items)}] {time.time() - begun:.0f} s", flush=True)
    alone = json.loads((HERE / "results" / "stage3" / "m2_static.json").read_text(encoding="utf-8"))
    m2_rows = [r for r in alone["rows"] if r["budget"] == BUDGET]
    table = {}
    for n in names:
        h = [r for r in rows if r["case"] == n]
        a = [r for r in m2_rows if r["case"] == n]
        ok = [r["errors"] for r in h if r["errors"] is not None]
        table[n] = {"hybrid_median": np.median(ok, axis=0).tolist() if len(ok) == len(h) else None,
                    "hybrid_worst_by_seed": {r["seed"]: (None if r["errors"] is None else max(r["errors"])) for r in h},
                    "m2_median": np.median([r["errors"] for r in a], axis=0).tolist(),
                    "hybrid_below_1pct_seeds": sum(max(e) < M.TOL for e in ok), "failures": [r["seed"] for r in h if r["errors"] is None],
                    "run_cpu_s_median": float(np.median([r["run_cpu_s"] for r in h]))}
    build = alone["construction"][BUDGET]["cpu_s_median"]
    fit = float(np.median([r["fit_cpu_s"] for r in rows]))
    runs = sum(v["run_cpu_s_median"] for v in table.values())
    by_seed = {s: sum(max(r["errors"]) < M.TOL for r in rows if r["seed"] == s and r["errors"] is not None) for s in M.SEEDS}
    record = {"labels": "M2 static dual equilibrium" if STATIC_LABELS else "projected FE duals", "p4_gate": p4_gate,
              "coupling": cpl, "label_check": check, "table": table, "rows": rows,
              "cost_h": {"m2_build_incl_static": build / 3600, "p4": p4_cpu / 3600, "fit_incl_m2_fit": fit / 3600, "prediction_runs": runs / 3600,
                         "total": (build + p4_cpu + fit + runs) / 3600},
              "below_1pct_by_seed": by_seed,
              "success": all(by_seed[s] == len(names) for s in M.SEEDS) and not any(v["failures"] for v in table.values())}
    (HERE / "results" / "stage3" / f"{TAG}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for n, v in table.items():
        print(n, "hybrid", None if v["hybrid_median"] is None else [round(x, 3) for x in v["hybrid_median"]],
              "M2", [round(x, 3) for x in v["m2_median"]], "seeds<1%", v["hybrid_below_1pct_seeds"], "fail", v["failures"])
    print(json.dumps({k: record[k] for k in ("cost_h", "below_1pct_by_seed", "success")}, indent=1))
    print(f"done in {time.time() - begun:.0f} s")


if __name__ == "__main__":
    main()
