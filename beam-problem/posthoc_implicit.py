"""Post-hoc, exploratory (13 Dec 2026): prediction cost of both prospective arms on F1-F16 with an implicit integrator.

    python posthoc_implicit.py

Models are those of the prospective comparison (Arm A: seven-dual M2, seed 1; Arm B: S0+I plus the P4 correction), rebuilt and not changed.
Integrator: average-acceleration Newmark (no numerical damping) at fixed step h, chord Newton with the constant matrix
I + h/2 C + h^2/4 K of the linear part. h = 2^-k of the 15.625 us output step. DOP853 (as frozen) is rerun in the same session, so all
times are from one machine, one process, run serially. Scoring is that of protocol_prospective.md. The sealed predictions and score.json are
read but not modified. Offline costs are taken from score.json; the break-even number is recomputed with each integrator's cost per
prediction. Output: results/posthoc/implicit.json.
"""
import json
import time
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import prospective as P
import prospective_score as PS
import rom as R
import stage0 as S0
import stage1 as S1
import stage3_m2 as M
import stage3_m2_duals as D

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "prospective"
LEVELS = (0, 1, 2, 3)          # h = 15.625, 7.8125, 3.90625, 1.953125 us
TOL, MAX_ITER = 1e-10, 30


def newmark(model, q0, v0, linear_k, linear_c, level):
    h = R.OUTPUT_STEP / 2**level
    steps, stride = round(F.WINDOW / h), 2**level
    r = len(q0)
    inverse = np.linalg.inv(np.eye(r) + 0.5 * h * linear_c + 0.25 * h**2 * linear_k)
    limit = TOL * np.linalg.norm(q0)
    q, v = q0.copy(), v0.copy()
    a = model.acceleration(q, v)
    out = np.empty((steps // stride + 1, r))
    out[0], evaluations = q, 1
    for n in range(1, steps + 1):
        qp, vp = q + h * v + 0.25 * h**2 * a, v + 0.5 * h * a
        new = a
        for _ in range(MAX_ITER):
            q1, v1 = qp + 0.25 * h**2 * new, vp + 0.5 * h * new
            step = inverse @ (new - model.acceleration(q1, v1))
            evaluations += 1
            new = new - step
            if 0.25 * h**2 * np.linalg.norm(step) <= limit:
                break
        else:
            raise RuntimeError("Newton did not converge")
        a = new
        q, v = qp + 0.25 * h**2 * a, vp + 0.5 * h * a
        if n % stride == 0:
            out[n // stride] = q
    return out, evaluations


def arm_a():
    op = M.Operators(F.FlatBeam())
    basis = np.load(ROOT / "predictions" / "A_basis.npz")
    b, r = basis["b"], basis["r"]
    model = D.fit(op, b, r, 1)[0]
    return op.beam, model, b.T @ op.K @ b, b.T @ op.C @ b


def arm_b():
    beam = F.FlatBeam()
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    base = rom.model(True)
    x, y = R.discrepancy_samples([S1.purchased("P4", beam)], base.acceleration)
    model = R.corrected_model(base, R.fit_discrepancy(x, y, S1.FIRST_RIDGE), "S0+I+D")
    return beam, model, np.diag(beam.lam), rom.c


def main():
    score = json.loads((ROOT / "score.json").read_text(encoding="utf-8"))["decision"]
    record = {"frozen_cost_split_s": score["cost_split_s"], "arms": {}}
    for arm, build in (("A", arm_a), ("B", arm_b)):
        beam, model, k, c = build()
        sealed = np.load(ROOT / "predictions" / f"{arm}.npz")
        key = "seed1_" if arm == "A" else "cut3.0_"
        rows = {}
        for name in P.FRESH:
            u0, v0 = beam.case_state(P.case(name))
            q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
            ref = np.load(ROOT / "reference" / f"{name}_k3.npz")["q"][:, S0.COLS]
            level = P.total_level(name) * F.E0
            cpu = time.process_time()
            explicit = model.simulate(q0, qd0, beam.lam, F.WINDOW)
            cpu = time.process_time() - cpu
            assert explicit["status"] == "ok"
            runs = {"DOP853": (explicit["q"][:, :3], cpu, explicit["evaluations"])}
            for lv in LEVELS:
                cpu = time.process_time()
                q, evaluations = newmark(model, q0, qd0, k, c, lv)
                runs[f"Newmark {R.OUTPUT_STEP / 2**lv * 1e6:g} us"] = (q[:, :3], time.process_time() - cpu, evaluations)
            rows[name] = {}
            for tag, (q, cpu, evaluations) in runs.items():
                res = PS.classify(q, ref, beam.lam, level)
                rows[name][tag] = {"cpu_s": cpu, "evaluations": evaluations, "pass": res["pass"], "worst_own_peak_pct": max(res["own_peak_pct"]),
                                   "vs_sealed_pct": float(R.own_peak_error_pct(q, sealed[key + name]).max())}
            print(arm, name, {t: (round(v["cpu_s"], 1), round(v["worst_own_peak_pct"], 3)) for t, v in rows[name].items()}, flush=True)
        summary = {tag: {"cpu_s_per_prediction": float(np.mean([rows[n][tag]["cpu_s"] for n in rows])),
                         "passes": sum(rows[n][tag]["pass"] for n in rows),
                         "worst_own_peak_pct": max(rows[n][tag]["worst_own_peak_pct"] for n in rows),
                         "max_vs_sealed_pct": max(rows[n][tag]["vs_sealed_pct"] for n in rows)} for tag in rows["F1"]}
        record["arms"][arm] = {"summary": summary, "releases": rows}
    offline = {arm: score["cost_split_s"][arm]["offline"] for arm in "AB"}
    record["break_even"] = {}
    for tag in record["arms"]["A"]["summary"]:
        a, b = (record["arms"][x]["summary"][tag]["cpu_s_per_prediction"] for x in "AB")
        record["break_even"][tag] = (offline["B"] - offline["A"]) / (a - b) if a > b else None
    out = HERE / "results" / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    (out / "implicit.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for arm in "AB":
        for tag, v in record["arms"][arm]["summary"].items():
            print(arm, tag, {k: round(x, 4) for k, x in v.items()})
    print("break-even predictions", record["break_even"])


if __name__ == "__main__":
    main()
