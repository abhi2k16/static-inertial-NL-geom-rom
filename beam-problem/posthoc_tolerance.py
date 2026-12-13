"""Post-hoc, exploratory (13 Dec 2026): Arm B with DOP853 at looser tolerances, so that the two arms in posthoc_implicit.py are
compared at matched accuracy. Models, releases and scoring as in posthoc_implicit.py. Output: results/posthoc/tolerance.json.

    python posthoc_tolerance.py
"""
import json
import time

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import posthoc_implicit as I
import prospective as P
import prospective_score as PS
import rom as R
import stage0 as S0

RTOLS = (1e-5, 1e-6, 1e-7, 1e-8)


def main():
    beam, model, _, _ = I.arm_b()
    sealed = np.load(I.ROOT / "predictions" / "B.npz")
    record = {}
    for rtol in RTOLS:
        R.RTOL = rtol
        rows = []
        for name in P.FRESH:
            u0, v0 = beam.case_state(P.case(name))
            q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
            ref = np.load(I.ROOT / "reference" / f"{name}_k3.npz")["q"][:, S0.COLS]
            cpu = time.process_time()
            out = model.simulate(q0, qd0, beam.lam, F.WINDOW)
            cpu = time.process_time() - cpu
            assert out["status"] == "ok", out["status"]
            res = PS.classify(out["q"][:, :3], ref, beam.lam, P.total_level(name) * F.E0)
            rows.append((cpu, res["pass"], max(res["own_peak_pct"]),
                         float(R.own_peak_error_pct(out["q"][:, :3], sealed["cut3.0_" + name]).max())))
        cpu, passed, worst, diff = map(np.array, zip(*rows))
        record[f"{rtol:g}"] = {"cpu_s_per_prediction": float(cpu.mean()), "passes": int(passed.sum()),
                               "worst_own_peak_pct": float(worst.max()), "max_vs_sealed_pct": float(diff.max())}
        print(f"{rtol:g}", record[f"{rtol:g}"], flush=True)
    (I.HERE / "results" / "posthoc" / "tolerance.json").write_text(json.dumps(record, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
