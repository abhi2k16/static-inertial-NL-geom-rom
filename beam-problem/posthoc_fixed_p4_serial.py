"""Post hoc, exploratory (16 Dec 2026): serial re-timing of the P4 purchase and of Arm A's predictions, to put A, B and the fixed-P4
variants of posthoc_fixed_p4.py on one footing.

    python posthoc_fixed_p4_serial.py      (after posthoc_fixed_p4.py)

The frozen run measured CPU seconds with up to five worker processes at a time (Arm A's predictions) or two (the purchases), so recorded
times are inflated by shared hardware. Here one process runs alone: the 80 ms release of P4 (same call as stage1.buy_one, not saved), and
the 16 seed-1 predictions of Arm A (same basis and fit). Arm A's offline work (29.8 CPU-s, one process) is taken from its record.
Output: results/posthoc/fixed_p4_serial.json. No frozen file or result is changed.
"""
import json
import time
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import prospective as P
import prospective_arms as PA
import stage1 as S1
import stage3_m2 as M
import stage3_m2_duals as D

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "posthoc" / "fixed_p4_serial.json"
SRC = HERE / "results" / "posthoc" / "fixed_p4.json"


def main():
    assert not OUT.exists(), f"{OUT} exists"
    # purchase P4, serial (stage1.buy_one)
    shares, signs, level = S1.PURCHASES["P4"]
    beam = F.FlatBeam()
    u0, v0 = beam.case_state({"shares": shares, "signs": (signs[0], signs[1], 1), "level": level})
    cpu = time.process_time()
    t, u, v, _ = beam.release(u0, v0, F.WINDOW, F.OUTPUT_STEP / 8)
    purchase = time.process_time() - cpu
    q = (u[::8] @ (beam.M @ beam.shapes))
    saved = np.load(S1.OUT / "purchase" / "P4.npz")["q"]
    purchase_diff = float(np.abs(q - saved).max() / np.abs(saved).max())
    print(f"P4 purchase serial {purchase:.1f} s (recorded {float(np.load(S1.OUT / 'purchase' / 'P4.npz')['cpu_s']):.1f}); relative difference {purchase_diff:.1e}", flush=True)
    # Arm A seed 1, serial
    op = M.Operators(F.FlatBeam())
    d = np.load(PA.PRED / "A_basis.npz")
    model = D.fit(op, d["b"], d["r"], 1)[0]
    saved_a = np.load(PA.PRED / "A.npz")
    sims, diff = {}, 0.0
    for n in PA.NAMES:
        out = PA.run(model, op.beam, P.case(n))
        assert out["status"] == "ok"
        sims[n] = out["cpu_s"]
        diff = max(diff, float(np.abs(out["q"][:, :3] - saved_a[f"seed1_{n}"]).max()))
    a_offline = json.loads((PA.PRED / "A_record.json").read_text())["cost_s"]["offline"]
    a_total = a_offline + sum(sims.values())
    print(f"Arm A: 16 predictions {sum(sims.values()):.1f} s serial (recorded {json.loads((PA.PRED / 'A_record.json').read_text())['cost_s']['per_prediction_total_seed1']:.1f}); "
          f"max difference vs frozen {diff:.1e}", flush=True)

    c = json.loads(SRC.read_text())["components_cpu_s"]
    common = c["base"] + purchase + c["fit"] + c["corrected_runs_16"]
    totals = {"B": common + c["guard_rollouts_16"] + c["candidate_rollouts_12"], "V2": common + c["guard_rollouts_16"], "V1": common}
    res = {"description": __doc__, "purchase_P4_serial_cpu_s": purchase, "purchase_relative_difference_vs_saved": purchase_diff,
           "A_predictions_serial_cpu_s": sum(sims.values()), "A_offline_recorded_cpu_s": a_offline, "A_total_serial_cpu_s": a_total,
           "A_max_prediction_difference_vs_frozen": diff, "totals_serial_cpu_s": totals,
           "A_over_variant": {k: a_total / v for k, v in totals.items()}, "variant_over_B": {k: v / totals["B"] for k, v in totals.items()},
           "per_prediction_A_serial": sims}
    with OUT.open("x", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("A_total_serial_cpu_s", "totals_serial_cpu_s", "A_over_variant", "variant_over_B")}, indent=1))


if __name__ == "__main__":
    main()
