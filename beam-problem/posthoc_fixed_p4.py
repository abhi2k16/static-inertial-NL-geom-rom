"""Post hoc, exploratory (16 Dec 2026): measured replay of a fixed purchase of P4 for Arm B on F1-F16.

    python posthoc_fixed_p4.py

Arm B of the prospective comparison (frozen) screened 12 candidates and guarded 16 targets with S0+I rollouts, bought P4 and used its
correction on all 16 releases. Here the same S0+I base model, the same P4 purchase (saved release, charged at its recorded CPU time), the
same ridge and the same corrected-model runs are repeated, serially on one process, under three accountings:
  B       as frozen: 16 guard + 12 candidate rollouts, purchase, fit, 16 corrected runs;
  V2      fixed P4 with the coverage guard: 16 guard rollouts, purchase, fit, 16 corrected runs (no candidate screening);
  V1      fixed P4 used unconditionally: purchase, fit, 16 corrected runs (no rollouts, no guard).
Selection by hindsight: P4 is the first pool candidate with mode-5 energy and was found good on E1-E16. No frozen file or result is changed;
the references are opened only after predictions exist (the prospective manifest is already written). Output: results/posthoc/fixed_p4.json.
"""
import json
import time
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import prospective as P
import prospective_arms as PA
import rom as R
import stage1 as S1
import stage2_first_batch as B
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "posthoc" / "fixed_p4.json"
NAMES, POOL, CUTOFF = PA.NAMES, PA.POOL_NAMES, 3.0


def main():
    assert not OUT.exists(), f"{OUT} exists"
    beam = F.FlatBeam()
    t = time.process_time()
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    base_cpu = time.process_time() - t
    base = rom.model(True)
    rollouts = {n: PA.run(base, beam, P.case(n)) for n in NAMES}
    guard_cpu = sum(o["cpu_s"] for o in rollouts.values())
    assert all(o["status"] == "ok" for o in rollouts.values())
    cand_cpu = 0.0
    for k in POOL:
        shares, signs, level = S1.PURCHASES[k]
        cand_cpu += PA.run(base, beam, {"shares": shares, "signs": (*signs, 1), "level": level})["cpu_s"]
    print(f"base {base_cpu:.2f} s, guard rollouts {guard_cpu:.1f} s, candidate rollouts {cand_cpu:.1f} s", flush=True)

    purchase_cpu = float(np.load(S1.OUT / "purchase" / "P4.npz")["cpu_s"])
    t = time.process_time()
    x, y = R.discrepancy_samples([S1.purchased("P4", beam)], base.acceleration)
    model = R.corrected_model(base, R.fit_discrepancy(x, y, S1.FIRST_RIDGE), "S0+I+D")
    fit_cpu = time.process_time() - t
    corrected = {n: PA.run(model, beam, P.case(n)) for n in NAMES}
    corr_cpu = sum(o["cpu_s"] for o in corrected.values())
    print(f"fit {fit_cpu:.2f} s, corrected runs {corr_cpu:.1f} s", flush=True)

    record = json.loads((PA.PRED / "B_record.json").read_text())["cutoffs"][str(CUTOFF)]
    saved = np.load(PA.PRED / "B.npz")
    reach = {n: max(B.assess(B.states(rollouts[n]), x, CUTOFF)["reach"]) for n in NAMES}
    reach_diff = max(abs(reach[n] - record["steps"][-1]["reach"][n]) for n in NAMES)
    pred_diff = {n: float(np.abs(corrected[n]["q"][:, :3] - saved[f"cut{CUTOFF}_{n}"]).max()) for n in NAMES}
    ref = {n: np.load(P.OUT / "reference" / f"{n}_k3.npz")["q"][:, M.S0.COLS] for n in NAMES}
    err = {n: [float(v) for v in R.own_peak_error_pct(corrected[n]["q"][:, :3], ref[n])] for n in NAMES}
    frozen = json.loads((P.OUT / "score.json").read_text())["releases"]
    err_diff = max(abs(max(err[n]) - max(frozen[n]["B"]["k3"]["own_peak_pct"])) for n in NAMES)
    guard_ok = {n: reach[n] <= CUTOFF for n in NAMES}
    meets = {n: bool(max(err[n]) < 1.0) for n in NAMES}
    print(f"max reach difference vs frozen {reach_diff:.2e}; max prediction difference {max(pred_diff.values()):.2e}; "
          f"max error difference {err_diff:.2e}; guard accepts {sum(guard_ok.values())}/16; within 1%: {sum(meets.values())}/16", flush=True)

    common = base_cpu + purchase_cpu + fit_cpu + corr_cpu
    totals = {"B": common + guard_cpu + cand_cpu, "V2": common + guard_cpu, "V1": common}
    a_total = json.loads((PA.PRED / "A_record.json").read_text())["cost_s"]["total_charged"]
    b_recorded = record["cost_s"]["total_charged"]
    out = {"description": __doc__, "cutoff": CUTOFF, "components_cpu_s": {"base": base_cpu, "guard_rollouts_16": guard_cpu,
           "candidate_rollouts_12": cand_cpu, "purchase_P4_recorded": purchase_cpu, "fit": fit_cpu, "corrected_runs_16": corr_cpu},
           "totals_cpu_s": totals, "recorded_B_total_cpu_s": b_recorded, "recorded_A_total_cpu_s": a_total,
           "B_replay_over_recorded": totals["B"] / b_recorded,
           "A_over_variant_recorded_units": {k: a_total / (v * b_recorded / totals["B"]) for k, v in totals.items()},
           "A_over_variant_unscaled": {k: a_total / v for k, v in totals.items()},
           "variant_over_B": {k: v / totals["B"] for k, v in totals.items()},
           "checks": {"max_reach_difference_vs_frozen": reach_diff, "max_prediction_difference_vs_frozen": max(pred_diff.values()),
                      "max_error_difference_vs_frozen_pct": err_diff, "guard_accepts": sum(guard_ok.values()), "within_1pct": sum(meets.values())},
           "worst_error_pct": {n: max(err[n]) for n in NAMES}, "reach": reach}
    with OUT.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("components_cpu_s", "totals_cpu_s", "B_replay_over_recorded", "A_over_variant_recorded_units",
                                          "A_over_variant_unscaled", "variant_over_B")}, indent=1))


if __name__ == "__main__":
    main()
