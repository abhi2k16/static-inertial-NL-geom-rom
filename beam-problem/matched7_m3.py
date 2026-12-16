"""Matched seven-dual study, stage M3: the D71-D74 regime and transfer check (protocol_matched7_draft.md, Draft 2, section 4).

    python matched7_m3.py        (requires the development lock and its M3 addendum; the eight references must exist)

Seed-1 predictions of A7 and C7 (coefficients from m2_record.json) on D71-D74, scored against the k = 3 and k = 4 references with the section 7
definitions (own-peak error, energy-scaled error for weak modes, S = max normalized error, pass if S < 1, failures score infinity).
Checks: execution and finite references; pass labels unchanged between the two reference steps for both arms. Reported: headroom (A7 S < 0.5 on
all four), the transfer gate (stop if C7 fails where A7 passes, or C7 is worse than A7 on three or more of four) on the finer grid k = 4, with
k = 3 as a sensitivity, the extrapolation record, and the FE step-refinement size. No G start is touched.
Output: results/matched7/m3_record.json.
"""
import json
import platform

import numpy as np
import scipy

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import check_matched7_cases as CC
import freeze_matched7_dev as L
import freeze_matched7_m3 as L3
import matched7_model as X
import stage1 as S1
import stage3_m2 as M

OUT, REF = X.OUT, X.OUT / "reference"
COLS = M.S0.COLS


def metrics(q_rom, q_fe, lam, level):
    peak = np.abs(q_fe).max(axis=0)
    rms = np.sqrt(np.mean((q_rom - q_fe)**2, axis=0))
    own = 100 * rms / peak
    scaled = 100 * np.sqrt(lam) * rms / np.sqrt(2 * level * F.E0)
    weak = np.sqrt(lam) * peak < 1e-3 * np.max(np.sqrt(lam) * peak)
    s = np.where(weak, scaled / 0.1, own / 1.0)
    return {"own_peak_pct": own.tolist(), "energy_scaled_pct": scaled.tolist(), "weak": weak.tolist(), "s": s.tolist(), "S": float(s.max()),
            "pass": bool(s.max() < 1.0)}


def main():
    L.require()
    L3.require()
    path = OUT / "m3_record.json"
    assert not path.exists(), f"{path} exists"
    data = json.loads((L.HERE / "matched7_cases.json").read_text())["development"]
    m2 = json.loads((OUT / "m2_record.json").read_text())
    assert m2["gate_passed"], "the P4 gate did not pass"
    theta = np.array(m2["seeds"]["1"]["theta"])
    beam = F.FlatBeam()
    op = M.Operators(beam)
    lam = beam.lam
    a7 = X.load_a7(1, op)
    models = {"A7": a7, "C7": X.make_c7(a7, theta, lam, op)}
    r = a7.parts["ranges"]
    p4peak = np.abs(np.load(S1.OUT / "purchase" / "P4.npz")["q"][:, COLS]).max(axis=0)
    rec = {"lock": L.lock_summary(), "m3_addendum": L3.summary(), "environment": {"python": platform.python_version(), "numpy": np.__version__,
           "scipy": scipy.__version__}, "theta_seed1": theta.tolist(), "cases": {}}
    execution_ok = True
    for name, row in data.items():
        level = row[2] + (row[5] if len(row) == 6 else 0.0)
        refs = {k: np.load(REF / f"{name}_k{k}.npz") for k in (3, 4)}
        qfe = {k: refs[k]["q"][:, COLS] for k in refs}
        finite = all(np.all(np.isfinite(v)) for v in qfe.values())
        execution_ok &= finite
        out = {arm: X.run(m, beam, CC.case(row), F.WINDOW) for arm, m in models.items()}
        entry = {"level": level, "finite_references": bool(finite), "reference_cpu_s": {str(k): float(refs[k]["cpu_s"]) for k in refs},
                 "runs": {arm: {"status": o["status"], "cpu_s": o["cpu_s"]} for arm, o in out.items()}, "scores": {}, "extrapolation": {}}
        for arm, o in out.items():
            execution_ok &= o["status"] == "ok"
            if o["status"] == "ok":
                peak = np.abs(o["q"][:, :3]).max(axis=0)
                entry["extrapolation"][arm] = {"peak_over_range": (peak / r[:3]).tolist(), "peak_over_p4_peak": (peak / p4peak).tolist()}
            for k in (3, 4):
                entry["scores"].setdefault(str(k), {})[arm] = (metrics(o["q"][:, :3], qfe[k], lam, level) if o["status"] == "ok"
                                                              else {"S": float("inf"), "pass": False})
        ref_diff = metrics(qfe[3], qfe[4], lam, level)       # coarse reference scored as a prediction of the finer one
        entry["fe_step_refinement"] = {"s": ref_diff["s"], "S": ref_diff["S"], "own_peak_pct": ref_diff["own_peak_pct"],
                                       "below_one_tenth_of_tolerance": bool(ref_diff["S"] < 0.1)}
        rec["cases"][name] = entry
        print(name, {k: {a: round(v["S"], 4) for a, v in d.items()} for k, d in entry["scores"].items()},
              "pass", {k: {a: v["pass"] for a, v in d.items()} for k, d in entry["scores"].items()}, flush=True)
    names = list(rec["cases"])
    label = lambda k, arm: [rec["cases"][n]["scores"][str(k)][arm]["pass"] for n in names]
    S = lambda k, arm: [rec["cases"][n]["scores"][str(k)][arm]["S"] for n in names]
    stable = {arm: label(3, arm) == label(4, arm) for arm in ("A7", "C7")}
    gate = {}
    for k in (4, 3):
        lost = [n for n, a, c in zip(names, label(k, "A7"), label(k, "C7")) if a and not c]
        worse = [n for n, a, c in zip(names, S(k, "A7"), S(k, "C7")) if c > a]
        gate[str(k)] = {"C7_fails_where_A7_passes": lost, "C7_worse_than_A7": worse, "stop": bool(lost or len(worse) >= 3)}
    rec["checks"] = {"execution_and_finite_references_ok": bool(execution_ok), "pass_labels_unchanged_under_step_refinement": stable,
                     "A7_misses": {str(k): [n for n, p in zip(names, label(k, "A7")) if not p] for k in (3, 4)},
                     "C7_misses": {str(k): [n for n, p in zip(names, label(k, "C7")) if not p] for k in (3, 4)},
                     "headroom_A7_S_below_half_on_all_four": {str(k): bool(all(s < 0.5 for s in S(k, "A7"))) for k in (3, 4)}}
    rec["transfer_gate"] = {"primary_grid": 4, "by_grid": gate, "decision_changes_with_grid": gate["3"]["stop"] != gate["4"]["stop"],
                            "stop_before_G": gate["4"]["stop"]}
    with path.open("x", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=float)
    print(json.dumps({k: rec[k] for k in ("checks", "transfer_gate")}, indent=1, default=float))


if __name__ == "__main__":
    main()
