"""Check the numbers printed in manuscript.tex against the saved results (no computation beyond arithmetic on result files).

    python check_numbers.py          (from beam-problem/paper)

Each check gives: the label, the value from the results, the text as printed, and the number of decimals shown. A check passes when the
value rounded to those decimals equals the printed number AND the printed text occurs in manuscript.tex. Numbers that exist only in the
run sheet (docs/run_sheet.md) are checked against its text and listed separately. Exit code 1 if any check fails.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
RUNSHEET = HERE.parents[1] / "docs" / "run_sheet.md"
TEX = (HERE / "manuscript.tex").read_text(encoding="utf-8")
TEX_FLAT = re.sub(r"\s+", " ", TEX)


def J(path):
    return json.loads(Path(path).read_text())


ev = J(RES / "stage3" / "evaluation.json")
sc = J(RES / "prospective" / "score.json")
dec = sc["decision"]
m2 = J(RES / "stage3" / "m2.json")
m2s = J(RES / "stage3" / "m2_static.json")
duals = J(RES / "stage3" / "m2_duals.json")
m7 = J(RES / "stage3" / "m2_mode7.json")
sweep = J(RES / "diagnosis" / "mode7_sweep.json")
ef = {c: {(r["span"], r["force"]): r for r in J(RES / "diagnosis" / f"exact_force_{c}.json")["rows"]} for c in ("E5", "E8")}
rob = J(RES / "diagnosis" / "robustness_duals.json")
e58 = J(RES / "diagnosis" / "e5_e8.json")
hs = J(RES / "stage3" / "m2_hybrid_static.json")
h1_eigs = [float(x) for x in re.findall(r'"min_mass_eigenvalue": ([0-9.e+-]+)', (RES / "stage1" / "h1.json").read_text())]
hy = J(RES / "stage3" / "m2_hybrid.json")
sev = J(RES / "diagnosis" / "seventh_dual.json")
fp = J(RES / "posthoc" / "fixed_p4.json")              # measured replay of a fixed P4 purchase (post hoc)
fs = J(RES / "posthoc" / "fixed_p4_serial.json")       # serial re-timing of the purchase and of Arm A
PANEL = HERE.parents[1] / "panel-problem" / "results" / "panel"       # transfer of the static rule (Arm A of protocol_panel.md)
pa = J(PANEL / "fresh" / "score.json")["arms"]["A"]
pa_err = sorted(r["error_pct"] for r in pa["releases"].values())
pa_val = J(PANEL / "models" / "armA_model.json")
recA = J(RES / "prospective" / "predictions" / "A_record.json")
recB = J(RES / "prospective" / "predictions" / "B_record.json")
rep = J(RES / "stage2_replay" / "replay.json")["replays"]
h1 = J(RES / "stage1" / "h1.json")
stc = J(RES / "stage1" / "static_check.json")

rule = ev["rule"]["3.0"]
bsteps = recB["cutoffs"]["3.0"]["steps"]
b_pre = bsteps[0]["cost_h"] * 3600
b_purchase = J(RES / "stage2_replay" / "replay.json")["purchase_cpu_s"]["P4"]
b_off = recB["cutoffs"]["3.0"]["cost_s"]["offline"]
r30 = rep["3.0"]["rule_steps"]
h1_red = max(h1["rows"][r]["S0"]["mean_abs_frequency_pct"] - h1["rows"][r]["S0+I"]["mean_abs_frequency_pct"] for r in h1["h1_releases"])
stc_worst = [c["worst_own_pct_T1_T6"] for c in stc]
d = ev["decision"]["checks"]
fresh = sc["releases"]
med = lambda xs: sorted(xs)[len(xs) // 2] if len(xs) % 2 else 0.5 * (sorted(xs)[len(xs) // 2 - 1] + sorted(xs)[len(xs) // 2])
freq = e58["modal_frequencies_hz"]
rob_angle = max(rob[k]["angle_7th_deg"][0] for k in ("polished", "steps5", "steps20"))
crossed = {k: len(v["crossed_below_tol"]) for k, v in rule["steps"][0]["candidates"].items()}
full_cov = sorted(k for k, v in rule["steps"][0]["candidates"].items() if v["predicted_gain"] == 16)

imp = J(RES / "posthoc" / "implicit.json")["arms"]
tol = J(RES / "posthoc" / "tolerance.json")
hyl = J(RES / "posthoc" / "hybrid.json")
cov = J(RES / "posthoc" / "coverage.json")
rows = [v for s in hyl["seeds"].values() for v in s.values()]
nm = "Newmark 3.90625 us"
without5 = cov["replays"]["F | without the mode-5 candidates | cutoff 3.0"]
terms = lambda n, low: sum(math.comb(n + d - 1, d) for d in range(low, 4))

# (label, value, printed text, decimals); decimals None = exact (int/str)
C = [
    # Benchmark
    ("mode 1 frequency (Hz)", freq[0], "79.0", 1),
    ("mode 3 frequency (Hz)", freq[2], "426.7", 1),
    ("mode 5 frequency (Hz)", freq[4], "1053.8", 1),
    ("mode 7 frequency (Hz)", freq[6], "1960", 0),
    ("resolution check, largest change E1-E16 (%)", max(max(v) for v in ev["resolution_delta_pct"].values()), "0.015", 3),
    # Stage 3
    ("S0 / S0+I initial conditions within tol at every budget", sorted({c["below_tol"] for a in ("S", "SIS") for c in ev["arms"][a]["checkpoints"].values() if c}), "3 of the 16", None),
    ("rule bought", rule["bought"], "P4", None),
    ("rule worst error (%)", max(max(v) for v in rule["final"]["errors"].values()), "0.140", 3),
    ("rule cost (CPU-h)", rule["final"]["cost_h"], "0.217", 3),
    ("cheapest fixed 16/16 cost (CPU-h)", d["2_cost_at_most_half_cheapest_fixed"]["cheapest_h"], "0.494", 3),
    ("cost ratio rule/fixed", rule["final"]["cost_h"] / d["2_cost_at_most_half_cheapest_fixed"]["cheapest_h"], "0.44", 2),
    ("cost ratio as percent (abstract)", 100 * rule["final"]["cost_h"] / d["2_cost_at_most_half_cheapest_fixed"]["cheapest_h"], "44\\%", 0),
    ("Spearman pooled", d["4_amended_h3_spearman_at_least_0.6"]["pooled"], "0.93", 2),
    ("Spearman within first step", d["4_amended_h3_spearman_at_least_0.6"]["within_step"][0], "0.87", 2),
    ("informative initial conditions", len(d["5_at_least_8_informative"]["informative"]), "13", None),
    ("candidates tied for full coverage", len(full_cov), "six candidates", None),
    ("each tied candidate brings 13 failing initial conditions below 1%", sorted({crossed[k] for k in full_cov}), "the 13 initially failing", None),
    # M2 six duals
    ("M2 6 duals E5 mode 5 (%)", duals["summary"]["6"]["E5"][2], "(1.06\\% and", 2),
    ("M2 6 duals E8 mode 5 (%)", duals["summary"]["6"]["E8"][2], "1.39\\%;", 2),
    ("M2 archived ranges: initial conditions with median below 1% (small, large)", [m2["summary"][b]["releases_median_below_1pct"] for b in ("small", "large")], "14 of 16 initial conditions in the median over five sampling seeds at both sample budgets", None),
    ("M2 archived ranges, small budget: extra single-seed miss E16 (%)", m2["evaluation"]["small"]["E16"]["max_worst"], "evaluation initial condition (1.12\\%)", 2),
    ("M2 archived ranges: initial conditions all seeds below 1% (small, large)", [m2["summary"][b]["releases_all_replicates_below_1pct"] for b in ("small", "large")], "At the smaller budget, one seed also exceeded the tolerance on one further evaluation initial condition", None),
    ("M2 static ranges: initial conditions all seeds below 1% (small, large)", [m2s["summary"][b]["releases_all_replicates_below_1pct"] for b in ("small", "large")], "met the tolerance on 14 of 16 initial conditions for every seed and both budgets", None),
    ("hybrid (projected labels): initial conditions where M2 better in worst mode", sum(max(v["hybrid_median"]) > max(v["m2_median"]) for v in hy["table"].values()), "the correction increased the error on every initial condition", None),
    ("hybrid (static labels) P4 mode 3, M2 (%)", min(hs["p4_gate"][s]["m2"][1] for s in hs["p4_gate"]), "0.13\\%", 2),
    ("hybrid (static labels) P4 mode 3, corrected (%)", hs["p4_gate"]["1"]["corrected"][1], "1.45\\%", 2),
    # Methods (Section 3)
    ("M2 samples, small / large budget", [m2["construction"][b]["force_evaluations"] for b in ("small", "large")], "six-dual model (840", None),
    ("static-rule six-dual span vs archived (deg)", max(rob["original"]["six_dual_span_vs_saved_deg"]), "to within $2\\times10^{-6}$ degrees", None),
    ("S0+I smallest mass eigenvalue - 1, development runs", min(h1_eigs) - 1, "at least 1 to within $10^{-9}$", None),
    # Phase 3: seventh dual geometry (results/diagnosis/seventh_dual.json)
    ("mode-7 direction transverse mass share (%)", 100 * sev["mode7_added_direction"]["mass_share_axial_transverse_rotation"][1], "(74\\% of", 0),
    ("mode-7 direction axial mass share (%)", 100 * sev["mode7_added_direction"]["mass_share_axial_transverse_rotation"][0], "19\\% axial", 0),
    ("mode-7 direction Rayleigh (kHz)", sev["mode7_added_direction"]["rayleigh_khz"], "about 44.7~kHz", 1),
    ("seventh dual axial share (%)", 100 * sev["seventh_dual"]["mass_share_axial_transverse_rotation"][0], "It is 97\\% axial", 0),
    ("seventh dual Rayleigh (kHz)", sev["seventh_dual"]["rayleigh_khz"], "about\n101~kHz", 0),
    ("cosine between the two directions", sev["cosine_between"], "mode-7 direction is 0.44", 2),
    # Phase 3: cost components (Table costsplit)
    ("Arm A offline (CPU-s)", recA["cost_s"]["offline"], "validation states, & 29.8", 1),
    ("Arm A predictions (CPU-s)", recA["cost_s"]["per_prediction_total_seed1"], "16 initial conditions & 522.6 &", 1),
    ("Arm A total (CPU-s)", recA["cost_s"]["total_charged"], "Total & 552.4", 1),
    ("Arm B base (CPU-s)", recB["base_cpu_s"], "fits) & 3.0", 1),
    ("Arm B rollouts (CPU-s)", b_pre - recB["base_cpu_s"], "candidate & 314.6", 1),
    ("Arm B purchase P4 (CPU-s)", b_purchase, "simulation) & 409.0", 1),
    ("Arm B refit (CPU-s)", b_off - b_pre - b_purchase, "correction & 1.1", 1),
    ("Arm B offline (CPU-s)", b_off, "Offline total & 727.7", 1),
    ("Arm B predictions (CPU-s)", recB["cutoffs"]["3.0"]["cost_s"]["per_prediction_total"], "16 initial conditions & 193.7", 1),
    ("Arm B total (CPU-s)", recB["cutoffs"]["3.0"]["cost_s"]["total_charged"], "Total & 921.5", 1),
    ("recorded Arm B without rollouts (CPU-s)", recB["cutoffs"]["3.0"]["cost_s"]["total_charged"] - (b_pre - recB["base_cpu_s"]), "leaves 606.8", 1),
    ("recorded A over B without rollouts", recA["cost_s"]["total_charged"] / (recB["cutoffs"]["3.0"]["cost_s"]["total_charged"] - (b_pre - recB["base_cpu_s"])), "ratio of 0.91", 2),
    ("fixed-P4 replay: serial Arm A predictions (CPU-s)", fs["A_predictions_serial_cpu_s"], "took 272.8", 1),
    ("fixed-P4 replay: serial P4 purchase (CPU-s)", fs["purchase_P4_serial_cpu_s"], "(409.0) took 297.1", 1),
    ("fixed-P4 replay: Arm B as run, serial (CPU-s)", fs["totals_serial_cpu_s"]["B"], "& 302.6 & 599.1", 1),
    ("fixed-P4 replay: fixed P4 with guard (CPU-s)", fs["totals_serial_cpu_s"]["V2"], "& 302.6 & 525.7", 1),
    ("fixed-P4 replay: fixed P4 unconditional (CPU-s)", fs["totals_serial_cpu_s"]["V1"], "& 302.6 & 405.4", 1),
    ("fixed-P4 replay: Arm A serial total (CPU-s)", fs["A_total_serial_cpu_s"], "Arm B as run & serial, one process & 302.6", 1),
    ("fixed-P4 replay: A over B", fs["A_over_variant"]["B"], "599.1 & 0.51", 2),
    ("Results: serial A over B", fs["A_over_variant"]["B"], "A/B cost ratio of 0.51", 2),
    ("fixed-P4 replay: A over guarded fixed P4", fs["A_over_variant"]["V2"], "525.7 & 0.58", 2),
    ("fixed-P4 replay: A over unconditional fixed P4", fs["A_over_variant"]["V1"], "405.4 & 0.75", 2),
    ("fixed-P4 replay: guard accepts", fp["checks"]["guard_accepts"], "accepted all 16 targets", None),
    ("fixed-P4 replay: initial conditions within tolerance", fp["checks"]["within_1pct"], "15 of 16 were within", None),
    ("fixed-P4 replay: differences vs frozen", fp["checks"]["max_reach_difference_vs_frozen"] + fp["checks"]["max_prediction_difference_vs_frozen"] + fp["checks"]["max_error_difference_vs_frozen_pct"], "reproduced its reach values", None),
    # Phase 3: Appendix A
    ("replay: R4 before purchase, max (%)", max(r30[0]["r4_diagnostic"].values()), "R4 was 0.70\\%", 2),
    ("replay: worst error before purchase (%)", max(r30[0]["guarded_worst"].values()), "worst error was 2.34\\%", 2),
    ("replay: R4 after P4, max (%)", max(r30[1]["r4_diagnostic"].values()), "it was 2.40\\%", 2),
    ("replay: worst error after P4 (%)", max(r30[1]["guarded_worst"].values()), "0.196\\%.", 3),
    ("replay: S0+I initial conditions below 1%", r30[0]["below_1pct"], "on only one of the seven", None),
    ("dev amended H3, cutoff 3.0", rep["3.0"]["amended_h3_spearman"], "replay it was 0.93", 2),
    ("dev amended H3, cutoff 2.0", rep["2.0"]["amended_h3_spearman"], "and 0.92", 2),
    ("dev amended H3 pairs", rep["3.0"]["pairs"], "over 13 pairs", None),
    ("H1 initial conditions improved", len(h1["improved"]), "It did so on all six", None),
    ("H1 largest frequency-error reduction (points)", h1_red, "at most 0.0025 percentage", 4),
    ("static refinement worst, min (%)", min(stc_worst), "between 2.33\\%", 2),
    ("static refinement worst, max (%)", max(stc_worst), "and 2.40\\%", 2),
    # Diagnosis
    ("field outside M2 basis (E5, E8)", [e58[c]["fe_outside_m2_basis_rel"] for c in ("E5", "E8")], "about $5\\times10^{-5}$", None),
    ("Table 2: 550 samples E5", sweep["control_550"]["E5"]["own_peak_median"][2], "550 samples & 1.06", 2),
    ("Table 2: 550 samples E8", sweep["control_550"]["E8"]["own_peak_median"][2], "1.39", 2),
    ("Table 2: 6 duals exact force E5", ef["E5"][("9D", "exact")]["own_peak_pct"][2], "1.06", 2),
    ("Table 2: 6 duals exact force E8", ef["E8"][("9D", "exact")]["own_peak_pct"][2], "1.37", 2),
    ("Table 2: + mode 7 cubic E5", m7["table"]["E5"]["median"][2], "0.29", 2),
    ("Table 2: + mode 7 cubic E8", m7["table"]["E8"]["median"][2], "0.37", 2),
    ("Table 2: + mode 7 at 2199 Hz E5", sweep["sweep"]["E5"]["2199"]["own_peak_median"][2], "2199~Hz & 0.29", 2),
    ("Table 2: + mode 7 at 2199 Hz E8", sweep["sweep"]["E8"]["2199"]["own_peak_median"][2], "0.37", 2),
    ("Table 2: + mode 7 exact force E5", ef["E5"][("10D", "exact")]["own_peak_pct"][2], "0.30", 2),
    ("Table 2: + mode 7 exact force E8", ef["E8"][("10D", "exact")]["own_peak_pct"][2], "0.36", 2),
    ("Table 2: 7 duals E5", duals["summary"]["7"]["E5"][2], "0.05", 2),
    ("Table 2: 7 duals E8", duals["summary"]["7"]["E8"][2], "0.06", 2),
    ("Table 2: S0+I+P4 E5", rule["final"]["errors"]["E5"][2], "0.08", 2),
    ("Table 2: S0+I+P4 E8", rule["final"]["errors"]["E8"][2], "0.14", 2),
    ("static metric, 6 duals", duals["validation"]["validation"]["6"]["metric"], "0.0242", 4),
    ("static metric, 7 duals", duals["validation"]["validation"]["7"]["metric"], "0.0196", 4),
    ("bending-strain error, 6 duals (x1e-3)", 1e3 * duals["validation"]["validation"]["6"]["median_axial_transverse_membrane_bending"][3], "8.8", 1),
    ("bending-strain error, 7 duals (x1e-4)", 1e4 * duals["validation"]["validation"]["7"]["median_axial_transverse_membrane_bending"][3], "3.8", 1),
    ("chosen duals", duals["validation"]["chosen_duals"], "selected seven duals", None),
    ("panel transfer: fresh initial conditions", len(pa_err), "None of\n16 fresh initial conditions met the tolerance (median", 0),
    ("panel transfer: initial conditions meeting tolerance", pa["k"], "met the tolerance on none of 16 initial conditions", None),
    ("panel transfer: median (%)", (pa_err[7] + pa_err[8]) / 2, "median error 27\\%", 0),
    ("panel transfer: worst (%)", pa_err[-1], "worst 72\\%", 0),
    ("panel static metric at the stop", pa_val["validation"][str(pa_val["chosen_duals"])]["metric"], "metric of 0.479", 3),
    ("beam static metric quoted with the panel", duals["validation"]["validation"]["7"]["metric"], "against 0.0196 for the beam", 4),
    ("7 duals: initial conditions all seeds below 1%", duals["summary"]["7"]["all_seeds_below_1pct"], "met the tolerance on all 16 initial conditions", None),
    ("7 duals worst (%)", duals["summary"]["7"]["worst_median"], "0.078", 3),
    ("added singular values (x1e-6)", 1e6 * duals["validation"]["candidates"][0]["sigma_rel"], "about $2\\times10^{-6}$", None),
    ("robustness: largest angle of the 7th direction (deg)", rob_angle, "0.19$^\\circ$", 2),
    ("robustness: chosen duals in every variant", sorted({rob[k]["chosen_duals"] for k in rob if isinstance(rob[k], dict)}), "chose seven duals every time", None),
    # Prospective
    ("Arm A initial conditions", dec["k_A"], "16/16", None),
    ("Arm B initial conditions", dec["k_B"], "15/16", None),
    ("Arm A worst (%)", dec["worst_own_peak_pct_non_weak"]["A"], "0.272", 3),
    ("Arm B worst (%)", dec["worst_own_peak_pct_non_weak"]["B"], "2.164", 3),
    ("F2 Arm B mode 1 (%)", fresh["F2"]["B"]["k3"]["own_peak_pct"][0], "2.16", 2),
    ("F2 S0+I mode 1 (%)", fresh["F2"]["S0+I"]["k3"]["own_peak_pct"][0], "2.62", 2),
    ("F2 Arm B mode 1 energy-scaled (%)", fresh["F2"]["B"]["k3"]["common_scale_pct"][0], "0.003", 3),
    ("Arm A cost (CPU-h)", dec["c_A_h"], "0.153", 3),
    ("Arm B cost (CPU-h)", dec["c_B_h"], "0.256", 3),
    ("cost ratio A/B", dec["ratio_cA_over_cB"], "0.60", 2),
    ("cost ratio as percent (conclusions)", 100 * dec["ratio_cA_over_cB"], "60\\%", 0),
    ("Arm A offline (CPU-s)", dec["cost_split_s"]["A"]["offline"], "& 30 &", 0),
    ("Arm B offline (CPU-s)", dec["cost_split_s"]["B"]["offline"], "& 728", 0),
    ("Arm A per prediction (CPU-s)", dec["cost_split_s"]["A"]["per_prediction_mean"], "32.7", 1),
    ("Arm B per prediction (CPU-s)", dec["cost_split_s"]["B"]["per_prediction_mean"], "12.1", 1),
    ("break-even predictions", dec["break_even_predictions"], "about 34 predictions", 0),
    ("sensitivity seeds 2-5", sorted(set(dec["sensitivity"]["A_seeds"].values())), "seeds 2--5: 16/16 each", None),
    ("sensitivity cutoff 2.0", dec["sensitivity"]["B_cut2.0"], "cutoff 2.0 (alternative candidate selected): 15/16", None),
    ("A chose seven duals", dec["A_chosen_duals"], "Arm A again selected seven duals", None),
    ("weak modes, failures, resolution flags (A, B)", [dec["failures"], dec["resolution_flags"], dec["counts_against_k4"]], "Refining the reference time step left all classifications unchanged", None),
    # Post hoc checks (results/posthoc)
    ("hybrid labels over FE acceleration, max (%)", 100 * max(max(v["label_over_a"]) for v in rows), "below 0.42\\%", None),
    ("hybrid labels: power above 3 kHz below 0.001%", max(max(v["label_power_above_3kHz"]) for v in rows), "less than 0.001\\%", None),
    ("hybrid labels: unfitted fraction at most 2.5%", max(max(v["unfitted_fraction"]) for v in rows), "within 2.5\\%", None),
    ("serial DOP853, static model (CPU-s)", imp["A"]["summary"]["DOP853"]["cpu_s_per_prediction"], "were 16.9", 1),
    ("serial DOP853, trajectory model (CPU-s)", imp["B"]["summary"]["DOP853"]["cpu_s_per_prediction"], "and 7.0~CPU-s", 1),
    ("Newmark static model (CPU-s)", imp["A"]["summary"][nm]["cpu_s_per_prediction"], "model 1.7~CPU-s", 1),
    ("Newmark static model passes", imp["A"]["summary"][nm]["passes"], "kept 16 of 16 initial conditions", None),
    ("Newmark static model vs frozen (%)", imp["A"]["summary"][nm]["max_vs_sealed_pct"], "within 0.08\\%", 2),
    ("trajectory model rtol 1e-6 (CPU-s)", tol["1e-06"]["cpu_s_per_prediction"], "cost 3.2~CPU-s", 1),
    ("trajectory model rtol 1e-6 passes", tol["1e-06"]["passes"], "with 15 of 16 initial conditions", None),
    ("trajectory model rtol 1e-6 vs frozen (%)", tol["1e-06"]["max_vs_sealed_pct"], "within 0.14\\%", 2),
    ("F2 reach with P4", max(cov["F2_reach_by_coordinate"]["P4"].values()), "reach was 1.90", 2),
    ("F2 reach with P5", max(cov["F2_reach_by_coordinate"]["P5"].values()), "(reach 1.72)", 2),
    ("F2 q1 reach below 0.01", cov["F2_reach_by_coordinate"]["P4"]["q1"], "was below 0.01", None),
    ("without mode-5 candidates: targets covered", without5["covered_by_step"][-1], "covered 8 of 16 targets", None),
    ("static force terms, M = 3, 6, 10", [terms(3 * m, 2) for m in (3, 6, 10)], "210, 1311 and 5425", None),
    ("correction terms, M = 3, 6, 10", [terms(2 * m, 1) for m in (3, 6, 10)], "83, 454 and 1770", None),
]

# Expected values for exact (non-rounded) checks
EXACT = {
    "S0 / S0+I initial conditions within tol at every budget": [3],
    "rule bought": ["P4"],
    "informative initial conditions": 13,
    "candidates tied for full coverage": 6,
    "each tied candidate brings 13 failing initial conditions below 1%": [13],
    "M2 archived ranges: initial conditions with median below 1% (small, large)": [14, 14],
    "M2 archived ranges: initial conditions all seeds below 1% (small, large)": [13, 14],
    "M2 static ranges: initial conditions all seeds below 1% (small, large)": [14, 14],
    "hybrid (projected labels): initial conditions where M2 better in worst mode": 16,
    "panel transfer: initial conditions meeting tolerance": 0,
    "fixed-P4 replay: guard accepts": 16,
    "fixed-P4 replay: initial conditions within tolerance": 15,
    "fixed-P4 replay: differences vs frozen": 0.0,
    "chosen duals": 7,
    "7 duals: initial conditions all seeds below 1%": 16,
    "robustness: chosen duals in every variant": [7],
    "Arm A initial conditions": 16,
    "Arm B initial conditions": 15,
    "sensitivity seeds 2-5": [16],
    "sensitivity cutoff 2.0": 15,
    "A chose seven duals": 7,
    "weak modes, failures, resolution flags (A, B)": [{"A": [], "B": []}, {"A": [], "B": []}, {"A": 16, "B": 15}],
    "M2 samples, small / large budget": [420, 840],
    "replay: S0+I initial conditions below 1%": 1,
    "dev amended H3 pairs": 13,
    "H1 initial conditions improved": 6,
    "Newmark static model passes": 16,
    "trajectory model rtol 1e-6 passes": 15,
    "without mode-5 candidates: targets covered": 8,
    "static force terms, M = 3, 6, 10": [210, 1311, 5425],
    "correction terms, M = 3, 6, 10": [83, 454, 1770],
}
APPROX = {  # value only needs to be close to the stated round figure
    "hybrid labels: power above 3 kHz below 0.001%": lambda v: v < 1e-5,
    "hybrid labels: unfitted fraction at most 2.5%": lambda v: v <= 0.025,
    "F2 q1 reach below 0.01": lambda v: v < 0.01,
    "hybrid labels over FE acceleration, max (%)": lambda v: v < 0.42,
    "field outside M2 basis (E5, E8)": lambda v: all(4e-5 <= x <= 6e-5 for x in v),
    "added singular values (x1e-6)": lambda v: 1.5 <= v <= 2.5,
    "static-rule six-dual span vs archived (deg)": lambda v: v < 2e-6,
    "S0+I smallest mass eigenvalue - 1, development runs": lambda v: v >= -1e-9,
}

# Matched comparison. Compute paired directions before rounding.
g7 = J(RES / "matched7/G/score.json")
p4fit = J(RES / "matched7/m2_record.json")["seeds"]["1"]
gs = g7["summary_by_grid"]["4"]
gm, gc = gs["margin"], g7["costs_cpu_s"]
gains = [a-c for a,c in zip(gm["A7_S"],gm["C7_S"])]
g10 = g7["per_start"]["G10"]["scores"]["4"]
import pandas as pd
SENS = pd.read_csv(RES / "matched7" / "G" / "sensitivity.csv")   # paired scores, 2 grids x 5 seeds (matched7_sensitivity.py, from the sealed predictions)
peaks = [g7["per_start"][f"G{i:02}"]["extrapolation"]["C7"]["peak_over_p4_peak"][2] for i in range(9,13)]
EXACT.update({"G pass counts on both grids": [16]*20, "G grid and paired categories": [4, [], [], []],
              "G worst cases": [7,10], "G sign of median gain": True})
C.extend([
    ("G pass counts on both grids", [s[f"{a}_seed{i}_passes"] for s in g7["summary_by_grid"].values()
        for a in ("A7","C7") for i in range(1,6)], "four sensitivity seeds", None),
    ("G grid and paired categories", [g7["primary_grid"],gs["rescues"],gs["losses"],gs["joint_misses"]],
        "no rescues, losses or joint failures", None),
    ("G worst cases", [x.index(max(x))+1 for x in (gm["A7_S"],gm["C7_S"])], "was 0.205", None),
    ("G reference step", g7["qualification"]["k3_vs_k4"]["max_S"], "S=0.0149", 4),
    ("G improved", sum(v>0 for v in gains), "on 7 initial conditions", 0),
    ("G worse", sum(v<0 for v in gains), "increased it on 9", 0),
    ("G sign of median gain", gm["median_paired_gain"]<0, "$-0.012$", None),
    ("G median gain magnitude", abs(gm["median_paired_gain"]), "$-0.012$", 3),
    ("G worst A7", max(gm["A7_S"]), "was 0.205", 3),
    ("G coarse-grid median gain", g7["summary_by_grid"]["3"]["margin"]["median_paired_gain"], "and $+0.001$ on the coarser grid", 3),
    ("G coarse-grid improved", g7["summary_by_grid"]["3"]["margin"]["n_improved"], "reduced $S$ on 8 initial conditions", 0),
    ("G coarse-grid increased", sum(x < y for x, y in zip(g7["summary_by_grid"]["3"]["margin"]["C7_S"], g7["summary_by_grid"]["3"]["margin"]["A7_S"])), "increased it on 8", 0),
    ("G09-G12 deteriorated in all seeds and grids (of 40)", sum(1 for _, r in SENS.iterrows() if r.release in ("G09","G10","G11","G12") and r.gain_static_minus_calibrated < 0), "(40 paired comparisons", 0),
    ("G worst C7", max(gm["C7_S"]), "was 0.777", 3),
    ("G tolerance remaining", 100*(1-max(gm["C7_S"])), "22.3\\%", 1),
    ("G A7 over C7", gc["C_A"]/gc["C_C"], "ratio of 0.375", 3),
    ("G C7 over A7", gc["C_C_over_C_A"], "factor of 2.67", 2),
    ("G extra prediction time", gc["sum_c_j"]-gc["sum_a_j"], "102.6~CPU-s", 1),
    ("G peak ratio minimum", min(peaks), "were 3.25", 2),
    ("G peak ratio maximum", max(peaks), "to 3.91", 2),
    ("P4 A7 mode five", p4fit["own_peak_pct_before"][2], "0.0488\\%", 4),
    ("P4 C7 mode five", p4fit["own_peak_pct_after"][2], "0.0158\\%", 4),
    ("G10 A7 mode five", g10["A7"]["own_peak_pct"][2], "0.0468\\%", 4),
    ("G10 C7 mode five", g10["C7"]["own_peak_pct"][2], "0.7773\\%", 4),
])
for key, val, decimals in [("H","24.6",1),("P","305.25",2),("T","193.4",1),("C_A","361.1",1),
                           ("C_C","962.4",1),("delta_C","601.3",1),("C_C_five_seed_calibration","1598.2",1)]:
    C.append(("G cost "+key, gc[key], val+"~CPU-s", decimals))
for i,v in enumerate(["0.489","0.777","0.766","0.611"],start=8):
    C.append((f"G{i+1:02} C7 score", gm["C7_S"][i], v, 3))

# Extrapolation record (Discussion sentence and appendix Table gextrap), read from score.json
ps = g7["per_start"]
def gp(i): return ps[f"G{i:02}"]["extrapolation"]["C7"]["peak_over_p4_peak"][2]
def gsc(i): return ps[f"G{i:02}"]["scores"]["4"]["C7"]["S"]
low = [i for i in range(1, 17) if gp(i) < 2.3]
EXACT.update({"G initial conditions with peak ratio below 2.3": [1,2,4,5,6,7,8,13,14]})
C.extend([
    ("G initial conditions with peak ratio below 2.3", low, "ratio below 2.3", None),
    ("G max C7 score for ratio below 2.3", max(gsc(i) for i in low), "scored 0.201 or less", 3),
    ("G15 peak ratio", gp(15), "peaks of 3.00", 2),
    ("G16 peak ratio", gp(16), "3.00, 2.63", 2),
    ("G03 peak ratio", gp(3), "2.63 and 2.34", 2),
    ("G15 C7 score", gsc(15), "scores of 0.431", 3),
    ("G16 C7 score", gsc(16), "0.431, 0.283", 3),
    ("G03 C7 score", gsc(3), "0.283 and 0.236", 3),
])
GROUPS = ["mixed bending", "mode 3 dominant", "mode 5 dominant", "initial velocity"]
for i in range(1, 17):
    sc = ps[f"G{i:02}"]["scores"]["4"]; ex = ps[f"G{i:02}"]["extrapolation"]["C7"]
    a_, c_ = sc["A7"]["S"], sc["C7"]["S"]
    gain = f"$-${abs(a_-c_):.3f}" if a_ < c_ else f"{a_-c_:.3f}"
    row = (f"G{i:02} & {GROUPS[(i-1)//4]} & {ex['peak_over_range'][2]:.2f} & {ex['peak_over_p4_peak'][2]:.2f} & "
           f"{a_:.3f} & {c_:.3f} & {gain} \\\\")
    ok = row in TEX_FLAT
    fails_table = globals().setdefault("fails_table", [])
    if not ok:
        fails_table.append(f"G{i:02}")
    C.append((f"Table gextrap row G{i:02}", row, row, None))
    EXACT[f"Table gextrap row G{i:02}"] = row if ok else None

# Ablation of theta_5 (exploratory)
_ab = J(RES / "matched7" / "ablation_theta5" / "score.json")
_rel = ("G03", "G09", "G10", "G11", "G12")
for _n in _rel:
    _row = f"{_n} & " + " & ".join(f"{x:.3f}" for x in [_ab["static_seed1_S_k4"][_n]] + [_ab["4"][k][_n]["S_by_seed"][0] for k in ("full", "no5", "only5")]) + " \\\\"
    C.append((f"Table ablation row {_n}", _row, _row, None)); EXACT[f"Table ablation row {_n}"] = _row if _row in TEX_FLAT else None
_dmax = max(abs(a - b) for g in ("4", "3") for n in _rel for a, b in zip(_ab[g]["full"][n]["S_by_seed"], _ab[g]["only5"][n]["S_by_seed"]))
_below = all(a <= b for g in ("4", "3") for n in _rel for a, b in zip(_ab[g]["no5"][n]["S_by_seed"], _ab[g]["full"][n]["S_by_seed"]))
_le_static = all(_ab[g]["no5"][n]["S_by_seed"][s] <= SENS[(SENS.k == int(g)) & (SENS.seed == s + 1) & (SENS.release == n)].S_static.iloc[0] + 1e-9 for g in ("4", "3") for n in _rel for s in range(5))
C.extend([("ablation: only theta5 vs full, max |dS| (x1e-5)", _dmax * 1e5, "within $4.1", 1),
          ("ablation: theta5=0 below full in all seeds and grids", _below, "on both reference grids", None),
          ("ablation: theta5=0 at or below static, all 50", _le_static, "at or below that of the static model", None)])
EXACT.update({"ablation: theta5=0 below full in all seeds and grids": True, "ablation: theta5=0 at or below static, all 50": True})

# Cost summary table (Table costsummary)
_cs = [("Arm B (prespecified decision) & charged cost, up to five processes sharing the machine", recA["cost_s"]["total_charged"], recB["cutoffs"]["3.0"]["cost_s"]["total_charged"], 2),
       ("Arm B as run & serial, one process", fs["A_total_serial_cpu_s"], fs["totals_serial_cpu_s"]["B"], 2),
       ("Fixed acquisition, with guard & serial, one process", fs["A_total_serial_cpu_s"], fs["totals_serial_cpu_s"]["V2"], 2),
       ("Fixed acquisition, unconditional & serial, one process", fs["A_total_serial_cpu_s"], fs["totals_serial_cpu_s"]["V1"], 2),
       ("Calibrated model & serial, process CPU time", gc["C_A"], gc["C_C"], 3)]
for _lab, _a, _b, _nd in _cs:
    _row = f"{_lab} & {_a:.1f} & {_b:.1f} & {_a/_b:.{_nd}f} \\\\"
    C.append((f"Table costsummary: {_lab[:30]}", _row, _row, None)); EXACT[f"Table costsummary: {_lab[:30]}"] = _row if _row in TEX_FLAT else None

# Numbers whose only source is the run sheet (checked against its text)
RUNSHEET_ONLY = []
import numpy as np
sys.path.insert(0, str(HERE.parent))
from diagnose_mode7_sweep import band_fraction
_z = np.load(RES / "diagnosis" / "e5_e8.npz")
_bf = [band_fraction(_z[e + "_m2"][:, 2] - _z[e + "_fe"][:, 2], _z[e + "_t"][1] - _z[e + "_t"][0]) for e in ("E5", "E8")]
_e = J(RES / "diagnosis" / "e5_e8.json")
C.extend([
    ("E5/E8 band share min (900-1010 Hz)", round(min(_bf) * 100), "52--66\\%", None),
    ("E5/E8 band share max", max(_bf) * 100, "52--66\\%", 0),
    ("measured f1 mean of E5, E8 (Hz)", round(sum(_e[k]["measured_f1_f3_hz"][0] for k in ("E5","E8"))/2), "$f_1\\approx86$", None),
    ("measured f3 mean of E5, E8 (Hz)", round(sum(_e[k]["measured_f1_f3_hz"][1] for k in ("E5","E8"))/2), "$f_3\\approx436$", None),
    ("2f3+f1 from measured (Hz)", _e["E5"]["combinations_hz"]["2f3+f1"], "give 960~Hz", 0),
    ("2f3+f1 from linear (Hz)", 2 * _e["modal_frequencies_hz"][2] + _e["modal_frequencies_hz"][0], "give 932~Hz", 0),
])
EXACT.update({"E5/E8 band share min (900-1010 Hz)": 52, "measured f1 mean of E5, E8 (Hz)": 86, "measured f3 mean of E5, E8 (Hz)": 436})

fails = 0
print(f"{'check':66s} {'from results':>16s}  printed")
for label, value, printed, nd in C:
    in_tex = printed in TEX or printed in TEX_FLAT
    if label in EXACT:
        ok = value == EXACT[label]
        shown = str(value)
    elif label in APPROX:
        ok = APPROX[label](value)
        shown = str([f"{x:.2e}" for x in value]) if isinstance(value, list) else f"{value:.3g}"
    else:
        num = float(re.findall(r"\d+\.\d+|\d+", printed.replace("2--5", ""))[-1]) if nd is not None else None
        ok = round(value, nd) == round(num, nd)
        shown = f"{value:.{nd + 2}f}"
    status = "ok" if (ok and in_tex) else ("NOT IN TEX" if ok else "MISMATCH")
    fails += status != "ok"
    print(f"{label[:66]:66s} {shown[:16]:>16s}  {printed[:40]}  [{status}]")

# Appendix A.1 numbers quoted from the frozen rule.md Section 7 (hashed in rule.sha256)
RULE = (HERE.parent / "rule.md").read_text(encoding="utf-8")
print("\nAppendix A.1 numbers against rule.md Section 7:")
for src, tex in (("underestimates by 1.7-7.1", "factors of 1.7--7.1"), ("R4 0.28-0.70%, true 0.84-2.34%", "0.28--0.70\\% against 0.84--2.34\\%"),
                 ("overestimates by 1.5-10", "factors of 1.5--10"), ("R4 0.77-2.76%, true 0.09-0.83%", "0.77--2.76\\% against\n0.09--0.83\\%"),
                 ("R4 19.7% against 21.5%", "19.7\\% against 21.5\\%"), ("runs from 0.1 to 7.1", "from 0.1 to 7.1")):
    ok = src in RULE and tex in TEX
    fails += not ok
    print(f"  {src:45s} [{'ok' if ok else 'PROBLEM'}]")

# Check the underlying records independently of manuscript wording.
for f, source, prefix in (("protocol.sha256", "protocol.md", "4387f9ca"),
                          ("rule.sha256", "rule.md", "c8c755b9"),
                          ("prospective.sha256", "static_rule.md", "2209f1a5"),
                          ("prospective.sha256", "protocol_prospective.md", "df9ac5ce"),
                          ("matched7_prosp.sha256", "protocol_matched7_draft.md", "f6234d95")):
    digest = hashlib.sha256((HERE.parent / source).read_bytes()).hexdigest()
    ok = digest.startswith(prefix) and [digest, source] in [
        row.split() for row in (HERE.parent / f).read_text().splitlines()]
    fails += not ok
    print(f"  hash {source:40s} [{'ok' if ok else 'PROBLEM'}]")

# Release tables (Appendix B) against the frozen protocol files
def md_rows(path):
    rows = {}
    for line in (HERE.parent / path).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        for k in range(0, len(cells) - 3, 4):
            if re.fullmatch(r"[EPF]\d+", cells[k]):
                rows[cells[k]] = cells[k + 1:k + 4]
    return rows

def tex_rows():
    rows = {}
    for line in TEX.splitlines():
        cells = [c.strip() for c in line.replace("\\\\", "").split("&")]
        for k in range(len(cells)):
            if re.fullmatch(r"[EPF]\d+", cells[k]) and k + 3 < len(cells) + 1 and k + 3 <= len(cells) - 0:
                rows[cells[k]] = [cells[k + 1], cells[k + 2].replace("$", ""), cells[k + 3] if k + 3 < len(cells) else ""]
    return rows

def norm_shares(x):
    return "/".join(f"{float(v):.2f}" for v in re.split(r"[,/]\s*", x))

ref = {**md_rows("protocol.md"), **md_rows("stage1_rules.md")}
fresh_md = {}
for line in (HERE.parent / "protocol_prospective.md").read_text(encoding="utf-8").splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) >= 4 and re.fullmatch(r"F\d+", c[0]):
        fresh_md[c[0]] = c[1:4]
tr = tex_rows()
bad = []
for name, (sh, sg, lv) in ref.items():
    t = tr.get(name)
    if not t or norm_shares(sh) != norm_shares(t[0]) or sg != t[1] or float(lv) != float(t[2]):
        bad.append(name)
for name, (sh, sg, lv) in fresh_md.items():
    t = tr.get(name)
    lv0 = lv.split("+")[0].strip()
    if not t or norm_shares(sh) != norm_shares(t[0]) or sg != t[1] or float(lv0) != float(t[2]):
        bad.append(name)
fails += bool(bad) or len(ref) != 28 or len(fresh_md) != 16
print(f"\nRelease tables: {len(ref)} E/P and {len(fresh_md)} F rows compared with the protocol files; mismatches: {bad or 'none'}")

rs = RUNSHEET.read_text(encoding="utf-8")
print("\nRun-sheet-only numbers (no results file):")
for label, text in RUNSHEET_ONLY:
    ok = text in rs
    fails += not ok
    print(f"  {label:60s} [{'in run sheet' if ok else 'NOT FOUND'}]")

print(f"\n{len(C)} result checks, {len(RUNSHEET_ONLY)} run-sheet checks, frozen-text, hash and initial-condition table checks; {fails} problems")
sys.exit(1 if fails else 0)
