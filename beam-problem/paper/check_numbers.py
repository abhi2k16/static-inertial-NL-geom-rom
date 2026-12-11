"""Check the numbers printed in manuscript.tex against the saved results (no computation beyond arithmetic on result files).

    python check_numbers.py          (from beam-problem/paper)

Each check gives: the label, the value from the results, the text as printed, and the number of decimals shown. A check passes when the
value rounded to those decimals equals the printed number AND the printed text occurs in manuscript.tex. Numbers that exist only in the
run sheet (docs/run_sheet.md) are checked against its text and listed separately. Exit code 1 if any check fails.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
PANEL = HERE.parents[1] / "panel-problem" / "results" / "panel"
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
pscore = J(PANEL / "fresh" / "score.json")
pA = J(PANEL / "models" / "armA_model.json")

rule = ev["rule"]["3.0"]
d = ev["decision"]["checks"]
fresh = sc["releases"]
med = lambda xs: sorted(xs)[len(xs) // 2] if len(xs) % 2 else 0.5 * (sorted(xs)[len(xs) // 2 - 1] + sorted(xs)[len(xs) // 2])
panelA = [r["error_pct"] for r in pscore["arms"]["A"]["releases"].values()]
freq = e58["modal_frequencies_hz"]
rob_angle = max(rob[k]["angle_7th_deg"][0] for k in ("polished", "steps5", "steps20"))
crossed = {k: len(v["crossed_below_tol"]) for k, v in rule["steps"][0]["candidates"].items()}
full_cov = sorted(k for k, v in rule["steps"][0]["candidates"].items() if v["predicted_gain"] == 16)

# (label, value, printed text, decimals); decimals None = exact (int/str)
C = [
    # Benchmark
    ("mode 1 frequency (Hz)", freq[0], "79.0", 1),
    ("mode 3 frequency (Hz)", freq[2], "426.7", 1),
    ("mode 5 frequency (Hz)", freq[4], "1053.8", 1),
    ("mode 7 frequency (Hz)", freq[6], "1960", 0),
    ("resolution check, largest change E1-E16 (%)", max(max(v) for v in ev["resolution_delta_pct"].values()), "0.015", 3),
    # Stage 3
    ("S0 / S0+I releases within tol at every budget", sorted({c["below_tol"] for a in ("S", "SIS") for c in ev["arms"][a]["checkpoints"].values() if c}), "3 of the 16", None),
    ("rule bought", rule["bought"], "P4", None),
    ("rule worst error (%)", max(max(v) for v in rule["final"]["errors"].values()), "0.140", 3),
    ("rule cost (CPU-h)", rule["final"]["cost_h"], "0.217", 3),
    ("cheapest fixed 16/16 cost (CPU-h)", d["2_cost_at_most_half_cheapest_fixed"]["cheapest_h"], "0.494", 3),
    ("cost ratio rule/fixed", rule["final"]["cost_h"] / d["2_cost_at_most_half_cheapest_fixed"]["cheapest_h"], "0.44", 2),
    ("cost ratio as percent (abstract)", 100 * rule["final"]["cost_h"] / d["2_cost_at_most_half_cheapest_fixed"]["cheapest_h"], "44\\%", 0),
    ("Spearman pooled", d["4_amended_h3_spearman_at_least_0.6"]["pooled"], "0.93", 2),
    ("Spearman within first step", d["4_amended_h3_spearman_at_least_0.6"]["within_step"][0], "0.87", 2),
    ("informative releases", len(d["5_at_least_8_informative"]["informative"]), "13", None),
    ("candidates tied for full coverage", len(full_cov), "six candidates", None),
    ("each tied candidate brings 13 failing releases below 1%", sorted({crossed[k] for k in full_cov}), "the 13 initially failing", None),
    # M2 six duals
    ("M2 6 duals E5 mode 5 (%)", duals["summary"]["6"]["E5"][2], "E5 (1.06\\%)", 2),
    ("M2 6 duals E8 mode 5 (%)", duals["summary"]["6"]["E8"][2], "E8 (1.39\\%)", 2),
    ("M2 archived ranges: releases with median below 1% (small, large)", [m2["summary"][b]["releases_median_below_1pct"] for b in ("small", "large")], "14 of 16 releases in the median over five sampling seeds at both sample budgets", None),
    ("M2 archived ranges, small budget: extra single-seed miss E16 (%)", m2["evaluation"]["small"]["E16"]["max_worst"], "E16 (1.12\\%)", 2),
    ("M2 archived ranges: releases all seeds below 1% (small, large)", [m2["summary"][b]["releases_all_replicates_below_1pct"] for b in ("small", "large")], "at the smaller budget one seed also missed E16", None),
    ("M2 static ranges: releases all seeds below 1% (small, large)", [m2s["summary"][b]["releases_all_replicates_below_1pct"] for b in ("small", "large")], "gave 14 of 16 for every seed and both budgets", None),
    ("hybrid (projected labels): releases where M2 better in worst mode", sum(max(v["hybrid_median"]) > max(v["m2_median"]) for v in hy["table"].values()), "every release became worse", None),
    ("hybrid (static labels) P4 mode 3, M2 (%)", min(hs["p4_gate"][s]["m2"][1] for s in hs["p4_gate"]), "0.13\\%", 2),
    ("hybrid (static labels) P4 mode 3, corrected (%)", hs["p4_gate"]["1"]["corrected"][1], "1.45\\%", 2),
    # Methods (Section 3)
    ("M2 samples, small / large budget", [m2["construction"][b]["force_evaluations"] for b in ("small", "large")], "(420; 840", None),
    ("static-rule six-dual span vs archived (deg)", max(rob["original"]["six_dual_span_vs_saved_deg"]), "to within $2\\times10^{-6}$ degrees", None),
    ("S0+I smallest mass eigenvalue - 1, development runs", min(h1_eigs) - 1, "at least 1 to within $10^{-9}$", None),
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
    ("7 duals: releases all seeds below 1%", duals["summary"]["7"]["all_seeds_below_1pct"], "met the tolerance on all 16 releases", None),
    ("7 duals worst (%)", duals["summary"]["7"]["worst_median"], "0.078", 3),
    ("added singular values (x1e-6)", 1e6 * duals["validation"]["candidates"][0]["sigma_rel"], "about $2\\times10^{-6}$", None),
    ("robustness: largest angle of the 7th direction (deg)", rob_angle, "0.19$^\\circ$", 2),
    ("robustness: chosen duals in every variant", sorted({rob[k]["chosen_duals"] for k in rob if isinstance(rob[k], dict)}), "chose seven duals every time", None),
    # Prospective
    ("Arm A releases", dec["k_A"], "16/16", None),
    ("Arm B releases", dec["k_B"], "15/16", None),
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
    ("sensitivity cutoff 2.0", dec["sensitivity"]["B_cut2.0"], "cutoff 2.0 (bought P5): 15/16", None),
    ("A chose seven duals", dec["A_chosen_duals"], "Arm A again selected seven duals", None),
    ("weak modes, failures, resolution flags (A, B)", [dec["failures"], dec["resolution_flags"], dec["counts_against_k4"]], "no classification changed", None),
    # Panel (Scope paragraph)
    ("panel Arm A releases", pscore["arms"]["A"]["k"], "met the 1\\% tolerance on none of the 16", None),
    ("panel Arm A chosen duals", pA["chosen_duals"], "stopped at 20 duals", None),
    ("panel Arm A median error (%)", med(panelA), "median error 27\\%", 0),
    ("panel Arm A worst error (%)", max(panelA), "worst 72\\%", 0),
    ("panel Arm B releases", pscore["arms"]["B"]["k"], "met it on 11", None),
]

# Expected values for exact (non-rounded) checks
EXACT = {
    "S0 / S0+I releases within tol at every budget": [3],
    "rule bought": ["P4"],
    "informative releases": 13,
    "candidates tied for full coverage": 6,
    "each tied candidate brings 13 failing releases below 1%": [13],
    "M2 archived ranges: releases with median below 1% (small, large)": [14, 14],
    "M2 archived ranges: releases all seeds below 1% (small, large)": [13, 14],
    "M2 static ranges: releases all seeds below 1% (small, large)": [14, 14],
    "hybrid (projected labels): releases where M2 better in worst mode": 16,
    "chosen duals": 7,
    "7 duals: releases all seeds below 1%": 16,
    "robustness: chosen duals in every variant": [7],
    "Arm A releases": 16,
    "Arm B releases": 15,
    "sensitivity seeds 2-5": [16],
    "sensitivity cutoff 2.0": 15,
    "A chose seven duals": 7,
    "weak modes, failures, resolution flags (A, B)": [{"A": [], "B": []}, {"A": [], "B": []}, {"A": 16, "B": 15}],
    "panel Arm A releases": 0,
    "panel Arm A chosen duals": 20,
    "panel Arm B releases": 11,
    "M2 samples, small / large budget": [420, 840],
}
APPROX = {  # value only needs to be close to the stated round figure
    "field outside M2 basis (E5, E8)": lambda v: all(4e-5 <= x <= 6e-5 for x in v),
    "added singular values (x1e-6)": lambda v: 1.5 <= v <= 2.5,
    "static-rule six-dual span vs archived (deg)": lambda v: v < 2e-6,
    "S0+I smallest mass eigenvalue - 1, development runs": lambda v: v >= -1e-9,
}

# Numbers whose only source is the run sheet (checked against its text)
RUNSHEET_ONLY = [
    ("52-66% of the E5/E8 mode-5 error energy near 2f3+f1", "52-66%"),
    ("added direction 74% transverse by mass", "74% transverse"),
    ("Rayleigh frequency about 44.7 kHz", "44.7 kHz"),
]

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

rs = RUNSHEET.read_text(encoding="utf-8")
print("\nRun-sheet-only numbers (no results file):")
for label, text in RUNSHEET_ONLY:
    ok = text in rs
    fails += not ok
    print(f"  {label:60s} [{'in run sheet' if ok else 'NOT FOUND'}]")

print(f"\n{len(C)} result checks, {len(RUNSHEET_ONLY)} run-sheet checks, {fails} problems")
sys.exit(1 if fails else 0)
