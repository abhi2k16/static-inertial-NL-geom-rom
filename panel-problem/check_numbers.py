"""Check the panel numbers printed in the experiment report (docs/experiment_report/s3_panel.tex) against the saved panel results.

    python check_numbers.py          (from panel-problem)

The beam counterpart is beam-problem/paper/check_numbers.py. No computation beyond arithmetic on result files. Each check gives a label, the
text as printed, and for each number in that text its value from the results. A check passes when the text occurs in s3_panel.tex and every
value rounds to the printed number at the printed precision. Numbers that exist only in the run sheet (docs/run_sheet.md) are checked against
its text and listed separately. Decimals of the section that neither list covers are printed at the end (information, not a failure).
Exit code 1 if any check fails.
"""
import glob
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "panel"
TEX = HERE.parent / "docs" / "experiment_report" / "s3_panel.tex"
RUNSHEET = HERE.parent / "docs" / "run_sheet.md"
FLAT = re.sub(r"\s+", " ", TEX.read_text(encoding="utf-8"))


def J(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


s1, s2 = J("fresh/score.json"), J("fresh2/score.json")
A1, B1 = ({k: v["error_pct"] for k, v in s1["arms"][a]["releases"].items()} for a in "AB")
A2, B2 = ({k: v["error_pct"] for k, v in s2["models"][a]["releases"].items()} for a in "AB")
base2 = s2["baselines"]
sens = J("fresh2/reference_sensitivity_R20.json")["model_B_error_pct_vs_reference_k"]
gate4 = {k: J(f"fresh/reference/gate_R4_{k}.json") for k in ("k3_k4", "k4_k5")}
gate20 = {k: J(f"fresh2/reference/gate_R20_{k}.json") for k in ("k4_k5", "k5_k6")}
pre1, pre2 = J("preflight.json")["releases"], J("preflight2.json")["releases"]
armA, armB = J("models/armA_model.json"), J("models/armB_model.json")
v2 = {a: J(f"models2/v2{a}_model.json") for a in "AB"}
dev = {f"{m}_{c}": J(f"condensed/{m}_{c}.json") for m in ("A", "B", "modes30", "modes40") for c in ("dev1", "dev2")}
dense, inertia = J("condensed/armA_b20.json"), J("condensed/armA_b20_inertia.json")
run20 = J("rule_dev/run_dev_b20_s1.json")
linear = J("explore/linear/summary.json")
screen = J("explore/enrich/screen.json")["variants"]
element, strain = J("check_element.json")["element"], J("check_strain.json")["8x2"]
strip = J("check_strip_mitc4.json")
roof, mitc = J("check_roof.json")["meshes"], J("check_roof_mitc4.json")["meshes"]
patch = J("check_roof_patch_mitc4.json")["meshes"]
tr, batch, fast = J("check_transient.json"), J("check_batch.json"), J("check_fast_release.json")
qual = J("qualify/qualify.json")
pct = lambda x: 100 * x
rng = lambda xs: (min(xs), max(xs))
median = lambda xs: (sorted(xs)[(len(xs) - 1) // 2] + sorted(xs)[len(xs) // 2]) / 2


def variant(name):
    hist = [r["error_pct"] for r in (json.loads(Path(f).read_text()) for f in glob.glob(str(RES / name)))]
    assert len(hist) == 16, (name, len(hist))
    return sum(e < 1 for e in hist), max(hist)


C = []


def check(label, printed, *values):
    """values: (value from results, the number as it appears in `printed`)."""
    C.append((label, printed, values))


def same(value, number):
    mantissa, _, exponent = number.partition("e")
    decimals = len(mantissa.partition(".")[2])
    return round(value / 10**int(exponent or 0), decimals) == float(mantissa)


# ---------------------------------------------------------------- P1: element, benchmark, mesh
check("tangent vs finite differences", "$8.6\\times10^{-9}$", (element["tangent_vs_fd_rel"], "8.6e-9"))
check("force vs energy gradient", "$1.1\\times10^{-8}$", (element["force_vs_energy_gradient_rel"], "1.1e-8"))
beam_k = strip["beam"]["160"]["linear_stiffness"]
check("strip/beam stiffness, 20/40/80", "1.025, 1.006, 1.002",
      *[(strip["strip"][n]["linear_stiffness"] / beam_k, t) for n, t in (("20", "1.025"), ("40", "1.006"), ("80", "1.002"))])
check("strip membrane energy share", "0.4285", (strip["strip"]["80"]["membrane_share"], "0.4285"))
check("one-point shear 32x32 limit, minimum ratios", "(limit 0.90, minimum 1.55",
      (roof["32"]["limit_load_ratio"], "0.90"), (roof["32"]["minimum_load_ratio"], "1.55"))
check("MITC4 32x32 limit, minimum, RMS", "(limit 1.0025, minimum load 0.982, RMS 0.27\\%",
      (mitc["32"]["limit_load_ratio"], "1.0025"), (mitc["32"]["minimum_load_ratio"], "0.982"),
      (pct(mitc["32"]["rms_error_over_ref_limit"]), "0.27"))
check("MITC4 patch-load mesh change (%)", "fell to 0.09\\%", (pct(abs(patch["16"]["limit_N"] / patch["32"]["limit_N"] - 1)), "0.09"))
check("limit-deflection ratio", "1.065", (mitc["32"]["limit_deflection_ratio"], "1.065"))
check("bending strain error", "$4.4\\times10^{-5}$", (abs(strain["bending_top_over_exact"] - 1), "4.4e-5"))
check("12x12 time-step gate (%)", "0.068\\% then 0.051\\%",
      (tr["n12_k1_vs_k2"]["strain_own_peak_pct"], "0.068"), (tr["n12_k2_vs_k3"]["strain_own_peak_pct"], "0.051"))
m12, m24 = tr["mesh_12_vs_24_k1"]["modal_hz_12"], tr["mesh_12_vs_24_k1"]["modal_hz_24"]
df = rng([pct(abs(a / b - 1)) for a, b in zip(m12, m24)])
check("12x12 vs 24x24 frequency, strain (%)", "1.7--7.3\\% and the patch-strain history by 13\\%",
      (df[0], "1.7"), (df[1], "7.3"), (tr["mesh_12_vs_24_k1"]["strain_own_peak_pct"], "13"))
kernel = max(max(v.values()) for v in batch["kernel_agreement"].values())
check("kernel agreement, order 1e-15 (largest below 5e-15)", "$10^{-15}$", (float(kernel < 5e-15), "1"))
per_step = rng([r["cpu_s"]["per_step"] for r in tr["runs"].values()])
check("loop-assembled cost per step (s)", "0.5--2.7", (per_step[0], "0.5"), (per_step[1], "2.7"))
check("solver agreement, full Newton", "$3\\times10^{-13}$", (batch["transient_agreement"]["u_rel"], "3e-13"))
check("solver agreement, modified Newton", "$4\\times10^{-7}$", (fast["n12"]["full_vs_modified_u"], "4e-7"))
check("24x24 cost per step, fast (s)", "0.05--0.10",
      (fast["n24"]["modified"]["cpu_per_step_s"], "0.05"), (fast["n24"]["full"]["cpu_per_step_s"], "0.10"))
check("48x48 cost per step (s)", "0.28--0.55",
      (fast["n48"]["modified"]["cpu_per_step_s"], "0.28"), (fast["n48"]["full"]["cpu_per_step_s"], "0.55"))
g = qual["gate"]
check("3.9 vs 7.8 us gate over 40 ms (%)", "up to 0.29\\%", (g["n48_k1_vs_k2_40ms"]["strain_eyy_pct"], "0.29"))
check("2.0 vs 3.9 us gate (%)", "(0.054\\% over 20~ms)", (g["n48_k2_vs_k3_20ms"]["strain_eyy_pct"], "0.054"))
check("24 vs 48 mesh difference (%)", "10.8\\%", (qual["mesh"]["24_vs_48_k2_20ms"]["strain_eyy"]["total_pct"], "10.8"))
check("48 vs 96 mesh difference (%)", "3.46\\%", (qual["mesh"]["48_vs_96_k2_20ms"]["strain_eyy"]["total_pct"], "3.46"))

# ---------------------------------------------------------------- P2: design of the transfer test
for key, lo, hi in (("share_m6", "0.465", "0.945"), ("share_m10", "0.687", "0.959"), ("share_m40", "0.876", "0.982")):
    a, b = rng([r[key] for r in pre1.values()])
    check(f"R1-R16 {key} range", f"{lo} to {hi}", (a, lo), (b, hi))
check("base beam-rule model strain, modal errors (%)", "22.5\\% (modal coordinates 7--37\\%)",
      (run20["e_yy_pct"], "22.5"), (min(run20["modal_pct"]), "7"), (max(run20["modal_pct"]), "37"))
check("Arm A shapes on dev releases (%)", "2.87\\% on development release~1 but 7.87\\%",
      (dev["A_dev1"]["e_yy_pct"], "2.87"), (dev["A_dev2"]["e_yy_pct"], "7.87"))
check("library shapes on dev releases (%)", "3.63\\% and 12.63\\%", (dev["B_dev1"]["e_yy_pct"], "3.63"), (dev["B_dev2"]["e_yy_pct"], "12.63"))
check("30 modes on dev releases (%)", "0.32\\% and 0.67\\%",
      (dev["modes30_dev1"]["e_yy_pct"], "0.32"), (dev["modes30_dev2"]["e_yy_pct"], "0.67"))
check("40 modes on dev releases (%)", "0.181\\% and 0.320\\%",
      (dev["modes40_dev1"]["e_yy_pct"], "0.181"), (dev["modes40_dev2"]["e_yy_pct"], "0.320"))
check("in-plane inertia, mode-1 and strain error (%)", "mode-1 error 1.26 $\\to$ 0.35\\%, strain error 2.96 $\\to$ 2.87\\%",
      (dense["modal_pct"][0], "1.26"), (inertia["modal_pct"][0], "0.35"), (dense["e_yy_pct"], "2.96"), (inertia["e_yy_pct"], "2.87"))
m20, m21 = armA["validation"]["20"]["metric"], armA["validation"]["21"]["metric"]
check("Arm A static rule stop", "0.479 $\\to$ 0.447, a 6.8\\% fall", (m20, "0.479"), (m21, "0.447"), (pct(1 - m21 / m20), "6.8"))

# ---------------------------------------------------------------- P3: transfer test
check("R4 gate at 1.953 us (%)", "patch strain 0.219\\%", (gate4["k3_k4"]["e_yy_pct"], "0.219"))
check("R4 gate at 0.977 us (%)", "0.0988\\%", (gate4["k4_k5"]["e_yy_pct"], "0.0988"))
non_weak = [e for e, w in zip(gate4["k4_k5"]["modal_pct"], gate4["k4_k5"]["weak"]) if not w]
check("R4 non-weak modal differences (%)", "at most 0.0025\\%", (max(non_weak), "0.0025"))
check("Arm A count and errors (%)", "0 of 16, errors 14.1--72.0\\% (median about 27\\%)",
      (s1["arms"]["A"]["k"], "0"), (min(A1.values()), "14.1"), (max(A1.values()), "72.0"), (median(list(A1.values())), "27"))
check("Arm B count", "11 of 16; misses R4", (s1["arms"]["B"]["k"], "11"))
for name, printed in (("R4", "1.51"), ("R11", "1.32"), ("R12", "2.04"), ("R13", "2.27"), ("R14", "2.79")):
    check(f"Arm B miss {name} (%)", f"{name} ({printed}\\%)", (B1[name], printed))
passes = rng([e for e in B1.values() if e < 1])
check("Arm B pass range (%)", "from 0.11 to 0.91\\%", (passes[0], "0.11"), (passes[1], "0.91"))

# ---------------------------------------------------------------- P4: span diagnosis
rows = linear["rows"]
miss = [r for r in rows if not r["B_meets"]]
lin, non = rng([r["lin_hist_err_pct"] for r in miss]), rng([r["B_nonlin_err_pct"] for r in miss])
check("misses, linear vs nonlinear (%)", "1.16--2.42\\% linear against 1.32--2.79\\% nonlinear",
      (lin[0], "1.16"), (lin[1], "2.42"), (non[0], "1.32"), (non[1], "2.79"))
check("Spearman linear vs nonlinear", "Spearman 0.953", (linear["spearman_lin_hist_vs_nonlin"], "0.953"))
fe = rng([r["fe_linear_vs_nonlinear_pct"] for r in rows])
check("FE linear vs nonlinear (%)", "14--70\\%", (fe[0], "14"), (fe[1], "70"))
check("worst load-dependent Ritz variant (%)", "up to 2.78\\%",
      (max(v["max_hist"] for k, v in screen.items() if k.startswith("M40+mta")), "2.78"))
k8, w8 = variant("explore/nonlinear/ranked8_R*.json")
k16, w16 = variant("explore/nonlinear/ranked16_R*.json")
k24, w24 = variant("explore/cubic/pred_ranked24_R*.json")
check("40+8 and 40+16 ranked modes", "40 + 8 ranked modes gave 14 of 16 and 40 + 16 gave 16 of 16 (worst 0.85\\%)",
      (k8, "14"), (k16, "16"), (w16, "0.85"))
check("64-coordinate cubic", "16 of 16, worst 0.52\\%", (k24, "16"), (w24, "0.52"))
check("exact cubic held-out error", "$2\\times10^{-12}$", (J("explore/cubic/ranked24.json")["heldout_rel_max"], "2e-12"))
check("rule v2 sizes", "selects 56 coordinates", (v2["A"]["size"], "56"))
check("rule v2 primary size", "or 64", (v2["B"]["size"], "64"))

# ---------------------------------------------------------------- P5: second protocol
share = rng([r["share_m10"] for r in pre2.values()])
check("R17-R32 10-mode shares", "0.295--0.925", (share[0], "0.295"), (share[1], "0.925"))
check("R20 10-mode share (%)", "only 29.5\\%", (pct(pre2["R20"]["share_m10"]), "29.5"))
check("R20 gate modal differences (%)", "from 0.0014 to 0.0033\\%",
      (min(gate20["k4_k5"]["modal_pct"]), "0.0014"), (max(gate20["k4_k5"]["modal_pct"]), "0.0033"))
check("R20 gate strain k4/k5 (%)", "0.1410\\%", (gate20["k4_k5"]["e_yy_pct"], "0.1410"))
check("R20 gate strain k5/k6 (%)", "0.0875\\% (limit", (gate20["k5_k6"]["e_yy_pct"], "0.0875"))
check("R20 gate modal k5/k6 (%)", "0.0004--0.0008\\%",
      (min(gate20["k5_k6"]["modal_pct"]), "0.0004"), (max(gate20["k5_k6"]["modal_pct"]), "0.0008"))
check("R20 gate ratio", "a factor of 1.6", (gate20["k4_k5"]["e_yy_pct"] / gate20["k5_k6"]["e_yy_pct"], "1.6"))
others = max(e for k, e in B2.items() if k not in ("R19", "R20"))
check("model B count, misses (%)", "R19 (1.32\\%) and R20 (1.67\\%); the other fourteen are at most 0.49\\%",
      (B2["R19"], "1.32"), (B2["R20"], "1.67"), (others, "0.49"))
check("model B count", "\\textbf{14 of 16}", (s2["models"]["B"]["k"], "14"))
check("model A count, misses (%)", "also 14 of 16, same two misses (1.45\\%, 1.78\\%)",
      (s2["models"]["A"]["k"], "14"), (A2["R19"], "1.45"), (A2["R20"], "1.78"))
check("baselines", "on 0 of 16 and its Arm B on 4 of 16",
      (base2["first-protocol Arm A"]["k_below_1pct"], "0"), (base2["first-protocol Arm B"]["k_below_1pct"], "4"))
check("R19, R20 40-mode shares", "(0.852 and 0.820)", (pre2["R19"]["share_m40"], "0.852"), (pre2["R20"]["share_m40"], "0.820"))
check("R20 against k = 4, 5, 6 references (%)", "1.665\\%, 1.672\\% and 1.673\\%",
      (sens["4"], "1.665"), (sens["5"], "1.672"), (sens["6"], "1.673"))
check("R27, R28 (%)", "(0.19\\%, 0.27\\%)", (B2["R27"], "0.19"), (B2["R28"], "0.27"))
check("R3, R4 in the first protocol (%)", "R3 passed at 0.91\\%, R4 missed at 1.50\\%", (B1["R3"], "0.91"), (B1["R4"], "1.50"))

# Numbers whose only source is the run sheet: (label, text in the report, text in the run sheet)
RUNSHEET_ONLY = [
    ("40-coordinate cubic fit CPU time (s)", "974~CPU-s", "974 CPU-s"),
    ("40-coordinate cubic fit memory (GB; sheet 8.67)", "8.7~GB", "8.67 GB"),
    ("in-plane field replaced on the saved trajectory (%)", "22.5\\% $\\to$ 15.8\\%", "22.5% -> 15.8%"),
]


def main():
    fails, spans = 0, []

    def mark(text):
        start = FLAT.find(text)
        if start < 0:
            return False
        while start >= 0:
            spans.append((start, start + len(text)))
            start = FLAT.find(text, start + 1)
        return True

    print(f"{'check':58s} {'from results':>28s}  status")
    for label, printed, values in C:
        in_tex = mark(printed)
        ok = all(same(v, t) for v, t in values)
        status = "ok" if ok and in_tex else ("NOT IN TEX" if ok else "MISMATCH")
        fails += status != "ok"
        shown = ", ".join(f"{v:.4g}" for v, _ in values)
        print(f"{label[:58]:58s} {shown[:28]:>28s}  [{status}]" + ("" if status == "ok" else f"  printed: {printed}"))
    sheet = RUNSHEET.read_text(encoding="utf-8")
    print("\nRun-sheet-only numbers (no results file):")
    for label, in_report, in_sheet in RUNSHEET_ONLY:
        ok = mark(in_report) and in_sheet in sheet
        fails += not ok
        print(f"  {label:56s} [{'in run sheet' if ok else 'NOT FOUND'}]")
    loose = sorted({m.group() for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\.?\w*\})", FLAT)
                    if not any(a <= m.start() and m.end() <= b for a, b in spans)}, key=float)
    print(f"\nDecimals in {TEX.name} covered by no check ({len(loose)}): {', '.join(loose) or 'none'}")
    print(f"\n{len(C)} result checks, {len(RUNSHEET_ONLY)} run-sheet checks; {fails} problems")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
