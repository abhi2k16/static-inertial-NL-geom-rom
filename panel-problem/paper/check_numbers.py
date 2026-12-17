"""Run with python check_numbers.py --selftest from this directory."""
from pathlib import Path
import sys
from number_check import num, exact, row, sha256, load_json, run

here = Path(__file__).resolve().parent
root = here.parent
MANUSCRIPT = here / "manuscript.tex"
results = root / "results/panel"


def read(rel):
    return load_json(results / rel)


models = [read(f"models/arm{arm}_model.json") for arm in "AB"]
small, universal = [read(f"models2/v2{arm}_model.json") for arm in "AB"]
hist = read("explore_fresh3/screen_mesh/history_48.json")
u = hist["R35"]["universal"]
gap = max(abs(group["check_pct"]/group["rms_share_pct"]-1)
          for case in hist.values() for group in (case["universal"], case["load_aware"]))
CHECKS = [
    num("reference energy", read("preflight3.json")["E0_J"], r"$E_0=0.04030$~J", 5),
    num("mesh difference", read("qualify/qualify.json")["mesh"]["48_vs_96_k2_20ms"]["strain_eyy"]["total_pct"], r"differed by 3.46\%", 2),
    exact("transferred model", models[0]["coordinates"], 30, "stopped at 30 coordinates"),
    exact("dual count", models[0]["chosen_duals"], 20, "supplied 20 dual coordinates"),
    exact("first condensed force", [models[1][k] for k in ("coordinates","samples","terms")], [40,24600,12300], "24,600 static evaluations for 12,300"),
    exact("library size", universal["n_library"], 175, "remaining 175 cells"),
    exact("universal dimensions", [universal["size"], small["size"]], [64,56], "contained 64 and 56 coordinates"),
    num("R35 signed sum",u["abs_static_share_pct"],r"ratio of 160.5\%",1),
    num("R35 indicator",u["check_pct"],r"indicator was 1.70\%",2),
    num("finite-window discrepancy",gap,r"denominator, was 12.4\%",1,scale=100),
]
for suffix, folder, name, case in [("", "fresh", "I", "R4"), ("2", "fresh2", "II", "R20"), ("3", "fresh3", "III", "R34")]:
    scores = read(folder + "/score.json")
    k = scores["reference_k"]
    def gate(j):
        if suffix == "3":
            return scores["gates"][str(j)]
        return read(f"{folder}/reference/gate_{case}_k{j}_k{j+1}.json")
    first, second = gate(k-1), gate(k)
    CHECKS += [
        sha256("protocol "+name, root/f"protocol_panel{suffix}.md", root/f"panel{suffix}.sha256"),
        exact("criterion "+name,[scores["threshold"],scores["n"]],[14,16],"at least 14 of 16 predictions"),
        exact("weak peaks "+name,scores["weak_releases"],[],"None of the three sets required this exception"),
        exact("qualification "+name,[first["pass"], second["pass"]],[False, True],"The original step failed in each set"),
        row("refinement "+name,[name,second["case"],f"{15.625/2**k:.5f}",f"{first['e_yy_pct']:.3f}",f"{second['e_yy_pct']:.4f}"]),
    ]

s3 = read("fresh3/score.json")
groups = read("fresh3/startstates.json")["cases"]
strips = sorted(k for k, v in groups.items() if v["group"] == "edge strip" and int(k[1:]) % 2)
CHECKS += [
    num("FE cost, Set III (CPU-h)", s3["costs"]["FE_cpu_s"]/3600, "took 164.1~CPU-hours", 1),
    exact("no strategy reached 14", max(s3["summary"][k]["k"] for k in ("V", "L", "C", "V96")) < 14, True, "No strategy reached 14 of 16"),
    exact("flagged regions are the strips", sorted(s3["costs"]["flagged_footprints"]), strips, "exactly the four edge strips"),
]

# ---- Section 5
import numpy as np
med = lambda d, k="error_pct": float(np.median([v[k] for v in d.values()]))
top = lambda d, k="error_pct": max(v[k] for v in d.values())
s1, s2 = read("fresh/score.json"), read("fresh2/score.json")
beam, m40, u64, u56 = s1["arms"]["A"]["releases"], s1["arms"]["B"]["releases"], s2["models"]["B"]["releases"], s2["models"]["A"]["releases"]
L, V, V96 = (s3["rows"][k] for k in ("L", "V", "V96"))
val = models[0]["validation"]
lin = read("explore/linear/summary.json")
misses1 = s1["arms"]["B"]["misses"]
ranked = {n: {f"R{i}": read(f"explore/nonlinear/ranked{n}_R{i}.json") for i in range(1, 17)} for n in (8, 16)}
mesh, bases = read("explore_fresh3/screen_mesh/comparison.json"), read("explore_fresh3/screen_mesh/bases_48.json")
cost, runs = s3["costs"], read("explore_fresh3/runs_score.json")["rows"]
strip = read("explore_fresh3/strip_mesh/comparison.json")["results"]
proj = read("explore_fresh3/projection.json")["cases"]
k20 = read("fresh2/reference_sensitivity_R20.json")["model_B_error_pct_vs_reference_k"]
pairs = [V[k]["error_pct"] - L[k]["error_pct"] for k in L]


def size_at(region, pool):
    A = np.load(results / f"explore_fresh3/screen_mesh/A_48_{region}.npz")["A"]
    o = np.r_[np.arange(40), 40 + np.argsort(-np.abs(A[40:pool]), kind="stable")]
    return int(np.argmax(np.cumsum(A[o]**2) >= (1 - 1e-4) * (A**2).sum()) + 1)


CHECKS += [
    num("I beam min", min(v["error_pct"] for v in beam.values()), r"ranged from 14.1\%", 1), num("I beam max", top(beam), r"to 72.0\%", 1),
    num("I beam median", med(beam), r"median of 27.0\%", 1), num("I beam centre", med(beam, "center_pct"), r"median error of 13.5\%", 1),
    num("static w", val["20"]["median_inplane_w_membrane_bending"][1], r"was 2.95\%", 2, scale=100),
    num("static membrane", val["20"]["median_inplane_w_membrane_bending"][2], r"but 47.9\%", 1, scale=100),
    num("criterion 20", val["20"]["metric"], "from 0.479", 3), num("criterion 21", val["21"]["metric"], "to 0.447", 3),
    num("criterion fall", 1 - val["21"]["metric"]/val["20"]["metric"], r"decrease of 6.8\%", 1, scale=100),
    exact("I 40 modes", [s1["arms"]["A"]["k"], s1["arms"]["B"]["k"]], [0, 11], "met the tolerance on 11 of 16 cases, with a median"),
    num("I 40 median", med(m40), r"median error of 0.29\% and", 2), num("I 40 max", top(m40), r"largest error of 2.79\%", 2),
    exact("I 40 misses", misses1, ["R4", "R11", "R12", "R13", "R14"], "were R4, R11, R12, R13 and R14"),
    num("linear, misses", min(r["lin_hist_err_pct"] for r in lin["rows"] if r["case"] in misses1), r"at least 1.16\%", 2),
    num("linear, passes", max(r["lin_hist_err_pct"] for r in lin["rows"] if r["case"] not in misses1), r"at or below 0.67\%", 2),
    num("linear correlation", lin["spearman_lin_hist_vs_nonlin"], "two errors was 0.95", 2),
    num("nonlinearity min", min(r["fe_linear_vs_nonlinear_pct"] for r in lin["rows"]), r"differed by 14\%", 0), num("nonlinearity max", max(r["fe_linear_vs_nonlinear_pct"] for r in lin["rows"]), r"to 70\%", 0),
    exact("added modes", [sum(v["error_pct"] < 1 for v in ranked[n].values()) for n in (8, 16)], [14, 16], "With 8 added modes 14 cases met the tolerance, and with 16 added modes all 16 did"),
    num("16 added, max", top(ranked[16]), r"largest error of 0.85\%", 2),
    num("II median", med(u64), r"The median error was 0.29\%", 2), num("R19", u64["R19"]["error_pct"], r"R19 at 1.32\%", 2), num("R20", u64["R20"]["error_pct"], r"R20 at 1.67\%", 2),
    num("II others", max(v["error_pct"] for k, v in u64.items() if k not in ("R19", "R20")), r"at most 0.49\%", 2),
    exact("II counts", [s2["models"]["B"]["k"], s2["models"]["A"]["k"], s2["models"]["A"]["misses"]], [14, 14, ["R19", "R20"]], "missed the same two"),
    exact("II baselines", [s2["baselines"][f"first-protocol Arm {a}"]["k_below_1pct"] for a in "BA"], [4, 0], "passed 4 cases and the transferred rule none"),
    num("R20 steps min", min(k20.values()), r"error was 1.66\%", 2), num("R20 steps max", max(k20.values()), r"to 1.67\% against", 2),
    exact("II other components", [sum(v[k] < 1 for v in u64.values() if v["error_pct"] < 1) for k in ("e_xx_pct", "g_xy_pct")], [9, 7], "9 also had an error below 1"),
    num("R34", L["R34"]["error_pct"], r"R34 at 1.18\%, R37", 2, number=1.18), num("R37", L["R37"]["error_pct"], r"R37 at 1.63\%", 2), num("R38", L["R38"]["error_pct"], r"R38 at 2.18\%", 2), num("R33", L["R33"]["error_pct"], r"R33 at 0.82\%", 2),
    num("R34 reference", s3["reference_uncertainty_gate_e_yy_pct"], r"changed by 0.098\%", 3),
    exact("III counts", [s3["summary"][k]["k"] for k in ("L", "V", "V96")], [13, 10, 12], "passed 10 and the universal basis with 96 coordinates passed 12"),
    exact("III groups", s3["summary"]["L"]["groups"]["edge strip"], {"meets": 5, "of": 8}, "passed 5 of 8 edge-strip cases and all 8 others"),
    exact("III paired", sum(x > 0 for x in pairs), 14, "in 14 of 16 cases"), num("III median V", med(V), r"fell from 0.56\%", 2), num("III median L", med(L), r"to 0.33\%", 2),
    num("outside pool R45", bases["outside_200_pct"]["R45"], r"amount to 0.06\%", 2), num("outside pool R37", bases["outside_200_pct"]["R37"], r"amount to 5.98\%", 2),
    num("rho V", s3["predictor"]["V"]["spearman_metric_vs_error"], "indicator and error was 0.95", 2), num("rho L", s3["predictor"]["L"]["spearman_metric_vs_error"], "universal and 0.80", 2),
    num("rho regions V", mesh["region_spearman"]["universal"], "it was 0.95", 2), num("rho regions L", mesh["region_spearman"]["load_aware"], "and 0.76 (exploratory)", 2),
    exact("false flag, 40 modes", bases["40 lowest, Sets I and II, N200"]["counts"], [17, 0, 1, 14], "one false flag among the 15 predictions"),
    num("V96 R37 indicator", bases["indicator"]["universal 96, N200"]["R37"], r"indicator of 0.54\%", 2), num("V96 R37 400", bases["indicator"]["universal 96, N400"]["R37"], r"rose to 6.00\%", 2),
    num("V96 R37", V96["R37"]["error_pct"], r"errors of 1.54\%", 2), num("V96 R38", V96["R38"]["error_pct"], r"and 2.07\%", 2),
    num("mesh change", mesh["flag_changes_48_to_96"]["universal/P200"]["largest_relative_change_pct"], r"at most 8.2\%", 1),
    num("R43 coarse", mesh["flag_changes_48_to_96"]["universal/P200"]["values_48"][5], r"from 0.960\%", 3), num("R43 fine", mesh["flag_changes_48_to_96"]["universal/P200"]["values_96"][5], r"to 1.011\%", 3),
    num("mesh history R33", strip["R33"]["linear"]["400"]["rms_pct"], r"differed by 10\%", 0), num("mesh history R37", strip["R37"]["linear"]["400"]["rms_pct"], r"and 31\% of the peak", 0),
    num("cost C", cost["totals_cpu_s"]["C"]/3600, "at 2.62", 2), num("cost L", cost["totals_cpu_s"]["L"]/3600, "instead of 3.82", 2), num("saving", 1 - cost["totals_cpu_s"]["C"]/cost["totals_cpu_s"]["L"], r"reduction of 31\%", 0, scale=100),
    num("screening", cost["screening_cpu_s"], "took 29~CPU-s", 0), num("cost V", cost["totals_cpu_s"]["V"]/3600, "cost 0.98~CPU-hours", 2), num("cost V96", cost["totals_cpu_s"]["V96"]/3600, "at 4.62~CPU-hours", 2),
    num("FE over C", cost["speed_up_vs_FE"]["C"], "or 63 times", 0), num("other references", sum(cost["qualification_and_unused_reference_cpu_s"].values())/3600, "further 60~CPU-hours", 0),
    exact("sizes", [size_at("R33", 200), size_at("R33", 400), size_at("R37", 400)], [93, 82, 91], "at 93 coordinates with 200 candidate modes and at 82 with 400"),
    num("R33/34 at 96", max(runs[f"L96_{n} {c}"]["e_yy_pct"] for n in (200, 400) for c in ("R33", "R34")), r"at most 0.82\%", 2),
    num("R37 64/400", runs["L64_400 R37"]["e_yy_pct"], r"errors of 1.07\%", 2), num("R38 64/400", runs["L64_400 R38"]["e_yy_pct"], r"and 1.53\%. With", 2),
    num("R37 96/400", runs["L96_400 R37"]["e_yy_pct"], r"fell to 0.46\%", 2), num("R38 96/400", runs["L96_400 R38"]["e_yy_pct"], r"and 0.61\%", 2),
    num("R37 projection", np.sqrt(np.mean(np.square(proj["R37"]["proj"]["all200"]))), r"errors of 1.53\%", 2), num("R38 projection", np.sqrt(np.mean(np.square(proj["R38"]["proj"]["all200"]))), r"and 1.95\% of the peak", 2),
]
for name, key in (("Universal, 64 (prespecified) & III & 200", "universal 64, Set III, N200"), ("Load-aware, 64 (prespecified) & III & 200", "load-aware 64, Set III, N200"),
                  ("Lowest 40 modes & I, II & 200", "40 lowest, Sets I and II, N200"), ("Universal, 64 & II & 200", "universal 64, Set II, N200"), ("Universal, 96 & III & 200", "universal 96, Set III, N200"),
                  ("Universal, 64 & III & 400", "universal 64, Set III, N400"), ("Load-aware, 64 & III & 400", "load-aware 64, Set III, N400"), ("Universal, 96 & III & 400", "universal 96, Set III, N400")):
    CHECKS.append(row("indicator table: " + key, [name, *bases[key]["counts"]]))
assert [[s3["predictor"][a]["table"][k] for k in ("flag_miss", "noflag_miss", "flag_pass", "noflag_pass")] for a in "VL"] == [bases["universal 64, Set III, N200"]["counts"], bases["load-aware 64, Set III, N200"]["counts"]]

# Exploratory linear comparison in Section 5 and the paired interpretation in Section 6.
participation = read("explore_fresh3/screen_mesh/participation_comparison.json")["regions"]
assert set(participation) == set(hist) and len(participation) == 8
matrix = []
ratios = []
for region, record in participation.items():
    matrix.append([record[key][measure] for measure in ("indicator", "peak_scaled")
                   for key in ("smpf", "amplitude", "strain")])
    np.testing.assert_allclose(record["strain"]["peak_scaled"], hist[region]["load_aware"]["peak_normalized_pct"], rtol=1e-7)
    for tag, method in (("V","universal"), ("L","load_aware")):
        pair = [s3["rows"][tag][f"R{int(region[1:])+j}"] for j in (0,1)]
        ratios.append(max(x["error_pct"] for x in pair) / hist[region][method]["peak_normalized_pct"])
for key, vals in zip([*participation, "Median"], [*matrix, np.median(matrix, axis=0)]):
    CHECKS.append(row("participation " + key, [key, *[f"{v:.3f}" for v in vals]]))
peak_ratios = [v["full_rms_over_peak"] for v in hist.values()]
CHECKS += [
    exact("finite-window ordering", all(x[5] < min(x[3:5]) for x in matrix), True,
          "relative to both alternatives in all eight regions"),
    num("paired minimum", min(ratios), "ratio ranged from 1.25", 2),
    num("paired maximum", max(ratios), "1.25 to 7.14", 2),
    num("linear RMS/peak minimum", min(peak_ratios), "strain was only 0.30", 2),
    num("linear RMS/peak maximum", max(peak_ratios), "0.30 to 0.43", 2),
    exact("40 modes across sets", [s1["arms"]["B"]["k"],s2["baselines"]["first-protocol Arm B"]["k_below_1pct"]],
          [11,4], "passed 11 of 16 cases in Set I and 4 of 16 in Set II"),
    exact("misses with accurate centre",sum(not r["meets"] and r["center_pct"] <= 1
          for a in ("V","L") for r in s3["rows"][a].values()),0,
          r"every strain miss coincided with a centre-displacement error above 1\%"),
]

# ---- Abstract, Conclusions, Appendix B
CHECKS += [
    exact("abstract, I", [s1["arms"]["A"]["k"], s1["arms"]["B"]["k"]], [0, 11], "met the tolerance in no case and the lowest 40 modes in 11"),
    exact("abstract, II", s2["models"]["B"]["k"], 14, "met it in 14 cases, which is exactly the required number"),
    exact("abstract, III", s3["primary"]["k_L"], 13, "met it in 13 cases and therefore failed the criterion"),
    exact("abstract, false flags", [s3["predictor"][a]["table"]["flag_pass"] for a in "VL"], [2, 1], "with two and one false flags"),
    num("abstract, saving", 1 - cost["totals_cpu_s"]["C"]/cost["totals_cpu_s"]["L"], r"complete rebuilding at 31\% lower cost, although neither", 0, scale=100),
    exact("conclusions, 96", [bases[f"universal 96, Set III, N{n}"]["counts"] for n in (200, 400)], [[2, 2, 0, 12], [4, 0, 0, 12]], "With 400 modes it classified the predictions of that basis correctly"),
    num("conclusions, saving", 1 - cost["totals_cpu_s"]["C"]/cost["totals_cpu_s"]["L"], r"complete rebuilding at 31\% lower", 0, scale=100),
]
for folder, name in (("fresh", "I"), ("fresh2", "II"), ("fresh3", "III")):
    cases = read(folder + "/startstates.json")["cases"]
    for i, k in enumerate([k for k in cases if int(k[1:]) % 2]):
        o = f"R{int(k[1:]) + 1}"
        area = " and ".join("$[%d,%d]\\times[%d,%d]$" % tuple(round(x * 48) for x in b) for b in cases[k]["boxes"])
        CHECKS.append(row(f"load {k}", [f"{k}, {o}", area, f"{cases[k]['energy_E0']:.1f}", f"{abs(cases[k]['resultant_N']):.1f}", f"{abs(cases[o]['resultant_N']):.1f}"]))

# ---- review revisions
rg = read("explore_fresh3/review/regions.json"); pk = read("explore_fresh3/review/peaks.json"); ld = read("explore_fresh3/review/loads.json"); po = read("explore_fresh3/review/pools.json")
mv = [k for k in pk if k.startswith("V ") and pk[k]["history"] >= 1]; ml = [k for k in pk if k.startswith("L ") and pk[k]["history"] >= 1]
mp = lambda a: max(abs(v["peak_abs"]) for k, v in pk.items() if k.startswith(a + " ")); mi = lambda a: max(v["largest_instant"] for k, v in pk.items() if k.startswith(a + " "))
mk = lambda r: read(f"explore_fresh3/models/{r}_model.json")["cpu_s"]
CHECKS += [
    row("by region, universal", ["Universal, 64, by region", "III", 200, *rg["universal 64, Set III, N200"]["counts"]]), row("by region, load-aware", ["Load-aware, 64, by region", "III", 200, *rg["load-aware 64, Set III, N200"]["counts"]]),
    num("peak error V", mp("V"), r"was 2.7\% for the universal", 1), num("peak error L", mp("L"), r"and 1.7\% for the load-aware", 1),
    exact("peak misses", [len(mv), sum(abs(pk[k]["peak_abs"]) < 1 for k in mv), sum(abs(pk[k]["peak_abs"]) < 1 for k in ml), len(ml)], [6, 3, 2, 3], "Of the 6 cases that the universal basis missed, 3 had a peak error below 1\\%, and the same held for 2 of the 3 misses"),
    num("instant error V", mi("V"), r"was much larger, 15.2\%", 1), num("instant error L", mi("L"), r"and 7.4\% of the reference peak", 1),
    exact("pool decisions V", [po["decisions_by_region"][f"V N{n}"] for n in (300, 400, 1200)], [[3, 0, 2, 3]] * 3, "did not change between 300 and 1200 modes"),
    exact("pool decisions V96", [po["decisions_by_region"]["V96 N200"], po["decisions_by_region"]["V96 N250"]], [[1, 1, 0, 6], [2, 0, 0, 6]], "R37 for the 96-coordinate basis, which was already flagged with 250 modes"),
    num("V96 R37 at 250", po["regions"]["R37"]["V96"]["250"], r"(2.74\%)", 2),
    num("R43 at 250", po["regions"]["R43"]["V"]["250"], r"(1.01\% to 1.19\%)", 2, number=1.01), num("R43 at 1200", po["regions"]["R43"]["V"]["1200"], r"(1.01\% to 1.19\%)", 2, number=1.19),
    exact("pool L", all(po["decisions_by_region"][f"L N{n}"] == [2, 0, 0, 6] for n in po["pools"]), True, "no decision changed at any pool size"),
    num("selection 200", read("models3/L_R33_model.json")["cpu_s"]["selection_and_ranking"] * 0 + read("explore_fresh3/models/L96_200_R33_model.json")["cpu_s"]["selection_and_ranking"], r"from 26 to 59~s", 0, number=26),
    num("selection 400", read("explore_fresh3/models/L96_400_R33_model.json")["cpu_s"]["selection_and_ranking"], r"from 26 to 59~s", 0, number=59),
    num("cubic 64", mk("L64_400_R37")["cubic"], r"(1\,233 to 3\,651~s", 0, number=1233), num("cubic 96", mk("L96_400_R33")["cubic"], r"(1\,233 to 3\,651~s", 0, number=3651),
    exact("candidate loads", [sum(o["kind"] == "edge strip" for o in ld), sum(o["kind"] == "edge strip" and o["N400"] > 1 for o in ld), sum(o["kind"] == "interior" for o in ld), sum(o["kind"] == "interior" and o["N400"] > 1 for o in ld), sum(o["kind"] == "interior" and o["N400"] > 1.5 for o in ld)], [696, 696, 866, 225, 70],
          "for 696 candidate strips of 2 to 4 elements width along the four edges and 866 interior rectangles. All 696 strips were flagged"),
]

if __name__ == "__main__":
    sys.exit(run(__file__, selftest="--selftest" in sys.argv, coverage="--coverage" in sys.argv, quiet="--quiet" in sys.argv))

