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

if __name__ == "__main__":
    sys.exit(run(__file__, selftest="--selftest" in sys.argv, coverage="--coverage" in sys.argv, quiet="--quiet" in sys.argv))

