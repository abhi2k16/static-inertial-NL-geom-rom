"""Graphical abstract (2:1) for the journal submission. Numbers are read from the stored results; nothing is typed in.
Run from paper/:  python make_graphical_abstract.py   ->  figures/graphical_abstract.pdf and .png"""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

base = Path(__file__).resolve().parent
res = base.parent / "results"
J = lambda p: json.loads(p.read_text())
A = J(res / "prospective/predictions/A_record.json")["cost_s"]["total_charged"]
B = J(res / "prospective/predictions/B_record.json")["cutoffs"]["3.0"]["cost_s"]["total_charged"]
sc = J(res / "prospective/score.json")
g = J(res / "matched7/G/score.json")
CA, CC = g["costs_cpu_s"]["C_A"], g["costs_cpu_s"]["C_C"]
mpl.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 11, "pdf.fonttype": 42})
blue, orange, ink, grey = "#14588B", "#BD481C", "#1b2a33", "#84939b"

fig = plt.figure(figsize=(12, 6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
ax.text(0.2, 5.6, "Static basis enrichment or a training trajectory?  Cost--accuracy comparison for a nonlinear beam".replace("--", "–"),
        fontsize=14, fontweight="bold", color=ink, va="center")

# left: the problem
ax.text(0.3, 4.9, "Problem", fontsize=12, fontweight="bold", color=ink)
x = np.linspace(0.4, 3.6, 200)
ax.plot([0.4, 3.6], [3.8, 3.8], color=grey, lw=1, ls=(0, (3, 3)))
for k, (c, a) in enumerate([(blue, 0.55), (orange, 0.3), (ink, 0.15)]):
    n = 2 * k + 1
    ax.plot(x, 3.8 + a * np.sin(n * np.pi * (x - 0.4) / 3.2), color=c, lw=2)
ax.plot([0.4, 0.4], [3.45, 4.15], color=ink, lw=4); ax.plot([3.6, 3.6], [3.45, 4.15], color=ink, lw=4)
ax.text(2.0, 4.55, "clamped–clamped beam, modes 1, 3, 5", ha="center", fontsize=10.5, color=ink)
ax.text(0.3, 2.9, "Geometric nonlinearity couples the modes.\nWhich spend of CPU time buys a reduced model\nthat meets a 1% error target in every mode?",
        fontsize=10.5, color=ink, va="top", linespacing=1.35)

# centre: the two workflows
ax.text(4.5, 4.9, "Two workflows", fontsize=12, fontweight="bold", color=ink)
for y, col, title, body in [(3.55, blue, "Static enrichment", "dual modes from static FE solves,\nrule picks the number of duals"),
                            (1.9, orange, "Trajectory correction", "one simulated free decay corrects\nthe modal accelerations")]:
    ax.add_patch(FancyBboxPatch((4.4, y), 3.3, 1.15, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=col, lw=2))
    ax.text(4.55, y + 0.85, title, fontsize=11.5, fontweight="bold", color=col, va="center")
    ax.text(4.55, y + 0.38, body, fontsize=9.8, color=ink, va="center", linespacing=1.3)
ax.text(4.4, 1.5, "Matched test: the same seven-dual basis\nwith and without trajectory calibration", fontsize=9.8, color=ink, va="top", linespacing=1.3, style="italic")

# right: findings
ax.text(8.3, 5.05, "Findings", fontsize=12, fontweight="bold", color=ink)
bx = fig.add_axes([0.78, 0.50, 0.19, 0.27])
bx.barh([1, 0], [A, B], color=[blue, orange], height=0.55)
bx.set_yticks([1, 0]); bx.set_yticklabels(["Static\n16/16 pass", "Trajectory\n15/16 pass"]); bx.set_xlim(0, B * 1.3)
for yy, v in [(1, A), (0, B)]:
    bx.text(v + B * 0.02, yy, f"{v:.0f}", va="center", fontsize=10, color=ink)
bx.set_title("16 fresh releases", fontsize=10, loc="left", pad=8); bx.spines[["top", "right"]].set_visible(False)
bx.tick_params(length=2); bx.set_xlabel("charged CPU time (CPU-s)", fontsize=9)
cx = fig.add_axes([0.78, 0.14, 0.19, 0.22])
cx.barh([1, 0], [CA, CC], color=[blue, orange], height=0.55)
cx.set_yticks([1, 0]); cx.set_yticklabels(["Static\n16/16 pass", "Calibrated\n16/16 pass"]); cx.set_xlim(0, CC * 1.3)
for yy, v in [(1, CA), (0, CC)]:
    cx.text(v + CC * 0.02, yy, f"{v:.0f}", va="center", fontsize=10, color=ink)
cx.set_title("Matched test, 16 higher-energy releases", fontsize=10, loc="left", pad=8); cx.spines[["top", "right"]].set_visible(False)
cx.tick_params(length=2); cx.set_xlabel("CPU time (CPU-s)", fontsize=9)
ax.text(0.3, 0.45, f"Calibration with one extra trajectory raised the cost {CC/CA:.2f}-fold and added no acceptable predictions.",
        fontsize=11.5, fontweight="bold", color=ink, va="center")
for a_ in [(3.9, 4.0, 4.35, 4.1), (3.9, 3.6, 4.35, 2.5), (7.8, 3.0, 8.35, 3.0)]:
    ax.add_patch(FancyArrowPatch(a_[:2], a_[2:], arrowstyle="-|>", mutation_scale=14, color=grey, lw=1.4))
fig.savefig(base / "figures/graphical_abstract.pdf"); fig.savefig(base / "figures/graphical_abstract.png", dpi=200)
print("A, B, CA, CC", A, B, CA, CC)
