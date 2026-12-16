"""Graphical abstract (2:1) for the journal submission. Numbers are read from the stored results and the beam shapes are the FE eigenvectors.
Run from paper/ (OPENBLAS_NUM_THREADS=1):  python make_graphical_abstract.py   ->  figures/graphical_abstract.pdf and .png"""
import json
import sys
from pathlib import Path

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent))
import flatbeam as F   # first: loads the BLAS runtime
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import CubicHermiteSpline

res = base.parent / "results"
J = lambda p: json.loads(p.read_text())
A = J(res / "prospective/predictions/A_record.json")["cost_s"]["total_charged"]
B = J(res / "prospective/predictions/B_record.json")["cutoffs"]["3.0"]["cost_s"]["total_charged"]
dec = J(res / "prospective/score.json")["decision"]
kA, kB = dec["k_A"], dec["k_B"]
g = J(res / "matched7/G/score.json")
CA, CC = g["costs_cpu_s"]["C_A"], g["costs_cpu_s"]["C_C"]
gs = g["summary_by_grid"][str(g["primary_grid"])]
pA, pC = gs["A7_seed1_passes"], gs["C7_seed1_passes"]

# Coordinates are in display pixels at the journal's 400 x 200 preview size.
mpl.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42,
                     "path.simplify": False})
blue, orange, ink = "#105D90", "#B84316", "#102E43"
fig = plt.figure(figsize=(400 / 72, 200 / 72))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 400), ylim=(200, 0))
ax.axis("off")


def label(x, y, text, size=11, color=ink, align="left", bold=False):
    return ax.text(x, y, text, ha=align, va="center", fontsize=size,
                   color=color, fontweight="bold" if bold else "normal")


label(200, 11, "Static enrichment or trajectory correction?", 16, align="center", bold=True)
label(200, 28, "Nonlinear beam  •  1% error target in each bending mode", 12, align="center")
ax.axhline(39, .02, .98, color=ink, lw=1)
ax.vlines(114, 46, 162, color="#BBCDD6", lw=.8)

# Hermite interpolation reproduces the transverse displacement and rotation
# at every node, including the zero slope and displacement at both clamps.
beam = F.FlatBeam()
nodes = np.linspace(0, F.LENGTH, F.N_ELEMENTS + 1)
x = np.linspace(0, F.LENGTH, 16 * F.N_ELEMENTS + 1)
label(56, 51, "Clamped beam", 12, align="center", bold=True)
for mode, vector, y in zip(F.MODES, beam.phi.T, (84, 117, 150)):
    w, rotation = vector[1::3], vector[2::3]
    curve = CubicHermiteSpline(nodes, w, rotation)
    ends = nodes[[0, -1]]
    np.testing.assert_allclose([curve(ends), curve(ends, 1)], 0, atol=1e-9)
    shape = curve(x)
    label(8, y - 16.5, f"Mode {mode}", 10, bold=True)
    ax.hlines(y, 10, 103, color="#92A8B4", lw=.65, ls="--")
    ax.plot(10 + 93 * x / F.LENGTH, y - 8.5 * shape / np.max(abs(shape)),
            color=blue, lw=1.65)
    ax.vlines([10, 103], y - 6, y + 6, color=ink, lw=2.3)

# A common zero and scale allow direct comparison of all four CPU charges.
scale = 68 / max(A, B, CA, CC)
for y, title, rows in [
    (51, "Fresh initial conditions", [("Static enrichment", A, kA), ("Trajectory correction", B, kB)]),
    (113, "Matched test", [("Seven-dual model", CA, pA), ("With calibration", CC, pC)]),
]:
    label(123, y, title, 12, bold=True)
    label(287, y, "CPU-s", 11, align="center", bold=True)
    label(371, y, "Passes", 11, align="center", bold=True)
    for dy, color, (name, cost, passes) in zip((20, 40), (blue, orange), rows):
        label(123, y + dy, name, 11.5)
        ax.barh(y + dy, cost * scale, left=230, height=11, color=color)
        label(329, y + dy, f"{cost:.0f}", 12, align="right", bold=True)
        label(371, y + dy, f"{passes}/16", 12, align="center", bold=True)
ax.hlines(102, 122, 392, color="#BBCDD6", lw=.8)
ax.axhspan(170, 200, color=ink)
assert pA == pC == 16, "Revisit the conclusion for changed matched results"
label(200, 185, f"Calibration raised CPU cost {CC / CA:.2f}-fold for the same 16 passes.",
      13, "white", "center", True)

out = base / "figures" / "graphical_abstract"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"), dpi=432)
fig.savefig(base / "submission_nd" / "preview_400x200.png", dpi=72)
print("A, B, CA, CC, passes", A, B, CA, CC, kA, kB, pA, pC)
