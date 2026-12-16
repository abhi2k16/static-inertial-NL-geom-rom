"""Graphical abstract (2:1) for the journal submission: two workflows side by side, the outcome of each, and the key result.
Numbers come from the stored results; the beam shapes are FE eigenvectors and the decay and its state-space cloud are the stored training decay.
Run from paper/ (OPENBLAS_NUM_THREADS=1):  python make_graphical_abstract.py   ->  figures/graphical_abstract.pdf/.png/.svg, submission_nd/preview_400x200.png"""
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
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from scipy.interpolate import CubicHermiteSpline

res = base.parent / "results"
J = lambda p: json.loads(p.read_text())
A = J(res / "prospective/predictions/A_record.json")["cost_s"]["total_charged"]
B = J(res / "prospective/predictions/B_record.json")["cutoffs"]["3.0"]["cost_s"]["total_charged"]
dec = J(res / "prospective/score.json")["decision"]
kA, kB, ratio, crossover = dec["k_A"], dec["k_B"], dec["ratio_cA_over_cB"], dec["break_even_predictions"]
record = J(res / "prospective/predictions/A_record.json")
chosen = record["chosen_duals"]
n = len(J(res / "prospective/score.json")["releases"])
assert kA == n == 16 and chosen == 7 and A < B, "Review the conclusion if the results change"
decay = np.load(res / "stage1/purchase/P4.npz")

navy, teal, green, orange, ink = "#1a365d", "#116c80", "#18734b", "#ac4615", "#24374a"
mpl.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none",
                     "path.simplify": False})
fig = plt.figure(figsize=(400 / 72, 200 / 72))
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 400), ylim=(200, 0))
ax.axis("off")


def text(x, y, s, size=10, color=ink, ha="center", bold=False):
    return ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=color,
                   fontweight="bold" if bold else "normal", zorder=7)


def badge(x, passes, cost, color, tint, accent):
    ax.add_patch(FancyBboxPatch((x, 128), 84, 26, boxstyle="round,pad=0,rounding_size=5",
                                fc=color, ec="none"))
    text(x+42, 141, f"{passes}/{n} pass", 12.6, "white", bold=True)
    ax.add_patch(FancyBboxPatch((x+88, 128), 92, 26, boxstyle="round,pad=0,rounding_size=5",
                                fc=tint, ec="none"))
    text(x+134, 141, f"{cost/3600:.3f} CPU-h", 11.5, accent, bold=True)


text(100, 12, "Static basis enrichment", 13.6, navy, bold=True)
text(300, 12, "Trajectory correction", 13.6, navy, bold=True)
ax.vlines(200, 6, 154, color="#cbd5e0", lw=.9)
ax.add_patch(Circle((200, 60), 10, fc="white", ec=navy, lw=1, zorder=6))
text(200, 60, "VS", 8.5, navy, bold=True)

# Exact nodal displacement and rotation for each retained bending mode.
beam = F.FlatBeam()
nodes = np.linspace(0, F.LENGTH, F.N_ELEMENTS + 1)
x = np.linspace(0, F.LENGTH, 16 * F.N_ELEMENTS + 1)
for j, mode in enumerate(F.MODES):
    left = 15 + 60*j
    text(left+25, 29, f"Mode {mode}", 9, navy)
    v = beam.phi[:, j]
    spline = CubicHermiteSpline(nodes, v[1::3], v[2::3])
    ends = nodes[[0, -1]]
    np.testing.assert_allclose([spline(ends), spline(ends, 1)], 0, atol=1e-9)
    w = spline(x)
    ax.hlines(46, left, left+50, lw=.55, ls="--", color="#91a9bd")
    ax.plot(left + 50*x/F.LENGTH, 46 - 7*w/np.max(abs(w)), color=teal, lw=1.4)
    ax.vlines([left, left+50], 40, 52, color=navy, lw=2)

# Sample the actual seventh dual, magnifying each component separately for visibility.
basis = np.load(res / "prospective/predictions/A_basis.npz")["b"]
np.testing.assert_allclose(abs(basis[:, :3]), abs(beam.phi[beam.free]), atol=1e-6)
dual = np.zeros(beam.n_dof)
dual[beam.free] = basis[:, len(F.MODES)+chosen-1]
u, w = dual[0::3], dual[1::3]
ax.add_patch(plt.Rectangle((19, 66), 162, 4, fc="#e6eef6", ec=navy, lw=.75))
for xe in (14, 181):
    ax.add_patch(plt.Rectangle((xe, 59), 5, 18, hatch="////", ec=navy, fc="white", lw=.65))
for i in (4, 10, 15, 20, 25, 30, 36):
    xi = 19 + 162*i/F.N_ELEMENTS
    dx, dy = 13*u[i]/abs(u).max(), -19*w[i]/abs(w).max()
    ax.add_patch(FancyArrowPatch((xi, 68), (xi+dx, 68+dy), arrowstyle="-|>",
                                mutation_scale=6, shrinkA=0, shrinkB=0, color=green, lw=1.3))
# A projection of the P4 training data, not the full six-coordinate coverage rule.
t, q, qd = decay["t"], decay["q"][:, 0], decay["qdot"][:, 0]
u, v = q/abs(q).max(), qd/abs(qd).max()
text(256, 29, "Mode 1 decay", 9.5, navy)
text(348, 29, "Phase portrait", 9.5, navy)
ax.hlines(57, 217, 295, color="#a0aec0", lw=.65)
ax.plot(217+78*t/t[-1], 57-19*u, color=navy, lw=1.15)
ax.hlines(57, 313, 383, color="#a0aec0", lw=.65)
ax.vlines(348, 36, 78, color="#a0aec0", lw=.65)
ax.plot(348+31*u, 57-19*v, color=orange, lw=.85)
for left, color, lines in [
    (10, green, ["Static FE solves yield dual modes", f"Static validation selects {chosen} duals", "No FE trajectory needed"]),
    (210, orange, ["Select one FE decay by coverage", "Fit modal acceleration corrections", "Apply only to covered cases"]),
]:
    for row, line in enumerate(lines):
        y = 89 + 13*row
        ax.add_patch(Circle((left+3, y), 1.65, fc=color, ec="none"))
        text(left+10, y, line, 10.25, ha="left")

badge(10, kA, A, green, "#e0f3f2", teal)
badge(210, kB, B, orange, "#fff0e6", orange)
ax.axhspan(159, 200, color="#e6f3f3", lw=0)
text(200, 168, "Static enrichment kept all 16 cases below 1% modal error", 11, navy, bold=True)
text(200, 181, f"at {ratio:.0%} of the trajectory workflow’s CPU cost for this beam.", 11, navy, bold=True)
text(200, 193, f"Estimated crossover ≈ {crossover:.0f} predictions with explicit integration and no new screening.", 9)

out = base / "figures" / "graphical_abstract"
for ext in (".pdf", ".png", ".svg"):
    fig.savefig(out.with_suffix(ext), dpi=432)
fig.savefig(base / "submission_nd" / "preview_400x200.png", dpi=72)
print("Passes, CPU seconds, ratio, crossover:", kA, kB, A, B, ratio, crossover)
