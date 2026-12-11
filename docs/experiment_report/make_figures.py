"""New figures for the experiment report (reads saved results only; no FE or ROM runs).

    python make_figures.py

timeline.pdf        study chronology, 24 November - 11 December 2026, colored by status
panel_results.pdf   panel transfer test: (a) frozen arms per release; (b) exploratory enriched condensed models

Colors: reference categorical slots 1-4 (adjacent bars only; every bar is also labeled in text) and the reference
sequential blue ramp for the ordered basis size.
"""
import datetime as dt
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
PANEL = HERE.parents[1] / "panel-problem" / "results" / "panel"
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
STATUS = {"verification": "#257de0", "development": "#f47230", "confirmatory": "#00b894", "exploratory": "#f2a600"}
RAMP = {40: "#9dc8f7", 48: "#519ced", 56: "#2370cd", 64: "#0e3d7e"}
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})

# (group, label, first day, last day, status); days inclusive; status "frozen" = protocol frozen, not run
STUDIES = [
    ("Earlier", "E1 Four-ROM feasibility comparison (He et al. beam)", "2026-11-24", "2026-11-27", "exploratory"),
    ("Earlier", "E2 Mixture benchmark: reference gates (Stage 0)", "2026-11-29", "2026-11-29", "verification"),
    ("Earlier", "E3 Mixture benchmark: fits and selection (Stage 1)", "2026-11-30", "2026-11-30", "development"),
    ("Earlier", "E4 Mixture benchmark: held-out test and correction", "2026-11-30", "2026-11-30", "confirmatory"),
    ("Earlier", "E5 Mixture benchmark: independent reproduction", "2026-12-03", "2026-12-03", "verification"),
    ("Earlier", "E6 Curved beam: rise sweep and reference gates", "2026-12-03", "2026-12-03", "verification"),
    ("Earlier", "E7 Curved beam: fits and held-out test", "2026-12-04", "2026-12-04", "confirmatory"),
    ("Earlier", "E8 Residual error indicator (retrospective)", "2026-12-06", "2026-12-06", "confirmatory"),
    ("Earlier", "E9 Training-design pilot: screening, headroom, transfer", "2026-12-06", "2026-12-07", "development"),
    ("Beam", "B1 Stage 0: reproduction of the archive", "2026-12-07", "2026-12-07", "verification"),
    ("Beam", "B2 Stage 1: inertia, static refinement, purchases", "2026-12-07", "2026-12-07", "development"),
    ("Beam", "B3 Stage 2: coverage, R4 failure, Amendment 1", "2026-12-07", "2026-12-08", "development"),
    ("Beam", "B4 Stage 3: preregistered evaluation (E1-E16)", "2026-12-08", "2026-12-08", "confirmatory"),
    ("Beam", "B5 M2 baseline, static ranges, hybrids", "2026-12-08", "2026-12-09", "exploratory"),
    ("Beam", "B6 E5/E8 diagnosis and seven duals", "2026-12-09", "2026-12-09", "exploratory"),
    ("Beam", "B7 Prospective comparison (F1-F16)", "2026-12-09", "2026-12-09", "confirmatory"),
    ("Panel", "P1 Element, solver and reference qualification", "2026-12-09", "2026-12-10", "verification"),
    ("Panel", "P2 Rule port and condensed models (development)", "2026-12-10", "2026-12-10", "development"),
    ("Panel", "P3 Transfer test (R1-R16), with amendment 1", "2026-12-10", "2026-12-11", "confirmatory"),
    ("Panel", "P4 Span diagnosis, enrichment, rule v2", "2026-12-11", "2026-12-11", "exploratory"),
    ("Panel", "P5 Second protocol (R17-R32): frozen, not run", "2026-12-11", "2026-12-11", "frozen"),
]


def timeline():
    day0 = dt.date(2026, 11, 24)
    days = lambda s: (dt.date.fromisoformat(s) - day0).days
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    n = len(STUDIES)
    for i, (group, label, a, b, status) in enumerate(STUDIES):
        y = n - 1 - i
        x0, w = days(a), days(b) - days(a) + 1
        if status == "frozen":
            ax.barh(y, w, left=x0, height=0.62, color="white", edgecolor=MUTED, hatch="////", lw=0.8)
        else:
            ax.barh(y, w, left=x0, height=0.62, color=STATUS[status], edgecolor="white", lw=2)
        ax.text(-0.4, y, label, ha="right", va="center", fontsize=6.8, color=INK)
    for y_sep in (n - 9.5, n - 16.5):
        ax.axhline(y_sep, color=GRID, lw=0.8)
    for y, g in ((n - 4.5, "Earlier studies"), (n - 12.5, "Flat beam"), (n - 18.5, "Panel")):
        ax.text(19.2, y, g, rotation=-90, ha="center", va="center", fontsize=7, color=MUTED)
    ticks = list(range(0, 18, 1))
    ax.set_xticks([t + 0.5 for t in ticks], [(day0 + dt.timedelta(t)).strftime("%d\n%b") for t in ticks], fontsize=6)
    ax.set_xlim(0, 18.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(True, axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=STATUS[k]) for k in STATUS]
    handles.append(plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=MUTED, hatch="////"))
    ax.legend(handles, ["verification", "development", "confirmatory", "exploratory", "frozen, not run"], frameon=False, ncol=5,
              fontsize=6.5, loc="upper center", bbox_to_anchor=(0.2, -0.09))
    fig.subplots_adjust(left=0.47, right=0.97, top=0.98, bottom=0.12)
    fig.savefig(FIG / "timeline.pdf")
    fig.savefig(FIG / "timeline.png")


def panel_results():
    score = json.loads((PANEL / "fresh" / "score.json").read_text())["arms"]
    names = [f"R{i}" for i in range(1, 17)]
    a = [score["A"]["releases"][r]["error_pct"] for r in names]
    b = [score["B"]["releases"][r]["error_pct"] for r in names]
    ex = PANEL / "explore"
    size = {
        40: b,
        48: [json.loads((ex / "nonlinear" / f"ranked8_{r}.json").read_text())["error_pct"] for r in names],
        56: [json.loads((ex / "nonlinear" / f"ranked16_{r}.json").read_text())["error_pct"] for r in names],
        64: [json.loads((ex / "cubic" / f"pred_ranked24_{r}.json").read_text())["error_pct"] for r in names],
    }
    x = np.arange(16)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    ax = axes[0]
    ax.plot(x, a, "s", color="#257de0", ms=5, label="Arm A: beam static rule (20 duals)")
    ax.plot(x, b, "o", color="#f47230", ms=5, label="Arm B: 40-mode condensed model")
    ax.set_title("(a) Frozen transfer test (confirmatory)", loc="left", fontsize=7.5)
    ax = axes[1]
    for k, (n, vals) in enumerate(size.items()):
        ax.plot(x + (k - 1.5) * 0.15, vals, "o", color=RAMP[n], ms=4.2,
                label=f"{n} coordinates" + (" (= Arm B)" if n == 40 else ""))
    ax.set_title("(b) Enriched condensed models (exploratory)", loc="left", fontsize=7.5)
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_xticks(x, names, fontsize=5.8)
        ax.grid(True, axis="y", color=GRID, lw=0.4)
        ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    axes[0].set_ylabel("Patch strain error, own peak (%)")
    axes[0].text(15.4, 1.12, "1% tolerance", ha="right", fontsize=6, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "panel_results.pdf")
    fig.savefig(FIG / "panel_results.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    timeline()
    panel_results()
    print("written to", FIG)
