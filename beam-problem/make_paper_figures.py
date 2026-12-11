"""Figures for paper/manuscript.tex from saved results (no FE runs; Fig. 3 regenerates reduced histories only).

    python make_paper_figures.py

Fig. 1  releases meeting 1% vs charged CPU-hours: (a) archived E1-E16, (b) fresh F1-F16.
Fig. 2  worst own-peak error per fresh release, Arms A and B.
Fig. 3  E8 mode-5 history (last 10 ms) and error: FE, M2 (6 duals), M2 (7 duals), S0+I+P4.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import flatbeam as F
import rom as R
import stage1 as S1
import stage3 as S3
import stage3_m2 as M
import stage3_m2_duals as D

HERE = Path(__file__).resolve().parent
FIG = HERE / "paper" / "figures"
RES = HERE / "results"
INK, GRID = "#222222", "#d9d9d9"
BLUE, VERM, GREEN, ORANGE, GRAY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#7f7f7f"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "savefig.dpi": 300})


def fig1():
    ev = json.loads((RES / "stage3" / "evaluation.json").read_text())
    sc = json.loads((RES / "prospective" / "score.json").read_text())["decision"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    ax = axes[0]
    for arm, color, label in (("D", ORANGE, "Fixed arm D (trajectory regression)"), ("SID", GRAY, "Fixed arm SID (S0+I+D)")):
        c = ev["arms"][arm]["curve"]
        ax.step([p["cost_h"] for p in c], [p["below_tol"] for p in c], where="post", color=color, label=label)
    ax.plot(0.217, 16, "o", color=VERM, ms=6, label="Frozen trajectory rule (P4)")
    ax.plot(0.141, 14, "s", color=BLUE, ms=6, label="M2, 6 duals (static only)")
    ax.plot(0.153, 16, "s", mfc="white", mec=BLUE, mew=1.5, ms=6, label="M2, 7 duals (post hoc)")
    ax.plot(0.127, 16, "^", mfc="white", mec=GREEN, mew=1.5, ms=6, label="M2 + mode 7 (post hoc)")
    ax.set_title("(a) Archived releases E1-E16", loc="left", fontsize=8)
    ax = axes[1]
    ax.plot(sc["c_A_h"], sc["k_A"], "s", color=BLUE, ms=6, label=f"Arm A: static rule ({sc['k_A']}/16)")
    ax.plot(sc["c_B_h"], sc["k_B"], "o", color=VERM, ms=6, label=f"Arm B: trajectory rule ({sc['k_B']}/16)")
    ax.set_title("(b) Fresh releases F1-F16 (prospective)", loc="left", fontsize=8)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(0.05, 2.0)
        ax.set_ylim(-0.5, 17)
        ax.set_yticks(range(0, 17, 2))
        ax.axhline(14, color=GRID, lw=1, zorder=0)
        ax.grid(True, color=GRID, lw=0.5, alpha=0.6)
        ax.set_xlabel("Charged cost (CPU-hours)")
    axes[0].set_ylabel("Releases with all modes below 1%")
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        handles += h
        labels += l
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles, labels, frameon=False, fontsize=6.5, ncol=4, loc="lower center")
    fig.savefig(FIG / "fig_cost_accuracy.pdf")
    fig.savefig(FIG / "fig_cost_accuracy.png")


def fig2():
    s = json.loads((RES / "prospective" / "score.json").read_text())["releases"]
    names = list(s)
    x = np.arange(len(names))
    a = [max(s[n]["A"]["k3"]["own_peak_pct"]) for n in names]
    b = [max(s[n]["B"]["k3"]["own_peak_pct"]) for n in names]
    o = [max(s[n]["S0+I"]["k3"]["own_peak_pct"]) for n in names]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    ax.plot(x, o, "_", color=GRAY, ms=10, mew=1.5, label="S0+I (start model of Arm B)")
    ax.plot(x - 0.12, b, "o", color=VERM, ms=5, label="Arm B: trajectory rule")
    ax.plot(x + 0.12, a, "s", color=BLUE, ms=5, label="Arm A: static rule")
    ax.axhline(1.0, color=INK, lw=0.8, ls="--")
    ax.text(len(names) - 0.5, 1.07, "1% tolerance", ha="right", va="bottom", fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(x, names)
    ax.set_ylabel("Worst own-peak error (%)")
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(FIG / "fig_prospective_releases.pdf")
    fig.savefig(FIG / "fig_prospective_releases.png")


def fig3():
    op = M.Operators(F.FlatBeam())
    beam = op.beam
    case = S3.case("E8")
    ref = np.load(S3.OUT / "reference" / "E8_k3.npz")["q"][:, M.S0.COLS]
    u0, v0 = beam.case_state(case)
    models = {}
    st = np.load(RES / "stage3" / "m2_static" / "data.npz")
    models["M2, 6 duals"] = M.model(op, st["basis"], st["ranges"], st["q_small_1"], st["theta_small_1"])[0]
    d7 = np.load(RES / "stage3" / "m2_duals" / "bases.npz")
    models["M2, 7 duals"] = D.fit(op, d7["b7"], d7["r7"], 1)[0]
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    base = rom.model(True)
    x, y = R.discrepancy_samples([S1.purchased("P4", beam)], base.acceleration)
    models["S0+I+D (P4)"] = R.corrected_model(base, R.fit_discrepancy(x, y, S1.FIRST_RIDGE), "S0+I+D")
    t = np.arange(len(ref)) * F.OUTPUT_STEP * 1e3
    pick = t >= 70.0
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    axes[0].plot(t[pick], ref[pick, 2] * 1e9, color=INK, lw=2.2, label="FE reference")
    for (label, m), color in zip(models.items(), (GRAY, BLUE, VERM)):
        q0, qd0 = m.initial(u0[beam.free], v0[beam.free])
        out = m.simulate(q0, qd0, beam.lam, F.WINDOW)
        err = R.own_peak_error_pct(out["q"][:, :3], ref)[2]
        axes[0].plot(t[pick], out["q"][pick, 2] * 1e9, color=color, lw=1.0, label=f"{label} ({err:.2f}%)")
        axes[1].plot(t[pick], (out["q"][pick, 2] - ref[pick, 2]) * 1e9, color=color, lw=1.0)
    axes[0].set_ylabel("Mode-5 coordinate (x1e-9)")
    axes[1].set_ylabel("Error (x1e-9)")
    axes[1].set_xlabel("Time (ms)")
    axes[0].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_e8_mode5.pdf")
    fig.savefig(FIG / "fig_e8_mode5.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    print("figures written to", FIG)
