"""Results figures of the panel manuscript, drawn only from stored results. Run from paper/:  python make_figures.py
fig_errors      error of every initial condition in the three evaluation sets, with pictograms of the load regions
fig_indicator   omitted modal strain indicator against the nonlinear strain error (Set III, both 64-coordinate bases)
fig_cost        charged CPU time of the four strategies of Set III, split by component, with the pass counts
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

here = Path(__file__).resolve().parent
R = here.parent / "results" / "panel"
J = lambda p: json.loads((R / p).read_text(encoding="utf-8"))
mpl.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "pdf.fonttype": 42, "axes.edgecolor": "#4a5560"})
BLUE, RUST, GREEN, GREY, INK = "#14588B", "#BD481C", "#5B9F5B", "#8A939B", "#1f2a33"
NAMES = {"beam": ("Transferred beam rule", GREY, "s"), "m40": ("Lowest 40 modes", GREEN, "D"), "u64": ("Universal basis, 64", BLUE, "o"),
         "l64": ("Load-aware basis, 64", RUST, "^"), "u96": ("Universal basis, 96", "#7FB2D6", "v")}
s1, s2, s3 = J("fresh/score.json"), J("fresh2/score.json"), J("fresh3/score.json")
rel = lambda d: {k: v["error_pct"] for k, v in d.items()}
SETS = [("I", "fresh", {"beam": rel(s1["arms"]["A"]["releases"]), "m40": rel(s1["arms"]["B"]["releases"])}, ["beam", "m40"]),
        ("II", "fresh2", {"beam": s2["baselines"]["first-protocol Arm A"]["error_pct"], "m40": s2["baselines"]["first-protocol Arm B"]["error_pct"],
                          "u64": rel(s2["models"]["B"]["releases"])}, ["u64"]),
        ("III", "fresh3", {"u64": rel(s3["rows"]["V"]), "u96": rel(s3["rows"]["V96"]), "l64": rel(s3["rows"]["L"])}, ["l64"])]
for d in (SETS[0][2], SETS[1][2], SETS[2][2]):
    assert all(len(e) == 16 for e in d.values())


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(here / "figures" / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def errors():
    fig = plt.figure(figsize=(7.2, 7.5))
    for i, (tag, folder, data, primary) in enumerate(SETS):
        y0 = .762 - i * .331
        ax = fig.add_axes([.075, y0, .915, .188])
        first = [1, 17, 33][i]
        cases = J(f"{folder}/startstates.json")["cases"]
        for j in range(8):
            a, b = f"R{first + 2 * j}", f"R{first + 2 * j + 1}"
            if j % 2:
                ax.axvspan(j - .5, j + .5, color="#f4f6f8", lw=0, zorder=0)
            for m, key in enumerate(data):
                x = j + (m - (len(data) - 1) / 2) * .27
                name, c, mk = NAMES[key]
                y = [data[key][a], data[key][b]]
                ax.plot([x - .045, x + .045], y, color=c, lw=.9, zorder=2)
                ax.plot(x - .045, y[0], mk, color=c, ms=4.2, mec=c, zorder=3)
                ax.plot(x + .045, y[1], mk, mfc="white", mec=c, ms=4.2, mew=1, zorder=3)
            p = fig.add_axes([.075 + .915 * (j + .5) / 8 - .0235, y0 - .057, .047, .046])
            p.add_patch(Rectangle((0, 0), 1, 1, fc="white", ec=INK, lw=.7))
            p.add_patch(Rectangle((2 / 3, 1 / 3), 1 / 6, 1 / 6, fc="none", ec=INK, lw=.8))
            for q in cases[a]["boxes"]:
                p.add_patch(Rectangle((q[0], q[2]), q[1] - q[0], q[3] - q[2], fc="#F0A63C", ec="none"))
            p.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03)); p.axis("off"); p.set_aspect("equal")
            fig.text(.075 + .915 * (j + .5) / 8, y0 - .072, f"{a}, {b}", ha="center", fontsize=7.5, color="#4a5560")
        ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2)), zorder=1)
        ax.set(yscale="log", xlim=(-.5, 7.5), ylim=(.04, 300), xticks=[], ylabel="Strain error (%)", yticks=[.1, 1, 10, 100])
        ax.set_yticklabels(["0.1", "1", "10", "100"]); ax.minorticks_off()
        h = [Line2D([], [], color=NAMES[k][1], marker=NAMES[k][2], ms=4.5, lw=0,
                    label=f"{NAMES[k][0]}: {sum(v < 1 for v in e.values())}/16" + (" (primary)" if k in primary else "")) for k, e in data.items()]
        fig.text(.012, y0 + .212, f"Set {tag}", fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.legend(handles=h, loc="lower left", bbox_to_anchor=(.0, .985), ncol=3, frameon=False, fontsize=8.5, handletextpad=.2, columnspacing=1.6)
    save(fig, "fig_errors")


def indicator():
    table = s3["predictor"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(.075, .13, .99, .83, wspace=.06)
    groups = {"edge strip": ("s", "Edge strip"), "narrow near patch": ("^", "Narrow, near the patch"), "control": ("o", "Control")}
    cases = J("fresh3/startstates.json")["cases"]
    off = {"V": {"R33": (6, 0), "R35": (6, 1), "R37": (-8, 0), "R39": (6, 0), "R41": (6, 0), "R43": (-7, 4), "R45": (-6, 0), "R47": (-5, 6)},
           "L": {"R33": (6, -2), "R35": (6, 1), "R37": (6, 0), "R39": (6, 0), "R41": (-5, 0), "R43": (6, 0), "R45": (-2, 13), "R47": (5, 0)}}
    for ax, arm, title, c, key in zip(axs, "VL", ("Universal basis, 64 coordinates", "Load-aware basis, 64 coordinates"), (BLUE, RUST), "ab"):
        ax.axvspan(1, 20, color="#f1f4f7", lw=0, zorder=0)
        ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2))); ax.axvline(1, color=INK, lw=.9, ls=(0, (4, 2)))
        for n in range(33, 49, 2):
            a, b = f"R{n}", f"R{n + 1}"
            x = table[arm]["metric_pct"][a]
            y = [s3["rows"][arm][k]["error_pct"] for k in (a, b)]
            mk = groups[cases[a]["group"]][0]
            ax.plot([x, x], y, color=c, lw=1)
            ax.plot(x, y[0], mk, color=c, ms=5.5); ax.plot(x, y[1], mk, mfc="white", mec=c, ms=5.5, mew=1.1)
            ax.annotate(f"R{n}/{n + 1}", (x, np.sqrt(y[0] * y[1])), xytext=off[arm][a], textcoords="offset points", fontsize=7.5, color="#4a5560", va="center",
                        ha="right" if off[arm][a][0] < -2 else "center" if off[arm][a][0] == -2 else "left")
        t = table[arm]["table"]
        for x, y, ha, va, s in ((18, 5.6, "right", "top", f"missed, flagged: {t['flag_miss']}"), (.066, 5.6, "left", "top", f"missed, not flagged: {t['noflag_miss']}"),
                                (18, .115, "right", "bottom", f"passed, flagged: {t['flag_pass']}"), (.066, .115, "left", "bottom", f"passed, not flagged: {t['noflag_pass']}")):
            ax.text(x, y, s, ha=ha, va=va, fontsize=8.5, color=INK, fontweight="bold" if y > 1 else "normal")
        ax.set(xscale="log", yscale="log", xlim=(.06, 20), ylim=(.1, 6.2), xticks=[.1, 1, 10], yticks=[.1, 1], xlabel="Omitted modal strain indicator (%)")
        ax.set_xticklabels(["0.1", "1", "10"]); ax.set_yticks([.1, .2, .5, 1, 2, 5]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"]); ax.minorticks_off()
        ax.set_title(f"({key}) {title}", loc="left", fontsize=9.5, color=INK)
    axs[0].set_ylabel("Nonlinear strain error (%)")
    h = [Line2D([], [], marker=m, color=INK, lw=0, ms=5.5, label=l) for m, l in groups.values()]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=8.5, handletextpad=.2, columnspacing=1.5, bbox_to_anchor=(.36, 1.0))
    fig.text(.62, .948, "filled: towards the chord     open: away from it", fontsize=8.5, color="#4a5560", va="center")
    save(fig, "fig_indicator")


def cost():
    c = s3["costs"]; T = c["totals_cpu_s"]; bl = c["L_build_cpu_s_per_footprint"]; flagged = c["flagged_footprints"]
    build = {"V": c["B_V_historical_cpu_s"], "L": sum(bl.values()), "C": c["B_V_historical_cpu_s"] + sum(bl[f] for f in flagged),
             "V96": J("models3/V96_model.json")["cpu_s"]["offline_total"]}
    screen = {"V": 0, "L": 0, "C": c["screening_cpu_s"], "V96": 0}
    rows = [("V", "Universal basis, 64", BLUE, "#A9C7DE"), ("C", "Selective rebuilding", "#6B5B95", "#CBC4DE"), ("L", "Load-aware basis, 64", RUST, "#EBB9A3"), ("V96", "Universal basis, 96", "#4F8FBA", "#C4DDED")]
    fig, ax = plt.subplots(figsize=(7.2, 2.25)); fig.subplots_adjust(.185, .2, .99, .88)
    for i, (k, name, dark, light) in enumerate(rows):
        b = (build[k] + screen[k]) / 3600; t = T[k] / 3600
        assert t > b
        ax.barh(i, b, height=.56, color=dark); ax.barh(i, t - b, left=b, height=.56, color=light)
        ax.text(t + .05, i, f"{t:.2f} CPU-h", va="center", fontsize=9, color=INK)
        n = s3["summary"][k]["k"]
        ax.text(5.95, i, f"{n}/16", va="center", ha="right", fontsize=10, color=INK, fontweight="bold")
    ax.text(5.95, -.72, "Passes", ha="right", fontsize=9, color=INK); ax.text(0, -.72, "dark: construction and screening      light: 16 predictions", fontsize=8.5, color="#4a5560")
    ax.set(yticks=range(4), xlim=(0, 6), ylim=(3.5, -.5), xlabel="Charged CPU time (CPU-hours)", xticks=range(0, 6)); ax.set_yticklabels([r[1] for r in rows]); ax.tick_params(axis="y", length=0)
    save(fig, "fig_cost")
    print({k: (round(build[k] / 3600, 3), round(T[k] / 3600, 3)) for k in build}, "FE", round(c["FE_cpu_s"] / 3600, 1))


if __name__ == "__main__":
    errors(); indicator(); cost()
