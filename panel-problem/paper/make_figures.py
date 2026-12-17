"""Results figures of the panel manuscript, drawn only from stored results. Run from paper/:  python make_figures.py
fig_errors      error of every initial condition in the three evaluation sets, with pictograms of the load regions
fig_indicator   omitted modal strain indicator against the nonlinear strain error (Set III, both 64-coordinate bases)
fig_diagnosis   Set I: linear against nonlinear error of the 40-mode basis; effect of adding output-ranked modes (exploratory)
fig_modes       modal strain contributions for a control load and an edge strip (Set III), with the load-aware selection
fig_retro       indicator against error for the 40-mode basis on Sets I and II (retrospective)
fig_basis       indicator against basis dimension for two candidate pools; nonlinear errors of the enlarged bases (exploratory)
fig_cost        charged CPU time of the four strategies of Set III, split by component, with the pass counts
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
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
           "L": {"R33": (6, 5), "R35": (-2, 12), "R37": (6, 0), "R39": (6, 0), "R41": (6, -2), "R43": (6, 0), "R45": (-2, 13), "R47": (5, 0)}}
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


def case_no(r):
    return int(r[1:])


def diagnosis():
    rows = J("explore/linear/summary.json")["rows"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2)); fig.subplots_adjust(.075, .145, .99, .91, wspace=.2)
    ax = axs[0]
    ax.plot([.05, 5], [.05, 5], color="#b9c2ca", lw=.8)
    ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2)))
    shift = {"R4": (-6, 0, "right"), "R11": (5, -4, "left"), "R12": (6, -2, "left"), "R13": (-6, 2, "right"), "R14": (6, 2, "left"), "R3": (6, -2, "left")}
    for r in rows:
        x, y, odd = r["lin_hist_err_pct"], r["B_nonlin_err_pct"], case_no(r["case"]) % 2
        ax.plot(x, y, "D", color=GREEN, mfc=GREEN if odd else "white", ms=4.6, mew=1)
        if r["case"] in shift:
            a, b, h = shift[r["case"]]; ax.annotate(r["case"], (x, y), xytext=(a, b), textcoords="offset points", fontsize=7.5, color="#4a5560", ha=h, va="center")
    ax.set(xscale="log", yscale="log", xlim=(.06, 4), ylim=(.06, 4), xlabel="Error of the linearized model (%)", ylabel="Nonlinear strain error (%)")
    ax.set_title("(a) Lowest 40 modes, Set I", loc="left", fontsize=9.5)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(mpl.ticker.FixedLocator([.1, .2, .5, 1, 2])); a.set_major_formatter(mpl.ticker.FixedFormatter(["0.1", "0.2", "0.5", "1", "2"]))
    ax.minorticks_off()
    ax = axs[1]; e40 = SETS[0][2]["m40"]
    E = {40: e40, **{40 + n: {f"R{i}": J(f"explore/nonlinear/ranked{n}_R{i}.json")["error_pct"] for i in range(1, 17)} for n in (8, 16)}}
    for c in e40:
        miss = e40[c] >= 1
        ax.plot([40, 48, 56], [E[k][c] for k in (40, 48, 56)], color=RUST if miss else "#aab4bd", lw=1.3 if miss else .8, marker="o", ms=3.8 if miss else 2.6, zorder=3 if miss else 2)
        if miss:
            ax.annotate(c, (40, e40[c]), xytext=(-5, {"R12": -3, "R13": 2}.get(c, 0)), textcoords="offset points", ha="right", va="center", fontsize=7.5, color="#4a5560")
    ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2)))
    for k in E:
        ax.text(k, 3.45, f"{sum(v < 1 for v in E[k].values())}/16", ha="center", fontsize=9, fontweight="bold", color=INK)
    ax.set(yscale="log", xlim=(37.4, 57.5), ylim=(.06, 4), xticks=[40, 48, 56], xlabel="Coordinates (40 lowest modes + output-ranked modes)", yticks=[.1, .2, .5, 1, 2]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2"]); ax.minorticks_off()
    ax.set_title("(b) Adding output-ranked modes, Set I", loc="left", fontsize=9.5)
    save(fig, "fig_diagnosis")


def modes():
    fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True, sharey=True); fig.subplots_adjust(.075, .115, .99, .9, hspace=.28)
    for ax, r, title in zip(axs, (45, 37), ("(a) Control load R45/46", "(b) Edge strip R37/38")):
        d = np.load(R / f"explore_fresh3/screen_mesh/A_48_R{r}.npz"); A = np.abs(d["A"]); A = 100 * A / np.sqrt((A**2).sum()); n = np.arange(1, 401); k = d["load_aware"]
        ax.axvspan(200.5, 401, color="#f1f4f7", lw=0)
        for m, c, z in ((~k, "#aab4bd", 1), (k & (n <= 40), BLUE, 2), (k & (n > 40), RUST, 3)):
            ax.vlines(n[m], .02, np.maximum(A[m], .02), color=c, lw=1.1, zorder=z)
        ax.set(yscale="log", ylim=(.02, 100), xlim=(0, 401), ylabel="Contribution (%)", yticks=[.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"]); ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=9.5); ax.text(396, 45, "outside the candidate pool", ha="right", fontsize=8, color="#4a5560")
    axs[1].set_xlabel("Mode number")
    h = [Line2D([], [], color=c, lw=2, label=l) for c, l in ((BLUE, "modes 1–40"), (RUST, "24 load-ranked modes"), ("#aab4bd", "omitted"))]
    fig.legend(handles=h, loc="upper right", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(.995, 1.005))
    save(fig, "fig_modes")


def retro():
    M = J("explore_edge/metric_own.json")["own_metric_pct"]["40"]
    B = J("explore_fresh3/screen_mesh/bases_48.json")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.55), sharex=True, sharey=True); fig.subplots_adjust(.07, .13, .99, .87, wspace=.06)
    def base(ax, counts, title):
        ax.axvspan(1, 20, color="#f1f4f7", lw=0, zorder=0); ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2))); ax.axvline(1, color=INK, lw=.9, ls=(0, (4, 2)))
        for x, y, ha, va, t, n, w in ((18, 5.2, "right", "top", "missed, flagged", counts[0], "bold"), (.024, 5.2, "left", "top", "missed, not flagged", counts[1], "bold"),
                                      (18, .036, "right", "bottom", "passed, flagged", counts[2], "normal"), (.024, .036, "left", "bottom", "passed, not flagged", counts[3], "normal")):
            ax.text(x, y, f"{t}: {n}", ha=ha, va=va, fontsize=8.5, fontweight=w, color=INK)
        ax.set(xscale="log", yscale="log", xlim=(.02, 20), ylim=(.031, 6), xlabel="Omitted modal strain indicator (%)", xticks=[.1, 1, 10], yticks=[.1, .2, .5, 1, 2, 5])
        ax.set_xticklabels(["0.1", "1", "10"]); ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"]); ax.minorticks_off(); ax.set_title(title, loc="left", fontsize=9.5)
    err = {**SETS[0][2]["m40"], **SETS[1][2]["m40"]}
    base(axs[0], B["40 lowest, Sets I and II, N200"]["counts"], "(a) Lowest 40 modes, Sets I and II")
    for i in range(1, 33, 2):
        a, b = f"R{i}", f"R{i + 1}"; mk = "D" if i < 17 else "o"
        axs[0].plot([M[a]] * 2, [err[a], err[b]], color=GREEN, lw=1); axs[0].plot(M[a], err[a], mk, color=GREEN, ms=4.8); axs[0].plot(M[a], err[b], mk, mfc="white", mec=GREEN, ms=4.8, mew=1)
    for c, xy, ha in (("R3/4", (2.25, .80), "right"), ("R11/12", (5.0, 1.27), "left"), ("R13/14", (4.7, 2.85), "right"), ("R21/22", (3.5, .93), "left"), ("R25/26", (5.2, 1.61), "left"), ("R27/28", (8.8, 2.9), "left"), ("R19/20", (2.5, 2.1), "right")):
        axs[0].text(*xy, c, fontsize=7.5, color="#4a5560", ha=ha, va="center")
    axs[0].legend(handles=[Line2D([], [], marker=m, color=GREEN, lw=0, ms=5, label=l) for m, l in (("D", "Set I"), ("o", "Set II"))], frameon=False, fontsize=8.5, loc="center left", handletextpad=.1)
    ax = axs[1]; e = s3["rows"]["V96"]; x2, x4 = B["indicator"]["universal 96, N200"], B["indicator"]["universal 96, N400"]; col = "#4F8FBA"
    base(ax, B["universal 96, Set III, N200"]["counts"], "(b) Universal basis, 96 coordinates, Set III")
    for i in range(33, 49, 2):
        a, b = f"R{i}", f"R{i + 1}"; y = [e[a]["error_pct"], e[b]["error_pct"]]; g = np.sqrt(y[0] * y[1])
        ax.plot([x2[a]] * 2, y, color=col, lw=1); ax.plot(x2[a], y[0], "v", color=col, ms=5); ax.plot(x2[a], y[1], "v", mfc="white", mec=col, ms=5, mew=1)
        ax.annotate("", (x4[a], g), (x2[a], g), arrowprops=dict(arrowstyle="-|>", color=RUST if i == 37 else "#9aa5af", lw=1.4 if i == 37 else .8, mutation_scale=8, shrinkA=2, shrinkB=0), zorder=1)
    for c, xy, ha in (("R37/38", (.47, 1.78), "right"), ("R33/34", (1.95, 1.46), "left"), ("R35/36", (.70, .6), "right")):
        ax.text(*xy, c, fontsize=7.5, color="#4a5560", ha=ha, va="center")
    ax.text(.024, 3.3, "arrows: relative to 400 modes\ninstead of 200", fontsize=8, color="#4a5560", va="center")
    axs[0].set_ylabel("Nonlinear strain error (%)")
    save(fig, "fig_retro")


def basis():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2)); fig.subplots_adjust(.07, .145, .99, .91, wspace=.2)
    ax = axs[0]
    for r, c, lx in ((37, RUST, (106, 6.9, 73, 2.75)), (33, BLUE, (104, 1.09, None, None)), (35, GREEN, (72, .31, None, None))):
        A = np.load(R / f"explore_fresh3/screen_mesh/A_48_R{r}.npz")["A"]; tot = (A**2).sum()
        for pool, ls in ((200, "-"), (400, (0, (3, 1.5)))):
            o = np.r_[np.arange(40), 40 + np.argsort(-np.abs(A[40:pool]), kind="stable")]
            m = 100 * np.sqrt(np.maximum(0, tot - np.cumsum(A[o]**2)) / tot); q = np.arange(40, 121)
            ax.plot(q, m[q - 1], color=c, lw=1.4, ls=ls)
        ax.text(lx[0], lx[1], f"R{r}/{r + 1}", color=c, fontsize=8.5)
    ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2))); ax.axvline(64, color="#b9c2ca", lw=.8); ax.axvline(96, color="#b9c2ca", lw=.8)
    ax.set(yscale="log", xlim=(40, 120), ylim=(.2, 40), xticks=[40, 64, 80, 96, 120], yticks=[.2, .5, 1, 2, 5, 10, 20], xlabel="Coordinates, load-aware ranking", ylabel="Indicator relative to 400 modes (%)")
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off(); ax.set_title("(a) Candidate pool and dimension", loc="left", fontsize=9.5)
    ax.legend(handles=[Line2D([], [], color="#4a5560", lw=1.3, ls=l, label=f"{p} candidate modes") for p, l in ((200, "-"), (400, (0, (3, 1.5))))], frameon=False, fontsize=8.5, loc="upper right")
    ax = axs[1]; X = {k: v["e_yy_pct"] for k, v in J("explore_fresh3/runs_score.json")["rows"].items()}
    models = [("L64_200", "64 from 200", RUST, "^"), ("L64_400", "64 from 400", "#E39B7B", "^"), ("L96_200", "96 from 200", "#6B5B95", "s"), ("L96_400", "96 from 400", "#2F2A4A", "D")]
    for i, c in enumerate(("R33", "R34", "R37", "R38")):
        for j, (k, _, col, mk) in enumerate(models):
            v = s3["rows"]["L"][c]["error_pct"] if k == "L64_200" else X.get(f"{k} {c}")
            if v is not None:
                ax.plot(i + (j - 1.5) * .17, v, mk, color=col, ms=6)
    ax.axhline(1, color=INK, lw=.9, ls=(0, (4, 2)))
    ax.set(xlim=(-.5, 3.5), ylim=(0, 2.4), xticks=range(4), ylabel="Nonlinear strain error (%)"); ax.set_xticklabels(["R33", "R34", "R37", "R38"]); ax.tick_params(axis="x", length=0)
    ax.set_title("(b) Load-aware bases, enlarged", loc="left", fontsize=9.5)
    ax.legend(handles=[Line2D([], [], marker=m, color=c, lw=0, ms=5.5, label=l) for _, l, c, m in models], frameon=False, fontsize=8.5, loc="upper left", handletextpad=.1)
    save(fig, "fig_basis")


if __name__ == "__main__":
    errors(); indicator(); cost(); diagnosis(); modes(); retro(); basis()
