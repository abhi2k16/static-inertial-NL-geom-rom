"""Figures for paper/manuscript.tex from saved results (no FE transients; fig3 reruns the reduced models only).

    python make_paper_figures.py [fig1 fig2 fig3 fig4 fig5]   (default: all)

fig1  fig_cost_accuracy         (a) releases meeting 1% vs charged CPU-hours, E1-E16; (b) cost split of the two arms, F1-F16
fig2  fig_prospective_releases  worst own-peak error per fresh release, with the start-state energy shares below
fig3  fig_e8_mode5              E8 mode 5: FE and model histories, and model errors in % of the FE peak over 80 ms and the last 10 ms
fig4  fig_beam_modes            beam in the E8 start state (rendered with fea_engine.visualization), mode shapes, added directions
                                (results/diagnosis/seventh_dual.npz from diagnose_seventh_dual.py)
fig5  fig_forced_pilot          forced pilot: mode-5 build-up and history errors of every retained mode (results/forced_pilot)

Style: drawn at the printed width (16.6 cm) in the text font, so nothing is rescaled in LaTeX. Blue = static models, vermilion =
trajectory models, gray = baselines; FE is black. Beam shapes are interpolated with the element's own cubic Hermite functions.
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import flatbeam as F
import rom as R
import stage1 as S1
import stage3 as S3
import stage3_m2 as M
import stage3_m2_duals as D
import prospective as P

HERE = Path(__file__).resolve().parent
FIG = HERE / "paper" / "figures"
RES = HERE / "results"
WIDE = 6.54                                                     # text width, inches (A4, 2.2 cm margins)
INK, MUTED, GRID = "#222222", "#666666", "#e3e3e3"
BLUE, VERM, GRAY = "#0072B2", "#D55E00", "#8a8a8a"
plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300})


def title(ax, letter, text, **kw):
    ax.set_title(f"({letter}) {text}", loc="left", **kw)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def load(*parts):
    return json.loads(RES.joinpath(*parts).read_text())


def plain_log(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def worst(record, arm):
    return max(record[arm]["k3"]["own_peak_pct"])


def fig1():
    ev = load("stage3", "evaluation.json")
    sc = load("prospective", "score.json")["decision"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.75), width_ratios=(1.55, 1), layout="constrained")
    for arm, ls in (("D", "-"), ("SID", (0, (4, 1.6)))):
        c = ev["arms"][arm]["curve"]
        ax.step([p["cost_h"] for p in c], [p["below_tol"] for p in c], where="post", color=GRAY, ls=ls, lw=1.2)
    ax.text(0.253, 1.0, "trajectory\nregression", color=MUTED, fontsize=8, ha="right", va="center", linespacing=0.95)
    ax.text(0.058, 3.35, "S0+I+D", color=MUTED, fontsize=8, va="bottom")
    ax.axhline(14, color=INK, lw=0.6, ls=":", zorder=0)
    ax.text(1.98, 13.75, "threshold 14", fontsize=7.5, ha="right", va="top", color=MUTED)
    for x, y, color, mark, hollow, text, dx, dy, ha in (
            (0.217, 16, VERM, "o", False, "trajectory rule (P4)", 0, 8, "left"),
            (0.141, 14, BLUE, "s", False, "M2, 6 duals", 0, -12, "right"),
            (0.153, 16, BLUE, "s", True, "M2, 7 duals", 2, 18, "center"),
            (0.127, 16, BLUE, "^", True, "M2 + mode 7", 3, 8, "right")):
        ax.plot(x, y, mark, color=color, mfc="white" if hollow else color, mew=1.2, ms=5.5, clip_on=False, zorder=3)
        ax.annotate(text, (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=8, color=INK)
    ax.annotate("", (0.153, 16.25), (0, 17), textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
    ax.set(xscale="log", xlim=(0.05, 2.0), ylim=(-0.4, 16.6), yticks=range(0, 17, 4), xlabel="Charged cost (CPU-hours)",
           ylabel="Initial conditions with all modes below 1%")
    plain_log(ax.xaxis, [0.05, 0.1, 0.2, 0.5, 1, 2])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    title(ax, "a", "Evaluation initial conditions E1–E16", pad=30)

    n = 16
    rows = (("A", "Static rule\n(Arm A)", BLUE, sc["k_A"], sc["c_A_h"]), ("B", "Trajectory rule\n(Arm B)", VERM, sc["k_B"], sc["c_B_h"]))
    for y, (arm, _, color, k, total) in enumerate(rows):
        s = sc["cost_split_s"][arm]
        off, pred = s["offline"] / 3600, n * s["per_prediction_mean"] / 3600
        assert abs(off + pred - total) < 1e-6
        bx.barh(y, off, 0.42, color=color, edgecolor="white", lw=1)
        bx.barh(y, pred, 0.42, left=off, color=color, alpha=0.38, edgecolor="white", lw=1)
        bx.text(total + 0.005, y, f"{total:.3f} h\n{k}/16 pass", va="center", fontsize=8)
        if arm == "B":
            bx.text(off / 2, y, "offline", ha="center", va="center", color="white", fontsize=8)
            bx.text(off + pred / 2, y, "runs", ha="center", va="center", fontsize=8)
        else:
            bx.text(off + pred / 2, y, "16 prediction runs", ha="center", va="center", fontsize=8)
            bx.text(0.002, y - 0.25, "offline (0.008 h)", fontsize=8, ha="left", va="bottom")
            assert round(off, 3) == 0.008
    bx.set(yticks=(0, 1), yticklabels=[r[1] for r in rows], ylim=(1.5, -0.6), xlim=(0, 0.345), xlabel="Charged cost (CPU-hours)")
    bx.set_xticks([0, 0.1, 0.2, 0.3])
    bx.tick_params(axis="y", length=0)
    title(bx, "b", "Fresh initial conditions F1–F16", pad=30)
    save(fig, "fig_cost_accuracy")


def fig2():
    s = load("prospective", "score.json")["releases"]
    names = list(s)
    x = np.arange(len(names))
    a, b, o = (np.array([worst(s[n], arm) for n in names]) for arm in ("A", "B", "S0+I"))
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(WIDE, 3.35), height_ratios=(1, 0.2), sharex=True, layout="constrained")
    ax.axhspan(1, 5, color="#f3f3f3", lw=0, zorder=0)
    ax.axhline(1, color=INK, lw=0.8, ls="--", zorder=1)
    d = 0.13
    ax.plot([x - d, x + d], [a, b], color="#c4c4c4", lw=1, zorder=1)
    ax.plot(x, o, "_", color=GRAY, ms=12, mew=1.5, label="S0+I (start model of Arm B)")
    ax.plot(x + d, b, "o", color=VERM, ms=5.5, mec="white", mew=0.6, label="Arm B: trajectory rule", zorder=3)
    ax.plot(x - d, a, "s", color=BLUE, ms=5.2, mec="white", mew=0.6, label="Arm A: static rule", zorder=3)
    i = names.index("F2")
    ax.annotate(f"only miss: {b[i]:.2f}%", (i, b[i]), (10, 0), textcoords="offset points", va="center", fontsize=8)
    ax.text(6.5, 1.08, "1% tolerance", ha="center", va="bottom", fontsize=8)          # F7 and F8 leave this spot free
    ax.set(yscale="log", ylim=(0.008, 5), ylabel="Worst own-peak error (%)", xlim=(-0.6, len(names) - 0.4))
    plain_log(ax.yaxis, [0.01, 0.1, 1])
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.3)
    shares = np.array([P.FRESH[n][0] for n in names])
    left = np.zeros(len(names))
    for k, color in enumerate(("#d4d4d4", "#8f8f8f", "#3c3c3c")):
        bx.bar(x, shares[:, k], 0.62, bottom=left, color=color, edgecolor="white", lw=0.6, label=f"mode {F.MODES[k]}")
        left += shares[:, k]
    bx.set(ylim=(0, 1), yticks=(0, 1), ylabel="Energy\nshare", xticks=x)
    bx.set_xticklabels([n + ("*" if P.FRESH[n][3] else "") for n in names])
    bx.tick_params(axis="x", length=0)
    bx.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.45), handlelength=1, handletextpad=0.4)
    save(fig, "fig_prospective_releases")


def fig3():
    op = M.Operators(F.FlatBeam())
    beam = op.beam
    case = S3.case("E8")
    ref = np.load(S3.OUT / "reference" / "E8_k3.npz")["q"][:, M.S0.COLS]
    u0, v0 = beam.case_state(case)
    st = np.load(RES / "stage3" / "m2_static" / "data.npz")
    d7 = np.load(RES / "stage3" / "m2_duals" / "bases.npz")
    rom = R.Condensation(beam, R.condensation_samples(beam, S1.N_STATIC, S1.SEED, S1.ENERGY), S1.ENERGY)
    base = rom.model(True)
    x, y = R.discrepancy_samples([S1.purchased("P4", beam)], base.acceleration)
    models = (("M2, 6 duals", GRAY, M.model(op, st["basis"], st["ranges"], st["q_small_1"], st["theta_small_1"])[0]),
              ("S0+I+D (P4)", VERM, R.corrected_model(base, R.fit_discrepancy(x, y, S1.FIRST_RIDGE), "S0+I+D")),
              ("M2, 7 duals", BLUE, D.fit(op, d7["b7"], d7["r7"], 1)[0]))
    t = np.arange(len(ref)) * F.OUTPUT_STEP * 1e3
    last = t >= 70
    fe = ref[:, 2]
    peak = np.abs(fe).max()
    fig, axes = plt.subplots(3, 1, figsize=(WIDE, 4.2), height_ratios=(0.9, 1, 1), layout="constrained")
    ax, bx, cx = axes
    ax.plot(t, 100 * fe / peak, color=INK, lw=1.8, label="FE")
    for label, color, m in models:
        q = m.simulate(*m.initial(u0[beam.free], v0[beam.free]), beam.lam, F.WINDOW)["q"][:, :3]
        rms = R.own_peak_error_pct(q, ref)[2]
        err = 100 * (q[:, 2] - fe) / peak
        assert abs(np.sqrt(np.mean(err**2)) - rms) < 1e-6 * rms
        ax.plot(t, 100 * q[:, 2] / peak, color=color, lw=0.6, ls=(0, (4, 3)))
        bx.plot(t, err, color=color, lw=0.8, label=f"{label}: {rms:.2f}%")
        cx.plot(t[last], err[last], color=color, lw=1.3)
    title(ax, "a", "Mode 5: FE (black) and the three models (dashed), which coincide at this scale")
    title(bx, "b", "Model error")
    title(cx, "c", "Model error, last 10 ms")
    for a in (bx, ax):
        a.axvspan(70, 80, color="#dcebf5", lw=0, zorder=0)
        a.set(xlim=(0, 80))
    ax.tick_params(labelbottom=False)
    ax.set(ylabel="$q_5$ (% of peak)", ylim=(-110, 110), yticks=(-100, 0, 100))
    bx.set(ylabel="Error (% of peak)")
    cx.set(xlim=(70, 80), xlabel="Time (ms)", ylabel="Error (% of peak)")
    leg = bx.legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 0.98), handlelength=1.6, borderaxespad=0)
    for line in leg.get_lines():
        line.set_linewidth(1.6)
    for a in axes:
        a.grid(True, color=GRID, lw=0.5)
        a.set_axisbelow(True)
    fig.align_ylabels(axes)
    save(fig, "fig_e8_mode5")


def hermite(vec, per=12):
    """Axial and transverse displacement along the beam from nodal (u, v, rotation) values: linear and cubic Hermite per element."""
    le = F.LENGTH / F.N_ELEMENTS
    n = vec.reshape(-1, 3)
    s = np.linspace(0, 1, per, endpoint=False)
    i, j = n[:-1, None], n[1:, None]
    w = ((1 - 3 * s**2 + 2 * s**3) * i[..., 1] + le * (s - 2 * s**2 + s**3) * i[..., 2]
         + (3 * s**2 - 2 * s**3) * j[..., 1] + le * (s**3 - s**2) * j[..., 2])
    u = (1 - s) * i[..., 0] + s * j[..., 0]
    x = (np.arange(F.N_ELEMENTS)[:, None] + s) * le
    return (np.append(x, F.LENGTH) * 1e3, np.append(u, n[-1, 0]), np.append(w, n[-1, 1]))


def render_beam(u, path, exaggeration=25.0):
    """Start state drawn as a strip (one cell per element along the length) with fea_engine.visualization."""
    import pyvista as pv
    from fea_engine.geometry import generate_mesh
    from fea_engine.visualization import deformed_grid, set_off_screen
    set_off_screen(True)
    length, width = F.LENGTH * 1e3, F.WIDTH * 1e3
    mesh = generate_mesh(dim=3, Lx=length, Ly=width, Lz=2.2, nx=F.N_ELEMENTS, ny=1, nz=1)
    node = np.rint(mesh.nodes[:, 0] / length * F.N_ELEMENTS).astype(int)
    disp = np.zeros((len(node), 3))
    disp[:, 2] = u[1::3][node] * 1e3
    disp[:, 0] = u[0::3][node] * 1e3
    grid = deformed_grid(mesh, disp, scale=exaggeration)
    grid.point_data["w/h"] = u[1::3][node] / F.THICK
    lim = np.abs(u[1::3]).max() / F.THICK
    pl = pv.Plotter(off_screen=True, window_size=(3000, 900))
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")
    pl.add_mesh(deformed_grid(mesh, disp, scale=0.0), style="wireframe", color="#b5b5b5", line_width=2)
    pl.add_mesh(grid, scalars="w/h", cmap="RdBu_r", clim=(-lim, lim), show_edges=True, edge_color="#444444", line_width=2,
                show_scalar_bar=False, lighting=False)
    for x0 in (-9.0, length):
        pl.add_mesh(pv.Box(bounds=(x0, x0 + 9, -5, width + 5, -9, 11)), color="#9a9a9a")
    pl.enable_parallel_projection()
    focus = (length / 2, width / 2, 0)
    pl.camera_position = [(length / 2, -length, 95), focus, (0, 0, 1)]
    pl.camera.parallel_scale = 37
    img = pl.screenshot(None, return_img=True)
    pl.close()
    keep = np.argwhere((img < 250).any(axis=2))
    (r0, c0), (r1, c1) = keep.min(0), keep.max(0)
    return img[r0:r1 + 1, c0:c1 + 1], lim


def fig4():
    g = np.load(RES / "diagnosis" / "seventh_dual.npz")

    def full(vec):
        out = np.zeros(3 * (F.N_ELEMENTS + 1))
        out[g["free"]] = vec
        return out

    beam = F.FlatBeam()
    img, lim = render_beam(beam.case_state(S3.case("E8"))[0], None)
    fig = plt.figure(figsize=(WIDE, 4.6), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=(0.72, 2.05))
    ax, cb = top.subplots(1, 2, width_ratios=(1, 0.012))
    ax.imshow(img, interpolation="lanczos")
    ax.axis("off")
    title(ax, "a", r"Beam, 228.6 × 12.7 × 0.787 mm, 40 elements, clamped ends: start state of initial condition E8")
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-lim, lim), "RdBu_r"), cax=cb, ticks=[-0.6, 0, 0.6])
    bar.set_label("$w/h$")
    bar.outline.set_linewidth(0.4)

    left, right = low.subfigures(1, 2, width_ratios=(1, 1))
    axes = left.subplots(4, 1, sharex=True)
    for ax, k, hz, kept in zip(axes, (0, 2, 4, 6), ("79.0", "426.7", "1053.8", "1960"), (True, True, True, False)):
        x, _, w = hermite(full(g["modes"][:, k]))
        w = w / np.abs(w).max() * np.sign(w[len(w) // 2])
        ax.axhline(0, color="#bdbdbd", lw=0.6)
        ax.fill_between(x, 0, w, color=INK if kept else GRAY, alpha=0.10, lw=0)
        ax.plot(x, w, color=INK if kept else GRAY, ls="-" if kept else (0, (4, 1.6)))
        ax.set(ylim=(-1.15, 1.15), yticks=[], xlim=(0, 228.6))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(k == 6)
        ax.tick_params(axis="x", length=3 if k == 6 else 0)
        ax.text(1.02, 0.5, f"mode {k + 1}\n{hz} Hz" + ("" if kept else "\nnot retained"), transform=ax.transAxes, va="center", fontsize=8,
                color=INK if kept else MUTED)
    title(axes[0], "b", "Transverse mode shapes")
    axes[-1].set_xlabel("Position (mm)")

    axes = right.subplots(2, 1, sharex=True)
    for ax, letter, key, text in zip(axes, "cd", ("mode7_dir", "dual7"), ("Direction added by mode 7", "Seventh dual (static rule)")):
        x, u, w = hermite(full(g[key]))
        scale = max(np.abs(u).max(), np.abs(w).max())
        ax.axhline(0, color="#bdbdbd", lw=0.6)
        ax.plot(x, w / scale, color=INK, label="transverse")
        ax.plot(x, u / scale, color=VERM, ls=(0, (5, 1.5)), label="axial")
        ax.set(ylim=(-1.2, 1.2), yticks=(-1, 0, 1), xlim=(0, 228.6), ylabel="Normalized")
        title(ax, letter, text)
    axes[1].text(31, 0.88, "axial", color=VERM, fontsize=8)
    axes[1].annotate("transverse", (115, 0.07), (112, 0.62), fontsize=8, ha="left", arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
    axes[-1].set_xlabel("Position (mm)")
    save(fig, "fig_beam_modes")


def fig5():
    out = RES / "forced_pilot"
    cases = (("aligned", "Aligned"), ("aligned_half", "Aligned, half load"), ("detuned_low", "Mode 5 shifted −5%"),
             ("detuned_high", "Mode 5 shifted +5%"), ("native_drive", "Driven at mode 3"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.6), width_ratios=(1, 1.05), layout="constrained")
    end = np.arange(10, 161, 5)
    weights = np.exp(-2j * np.pi * 3 * np.arange(2560) / 256)

    def envelope(x):
        return np.array([2 * abs(np.mean(x[(i - 10) * 256:i * 256, 2] * weights)) for i in end])

    styles = {"aligned": (INK, "aligned: $3\\Omega=\\omega_5$", 8, "bottom"), "detuned_low": (MUTED, "mode 5 shifted −5%", 7, "bottom"),
              "detuned_high": ("#a3a3a3", "mode 5 shifted +5%", -8, "top")}
    data = {name: np.load(out / f"{name}.npz") for name, _ in cases}
    final = envelope(data["aligned"]["fe"])[-1]
    for name, (color, text, dy, va) in styles.items():
        fe = 100 * envelope(data[name]["fe"]) / final
        ax.plot(end, fe, color=color, lw=1.4)
        ax.plot(end[::3], 100 * envelope(data[name]["rom"])[::3] / final, "o", mfc="white", mec=color, ms=4, mew=1)
        ax.annotate(text, (160, fe[-1]), (0, dy if name != "aligned" else -9), textcoords="offset points", ha="right",
                    va=va if name != "aligned" else "top", fontsize=8)
    ax.plot([], [], color=INK, label="FE")
    ax.plot([], [], "o", mfc="white", mec=INK, ms=4, label="static ROM")
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.58), ncol=2, handlelength=1.5)
    ax.set(xlim=(0, 163), ylim=(0, 108), xticks=range(0, 161, 40), xlabel="Drive cycle (end of ten-cycle window)", ylabel="Mode-5 amplitude at $3\\Omega$\n(% of aligned final value)")
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    title(ax, "a", "Build-up of mode 5", pad=18)

    bx.axvspan(1, 5, color="#f3f3f3", lw=0, zorder=0)
    bx.axvline(1, color=INK, lw=0.8, ls="--")
    bx.text(1.12, -0.62, "1%", fontsize=8, va="center")
    marks = ((0, "D", "#d4d4d4", "mode 1 (weak)"), (1, "s", "#8f8f8f", "mode 3 (driven)"), (2, "o", "#3c3c3c", "mode 5"))
    for y, (name, _) in enumerate(cases):
        d = data[name]
        err = 100 * np.abs(d["rom"] - d["fe"]).max(axis=0) / np.abs(d["fe"]).max(axis=0)
        bx.plot([err.min(), err.max()], [y, y], color="#d0d0d0", lw=1, zorder=1)
        for k, mark, color, label in marks:
            bx.plot(err[k], y, mark, color=color, mec=INK, mew=0.5, ms=5.5, zorder=3, label=label if y == 0 else None)
    bx.set(xscale="log", xlim=(2e-5, 5), ylim=(4.6, -0.95), yticks=range(5), xlabel="Peak history error (% of the mode's FE peak)")
    bx.set_yticklabels([c[1] for c in cases])
    bx.xaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2, 1e-1, 1]))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4f}".rstrip("0").rstrip(".")))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.tick_params(axis="y", length=0)
    bx.grid(True, axis="x", color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    title(bx, "b", "Static ROM against FE", pad=18)
    bx.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.36, 0.985), handletextpad=0.1, columnspacing=0.9, borderaxespad=0)
    save(fig, "fig_forced_pilot")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    chosen = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5"]
    for name in chosen:
        globals()[name]()
    print("figures written to", FIG, chosen)
