"""EXPLORATORY (13 Dec 2026, after the second panel protocol was scored; R1-R32 are development data). Edge-strip study, step D1.

    python explore_edge.py metric   -> results/panel/explore_edge/metric_own.json
    python explore_edge.py library  -> results/panel/explore_edge/library_strips.json  (step D2)
    python explore_edge.py variants -> results/panel/explore_edge/variants.json        (steps D2b, D2c)
    python explore_edge.py maxrank  -> results/panel/explore_edge/maxrank.json         (step D2d)

Does the frozen rule v2's linear metric "see" the difficulty of the R19/R20 footprint? For every footprint of R1-R32 (the release's own
load, sign irrelevant for this linear quantity) compute the missed strain signal of the rule's ranked basis,
    m(size) = 100 sqrt(sum_{omitted i} A_i^2) / sqrt(sum_{i<=200} A_i^2),   A_i = (g . phi_i)(phi_i' M u),   u = K^-1 p(footprint),
exactly as rule_v2.select computes it for library cells (same modes, gradient, ranking; no floor, since a footprint is not compared with the
library median). Sizes 40-96. Reported next to the 1/6-cell library statistics of the rule and, for R17-R32, the scored model B errors.
Reads rule_v2.select (frozen, read-only use), the start-state files (footprints) and the second protocol's score; writes nothing else.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import check_transient as ct
import rule_panel as rp
import rule_v2 as rv
from panel_fast import factor
from startstate_check import load_of

OUT = ct.OUT / "explore_edge"
SIZES = list(range(40, 97, 8))


def footprints():
    rows = {}
    for which in ("fresh", "fresh2"):
        cases = json.loads((ct.OUT / which / "startstates.json").read_text())["cases"]
        for c, v in cases.items():
            rows[c] = [tuple(b) for b in v["boxes"]]
    return rows


def metric():
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    phi, g, rank = sel["phi"], sel["g"], sel["rank"]
    fps = footprints()
    names = list(fps)
    P = np.column_stack([load_of(p.s, fps[c])[p.f] for c in names])
    U = factor(p.K).solve(P)
    A = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))           # modes x footprints
    total = np.sqrt((A ** 2).sum(axis=0))
    own = {}
    for size in SIZES:
        keep = np.r_[np.arange(rv.N_BASE), rank[:size - rv.N_BASE]]
        miss = np.setdiff1d(np.arange(rv.N_MODES), keep)
        m = 100 * np.sqrt((A[miss] ** 2).sum(axis=0)) / total
        own[size] = {c: float(v) for c, v in zip(names, m)}
    score = json.loads((ct.OUT / "fresh2" / "score.json").read_text())["models"]["B"]["releases"]
    lib = {r["size"]: {k: r[k] for k in ("p90", "median", "max")} for r in sel["table"] if r["size"] in SIZES}
    rec = {"exploratory": True, "definition": __doc__.split("\n\n")[1], "sizes": SIZES, "own_metric_pct": own,
           "library_1_6_cells": lib, "rule_sizes": sel["size"], "model_B_error_pct_R17_R32": {c: score[c]["error_pct"] for c in score},
           "cpu_s": time.process_time() - c0}
    (OUT / "metric_own.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print("sizes", sel["size"], "library 1/6 cells at 64:", lib.get(64))
    print("release  " + "  ".join(f"m@{s}" for s in SIZES) + "   B error (R17-R32)")
    for c in names:
        e = score.get(c, {}).get("error_pct")
        print(f"{c:5s} " + "  ".join(f"{own[s][c]:5.2f}" for s in SIZES) + (f"   {e:.3f}" if e is not None else ""))
    print(f"CPU {rec['cpu_s']:.1f} s")


def strip_boxes():
    """Step D2 library extension: strips flush with each clamped edge, widths 1/24 and 1/12, lengths 1/3 and 2/3 stepped by 1/6,
    excluding any overlap with the strain patch. None equals an R1-R32 footprint (R19/R20 is offset 1/24 from its edge)."""
    out = []
    for w in (1 / 24, 1 / 12):
        for ln in (1 / 3, 2 / 3):
            for s0 in np.arange(0, 1 - ln + 1e-9, 1 / 6):
                a, b = float(s0), float(s0 + ln)
                for box in ((0.0, w, a, b), (1 - w, 1.0, a, b), (a, b, 0.0, w), (a, b, 1 - w, 1.0)):
                    if not rv.overlaps(box, ct.STR):
                        out.append(box)
    return out


def ranking(p, phi, g, boxes):
    """rule_v2.select steps 3-4 for a given library (same normalization and ranking)."""
    U = factor(p.K).solve(np.column_stack([load_of(p.s, [b])[p.f] for b in boxes]))
    U = U / np.sqrt(np.einsum("ij,ij->j", U, np.asarray(p.K @ U)))
    A = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))
    return rv.N_BASE + np.argsort(-np.sqrt((A[rv.N_BASE:] ** 2).sum(axis=1)), kind="stable")


def library():
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    phi, g = sel["phi"], sel["g"]
    base, strips = rv.library_boxes(), strip_boxes()
    fps = footprints()
    assert not any(sorted(s) == sorted(f) for s in strips for fp in fps.values() for f in fp)
    ranks = {"original": sel["rank"], "with_strips": ranking(p, phi, g, base + strips)}
    assert np.array_equal(ranking(p, phi, g, base), sel["rank"])          # reproduces the frozen ranking
    names = list(fps)
    U = factor(p.K).solve(np.column_stack([load_of(p.s, fps[c])[p.f] for c in names]))
    A = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))
    total = np.sqrt((A ** 2).sum(axis=0))
    res = {}
    for lib, rank in ranks.items():
        res[lib] = {}
        for size in SIZES:
            keep = np.r_[np.arange(rv.N_BASE), rank[:size - rv.N_BASE]]
            miss = np.setdiff1d(np.arange(rv.N_MODES), keep)
            res[lib][size] = {c: float(v) for c, v in zip(names, 100 * np.sqrt((A[miss] ** 2).sum(axis=0)) / total)}
    shared = {s: len(set(ranks["original"][:s - rv.N_BASE]) & set(ranks["with_strips"][:s - rv.N_BASE])) for s in SIZES}
    rec = {"exploratory": True, "n_library": {"original": len(base), "strips_added": len(strips)}, "strips": strips,
           "own_metric_pct": res, "shared_modes_in_first_k": shared, "cpu_s": time.process_time() - c0}
    (OUT / "library_strips.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"library: {len(base)} cells + {len(strips)} strips; ranking reproduces the frozen one")
    for size in (48, 56, 64, 72):
        o, w = res["original"][size], res["with_strips"][size]
        others = [c for c in names if c not in ("R19", "R20")]
        print(f"size {size}: R19/R20 {o['R19']:.2f} -> {w['R19']:.2f} | max of other 30: {max(o[c] for c in others):.2f} -> "
              f"{max(w[c] for c in others):.2f} (worst {max(others, key=lambda c: w[c])}) | median of others {np.median([o[c] for c in others]):.2f}"
              f" -> {np.median([w[c] for c in others]):.2f} | modes shared {shared[size] if size in shared else '-'} of {size - rv.N_BASE}")
    print(f"CPU {rec['cpu_s']:.1f} s")


def ring_boxes():
    """Step D2b: narrow strips around the strain patch STR = (x0, x1, y0, y1): parallel to each side, widths 1/24 and 1/12, gaps 0 and 1/24,
    each extending 1/12 beyond the side's ends (clipped to the panel)."""
    x0, x1, y0, y1 = ct.STR
    clip = lambda a, b: (max(0.0, a), min(1.0, b))
    out = []
    for w in (1 / 24, 1 / 12):
        for gap in (0.0, 1 / 24):
            ya, yb = clip(y0 - 1 / 12, y1 + 1 / 12)
            xa, xb = clip(x0 - 1 / 12, x1 + 1 / 12)
            for box in ((x1 + gap, x1 + gap + w, ya, yb), (x0 - gap - w, x0 - gap, ya, yb),
                        (xa, xb, y1 + gap, y1 + gap + w), (xa, xb, y0 - gap - w, y0 - gap)):
                if 0 <= box[0] and box[1] <= 1 and 0 <= box[2] and box[3] <= 1 and not rv.overlaps(box, ct.STR):
                    out.append(tuple(float(v) for v in box))
    return out


def variants():
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    phi, g = sel["phi"], sel["g"]
    base, ring = rv.library_boxes(), ring_boxes()
    fps = footprints()
    names = list(fps)
    assert not any(sorted(s) == sorted(f) for s in ring for fp in fps.values() for f in fp)
    U = factor(p.K).solve(np.column_stack([load_of(p.s, fps[c])[p.f] for c in names]))
    A = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))
    total = np.sqrt((A ** 2).sum(axis=0))
    def missed(rank, size, j):
        keep = np.r_[np.arange(rv.N_BASE), rank[:size - rv.N_BASE]]
        miss = np.setdiff1d(np.arange(rv.N_MODES), keep)
        return float(100 * np.sqrt((A[miss, j] ** 2).sum()) / total[j])
    ranks = {"original": sel["rank"], "with_ring": ranking(p, phi, g, base + ring)}
    res = {lib: {s: {c: missed(r, s, j) for j, c in enumerate(names)} for s in SIZES} for lib, r in ranks.items()}
    # D2c: load-aware ranking (each footprint ranks modes 41-200 by its own |A_i|); size at which its own metric first falls to 1%
    aware = {}
    for j, c in enumerate(names):
        r = rv.N_BASE + np.argsort(-np.abs(A[rv.N_BASE:, j]), kind="stable")
        curve = {s: missed(r, s, j) for s in range(40, 201, 4)}
        aware[c] = {"m_at_64": curve[64], "m_at_56": curve[56], "size_for_1pct": min([s for s, v in curve.items() if v <= 1.0], default=None)}
    rec = {"exploratory": True, "ring": ring, "own_metric_pct": res, "load_aware": aware, "cpu_s": time.process_time() - c0}
    (OUT / "variants.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"D2b ring library: {len(base)} cells + {len(ring)} ring strips")
    others = [c for c in names if c not in ("R19", "R20")]
    for size in (56, 64, 72):
        o, w = res["original"][size], res["with_ring"][size]
        print(f"  size {size}: R19/R20 {o['R19']:.2f} -> {w['R19']:.2f} | max of other 30 {max(o[c] for c in others):.2f} -> "
              f"{max(w[c] for c in others):.2f} | median of others {np.median([o[c] for c in others]):.2f} -> {np.median([w[c] for c in others]):.2f}")
    print("D2c load-aware ranking (own load): R19/R20 m@56 %.2f m@64 %.2f, size for <=1%%: %s; largest size needed by any other footprint: %s"
          % (aware["R19"]["m_at_56"], aware["R19"]["m_at_64"], aware["R19"]["size_for_1pct"],
             max(aware[c]["size_for_1pct"] for c in others)))
    print(f"CPU {rec['cpu_s']:.1f} s")


def maxrank():
    """Step D2d: rank modes 41-200 by max over library loads of the share of that load's strain signal carried by the mode,
    s_il = A_il^2 / sum_i A_il^2 (a load-coverage ranking), instead of the frozen sum over loads. Libraries: original cells; cells + strips."""
    OUT.mkdir(parents=True, exist_ok=True)
    c0 = time.process_time()
    p = rp.Panel()
    sel = rv.select(p)
    phi, g = sel["phi"], sel["g"]
    fps = footprints()
    names = list(fps)
    def contrib(boxes):
        U = factor(p.K).solve(np.column_stack([load_of(p.s, [b])[p.f] for b in boxes]))
        return (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))
    U = factor(p.K).solve(np.column_stack([load_of(p.s, fps[c])[p.f] for c in names]))
    Af = (g @ phi)[:, None] * (phi.T @ np.asarray(p.M @ U))
    total = np.sqrt((Af ** 2).sum(axis=0))
    def missed(rank, size, j):
        keep = np.r_[np.arange(rv.N_BASE), rank[:size - rv.N_BASE]]
        miss = np.setdiff1d(np.arange(rv.N_MODES), keep)
        return float(100 * np.sqrt((Af[miss, j] ** 2).sum()) / total[j])
    out = {}
    for lib, boxes in (("cells", rv.library_boxes()), ("cells_and_strips", rv.library_boxes() + strip_boxes())):
        Al = contrib(boxes)
        share = Al ** 2 / (Al ** 2).sum(axis=0, keepdims=True)
        rank = rv.N_BASE + np.argsort(-share[rv.N_BASE:].max(axis=1), kind="stable")
        out[lib] = {s: {c: missed(rank, s, j) for j, c in enumerate(names)} for s in SIZES}
    base = {s: {c: missed(sel["rank"], s, j) for j, c in enumerate(names)} for s in SIZES}
    rec = {"exploratory": True, "frozen_sum_ranking": base, "max_share_ranking": out, "cpu_s": time.process_time() - c0}
    (OUT / "maxrank.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    others = [c for c in names if c not in ("R19", "R20")]
    for size in (56, 64, 72):
        line = f"size {size}: frozen R19/R20 {base[size]['R19']:.2f}, others max {max(base[size][c] for c in others):.2f}"
        for lib, r in out.items():
            line += f" | max-share[{lib}] R19/R20 {r[size]['R19']:.2f}, others max {max(r[size][c] for c in others):.2f} median {np.median([r[size][c] for c in others]):.2f}"
        print(line)
    print(f"CPU {rec['cpu_s']:.1f} s")


if __name__ == "__main__":
    {"metric": metric, "library": library, "variants": variants, "maxrank": maxrank}[sys.argv[1]]()
