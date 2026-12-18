"""Fourth panel evaluation, DRAFT (17 Dec 2026): region selection by a fixed rule and static preflight. Static and linear only; reads no
nonlinear result. Run from panel/ with one BLAS thread. Nothing is frozen; output goes to results/panel/panel4_draft/.

    python panel4_select.py select      candidate survey and selection -> selection.json
    python panel4_select.py preflight   static feasibility of the selected regions and the alternates -> preflight.json

Candidates: axis-aligned rectangles with width in {2, 4, 6, 10} and height in {2, 4, 6, 10, 16} elements, left and lower edge from 8 in steps of 4,
entirely inside [8, 40] x [8, 40] (806 remain after the exclusions). Excluded: overlap with the strain patch, equality with the single box of any
R1-R48 footprint, equality with a library cell (aligned 1/6 or 1/12 cells). **Narrow family: only candidates whose shorter side is 2 elements are
eligible** (398). On this survey every broader candidate has an indicator below 1%, so a width rule and the indicator agree on all broad loads; only
among narrow loads can the indicator say something that a width rule does not (209 of 398 are flagged).
Indicator: omitted modal strain of the existing universal basis (model B, 64 coordinates) against 400 modes, 48 x 48 mesh (rule_v3 definition).
Selection: for each band the target indicator is A 2.2, B 1.35, C 0.85, D 0.4 (percent), bands A > 2.0, B 1.2-1.5, C 0.7-0.95, D < 0.6; take the
candidate closest to the target in absolute difference; ties go to the smaller (x0, y0, width, height). The four boxes must be pairwise different
(they are, by band).
Alternates for each band: the next two candidates by the same ordering. Preflight at 1.0 E0 only (no step-down): a selected region that is infeasible is
replaced by its first feasible alternate; if a band has no feasible region among the selected and two alternates, work stops before freezing.
"""
import json
import sys

import numpy as np

import check_transient as ct
import explore_review_static as es
import explore_strip_mesh as m
from panel2_set import overlaps
from panel3_set import PAIRS48
from preflight import PAIRS as P1
import panel2_set as p2

OUT = ct.OUT / "panel4_draft"
BANDS = {"A": (2.0, 99.0, 2.2), "B": (1.2, 1.5, 1.35), "C": (0.7, 0.95, 0.85), "D": (0.0, 0.6, 0.4)}


def candidates():
    old = {tuple(tuple(round(x * 48) for x in b) for b in boxes) for _, boxes, _ in P1 + p2.PAIRS}
    old |= {tuple(tuple(b) for b in boxes) for _, boxes, _, _ in PAIRS48}
    cells = {(i * 48 // n, (i + 1) * 48 // n, j * 48 // n, (j + 1) * 48 // n) for n in (6, 12) for i in range(n) for j in range(n)}
    out = []
    for w in (2, 4, 6, 10):
        for h in (2, 4, 6, 10, 16):
            for x in range(8, 41 - w, 4):
                for y in range(8, 41 - h, 4):
                    b = (x, x + w, y, y + h)
                    if min(w, h) != 2 or b in cells or (b,) in old or overlaps(tuple(v / 48 for v in b), ct.STR):
                        continue
                    out.append(b)
    return out


def select():
    s, asm, lam, phi, G = es.modes(400)
    v, _ = es.bases()
    keep = np.zeros(400, bool); keep[v] = True
    rows = []
    for b in candidates():
        A = G * (phi.T @ m.load_of(s, [tuple(x / 48 for x in b)])[asm.free]) / lam
        f = lambda N: float(100 * np.sqrt((A[:N][~keep[:N]]**2).sum() / (A[:N]**2).sum()))
        rows.append({"box48": b, "N200": f(200), "N400": f(400)})
    out = {"n_candidates": len(rows), "bands": {}, "selected": {}, "alternates": {}}
    for band, (lo, hi, target) in BANDS.items():
        ok = sorted((r for r in rows if lo <= r["N400"] < hi), key=lambda r: (abs(r["N400"] - target), r["box48"][0], r["box48"][2], r["box48"][1] - r["box48"][0], r["box48"][3] - r["box48"][2]))
        out["bands"][band] = len(ok)
        out["selected"][band] = ok[0]; out["alternates"][band] = ok[1:3]
        print(band, len(ok), "selected", ok[0], "alternates", [a["box48"] for a in ok[1:3]], flush=True)
    (OUT / "selection.json").write_text(json.dumps(out, indent=1))


def preflight():
    sel = json.loads((OUT / "selection.json").read_text())
    s, asm, K0, lam, phi, E0 = p2.setup()
    import panel3_set as p3
    from panel_fast import preload
    from qualify_mesh import critical
    from check_transient import H
    f = asm.free; res = {}
    for band in BANDS:
        for kind, rs in (("selected", [sel["selected"][band]]), ("alternate", sel["alternates"][band])):
            for r in rs:
                g = m.load_of(s, [tuple(x / 48 for x in r["box48"])])
                out = {"band": band, "kind": kind, "box48": r["box48"], "N400": r["N400"], "level": {}}
                for lev in (1.0,):
                    ok = True; info = []
                    for sign in (+1, -1):
                        d = 1.0 * H
                        try:
                            for _ in range(8):
                                ps = []
                                u, p = preload(asm, g, g, sign * d, history=ps)
                                U = asm.strain_energy(u)
                                if abs(U / (lev * E0) - 1) < 1e-4:
                                    break
                                d *= np.sqrt(lev * E0 / U)
                            else:
                                raise RuntimeError("energy matching")
                            lam_c, cb = critical(asm, u, K0, 48)
                            mono = bool(np.all(np.diff(np.abs(ps)) > 0))
                            info.append({"sign": sign, "resultant_N": float(p), "deflection_h": float(sign * d / H), "critical": lam_c, "monotonic": mono,
                                         "share_m10": float((np.cumsum(0.5 * lam * (phi.T @ (asm.M @ u[f]))**2) / (0.5 * u[f] @ (K0 @ u[f])))[9])})
                            ok &= mono and lam_c >= 0.05
                        except RuntimeError as e:
                            info.append({"sign": sign, "failed": str(e)}); ok = False
                    out["level"][str(lev)] = {"feasible": ok, "cases": info}
                    if ok:
                        out["final_level_E0"] = lev; break
                res[f"{band}_{kind}_{'_'.join(map(str, r['box48']))}"] = out
                print(band, kind, r["box48"], "level", out.get("final_level_E0"), flush=True)
    (OUT / "preflight.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); {"select": select, "preflight": preflight}[sys.argv[1]]()
