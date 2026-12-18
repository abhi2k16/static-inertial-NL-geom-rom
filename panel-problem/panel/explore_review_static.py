"""Exploratory analyses for the review (17 Dec 2026; linear and static or from stored histories; frozen files only read).

    python explore_review_static.py pools       flags of the Set III bases against assessment pools of 200 to 1200 modes (48 x 48)
    python explore_review_static.py regions     region-level counts (a region is inadequate if either direction misses)
    python explore_review_static.py peaks       errors of the peak strain magnitude, Set III, V and L, with the scored history errors
    python explore_review_static.py cutoffs     false and missed warnings of the two prespecified bases for cutoffs 0.5 to 2.0% (region level)
    python explore_review_static.py loads       common-basis indicator of many candidate loads: where do the indicator and the edge-strip rule
                                                disagree? (200- and 400-mode assessment)
Output: results/panel/explore_fresh3/review/{pools,regions,peaks,loads}.json
"""
import json
import sys

import numpy as np
from scipy.sparse.linalg import eigsh

import explore_strip_mesh as m
from panel3_set import PAIRS48
from rule_v2 import overlaps

ROOT = m.ct.OUT
OUT = ROOT / "explore_fresh3" / "review"
J = lambda p: json.loads((ROOT / p).read_text())
POOLS = (200, 250, 300, 400, 600, 800, 1000, 1200)


def modes(n):
    f = OUT / f"modes_{n}.npz"
    s, asm, _ = m.setup(48)
    if f.exists():
        d = np.load(f); return s, asm, d["lam"], d["phi"], d["G"]
    K = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K, k=n, M=asm.M, sigma=0.0, which="LM", tol=1e-10)
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    mask = m.mask_of(s, m.ct.STR); G = np.empty(n)
    lin = lambda z: (asm.surface_strain(z, mask, m.ct.H)[..., 1] - asm.surface_strain(-z, mask, m.ct.H)[..., 1]) / 2
    for i in range(0, n, 50):
        z = np.zeros((min(50, n - i), asm.n)); z[:, asm.free] = phi[:, i:i + 50].T; G[i:i + 50] = lin(z)
    if n <= 400:
        np.savez(f, lam=lam, phi=phi, G=G)
    return s, asm, lam, phi, G


def bases():
    v = np.array(J("models2/v2B_model.json")["modes_used"]) - 1
    v96 = np.array(J("models3/V96_model.json")["modes_used"]) - 1
    return v, v96


def pools():
    s, asm, lam, phi, G = modes(1200)
    v, v96 = bases(); rows = J("fresh3/score.json")["rows"]; out = {}
    for first, bx, _, group in PAIRS48:
        r = f"R{first}"
        A = G * (phi.T @ m.load_of(s, [tuple(x / 48 for x in b) for b in bx])[asm.free]) / lam
        l = np.array(J(f"models3/L_{r}_model.json")["modes_used"]) - 1
        out[r] = {"group": group, **{n: {N: float(100 * np.sqrt((A[np.setdiff1d(np.arange(N), k)]**2).sum() / (A[:N]**2).sum())) for N in POOLS} for n, k in (("V", v), ("L", l), ("V96", v96))},
                  "worst_error_pct": {a: max(rows[a][c]["error_pct"] for c in (r, f"R{first + 1}")) for a in ("V", "L", "V96")}}
        print(r, {n: [round(x, 2) for x in out[r][n].values()] for n in ("V", "L", "V96")}, flush=True)
    out = {"pools": POOLS, "regions": out, "decisions_by_region": {}}
    for n in ("V", "L", "V96"):
        for N in POOLS:
            c = [0, 0, 0, 0]
            for q in out["regions"].values():
                c[2 * (q["worst_error_pct"][n] < 1) + (q[n][N] <= 1)] += 1
            out["decisions_by_region"][f"{n} N{N}"] = c   # missed flagged, missed not flagged, passed flagged, passed not flagged
    (OUT / "pools.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["decisions_by_region"]))


def regions():
    b = J("explore_fresh3/screen_mesh/bases_48.json"); out = {}
    for key, c in b.items():
        if not (isinstance(c, dict) and "counts" in c):
            continue
        reg = lambda r: f"R{int(r[1:]) if int(r[1:]) % 2 else int(r[1:]) - 1}"
        mis = {reg(r) for r in c["missed_flagged"] + c["missed_not_flagged"]}; fl = {reg(r) for r in c["missed_flagged"] + c["passed_flagged"]}
        al = {reg(r) for k in ("missed_flagged", "missed_not_flagged", "passed_flagged", "passed_not_flagged") for r in c[k]}
        out[key] = {"counts": [len(mis & fl), len(mis - fl), len(fl - mis), len(al - mis - fl)], "missed_not_flagged": sorted(mis - fl), "passed_flagged": sorted(fl - mis)}
        print(key, out[key])
    (OUT / "regions.json").write_text(json.dumps(out, indent=1))


def peaks():
    rows = J("fresh3/score.json")["rows"]; out = {}
    for a, tag in (("V", "V"), ("L", "L")):
        for c in rows[a]:
            p = np.load(ROOT / f"fresh3/pred/pred_{tag}_{c}.npz")["strain"][:, 1]; q = np.load(ROOT / f"fresh3/reference/ref_{c}_k6.npz")["strain"][:, 1]
            out[f"{a} {c}"] = {"history": rows[a][c]["error_pct"], "peak_abs": float(100 * (np.abs(p).max() / np.abs(q).max() - 1)), "max": float(100 * (p.max() - q.max()) / np.abs(q).max()),
                               "min": float(100 * (p.min() - q.min()) / np.abs(q).max()), "largest_instant": float(100 * np.abs(p - q).max() / np.abs(q).max())}
            print(a, c, {k: round(x, 2) for k, x in out[f"{a} {c}"].items()})
    (OUT / "peaks.json").write_text(json.dumps(out, indent=1))


def loads():
    s, asm, lam, phi, G = modes(400); v, _ = bases()
    keep = np.zeros(400, bool); keep[v] = True; out = []
    strips = [(a, a + w, y, y + L) for w in (2, 3, 4) for a in (1, 2, 47 - w, 46 - w) for L in (12, 16, 20, 28) for y in range(2, 47 - L, 4)]
    strips += [(y, y + L, a, a + w) for w in (2, 3, 4) for a in (1, 2, 47 - w, 46 - w) for L in (12, 16, 20, 28) for y in range(2, 47 - L, 4)]
    inner = [(x, x + w, y, y + h) for w in (2, 4, 6, 10) for h in (2, 4, 6, 10, 16) for x in range(8, 41 - w, 4) for y in range(8, 41 - h, 4)]
    for kind, L in (("edge strip", strips), ("interior", inner)):
        for b in dict.fromkeys(L):
            u = tuple(x / 48 for x in b)
            if overlaps(u, m.ct.STR):
                continue
            A = G * (phi.T @ m.load_of(s, [u])[asm.free]) / lam
            f = lambda N: float(100 * np.sqrt((A[:N][~keep[:N]]**2).sum() / (A[:N]**2).sum()))
            out.append({"kind": kind, "box48": b, "N200": f(200), "N400": f(400)})
    for kind in ("edge strip", "interior"):
        x = [o for o in out if o["kind"] == kind]
        print(kind, len(x), {N: {"flagged": sum(o[N] > 1 for o in x), "not": sum(o[N] <= 1 for o in x)} for N in ("N200", "N400")}, "clear disagreement at N400:",
              sum((o["N400"] < .7) if kind == "edge strip" else (o["N400"] > 1.5) for o in x))
    (OUT / "loads.json").write_text(json.dumps(out))



def cutoffs():
    """Region-level false and missed warnings of the two prespecified 64-coordinate bases (Set III) for cutoffs 0.5 to 2.0%, with the
    indicator against 200 and against 400 modes (bases_48.json). A region is inadequate if either direction misses the 1% tolerance.
    -> results/panel/explore_fresh3/review/cutoffs.json. Exploratory; the prespecified cutoff is 1% with 200 modes."""
    b = J("explore_fresh3/screen_mesh/bases_48.json")["indicator"]; s = J("fresh3/score.json")["rows"]; out = {"cutoffs": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0], "rows": {}}
    for arm, name in (("V", "universal 64"), ("L", "load-aware 64")):
        for N in (200, 400):
            ind = b[f"{name}, N{N}"]; rows = []
            for c in out["cutoffs"]:
                fw = ms = 0
                for r in range(33, 49, 2):
                    e = max(s[arm][f"R{r}"]["error_pct"], s[arm][f"R{r + 1}"]["error_pct"]); f = ind[f"R{r}"] > c
                    fw += bool(f and e < 1); ms += bool((not f) and e >= 1)
                rows.append([fw, ms])
            out["rows"][f"{arm} N{N}"] = rows; print(arm, N, rows)
    (OUT / "cutoffs.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); globals()[sys.argv[1]]()
