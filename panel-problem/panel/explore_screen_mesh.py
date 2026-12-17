"""Exploratory (post hoc, linear and static; frozen files unchanged): do the static-check decisions of the third protocol depend on the
mesh or on the candidate pool, and does the check add anything to a purely geometric rule? Run from panel/ with one BLAS thread.

    python explore_screen_mesh.py run 48 | run 96      -> results/panel/explore_fresh3/screen_mesh/metrics_<n>.json
    python explore_screen_mesh.py history              -> results/panel/explore_fresh3/screen_mesh/history_48.json (linear free vibration from
                                                          the static state, 200 modes, 20 ms: does the RMS share of the omitted strain equal the check?)
    python explore_screen_mesh.py bases                -> results/panel/explore_fresh3/screen_mesh/bases_48.json (indicator of every scored basis,
                                                          relative to 200 and to 400 modes, against pass and miss; Sets I and II from metric_own.json)
    python explore_screen_mesh.py compare              -> results/panel/explore_fresh3/screen_mesh/comparison.json

Fixed before running: meshes 48 and 96; the eight load regions of the third set; 64 retained coordinates (modes 1-40 plus 24 ranked);
both ranking rules repeated on each mesh; threshold 1% unchanged. Three variants of the pool, reported separately:
  P200      ranked among 200 modes, missed share relative to 200 modes (the protocol's definition)
  P400      ranked among 400 modes, missed share relative to 400 modes
  P200in400 ranked among 200 modes, missed share relative to 400 modes (shows what the 200-mode pool cannot see)
The 48/P200 values must reproduce the sealed models3/metrics.json.
Geometric comparator (post hoc): flag a region when it is an edge strip.
"""
import json
import sys
import time

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.stats import spearmanr

import explore_strip_mesh as m
from panel3_set import PAIRS48
from rule_v2 import library_boxes

OUT = m.OUT.parent / "screen_mesh"
BASE, SIZE, TOL = 40, 64, 1.0


def run(n):
    c0 = time.process_time()
    s, asm, _ = m.setup(n)
    f, mask = asm.free, m.mask_of(s, m.ct.STR)
    K = asm.tangent(np.zeros(asm.n))
    lam, phi = eigsh(K, k=400, M=asm.M, sigma=0.0, which="LM", ncv=480, v0=np.random.default_rng(31).normal(size=len(f)), tol=1e-10)
    o = np.argsort(lam); lam, phi = lam[o], phi[:, o]
    lin = lambda z: (asm.surface_strain(z, mask, m.ct.H)[..., 1] - asm.surface_strain(-z, mask, m.ct.H)[..., 1]) / 2
    G = np.empty(400)
    for i in range(0, 400, 8):
        z = np.zeros((8, asm.n)); z[:, f] = phi[:, i:i + 8].T
        G[i:i + 8] = lin(z)
    lu = m.factor(K)
    lib = np.zeros((400, 0))
    boxes = library_boxes()
    for i in range(0, len(boxes), 16):
        P = np.column_stack([m.load_of(s, [b])[f] for b in boxes[i:i + 16]])
        U = lu.solve(P)
        lib = np.column_stack([lib, G[:, None] * (phi.T @ P) / lam[:, None] / np.sqrt(np.einsum("ij,ij->j", U, P))])
    out = {"mesh": n, "library": len(boxes), "hz": [float(np.sqrt(lam[i]) / 2 / np.pi) for i in (0, 39, 199, 399)], "regions": {}}
    score = np.sqrt((lib**2).sum(axis=1))

    def keep(a, pool):
        k = np.zeros(400, bool); k[:BASE] = True
        k[BASE + np.argsort(-a[BASE:pool], kind="stable")[:SIZE - BASE]] = True
        return k
    missed = lambda A, k, pool: float(100 * np.sqrt((A[:pool][~k[:pool]]**2).sum() / (A[:pool]**2).sum()))
    for first, bx, _, group in PAIRS48:
        A = G * (phi.T @ m.load_of(s, [tuple(x / 48 for x in b) for b in bx])[f]) / lam
        row = {"group": group}
        for rule, a in (("universal", score), ("load_aware", np.abs(A))):
            k2, k4 = keep(a, 200), keep(a, 400)
            row[rule] = {"P200": missed(A, k2, 200), "P400": missed(A, k4, 400), "P200in400": missed(A, k2, 400)}
        out["regions"][f"R{first}"] = row
        print(n, f"R{first}", group, json.dumps({r: {k: round(v, 3) for k, v in row[r].items()} for r in ("universal", "load_aware")}), flush=True)
        if n == 48:
            np.savez(OUT / f"A_48_R{first}.npz", A=A, lam=lam, universal=keep(score, 200), load_aware=keep(np.abs(A), 200))
    out["cpu_s"] = time.process_time() - c0
    if n == 48:
        sealed = json.loads((m.ct.OUT / "models3" / "metrics.json").read_text())["footprints"]
        for r, v in sealed.items():
            assert abs(out["regions"][r]["universal"]["P200"] - v["m_V_pct"]) < 1e-3 * v["m_V_pct"], r
            assert abs(out["regions"][r]["load_aware"]["P200"] - v["m_L_pct"]) < 1e-3 * v["m_L_pct"], r
        print("48/P200 reproduces the sealed metrics")
    (OUT / f"metrics_{n}.json").write_text(json.dumps(out, indent=1))
    print("CPU-s", round(out["cpu_s"]), flush=True)


def history():
    t, out = m.t, {}
    for first, *_ in PAIRS48:
        d = np.load(OUT / f"A_48_R{first}.npz")
        A, w = d["A"][:200], np.sqrt(d["lam"][:200])
        C = np.cos(np.outer(t, w))
        full = C @ A
        rms = lambda x: float(np.sqrt(np.mean(x**2)))
        out[f"R{first}"] = {"full_rms_over_peak": rms(full) / float(np.abs(full).max())}
        for rule in ("universal", "load_aware"):
            k = d[rule][:200]
            e = C[:, ~k] @ A[~k]
            out[f"R{first}"][rule] = {"check_pct": float(100 * np.sqrt((A[~k]**2).sum() / (A**2).sum())), "rms_share_pct": 100 * rms(e) / rms(full),
                                     "peak_normalized_pct": 100 * rms(e) / float(np.abs(full).max()), "abs_static_share_pct": float(100 * abs(A[~k].sum() / A.sum()))}
        print(f"R{first}", json.dumps(out[f"R{first}"]))
    (OUT / "history_48.json").write_text(json.dumps(out, indent=1))


def bases():
    J = lambda p: json.loads((m.ct.OUT / p).read_text())
    s1, s2, s3 = J("fresh/score.json"), J("fresh2/score.json"), J("fresh3/score.json")["rows"]
    own = J("explore_edge/metric_own.json")["own_metric_pct"]
    e40 = {**{k: v["error_pct"] for k, v in s1["arms"]["B"]["releases"].items()}, **s2["baselines"]["first-protocol Arm B"]["error_pct"]}
    e64 = {k: v["error_pct"] for k, v in s2["models"]["B"]["releases"].items()}

    def tab(ind, err):
        c = {"missed_flagged": [], "missed_not_flagged": [], "passed_flagged": [], "passed_not_flagged": []}
        for k in err:
            c[("missed" if err[k] >= TOL else "passed") + ("_flagged" if ind[k] > TOL else "_not_flagged")].append(k)
        first = [k for k in err if int(k[1:]) % 2]
        return {"counts": [len(v) for v in c.values()], **c, "spearman_regions": float(spearmanr([ind[k] for k in first], [max(err[k], err[f"R{int(k[1:]) + 1}"]) for k in first])[0])}
    out = {"40 lowest, Sets I and II, N200": tab(own["40"], e40), "universal 64, Set II, N200": tab(own["64"], e64), "indicator": {}}
    v96 = np.array(J("models3/V96_model.json")["modes_used"]) - 1
    for name, arm in (("universal 64", "V"), ("load-aware 64", "L"), ("universal 96", "V96")):
        for N in (200, 400):
            ind = {}
            for first, *_ in PAIRS48:
                d = np.load(OUT / f"A_48_R{first}.npz"); A = d["A"][:N]
                k = np.zeros(400, bool)
                if arm == "V96":
                    k[v96] = True
                else:
                    k = d["universal" if arm == "V" else "load_aware"].copy()
                ind[f"R{first}"] = ind[f"R{first + 1}"] = float(100 * np.sqrt((A[~k[:N]]**2).sum() / (A**2).sum()))
            out[f"{name}, Set III, N{N}"] = tab(ind, {c: v["error_pct"] for c, v in s3[arm].items()})
            out["indicator"][f"{name}, N{N}"] = ind
    out["outside_200_pct"] = {f"R{f}": float(100 * np.sqrt((np.load(OUT / f"A_48_R{f}.npz")["A"][200:]**2).sum() / (np.load(OUT / f"A_48_R{f}.npz")["A"]**2).sum())) for f, *_ in PAIRS48}
    (OUT / "bases_48.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, v["counts"] + [round(v["spearman_regions"], 2)] if "counts" in v else {a: (round(b, 2) if isinstance(b, float) else "") for a, b in v.items()})


def compare():
    d = {n: json.loads((OUT / f"metrics_{n}.json").read_text()) for n in (48, 96)}
    rows = json.loads((m.ct.OUT / "fresh3" / "score.json").read_text())["rows"]
    err = lambda arm, r: [float(rows[arm][q]["error_pct"]) for q in (r, f"R{int(r[1:]) + 1}")]
    res = {"regions": {}, "flag_changes_48_to_96": {}, "region_spearman": {}, "geometric_rule": {}}
    names = list(d[48]["regions"])
    for rule, arm in (("universal", "V"), ("load_aware", "L")):
        worst = np.array([max(err(arm, r)) for r in names])
        for pool in ("P200", "P400", "P200in400"):
            a, b = (np.array([d[n]["regions"][r][rule][pool] for r in names]) for n in (48, 96))
            res["flag_changes_48_to_96"][f"{rule}/{pool}"] = {"flags_48": [r for r, x in zip(names, a) if x > TOL], "flags_96": [r for r, x in zip(names, b) if x > TOL],
                "largest_relative_change_pct": float(100 * np.max(np.abs(b / a - 1))), "rank_correlation_48_96": float(spearmanr(a, b)[0]),
                "values_48": a.round(3).tolist(), "values_96": b.round(3).tolist()}
        a = np.array([d[48]["regions"][r][rule]["P200"] for r in names])
        res["region_spearman"][rule] = float(spearmanr(a, worst)[0])
        res["regions"][rule] = {r: {"metric_pct": float(x), "worst_error_pct": float(w)} for r, x, w in zip(names, a, worst)}
        edge = [r for r in names if d[48]["regions"][r]["group"] == "edge strip"]
        res["geometric_rule"][rule] = {"edge_strip_regions": edge, "flagged_by_check": [r for r, x in zip(names, a) if x > TOL],
                                      "regions_with_a_miss": [r for r, w in zip(names, worst) if w >= TOL]}
    res["cpu_s"] = {n: d[n]["cpu_s"] for n in d}
    (OUT / "comparison.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(int(sys.argv[2])), "history": history, "bases": bases, "compare": compare}[sys.argv[1]]()
