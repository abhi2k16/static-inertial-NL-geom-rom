"""Exploratory prediction-tolerance sensitivity analysis (19 Dec 2026, after all four sets were scored). No simulation: it recounts acceptable
predictions from the stored unrounded errors of the frozen scoring files at other tolerances. Routing decisions (strategy C) and screening
cutoff stay as recorded; the tolerance 1.0% reproduces every stored pass count (asserted).

    python explore_tolerance_sensitivity.py   -> results/panel/explore_fresh3/review/tolerance_sensitivity.json

Errors are the stored peak- or median-normalized errors of each scoring (weak-output normalization of the protocol is therefore kept). A
missing or failed prediction (error None) never meets any tolerance. Release level: one count per prediction. Region level: the larger error
of the two directions of a region (releases 2k-1 and 2k of a set; Set III pairs R33/R34, ...), the Set IV definition.
For every strategy also: the critical tolerance of the specified count = the k-th smallest error. Acceptance is the strict inequality
e < tau, so the count is reached for every tolerance strictly ABOVE this value and not at it (k = 14 of 16 for Sets I-III; for Set IV
there is no prescribed count and "all" is a descriptive measure of complete coverage: the largest release or regional error).
"continuous": exact comparisons over all tolerances (the counts change only at stored errors): intervals (lo, hi] of tolerance on which
one strategy is acceptable in more cases than another, at release and region level.
"""
import json
import numpy as np
import check_transient as ct

TOL = [0.25, 0.50, 0.60, 0.75, 0.90, 1.00, 1.10, 1.20, 1.50, 2.00]
R = ct.OUT


def load(f):
    return json.loads((R / f).read_text())


def errs(rows):
    return {c: (v["error_pct"] if v["error_pct"] is not None else np.inf) for c, v in rows.items()}


def region_max(e):
    cases = sorted(e, key=lambda c: int(c[1:]))
    return {f"{a}/{b}": max(e[a], e[b]) for a, b in zip(cases[0::2], cases[1::2])}


def count(e, tol):
    return int(sum(v < tol for v in e.values()))


def kth(e, k):
    s = sorted(e.values())
    return float(s[k - 1]) if len(s) >= k else None


s1, s2, s3, s4 = load("fresh/score.json"), load("fresh2/score.json"), load("fresh3/score.json"), load("fresh4/score.json")
SEC = {"universal 56": sum(v["meets"] for v in s2["models"]["A"]["releases"].values()),
       "lowest 40 modes": sum(v is not None and v < 1.0 for v in s2["baselines"]["first-protocol Arm B"]["error_pct"].values())}
assert SEC == {"universal 56": 14, "lowest 40 modes": 4}, SEC
SETS = {
    "I": {"n": 16, "need": 14, "strategies": {"transferred beam rule (30)": errs(s1["arms"]["A"]["releases"]), "lowest 40 modes": errs(s1["arms"]["B"]["releases"])},
          "stored_pass": {"transferred beam rule (30)": 0, "lowest 40 modes": 11}},
    "II": {"n": 16, "need": 14, "strategies": {"universal 64": errs(s2["models"]["B"]["releases"]), "universal 56": errs(s2["models"]["A"]["releases"]),
                                              "lowest 40 modes": {c: (v if v is not None else np.inf) for c, v in s2["baselines"]["first-protocol Arm B"]["error_pct"].items()}},
           "stored_pass": {"universal 64": 14}},
    "III": {"n": 16, "need": 14, "strategies": {k: errs(s3["rows"][k]) for k in ("V", "L", "C", "V96")},
            "stored_pass": {"V": 10, "L": 13, "C": 13, "V96": 12}},
    "IV": {"n": 8, "need": None, "strategies": {k: errs(s4["rows"][k]) for k in ("V", "L64", "C")},
           "stored_pass": {"V": 8, "L64": 8, "C": 8}},
}
out = {"tolerances_pct": TOL, "note": __doc__, "sets": {}, "continuous": {}}


def intervals(a, b):
    """Maximal intervals (lo, hi] of tolerance on which strategy a is acceptable in more cases than b (counts of errors strictly below tau)."""
    pts = sorted({v for v in list(a.values()) + list(b.values()) if np.isfinite(v)})
    cuts = [0.0] + pts
    res = []
    for lo, hi in zip(cuts, cuts[1:] + [np.inf]):
        tau = hi if np.isfinite(hi) else lo + 1.0                 # counts are constant on (lo, hi]
        if count(a, tau) > count(b, tau):
            if res and res[-1][1] == lo:
                res[-1][1] = hi
            else:
                res.append([lo, hi])
    return res

for name, d in SETS.items():
    rec = {"release_level": {}, "region_level": {}, "tau_required": {}}
    for sname, e in d["strategies"].items():
        rec["release_level"][sname] = {str(t): count(e, t) for t in TOL}
        reg = region_max(e)
        rec["region_level"][sname] = {str(t): count(reg, t) for t in TOL}
        rec["tau_required"][sname] = {"release_level_kth": kth(e, d["need"]) if d["need"] else float(max(e.values())),
                                      "region_level_all": float(max(reg.values())), "median_error_pct": float(np.median([v for v in e.values() if np.isfinite(v)])),
                                      "worst_error_pct": float(max(e.values()))}
        if sname in d["stored_pass"]:
            assert rec["release_level"][sname]["1.0"] == d["stored_pass"][sname], (name, sname, rec["release_level"][sname]["1.0"])
    out["sets"][name] = rec
    print(f"\nSet {name} (release level, acceptable of {d['n']})")
    print(f"{'strategy':32s}" + "".join(f"{t:>6.2f}" for t in TOL) + "   tau(req)")
    for sname in d["strategies"]:
        tr = rec["tau_required"][sname]["release_level_kth"]
        print(f"{sname:32s}" + "".join(f"{rec['release_level'][sname][str(t)]:>6d}" for t in TOL) + f"   {tr:.3f}")
    print(f"Set {name} (region level, acceptable of {d['n'] // 2})")
    for sname in d["strategies"]:
        print(f"{sname:32s}" + "".join(f"{rec['region_level'][sname][str(t)]:>6d}" for t in TOL) + f"   {rec['tau_required'][sname]['region_level_all']:.3f}")
st = SETS["III"]["strategies"]; s4s = SETS["IV"]["strategies"]
reg = lambda e: region_max(e)
out["continuous"] = {
    "III release: L above V": intervals(st["L"], st["V"]), "III release: V above L": intervals(st["V"], st["L"]),
    "III release: V96 above L": intervals(st["V96"], st["L"]), "III release: L above V96": intervals(st["L"], st["V96"]),
    "IV region: C above V": intervals(reg(s4s["C"]), reg(s4s["V"])), "IV region: V above C": intervals(reg(s4s["V"]), reg(s4s["C"])),
    "IV region: L64 above C": intervals(reg(s4s["L64"]), reg(s4s["C"])), "IV region: C above L64": intervals(reg(s4s["C"]), reg(s4s["L64"])),
    "IV release: C above V": intervals(s4s["C"], s4s["V"]), "IV release: V above C": intervals(s4s["V"], s4s["C"])}
for k, v in out["continuous"].items():
    print(k, [(round(a, 5), round(b, 5)) if np.isfinite(b) else (round(a, 5), "inf") for a, b in v])
(R / "explore_fresh3" / "review" / "tolerance_sensitivity.json").write_text(json.dumps(out, indent=1))
