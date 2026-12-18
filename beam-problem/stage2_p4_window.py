"""Development probe of the guard cutoff: P1 plus time-windowed parts of P4 (no full-order runs).

For each cut time c, the correction is fitted to P1 plus the P4 samples at t >= c ("tail"), and to P1 plus an equal number of P4 samples
spread evenly over the full window ("control"). Fixed across all fits: the static-plus-inertia base (30 static solves, seed 1), the P1 data,
the polynomial terms (degree 1-3 in q, q'), the feature scaling (largest |value| of P1 + full P4) and the ridge (0, the leave-one-release-out
choice for P1 + P4). Acceleration targets are computed from the full P4 history before slicing.
Scored on the seven development releases: T6 reach (start state included), worst error, and whether the correction is worse than the
static-plus-inertia fallback. The cuts share one purchase and one T6 reference: this calibrates the guard for this failure mechanism only.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import flatbeam as F
import freeze_protocol
import rom as R
import stage0 as S0
import stage1 as S1
import stage2_first_batch as B

OUT = Path(__file__).resolve().parent / "results" / "stage2_p4_window"
CUTS_MS = (0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0, 35.0)
RIDGE = 0.0
CASES = S1.H1_RELEASES + S1.REPORTED
_state = {}


def init():
    beam, base, rollouts, _ = B.context()
    p1, p4 = S1.purchased("P1", beam), S1.purchased("P4", beam)
    x1, y1 = R.discrepancy_samples([p1], base.acceleration)
    x4, y4 = R.discrepancy_samples([p4], base.acceleration)          # targets from the full P4 history
    n = len(p4["q"])
    times = np.arange(0, n, 4)
    times = times[(times >= 2) & (times < n - 2)] * F.OUTPUT_STEP      # sample times of x4 rows (rom.samples, skip 0)
    assert len(times) == len(x4)
    scale = np.abs(np.vstack([x1, x4])).max(axis=0)
    refs = {c: np.load(S0.OUT / "reference" / f"{c}_k3.npz")["q"][:, S0.COLS] for c in CASES}
    fallback = {c: S1.measures(run, refs[c]) for c, run in rollouts.items()}
    _state.update(beam=beam, base=base, rollouts=rollouts, x1=x1, y1=y1, x4=x4, y4=y4, times=times, scale=scale, refs=refs, fallback=fallback)


def job(item):
    cut_ms, kind = item
    s = _state
    keep = np.flatnonzero(s["times"] >= cut_ms / 1000)
    if kind == "control":
        keep = np.unique(np.round(np.linspace(0, len(s["x4"]) - 1, len(keep))).astype(int))
    x = np.vstack([s["x1"], s["x4"][keep]])
    y = np.vstack([s["y1"], s["y4"][keep]])
    correction = R.Polynomial(s["scale"], (1, 2, 3)).fit(x, y, RIDGE)
    model = R.corrected_model(s["base"], correction, "S0+I+D")
    rows = {}
    for case in CASES:
        corrected = S1.measures(S1.run(s["beam"], model, case), s["refs"][case])
        reach = B.assess(B.states(s["rollouts"][case]), x, 2.0)
        fb = s["fallback"][case]
        worse = corrected["status"] != "ok" or max(corrected["own_pct"]) > max(fb["own_pct"])
        rows[case] = {"reach": max(reach["reach"]), "limiting": reach["limiting_coordinate"], "status": corrected["status"],
                      "worst_pct": max(corrected["own_pct"]) if corrected["status"] == "ok" else None,
                      "fallback_worst_pct": max(fb["own_pct"]), "worse_than_fallback": bool(worse)}
    return cut_ms, kind, len(keep), rows


def main(workers=5):
    freeze_protocol.require()
    items = [(c, k) for c in CUTS_MS for k in ("tail", "control")]
    results = []
    with Pool(min(int(workers), 5), initializer=init) as pool:
        for cut, kind, n, rows in pool.imap_unordered(job, items):
            results.append({"cut_ms": cut, "kind": kind, "p4_samples": n, "rows": rows})
            t6 = rows["T6"]
            print(f"{kind:7s} cut {cut:4.1f} ms, {n:4d} P4 samples: T6 reach {t6['reach']:6.2f} ({t6['limiting']}), "
                  f"T6 worst {t6['worst_pct'] if t6['worst_pct'] is not None else t6['status']}, worse than fallback {t6['worse_than_fallback']}", flush=True)
    results.sort(key=lambda r: (r["kind"], r["cut_ms"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"ridge": RIDGE, "cuts_ms": CUTS_MS, "results": results}, indent=1), encoding="utf-8")
    print("\nkind     cut ms  P4 n | T6 reach  T6 worst %  T6 <1%  T6 worse than fallback (1.404%) | other releases: worst %, any worse than fallback")
    for r in results:
        t6 = r["rows"]["T6"]
        others = {c: v for c, v in r["rows"].items() if c != "T6"}
        ow = max((v["worst_pct"] for v in others.values() if v["worst_pct"] is not None), default=None)
        t6w = "failed" if t6["worst_pct"] is None else f"{t6['worst_pct']:.3f}"
        print(f"{r['kind']:7s} {r['cut_ms']:6.1f} {r['p4_samples']:5d} | {t6['reach']:8.2f}  {t6w:>10s}  {str(t6['worst_pct'] is not None and t6['worst_pct'] < 1):6s}  "
              f"{str(t6['worse_than_fallback']):6s} | {ow:.3f}, {any(v['worse_than_fallback'] for v in others.values())}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else 5)
