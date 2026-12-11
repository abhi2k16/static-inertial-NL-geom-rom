"""Prediction manifest and scoring (protocol_panel.md Sections 4, 5, 7, 8).

    python panel_score.py manifest <set> <model_dir>        SHA-256 of every prediction file, both model files and the start-state file,
                                                           with a timestamp -> results/panel/<set>/manifest.json (written once)
    python panel_score.py score <set> <model_dir> [k=3]     verifies the manifest BEFORE opening any reference, then scores
                                                           -> results/panel/<set>/score.json
    python panel_score.py selftest                         synthetic edge cases of the scoring core (no FE data)

Scoring (per arm separately): primary error = own-peak RMS of the top-surface patch e_yy over 0-20 ms, 100 RMS(e - e_ref) / max |e_ref|.
Weak output: reference peak < 0.1 x the median of the set's reference peaks -> denominator = that median (common scale); listed.
Meets tolerance: error < 1%. A prediction whose status is not "ok" is a miss. Prediction and reference must share the output grid
(equal length, |t_pred - t_ref| <= 1e-12 s), else scoring stops. Threshold ceil(0.875 n). Secondary: e_xx, g_xy, center deflection,
FE modes 1-6 (weak-mode rule: sqrt(lambda) x peak < 1e-3 of the largest; weak modes reported with the energy-scaled error), e_yy at release,
e_yy RMS by interval (0-2, 2-5, 5-10, 10-20 ms). Predictor: Spearman of (1 - share in the lowest 10 modes) vs Arm A's error and of
(1 - share in the lowest 40 modes) vs Arm B's error. Paired misses; offline and per-prediction CPU of each arm.
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ARMS = ("A", "B")
INTERVALS = ((0, 128), (128, 320), (320, 640), (640, None))


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def set_dir(which):
    import check_transient as ct
    return ct.OUT / which


def manifest_files(which, model_dir):
    d = set_dir(which)
    files = sorted((d / "pred").glob("pred_*")) + [d / "startstates.npz", d / "startstates.json"]
    files += [model_dir / f"arm{a}_model.{x}" for a in ARMS for x in ("npz", "json")]
    return files


def make_manifest(which, model_dir):
    if which == "fresh":
        import freeze_panel
        freeze_panel.require()

    target = set_dir(which) / "manifest.json"
    if target.exists():
        raise SystemExit("manifest exists; it is written once")
    rec = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {str(f): sha256(f) for f in manifest_files(which, model_dir)}}
    target.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(f"manifest: {len(rec['files'])} files, {rec['created']}")


def verify_manifest(which, model_dir):
    rec = json.loads((set_dir(which) / "manifest.json").read_text())
    now = {str(f): sha256(f) for f in manifest_files(which, model_dir)}
    if now != rec["files"]:
        changed = sorted(set(now) ^ set(rec["files"]) | {k for k in now if k in rec["files"] and now[k] != rec["files"][k]})
        raise SystemExit(f"prediction manifest does not match: {changed[:5]}")
    return rec


def own(x, ref, denom=None):
    return float(100 * np.sqrt(np.mean((x - ref)**2)) / (np.abs(ref).max() if denom is None else denom))


def spearman(x, y):
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(np.asarray(x)[ok], np.asarray(y)[ok]).statistic) if ok.sum() > 2 else float("nan")


def score_cases(preds, refs, shares, costs=None):
    """preds[arm][case] = dict(status, t, strain, center, q) ; refs[case] = dict(t, strain, center, q, lam); shares[case] = (m10, m40)."""
    names = list(refs)
    peaks = {c: float(np.abs(refs[c]["strain"][:, 1]).max()) for c in names}
    median = float(np.median(list(peaks.values())))
    weak = {c: peaks[c] < 0.1 * median for c in names}
    n = len(names)
    out = {"n": n, "threshold": math.ceil(0.875 * n), "median_peak_e_yy": median, "weak_releases": [c for c in names if weak[c]], "arms": {}}
    for arm in ARMS:
        rows = {}
        for c in names:
            p, r = preds[arm][c], refs[c]
            row = {"status": str(p["status"])}
            if row["status"] != "ok":
                row.update(meets=False, error_pct=None)
                rows[c] = row
                continue
            if p["t"].shape != r["t"].shape or np.abs(p["t"] - r["t"]).max() > 1e-12:
                raise SystemExit(f"output grid differs for {arm} {c}")
            e, er = p["strain"][:, 1], r["strain"][:, 1]
            err = own(e, er, median if weak[c] else None)
            w = np.sqrt(r["lam"]) * np.abs(r["q"]).max(axis=0)
            wk = w < 1e-3 * w.max()
            row.update(error_pct=err, own_peak_pct=own(e, er), weak_output=weak[c], meets=bool(err < 1.0),
                       e_xx_pct=own(p["strain"][:, 0], r["strain"][:, 0]), g_xy_pct=own(p["strain"][:, 2], r["strain"][:, 2]),
                       center_pct=own(p["center"], r["center"]),
                       modal_pct=[own(p["q"][:, i], r["q"][:, i]) for i in range(r["q"].shape[1])], weak_modes=wk.tolist(),
                       release_pct=float(100 * (e[0] - er[0]) / np.abs(er).max()),
                       intervals_pct=[float(100 * np.sqrt(np.mean((e[a:b] - er[a:b])**2)) / np.abs(er).max()) for a, b in INTERVALS])
            rows[c] = row
        k = sum(r["meets"] for r in rows.values())
        errs = [r["error_pct"] if r["error_pct"] is not None else np.inf for r in rows.values()]
        share = [1 - shares[c][0 if arm == "A" else 1] for c in names]
        out["arms"][arm] = {"releases": rows, "k": k, "meets_threshold": k >= out["threshold"],
                            "worst_error_pct": float(max(errs)), "misses": [c for c in names if not rows[c]["meets"]],
                            "predictor_spearman": spearman(np.array(share), np.array(errs, float))}
    mA, mB = set(out["arms"]["A"]["misses"]), set(out["arms"]["B"]["misses"])
    out["paired_misses"] = {"A_only": sorted(mA - mB), "B_only": sorted(mB - mA), "both": sorted(mA & mB)}
    out["outcome_wording"] = {
        "A": (f"the frozen static selection rule, applied unchanged with the structure-specific inputs of Section 2, met the 1% tolerance on "
              f"the prespecified local strain output against the 48 x 48 panel model on {out['arms']['A']['k']} of {n} fresh releases"
              if out["arms"]["A"]["meets_threshold"] else f"transfer not supported: {out['arms']['A']['k']} of {n}"),
        "B": (f"the condensed modal model of Section 3, with a force law fitted from static data, met the 1% tolerance on the prespecified "
              f"local strain output against the 48 x 48 panel model on {out['arms']['B']['k']} of {n} fresh releases"
              if out["arms"]["B"]["meets_threshold"] else f"not supported: {out['arms']['B']['k']} of {n}")}
    if costs is not None:
        out["costs"] = costs
    return out


def load_npz(path):
    d = np.load(path)
    return {k: (d[k] if k != "status" else str(d[k])) for k in d.files}


def score(which, model_dir, k=3):
    if which == "fresh":
        import freeze_panel
        freeze_panel.require()

    verify_manifest(which, model_dir)                       # before any reference is opened
    d = set_dir(which)
    meta = json.loads((d / "startstates.json").read_text())
    names = list(meta["cases"])
    preds = {a: {c: load_npz(d / "pred" / f"pred_{a}_{c}.npz") for c in names} for a in ARMS}
    refs = {c: load_npz(d / "reference" / f"ref_{c}_k{k}.npz") for c in names}
    shares = {c: (meta["cases"][c]["share_m10"], meta["cases"][c]["share_m40"]) for c in names}
    costs = {}
    for a in ARMS:
        m = json.loads((model_dir / f"arm{a}_model.json").read_text())
        per = [json.loads((d / "pred" / f"pred_{a}_{c}.json").read_text())["cpu_s"] for c in names]
        costs[a] = {"offline_cpu_s": m["cpu_s"]["offline_total"], "per_prediction_cpu_s": per, "prediction_total_cpu_s": float(sum(per))}
    out = score_cases(preds, refs, shares, costs)
    out["reference_k"] = k
    (d / "score.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for a in ARMS:
        print(a, "k =", out["arms"][a]["k"], "of", out["n"], "| worst", round(out["arms"][a]["worst_error_pct"], 3), "| misses", out["arms"][a]["misses"])
    print(json.dumps(out["paired_misses"]), json.dumps(out["outcome_wording"], indent=1))
    return out


def selftest():
    """Synthetic edge cases of the scoring core: a weak-strain release (common-scale denominator), a failed prediction (a miss), a
    shifted output grid (must stop)."""
    rng = np.random.default_rng(0)
    t = np.arange(1281) * 15.625e-6

    def ref(amp):
        s = amp * np.stack([np.sin(300 * t), np.cos(400 * t), np.sin(500 * t)], 1)
        return {"t": t, "strain": s, "center": s[:, 0], "q": s[:, :1].repeat(6, 1), "lam": np.ones(6)}
    refs = {"big1": ref(1.0), "big2": ref(1.2), "big3": ref(0.9), "weak": ref(0.01)}
    pred = lambda r, rel: {"status": "ok", "t": r["t"], "strain": r["strain"] * (1 + rel), "center": r["center"], "q": r["q"]}
    preds = {"A": {c: pred(r, 0.005) for c, r in refs.items()}, "B": {c: pred(r, 0.005) for c, r in refs.items()}}
    preds["B"]["big2"] = {"status": "failed: energy above 10 times start"}
    preds["A"]["weak"] = pred(refs["weak"], 0.5)            # 50% own-peak error on a weak release -> small on the common scale
    out = score_cases(preds, refs, {c: (0.9, 0.95) for c in refs})
    a_weak = out["arms"]["A"]["releases"]["weak"]
    checks = {"weak_detected": out["weak_releases"] == ["weak"],
              "weak_common_scale": a_weak["weak_output"] and a_weak["own_peak_pct"] > 30 and a_weak["error_pct"] < 1 and a_weak["meets"],
              "failed_is_miss": out["arms"]["B"]["releases"]["big2"]["meets"] is False and "big2" in out["arms"]["B"]["misses"],
              "paired": out["paired_misses"] == {"A_only": [], "B_only": ["big2"], "both": []}}
    bad = dict(preds["A"]["big1"]); bad["t"] = t + 1e-9
    try:
        score_cases({"A": {**preds["A"], "big1": bad}, "B": preds["B"]}, refs, {c: (0.9, 0.95) for c in refs})
        checks["grid_mismatch_stops"] = False
    except SystemExit:
        checks["grid_mismatch_stops"] = True
    print(json.dumps(checks))
    assert all(checks.values()), checks
    return checks


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        make_manifest(sys.argv[2], Path(sys.argv[3]))
    elif cmd == "score":
        score(sys.argv[2], Path(sys.argv[3]), *(int(x) for x in sys.argv[4:5]))
    else:
        selftest()
