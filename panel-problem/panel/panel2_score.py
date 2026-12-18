"""Prediction manifest and scoring for the second panel protocol (protocol_panel2.md Sections 5 and 7). B (primary criterion) decides;
A (secondary criterion) is reported only.

    python panel2_score.py manifest <set> <model_dir>   SHA-256 of every prediction file, both model files and the start-state file
                                                       -> results/panel/<set>/manifest.json (written once)
    python panel2_score.py score <set> <model_dir> [k=4]  verifies the manifest BEFORE opening any reference -> results/panel/<set>/score.json
    python panel2_score.py selftest                    synthetic edge cases (no FE data)

Scoring as protocol_panel.md Section 5 (panel_score.own): primary error = own-peak RMS of the top-surface patch e_yy over 0-20 ms; weak
release (reference peak < 0.1 x median peak) normalized by the median peak; meets tolerance below 1%; a prediction whose status is not
"ok" is a miss; equal output grids required. Threshold ceil(0.875 n).
"""
import json
import math
import sys
import time

import numpy as np

from panel_score import own, sha256, load_npz, spearman, INTERVALS

LABELS = ("B", "A")


def set_dir(which):
    import check_transient as ct
    return ct.OUT / which


def require(which):
    if which == "fresh2":
        import freeze_panel2
        freeze_panel2.require()


def manifest_files(which, model_dir):
    d = set_dir(which)
    files = sorted((d / "pred").glob("pred_*")) + [d / "startstates.npz", d / "startstates.json"]
    files += [f for a in LABELS for x in ("npz", "json") for f in [model_dir / f"v2{a}_model.{x}"] if f.exists()]
    return files


def make_manifest(which, model_dir):
    require(which)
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
        raise SystemExit("prediction manifest does not match")
    return rec


def score_cases(preds, refs, shares):
    """preds[label][case] = dict(status, t, strain, center, q) or None (no model); refs[case]; shares[case] = share in lowest 40 modes."""
    names = list(refs)
    peaks = {c: float(np.abs(refs[c]["strain"][:, 1]).max()) for c in names}
    median = float(np.median(list(peaks.values())))
    weak = {c: peaks[c] < 0.1 * median for c in names}
    n = len(names)
    out = {"n": n, "threshold": math.ceil(0.875 * n), "median_peak_e_yy": median, "weak_releases": [c for c in names if weak[c]], "models": {}}
    for label in LABELS:
        if preds.get(label) is None:
            out["models"][label] = {"k": 0, "meets_threshold": False, "status": "no model"}
            continue
        rows = {}
        for c in names:
            p, r = preds[label][c], refs[c]
            row = {"status": str(p["status"])}
            if row["status"] != "ok":
                row.update(meets=False, error_pct=None)
                rows[c] = row
                continue
            if p["t"].shape != r["t"].shape or np.abs(p["t"] - r["t"]).max() > 1e-12:
                raise SystemExit(f"output grid differs for {label} {c}")
            e, er = p["strain"][:, 1], r["strain"][:, 1]
            err = own(e, er, median if weak[c] else None)
            row.update(error_pct=err, own_peak_pct=own(e, er), weak_output=weak[c], meets=bool(err < 1.0),
                       e_xx_pct=own(p["strain"][:, 0], r["strain"][:, 0]), g_xy_pct=own(p["strain"][:, 2], r["strain"][:, 2]),
                       center_pct=own(p["center"], r["center"]), modal_pct=[own(p["q"][:, i], r["q"][:, i]) for i in range(r["q"].shape[1])],
                       release_pct=float(100 * (e[0] - er[0]) / np.abs(er).max()),
                       intervals_pct=[float(100 * np.sqrt(np.mean((e[a:b] - er[a:b])**2)) / np.abs(er).max()) for a, b in INTERVALS])
            rows[c] = row
        k = sum(r["meets"] for r in rows.values())
        errs = [r["error_pct"] if r["error_pct"] is not None else np.inf for r in rows.values()]
        out["models"][label] = {"releases": rows, "k": k, "meets_threshold": k >= out["threshold"], "worst_error_pct": float(max(errs)),
                                "misses": [c for c in names if not rows[c]["meets"]],
                                "spearman_share_outside_40_vs_error": spearman(np.array([1 - shares[c] for c in names]), np.array(errs, float))}
    B = out["models"]["B"]
    out["outcome_wording"] = {
        "B (primary, decides)": (f"static rule v2 with the primary stopping criterion met the 1% tolerance on the prespecified local strain "
                                 f"output against the 48 x 48 panel model on {B['k']} of {n} fresh releases"
                                 if B["meets_threshold"] else f"not supported: {B['k']} of {n}"),
        "A (secondary, reported)": f"{out['models']['A']['k']} of {n}"}
    if all("misses" in out["models"][x] for x in LABELS):
        mB, mA = set(out["models"]["B"]["misses"]), set(out["models"]["A"]["misses"])
        out["paired_misses"] = {"B_only": sorted(mB - mA), "A_only": sorted(mA - mB), "both": sorted(mA & mB)}
    return out


def score(which, model_dir, k=4):
    require(which)
    verify_manifest(which, model_dir)                       # before any reference is opened
    d = set_dir(which)
    meta = json.loads((d / "startstates.json").read_text())
    names = list(meta["cases"])
    preds = {a: ({c: load_npz(d / "pred" / f"pred_v2{a}_{c}.npz") for c in names} if (model_dir / f"v2{a}_model.npz").exists() else None)
             for a in LABELS}
    refs = {c: load_npz(d / "reference" / f"ref_{c}_k{k}.npz") for c in names}
    out = score_cases(preds, refs, {c: meta["cases"][c]["share_m40"] for c in names})
    out["reference_k"] = k
    out["costs"] = {}
    for a in LABELS:
        m = json.loads((model_dir / f"v2{a}_model.json").read_text())
        per = [json.loads((d / "pred" / f"pred_v2{a}_{c}.json").read_text())["cpu_s"] for c in names] if preds[a] is not None else []
        out["costs"][a] = {"offline_cpu_s": m["cpu_s"].get("offline_total"), "per_prediction_cpu_s": per, "prediction_total_cpu_s": float(sum(per))}
    # baselines (frozen first-protocol Arm A and Arm B models; reported, no decision; same error definition, own peak)
    out["baselines"] = {}
    for arm in ("A", "B"):
        files = {c: d / "pred" / f"pred_{arm}_{c}.npz" for c in names}
        if all(f.exists() for f in files.values()):
            row = {}
            for c in names:
                p = load_npz(files[c])
                row[c] = own(p["strain"][:, 1], refs[c]["strain"][:, 1]) if str(p["status"]) == "ok" else None
            out["baselines"][f"first-protocol Arm {arm}"] = {"error_pct": row, "k_below_1pct": sum(v is not None and v < 1 for v in row.values())}
    (d / "score.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for a in LABELS:
        r = out["models"][a]
        print(a, "k =", r["k"], "of", out["n"], "| worst", round(r.get("worst_error_pct", float("nan")), 3), "| misses", r.get("misses"))
    print(json.dumps(out["outcome_wording"], indent=1))
    return out


def selftest():
    t = np.arange(1281) * 15.625e-6
    def ref(amp):
        s = amp * np.sin(2 * np.pi * 300 * t)
        return {"t": t, "strain": np.c_[s, s, s], "center": s, "q": np.c_[s, s], "lam": np.ones(2)}
    refs = {f"R{i}": ref(1.0) for i in range(16)}
    refs["R15"] = ref(0.01)                                                        # weak release
    good = lambda r, eps: {"status": "ok", "t": r["t"], "strain": r["strain"] * (1 + eps), "center": r["center"], "q": r["q"]}
    predB = {c: good(r, 0.005) for c, r in refs.items()}
    predB["R0"] = {"status": "failed: evaluation cap"}
    predB["R15"] = good(refs["R15"], 0.5)                                          # 50% own error, tiny on the common scale
    out = score_cases({"B": predB, "A": None}, refs, {c: 0.9 for c in refs})
    b = out["models"]["B"]
    assert out["weak_releases"] == ["R15"] and b["releases"]["R15"]["meets"] and not b["releases"]["R0"]["meets"]
    assert b["k"] == 15 and b["meets_threshold"] and out["models"]["A"]["status"] == "no model"
    bad = dict(predB); bad["R1"] = dict(good(refs["R1"], 0.0)); bad["R1"]["t"] = t + 1e-6
    try:
        score_cases({"B": bad, "A": None}, refs, {c: 0.9 for c in refs})
        raise AssertionError("grid mismatch not caught")
    except SystemExit:
        pass
    print("selftest passed")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "manifest":
        from pathlib import Path
        make_manifest(sys.argv[2], Path(sys.argv[3]))
    elif cmd == "score":
        from pathlib import Path
        score(sys.argv[2], Path(sys.argv[3]), *(int(x) for x in sys.argv[4:5]))
    else:
        selftest()
