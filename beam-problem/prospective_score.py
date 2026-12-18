"""Prospective comparison, steps 3-4 (protocol_prospective.md Sections 1, 3-5; frozen).

    python prospective_score.py manifest   # hash every prediction file (before any reference is opened)
    python prospective_score.py score      # verify the manifest, then open the references and apply the decision rule

Outputs results/prospective/manifest.json and results/prospective/score.json.
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import flatbeam as F
import freeze_prospective
import prospective as P
import rom as R
import stage0 as S0

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results" / "prospective"
PRED, MANIFEST = ROOT / "predictions", ROOT / "manifest.json"
NAMES = tuple(P.FRESH)
NEAR_ZERO, WEAK_PASS, TOL = 1e-3, 0.1, 1.0


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PRED.iterdir()) if p.is_file()}


def manifest():
    freeze_prospective.require()
    if MANIFEST.exists():
        raise SystemExit("manifest already exists")
    files = hashes()
    assert {"A.npz", "A_record.json", "B.npz", "B_record.json"} <= set(files), files
    with MANIFEST.open("x", encoding="utf-8") as f:
        json.dump({"written": datetime.datetime.now().isoformat(timespec="seconds"), "files": files}, f, indent=1)
    print("manifest written:", files)


def classify(q, ref, lam, level):
    """Per-mode own-peak and energy-scaled errors, weak modes and the release pass (protocol Section 3)."""
    if q is None:
        return {"status": "failed", "pass": False}
    weight = np.sqrt(lam) * np.abs(ref).max(axis=0)
    weak = weight < NEAR_ZERO * weight.max()
    own = R.own_peak_error_pct(q, ref)
    common = R.common_scale_error_pct(q, ref, lam, level)
    ok = all((common[i] < WEAK_PASS) if weak[i] else (own[i] < TOL) for i in range(3))
    return {"status": "ok", "own_peak_pct": own.tolist(), "common_scale_pct": common.tolist(), "weak": weak.tolist(), "pass": bool(ok)}


def score():
    freeze_prospective.require()
    saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if saved["files"] != hashes():
        raise SystemExit("prediction files differ from the manifest")
    beam = F.FlatBeam()
    lam = beam.lam
    a, b = np.load(PRED / "A.npz"), np.load(PRED / "B.npz")
    ra = json.loads((PRED / "A_record.json").read_text(encoding="utf-8"))
    rb = json.loads((PRED / "B_record.json").read_text(encoding="utf-8"))
    out = {"manifest_written": saved["written"], "releases": {}}
    for n in NAMES:
        level = P.total_level(n) * F.E0
        refs = {k: np.load(ROOT / "reference" / f"{n}_k{k}.npz")["q"][:, S0.COLS] for k in (3, 4)}
        row = {"resolution_change_pct": R.own_peak_error_pct(refs[3], refs[4]).tolist()}
        for label, arr, key in [("A", a, f"seed1_{n}")] + [(f"A_seed{s}", a, f"seed{s}_{n}") for s in (2, 3, 4, 5)] + \
                [("B", b, f"cut3.0_{n}"), ("B_cut2.0", b, f"cut2.0_{n}"), ("S0+I", b, f"S0I_{n}")]:
            q = arr[key] if key in arr.files else None
            row[label] = {f"k{k}": classify(q, refs[k], lam, level) for k in (3, 4)}
            row[label]["flag"] = row[label]["k3"]["pass"] != row[label]["k4"]["pass"]
        row["B_route"] = rb["cutoffs"]["3.0"]["final"][n]
        out["releases"][n] = row
    rel = out["releases"]

    def count(label, k="k3"):
        return sum(rel[n][label][k]["pass"] for n in NAMES)

    k_a, k_b = count("A"), count("B")
    c_a, c_b = ra["cost_s"]["total_charged"], rb["cutoffs"]["3.0"]["cost_s"]["total_charged"]
    if k_a >= 14 and k_b >= 14:
        decision = "A preferred" if c_a <= 0.8 * c_b else "B preferred" if c_b <= 0.8 * c_a else \
            "neither arm met the prespecified cost-advantage threshold"
    elif k_a >= 14 or k_b >= 14:
        decision = "A preferred" if k_a >= 14 else "B preferred"
    else:
        decision = "no arm preferred (neither reached 14/16)"
    flags = {lab: [n for n in NAMES if rel[n][lab]["flag"]] for lab in ("A", "B")}
    k4 = (count("A", "k4"), count("B", "k4"))
    off_a, off_b = ra["cost_s"]["offline"], rb["cutoffs"]["3.0"]["cost_s"]["offline"]
    p_a, p_b = ra["cost_s"]["per_prediction_total_seed1"] / 16, rb["cutoffs"]["3.0"]["cost_s"]["per_prediction_total"] / 16
    crossing = (off_b - off_a) / (p_a - p_b) if p_a != p_b else None
    out["decision"] = {
        "k_A": k_a, "k_B": k_b, "c_A_h": c_a / 3600, "c_B_h": c_b / 3600, "ratio_cA_over_cB": c_a / c_b, "decision": decision,
        "paired": {"A_only_missed": [n for n in NAMES if not rel[n]["A"]["k3"]["pass"] and rel[n]["B"]["k3"]["pass"]],
                   "B_only_missed": [n for n in NAMES if rel[n]["A"]["k3"]["pass"] and not rel[n]["B"]["k3"]["pass"]],
                   "both_missed": [n for n in NAMES if not rel[n]["A"]["k3"]["pass"] and not rel[n]["B"]["k3"]["pass"]]},
        "worst_own_peak_pct_non_weak": {lab: max((e for n in NAMES if rel[n][lab]["k3"]["status"] == "ok"
                                                  for e, w in zip(rel[n][lab]["k3"]["own_peak_pct"], rel[n][lab]["k3"]["weak"]) if not w), default=None)
                                        for lab in ("A", "B")},
        "failures": {lab: [n for n in NAMES if rel[n][lab]["k3"]["status"] != "ok"] for lab in ("A", "B")},
        "resolution_flags": flags, "counts_against_k4": {"A": k4[0], "B": k4[1]},
        "cost_split_s": {"A": {"offline": off_a, "per_prediction_mean": p_a}, "B": {"offline": off_b, "per_prediction_mean": p_b}},
        "break_even_predictions": crossing,
        "sensitivity": {"A_seeds": {s: count(f"A_seed{s}") for s in (2, 3, 4, 5)}, "B_cut2.0": count("B_cut2.0"), "S0+I": count("S0+I"),
                        "A_seeds2to5_cpu_s_not_charged": ra["cost_s"]["sensitivity_seeds2to5_not_charged"]},
        "B_bought": rb["cutoffs"]["3.0"]["bought"], "B_stop": rb["cutoffs"]["3.0"]["stop"],
        "B_fallbacks": {n: rb["cutoffs"]["3.0"]["final"][n]["reason"] for n in NAMES if not rb["cutoffs"]["3.0"]["final"][n]["uses_D"]},
        "A_chosen_duals": ra["chosen_duals"]}
    with (ROOT / "score.json").open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for n in NAMES:
        r = rel[n]
        show = lambda lab: "FAIL" if r[lab]["k3"]["status"] != "ok" else \
            f"{'pass' if r[lab]['k3']['pass'] else 'miss'} {max(r[lab]['k3']['own_peak_pct']):.3f}%"
        print(n, "A", show("A"), "| B", show("B"), "|", r["B_route"]["reason"], "| weak", r["A"]["k3"].get("weak"))
    print(json.dumps(out["decision"], indent=1))


if __name__ == "__main__":
    {"manifest": manifest, "score": score}[sys.argv[1]]()
