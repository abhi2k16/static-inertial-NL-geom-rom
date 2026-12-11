"""Stage 0 of protocol.md: this study's own flat-beam code reproduces the archived benchmark.

Usage (from this folder; at most 5 processes):
    python stage0.py states                  # start states of V and T1-T6 against the archived ones (seconds)
    python stage0.py references [workers]    # T1-T6 (7 releases) at 1.953 and 0.977 us (14 runs, about 1 h on 5 processes)
    python stage0.py models                  # M0, M1 (archived static data and regenerated static data), M3; scores against the archive
    python stage0.py gate                    # gate of protocol.md Section 8, Stage 0

Reads archived DATA of the flat-beam benchmark (start states, references, static and trajectory training data, scores); imports none of its
code. Results: results/stage0/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import freeze_protocol
import rom as R

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "benchmarks" / "mixture-benchmark" / "results"
MERGED = ARCHIVE / "stage2" / "correction" / "merged"
OUT = HERE / "results" / "stage0"
COLS = [0, 2, 4]                      # modes 1, 3, 5 among the first five
CASES = {   # archived case definitions (shares and signs of modes 1, 3, 5; level in E0)
    "V": {"shares": (0.80, 0.20, 0.0), "signs": (1, 1, 1), "level": 1.0},
    "T1": {"shares": (0.70, 0.30, 0.0), "signs": (1, 1, 1), "level": 1.0},
    "T2": {"shares": (0.25, 0.75, 0.0), "signs": (1, 1, 1), "level": 1.0},
    "T3": {"shares": (0.70, 0.30, 0.0), "signs": (1, -1, 1), "level": 1.0},
    "T4": {"shares": (0.70, 0.30, 0.0), "signs": (1, 1, 1), "level": 0.5,
           "velocity": {"shares": (0.70, 0.30, 0.0), "signs": (1, -1, 1), "level": 0.5}},
    "T5a": {"shares": (0.70, 0.30, 0.0), "signs": (1, 1, 1), "level": 0.5},
    "T5b": {"shares": (0.70, 0.30, 0.0), "signs": (1, 1, 1), "level": 1.5},
    "T6": {"shares": (0.60, 0.20, 0.20), "signs": (1, 1, 1), "level": 1.0},
}
TESTS = ("T1", "T2", "T3", "T4", "T5a", "T5b", "T6")
# Archived selections (results/stage1/selection.json of the benchmark)
M1_RIDGE = {"small": 1e-6, "large": 1e-6}
M1_SAMPLES = {"small": 30, "large": 60}
M3_SETTINGS = {"small": {"degree": 5, "skip": 0.002, "ridge": 0.0}, "large": {"degree": 5, "skip": 0.0, "ridge": 1e-8}}
BUDGET_RELEASES = {"small": ("A", "B"), "large": ("A", "B", "Ap", "Bp")}


def relative_max(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


# ---------------------------------------------------------------- start states
def states():
    freeze_protocol.require()
    beam = F.FlatBeam()
    archived = np.load(ARCHIVE / "stage0" / "start_states.npz")
    out = {}
    for name, case in CASES.items():
        u, v = beam.case_state(case)
        out[name] = {"u": relative_max(u, archived[f"u_40_{name}"]),
                     "v": relative_max(v, archived[f"v_40_{name}"]) if np.abs(archived[f"v_40_{name}"]).max() > 0 else float(np.abs(v).max())}
        print(name, out[name], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "states.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- references
def reference_job(item):
    case, k = item
    path = OUT / "reference" / f"{case}_k{k}.npz"
    if path.exists():
        return path.stem, "kept", 0.0
    beam = F.FlatBeam()
    u0, v0 = beam.case_state(CASES[case])
    dt = F.OUTPUT_STEP / 2**k
    t, u, v, seconds = beam.release(u0, v0, F.WINDOW, dt)
    assert len(t) == round(F.WINDOW / dt) + 1 and np.isfinite(u).all()
    pick = slice(None, None, 2**k)
    projector = beam.M @ beam.shapes
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t=t[pick], q=u[pick] @ projector, qdot=v[pick] @ projector, u=u[pick][::4], seconds=seconds)
    return path.stem, "done", seconds


def references(workers=5):
    from multiprocessing import Pool
    freeze_protocol.require()
    items = [(c, 4) for c in TESTS] + [(c, 3) for c in TESTS]      # longest first
    with Pool(min(int(workers), 5)) as pool:
        for name, status, seconds in pool.imap_unordered(reference_job, items):
            print(name, status, f"{seconds:.0f} s", flush=True)
    compare_references()


def archived_reference(case, k):
    """Archived file holding the run at step OUTPUT_STEP / 2**k (T6: 1.953 us is 'coarse' and 0.977 us is 'fine' in the merged archive)."""
    if case == "T6":
        name = {3: "coarse", 4: "fine"}.get(k)
    else:
        name = {2: "coarse", 3: "fine"}.get(k)
    return None if name is None else MERGED / "reference" / f"{case}_{name}.npz"


def compare_references():
    rows = {}
    for case in TESTS:
        for k in (3, 4):
            mine = OUT / "reference" / f"{case}_k{k}.npz"
            archived = archived_reference(case, k)
            if not mine.exists():
                continue
            m = np.load(mine)
            row = {"seconds": float(m["seconds"])}
            if archived is not None and archived.exists():
                a = np.load(archived)
                row["q_relative_max_difference"] = relative_max(m["q"], a["q"])
                row["u_relative_max_difference"] = relative_max(m["u"], a["u"])
            rows[f"{case}_k{k}"] = row
        if (OUT / "reference" / f"{case}_k3.npz").exists() and (OUT / "reference" / f"{case}_k4.npz").exists():
            q3, q4 = np.load(OUT / "reference" / f"{case}_k3.npz")["q"][:, COLS], np.load(OUT / "reference" / f"{case}_k4.npz")["q"][:, COLS]
            rows[f"{case}_resolution"] = {"own_peak_change_1.953_to_0.977_pct": R.own_peak_error_pct(q3, q4).tolist()}
    (OUT / "references.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    for key, row in rows.items():
        print(key, {k: (round(v, 3) if isinstance(v, float) and k == "seconds" else v) for k, v in row.items()})


# ---------------------------------------------------------------- reduced models
def training_releases(set_id, budget):
    out = []
    for name in BUDGET_RELEASES[budget]:
        with np.load(ARCHIVE / "stage1" / "data" / f"set{set_id}_{name}.npz") as d:
            out.append({"q": d["q"][:, COLS], "qdot": d["qdot"][:, COLS], "u": d["u"]})
    return out


def static_ranges():
    """1.2 times the largest |q| of modes 1, 3, 5 in A and B (set 1, 0.4 s) and V (80 ms), as archived."""
    peaks = [np.abs(r["q"]).max(axis=0) for r in training_releases("1", "small")]
    with np.load(ARCHIVE / "stage0" / "runs" / "V_n40_k3_w80_damped_tol1e-05.npz") as d:
        peaks.append(np.abs(d["q"][:, COLS]).max(axis=0))
    return 1.2 * np.max(peaks, axis=0)


def reference_for_scoring(case):
    """Scoring reference as in the merged archive: 1.953 us for T1-T5b, 0.977 us for T6 (this study's runs)."""
    k = 4 if case == "T6" else 3
    with np.load(OUT / "reference" / f"{case}_k{k}.npz") as d:
        return d["q"][:, COLS]


def score_model(beam, model, cases):
    out = {}
    for case in cases:
        u0, v0 = beam.case_state(CASES[case])
        q0, qd0 = model.initial(u0[beam.free], v0[beam.free])
        run = model.simulate(q0, qd0, beam.lam, F.WINDOW)
        if run["status"] != "ok":
            out[case] = {"status": run["status"]}
            continue
        out[case] = {"status": "ok", "own_pct": R.own_peak_error_pct(run["q"], reference_for_scoring(case)).tolist()}
    return out


def archived_score(fit, case):
    r = json.loads((MERGED / "reduced" / f"{fit}__{case}.json").read_text(encoding="utf-8"))
    return {"status": r["status"], "own_pct": r["modes"]["history"] if r["status"] == "ok" else None}


def models():
    freeze_protocol.require()
    beam = F.FlatBeam()
    ranges = static_ranges()
    rows = []

    def record(fit, label, scores, extra=None):
        for case, s in scores.items():
            a = archived_score(fit, case)
            row = {"fit": fit, "variant": label, "case": case, "status": s["status"], "archived_status": a["status"]}
            if s["status"] == "ok" and a["status"] == "ok":
                mine, theirs = np.array(s["own_pct"]), np.array([np.nan if x is None else x for x in a["own_pct"]])
                row.update(own_pct=s["own_pct"], archived_own_pct=a["own_pct"],
                           relative_difference=float(np.nanmax(np.abs(mine - theirs) / theirs)))
            row.update(extra or {})
            rows.append(row)

    record("M0_none_0", "M0", score_model(beam, R.m0(beam), TESTS))
    begun = time.perf_counter()
    limits = R.load_limits(beam, ranges)
    limit_seconds = time.perf_counter() - begun
    for budget in ("small", "large"):
        for seed in (1, 2, 3, 4, 5):
            fit = f"M1_{budget}_{seed}"
            with np.load(ARCHIVE / "stage1" / "static" / f"m1_{budget}_{seed}.npz") as d:
                archived_data = {"q": d["q"], "theta": d["theta"], "u": d["u"]}
            record(fit, "M1 from archived static data", score_model(beam, R.fit_m1(beam, archived_data, ranges, M1_RIDGE[budget]), TESTS))
            begun = time.perf_counter()
            data = R.m1_static_data(beam, M1_SAMPLES[budget], seed, limits)
            seconds = time.perf_counter() - begun
            extra = {"static_seconds": seconds, "static_q_relative_difference": relative_max(data["q"], archived_data["q"]),
                     "static_theta_relative_difference": relative_max(data["theta"], archived_data["theta"])}
            record(fit, "M1 from regenerated static data", score_model(beam, R.fit_m1(beam, data, ranges, M1_RIDGE[budget]), TESTS), extra)
            print(fit, f"static data regenerated in {seconds:.1f} s; q difference {extra['static_q_relative_difference']:.1e}", flush=True)
    for budget, s in M3_SETTINGS.items():
        for seed in "12345":
            fit = f"M3_{budget}_{seed}"
            free = beam.free
            model = R.fit_m3(training_releases(seed, budget), beam.phi[free], beam.M[np.ix_(free, free)], free, s["degree"], s["skip"], s["ridge"])
            record(fit, "M3 from archived training data", score_model(beam, model, TESTS))
            print(fit, "scored", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models.json").write_text(json.dumps({"ranges": ranges.tolist(), "load_limits": limits.tolist(),
                                                 "load_limit_seconds": limit_seconds, "rows": rows}, indent=1), encoding="utf-8")
    gate()


def gate():
    refs = json.loads((OUT / "references.json").read_text())
    reference_ok = all(r.get("q_relative_max_difference", 0.0) <= 1e-10 for r in refs.values() if "q_relative_max_difference" in r)
    worst_reference = max((r["q_relative_max_difference"] for r in refs.values() if "q_relative_max_difference" in r), default=None)
    rows = json.loads((OUT / "models.json").read_text())["rows"]
    summary = {}
    for variant in sorted({r["variant"] for r in rows}):
        rr = [r for r in rows if r["variant"] == variant]
        status_match = all((r["status"] == "ok") == (r["archived_status"] == "ok") for r in rr)
        worst = max((r["relative_difference"] for r in rr if "relative_difference" in r), default=None)
        summary[variant] = {"runs": len(rr), "status_matches": status_match, "worst_relative_difference": worst,
                            "failed": sorted({f"{r['fit'].split('_')[0]}/{r['case']}" for r in rr if r["status"] != "ok"})}
    m3_t6 = [r for r in rows if r["fit"].startswith("M3") and r["case"] == "T6"]
    result = {"references_within_1e-10": reference_ok, "worst_reference_difference": worst_reference, "models": summary,
              "M3_T6_failures_reproduced": all(r["status"] != "ok" for r in m3_t6) and len(m3_t6) == 10}
    result["pass"] = bool(reference_ok and result["M3_T6_failures_reproduced"]
                          and all(v["status_matches"] and (v["worst_relative_difference"] is None or v["worst_relative_difference"] <= 0.01)
                                  for v in summary.values()))
    (OUT / "gate.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "references":
        references(sys.argv[2] if len(sys.argv) > 2 else 5)
    else:
        {"states": states, "models": models, "gate": gate, "compare": compare_references}[command]()
