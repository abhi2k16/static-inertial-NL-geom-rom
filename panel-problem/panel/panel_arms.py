"""Arms of protocol_panel.md: offline construction and predictions. Never reads a reference.

    python panel_arms.py offline A <model_dir>          Arm A: static_rule.md end to end (Section 2) -> <model_dir>/armA_model.npz + .json
    python panel_arms.py offline B <model_dir>          Arm B: condensed 40-mode model (Section 3) -> <model_dir>/armB_model.npz + .json,
                                                        then the rebuild check against the development build (tolerances below)
    python panel_arms.py predict <A|B> <model_dir> <set>   -> results/panel/<set>/pred/pred_<arm>_<case>.npz + .json (refuses to overwrite)

Predictions read only the model file and the shared start-state file (panel_cases.load). Outputs on the 15.625 us grid over 20 ms: top-surface
patch strain (e_xx, e_yy, g_xy), center deflection (downward positive), coordinates of FE modes 1-6 (M-orthogonal projection of the
reconstructed field; same modes and sign rule as the references), status, evaluations and CPU (run + strain recovery).
Runaway guards: Arm A, energy of the first 10 coordinates (they are the retained FE modes); Arm B, energy of the 10 lowest reduced modes
(generalized eigenvectors V of (K_red, M_red), V' M_red V = I; xi = V' M_red eta, energy 0.5 sum (xi'^2 + lambda xi^2) over those 10).
Rebuild checks (stop on failure, before any prediction): relative max differences against the pre-freeze builds (Arm A
results/panel/models_dev/armA_model.npz, Arm B results/panel/models_smoke/armB_model.npz): basis <= 1e-8, ranges (scale) <= 1e-10,
coefficients (same coordinates: the scaled monomials of q / scale) <= 1e-6, fitted force on 500 held-out states (seed 101) <= 1e-8 relative
RMS; Arm B also reduced mass <= 1e-8; Arm A also the same chosen size.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

import check_transient as ct
from check_transient import H, LX, LY
import panel_cases as pc
import rule_panel as rp
import condensed_rom as cr

PRE_A = ct.OUT / "models_dev" / "armA_model.npz"      # pre-freeze builds (protocol_panel.md Section 9)
PRE_B = ct.OUT / "models_smoke" / "armB_model.npz"


# ---------------------------------------------------------------- offline
def offline_a(model_dir):
    if model_dir.name == "models":
        import freeze_panel
        freeze_panel.require()

    model_dir.mkdir(parents=True, exist_ok=True)
    p = rp.Panel()
    E = 1.5 * rp.e0()
    cpu = {}
    c = time.process_time()
    cands, solves, _ = rp.candidates(p)
    bases, log_base, log_ext = rp.nested_from(p, cands)
    cpu["dual_solves_and_bases"] = time.process_time() - c
    c = time.process_time()
    _, us = rp.condensation_samples(p, rp.N_STATIC, rp.RANGE_SEED, E)
    mode_r = rp.FACTOR * np.sqrt(2 * E / p.lam)
    ranges = {n: np.r_[mode_r, rp.FACTOR * np.abs(us @ (p.M @ b)).max(axis=0)[rp.M_RET:]] for n, b in bases.items()}
    cpu["range_states"] = time.process_time() - c
    c = time.process_time()
    hq, hu = rp.condensation_samples(p, rp.N_VALID, rp.VALID_SEED, E)
    cpu["validation_states"] = time.process_time() - c

    def log(n, row):
        print("size", n, json.dumps(row), flush=True)
    table, chosen, vcpu = rp.validate(p, bases, ranges, {"q": hq, "u": hu}, log=log)
    cpu["validation_fits"], cpu["validation_solves"] = vcpu["fits"], vcpu["validation"]
    force, cpu["final_seed1_fit"] = rp.fit_force(p, bases[chosen], ranges[chosen], 1)
    cpu["offline_total"] = sum(cpu.values())
    np.savez(model_dir / "armA_model.npz", basis=bases[chosen], scale=force.scale, coefficients=force.coefficients, chosen=chosen)
    rec = {"chosen_duals": chosen, "coordinates": int(bases[chosen].shape[1]), "sizes_available": sorted(bases),
           "validation": {str(k): v for k, v in table.items()}, "base_log": log_base, "extension_log": log_ext,
           "dual_solves_max_residual": max(x["residual_rel"] for x in solves), "cpu_s": cpu}
    rec["rebuild_check"] = rebuild_check(model_dir / "armA_model.npz", PRE_A)
    (model_dir / "armA_model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"chosen_duals": chosen, "cpu_s": cpu, "rebuild_check": rec["rebuild_check"]}), flush=True)
    if not rec["rebuild_check"]["pass"]:
        raise SystemExit("Arm A rebuild check FAILED: record the difference before any prediction")


def offline_b(model_dir):
    if model_dir.name == "models":
        import freeze_panel
        freeze_panel.require()

    model_dir.mkdir(parents=True, exist_ok=True)
    c = time.process_time()
    basis = cr.modes_basis(40)
    cr.build("armB", basis, inertia=True, out=model_dir)
    total = time.process_time() - c
    rec = json.loads((model_dir / "armB_model.json").read_text())
    states_cpu = json.loads((rp.OUT / "states.json").read_text())["cpu_s"]     # Arm A's 30 range states, shared and charged to both
    rec["cpu_s"] = {"build": total, "shared_range_states": states_cpu, "offline_total": total + states_cpu}
    rec["rebuild_check"] = rebuild_check(model_dir / "armB_model.npz", PRE_B)
    (model_dir / "armB_model.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec["rebuild_check"]), flush=True)
    if not rec["rebuild_check"]["pass"]:
        raise SystemExit("Arm B rebuild check FAILED: record the difference before any prediction")


def rebuild_check(path, ref_path):
    R = rp.rom_module()
    a, b = np.load(path), np.load(ref_path)
    rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
    if a["basis"].shape != b["basis"].shape:
        return {"pass": False, "reason": f"basis shape {a['basis'].shape} vs {b['basis'].shape}"}
    out = {"basis": rel(a["basis"], b["basis"]), "scale": rel(a["scale"], b["scale"]), "coefficients": rel(a["coefficients"], b["coefficients"])}
    if "M_red" in b.files:
        out["M_red"] = rel(a["M_red"], b["M_red"])
    if "chosen" in b.files:
        out["same_chosen"] = bool(int(a["chosen"]) == int(b["chosen"]))
    pa, pb = R.Polynomial(a["scale"], rp.DEGREES, a["coefficients"]), R.Polynomial(b["scale"], rp.DEGREES, b["coefficients"])
    qh = (2 * np.random.default_rng(101).random((500, len(a["scale"]))) - 1) * b["scale"]
    fb = pb(qh)
    out["force_heldout"] = float(np.sqrt(np.mean((pa(qh) - fb)**2)) / np.sqrt(np.mean(fb**2)))
    tol = {"basis": 1e-8, "scale": 1e-10, "M_red": 1e-8, "coefficients": 1e-6, "force_heldout": 1e-8}
    out["tolerances"] = tol
    out["pass"] = all(out[k] <= v for k, v in tol.items() if k in out) and out.get("same_chosen", True)
    return out


# ---------------------------------------------------------------- predictions
def outputs(p, X, mask):
    """X: (n_t, n_free) reconstructed fields -> strain (n_t, 3), center deflection, FE modes 1-6 coordinates."""
    m = len(X)
    Uf = np.zeros((m, p.asm.n)); Uf[:, p.f] = X
    eps = p.asm.surface_strain(Uf, mask, H)
    center = int(np.argmin(np.hypot(p.s.mesh.nodes[:, 0] - LX / 2, p.s.mesh.nodes[:, 1] - LY / 2)))
    return eps, -Uf[:, 5 * center + 2], X @ (p.M @ p.phi[:, :6])


def predict(arm, model_dir, which):
    if which == "fresh":
        import freeze_panel
        freeze_panel.require()

    R = rp.rom_module()
    out = pc.set_dir(which) / "pred"
    out.mkdir(parents=True, exist_ok=True)
    states, meta = pc.load(which)
    p = rp.Panel()
    mask = np.array([ct.inside(cn, p.s, ct.STR) for cn in p.s.mesh.elements])
    d = np.load(model_dir / f"arm{arm}_model.npz")
    poly = R.Polynomial(d["scale"], rp.DEGREES, d["coefficients"])
    if arm == "A":
        b = d["basis"]
        kb = b.T @ (p.K @ b)
        proj = p.M @ b
        acc, guard = (lambda x, v: -(kb @ x) - poly(x)), None
        lam = p.lam
        start = lambda u0: proj.T @ u0[p.f]
        field = lambda Q: Q @ b.T
    else:
        cm = cr.Condensed(p, d["basis"])
        M_red = d["M_red"]
        Minv = np.linalg.inv(M_red)
        lam_all, V = eigh(cm.K_red, M_red)
        lam, V10 = lam_all[:rp.M_RET], V[:, :rp.M_RET]
        P10 = V10.T @ M_red

        def guard(x, v):
            xi, vi = P10 @ x, P10 @ v
            return 0.5 * (vi @ vi + lam @ xi**2)
        acc = lambda x, v: -(Minv @ (cm.K_red @ x + poly(x)))
        start = lambda u0: cm.T.T @ (cm.Mtt @ u0[p.f][cm.it])
        field = lambda Q: np.array([cm.field(e) for e in Q])
    for case in meta["cases"]:
        stem = out / f"pred_{arm}_{case}"
        if stem.with_suffix(".npz").exists():
            raise SystemExit(f"{stem}.npz exists")
        u0 = states[case]
        q0 = start(u0)
        c = time.process_time()
        res = rp.simulate(acc, q0, np.zeros_like(q0), lam, 20e-3, guard=guard)
        rec = {"arm": arm, "case": case, "status": res["status"], "evaluations": res["evaluations"]}
        arrays = {"status": np.array(res["status"])}
        if res["status"] == "ok":
            eps, center, q6 = outputs(p, field(res["q"]), mask)
            arrays.update(t=res["t"], strain=eps, center=center, q=q6)
        rec["cpu_s"] = time.process_time() - c
        np.savez(stem.with_suffix(".npz"), **arrays)
        stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "offline":
        {"A": offline_a, "B": offline_b}[sys.argv[2]](Path(sys.argv[3]))
    else:
        predict(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
