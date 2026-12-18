"""Segmented FE references for the third panel protocol (protocol_panel3.md Sections 1, 6 and 9).

    python panel3_ref.py segment <case> <k> <j>        fresh3: segment j (0-based) of release <case> at dt = 15.625 us / 2^k
                                                       (k = 5: four 5 ms; k = 6: eight 2.5 ms; k = 7: sixteen 1.25 ms segments)
    python panel3_ref.py join <case> <k>               -> results/panel/fresh3/reference/ref_<case>_k<k>.npz (+ .json)
    python panel3_ref.py gate                          next time-step gate on the gate release (preflight3.json): k = 5 vs k = 6, or,
                                                       after a k5/k6 failure, k = 6 vs k = 7 (panel_r4_gate, unchanged)
    python panel3_ref.py plan [n=5]                    prints the next batch: up to n ready segments of the current phase
                                                       (panel3_score.decide / chains: gate chain first; "stop" prints nothing)
    python panel3_ref.py status                        segments done / running per release
    python panel3_ref.py restartcheck                  pre-freeze check P2: R20 (fresh2) at k = 5, two 1.25 ms segments, against the
                                                       continuous ref_R20_k5 over 0-2.5 ms -> results/panel/panel3_dev/restart/
    python panel3_ref.py selftest                      synthetic join checks (no FE)

Same discrete model and step as panel_references.py / panel_fast.newmark (Newmark average acceleration, modified Newton, tol 1e-8,
outputs every 15.625 us). newmark_seg() is panel_fast.newmark's step loop unchanged, except that it starts from a saved (u, v, a) state and
a global step offset; modified Newton refactors at every step, so no solver state crosses a step and a segmented history equals a
continuous one. Each segment stores its outputs including its first record (= the previous segment's last), a checkpoint (u, v, a) of its
end state and its CPU. join() checks every seam (first record of segment j identical to the last of segment j-1) and that every
segment is complete. Refuses to overwrite.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

import check_transient as ct
from check_transient import H, LX, LY, OUTPUT_STEP
from check_batch import build
from panel_fast import Assembler, factor, _full
from qualify_mesh import modes, mask_of
import panel_cases as pc
from panel3_score import decide, chains

SET = "fresh3"
SEG_MS = {5: 5.0, 6: 2.5, 7: 1.25}                                      # 10,240 steps per segment at every level
WINDOW_MS = 20.0


def n_segments(k):
    return int(round(WINDOW_MS / SEG_MS[k]))


def seg_dir(which=SET):
    return pc.set_dir(which) / "reference" / "seg"


def seg_stem(d, case, k, j):
    return d / f"{case}_k{k}_s{j}"


def newmark_seg(asm, n_steps, dt, step0, u, v, a, tol=1e-8, max_iter=40, beta=0.25, gamma=0.5, record_every=1):
    """panel_fast.newmark (newton="modified") from state (u full, v free, a free) at global step step0. Returns recorded global times,
    U, Vel (including the start record), Newton counts and the end state."""
    f, M = asm.free, asm.M
    a0c, a2c, a3c = 1 / (beta * dt**2), 1 / (beta * dt), 1 / (2 * beta) - 1
    a6c, a7c, a1c = dt * (1 - gamma), dt * gamma, gamma / (beta * dt)
    u = np.asarray(u, float).copy()
    d = u[f].copy()
    v = np.asarray(v, float).copy()
    a = np.asarray(a, float).copy()
    t_out, U, Vel, iters = [step0 * dt], [u.copy()], [_full(asm, v)], []
    for step in range(step0, step0 + n_steps):
        d_pred = a0c * d + a2c * v + a3c * a
        v_pred = v + a6c * a

        def residual(dv):
            u[f] = dv
            return M @ (a0c * dv - d_pred) + asm.force(u)[f]
        dn = d.copy()
        R = residual(dn)
        ref = max(np.linalg.norm(R), 1e-30)
        lu, prev = None, None
        for it in range(max_iter):
            Rn = np.linalg.norm(R)
            if Rn < tol * ref or Rn < tol:
                break
            if lu is None or (prev is not None and Rn > 0.25 * prev):
                lu = factor(asm.tangent(u) + a0c * M)
            prev = Rn
            dn = dn + lu.solve(-R)
            R = residual(dn)
        else:
            raise RuntimeError(f"Newmark step {step} did not converge (|R| = {np.linalg.norm(R):.3e}, ref {ref:.3e})")
        iters.append(it)
        a_new = a0c * dn - d_pred
        v = v_pred - a7c * d_pred + a1c * dn
        d, a = dn, a_new
        if (step + 1) % record_every == 0:
            t_out.append((step + 1) * dt)
            U.append(u.copy())
            Vel.append(_full(asm, v))
    return np.array(t_out), np.array(U), np.array(Vel), np.array(iters), (u.copy(), v.copy(), a.copy())


class Model:
    """48 x 48 model, strain mask, center node and FE modes 1-6, set up once per process (same calls as panel_references.main)."""
    def __init__(self):
        self.s = build(48, sparse=True)
        self.asm = Assembler(self.s, ct.D)
        _, self.lam, self.phi = modes(self.asm)
        self.mask = mask_of(self.s, ct.STR)
        self.center = int(np.argmin(np.hypot(self.s.mesh.nodes[:, 0] - LX / 2, self.s.mesh.nodes[:, 1] - LY / 2)))


def run_segment(mdl, which, case, k, j, seg_ms, d):
    every = 2**k
    dt = OUTPUT_STEP / every
    n_steps = int(round(seg_ms * 1e-3 / dt))
    if n_steps % every:
        raise SystemExit("segment length is not a whole number of output steps")
    stem = seg_stem(d, case, k, j)
    if stem.with_suffix(".json").exists():
        raise SystemExit(f"{stem}.json exists")
    asm, f = mdl.asm, mdl.asm.free
    if j == 0:
        u0 = pc.load(which)[0][case]
        u, v = np.asarray(u0, float), np.zeros(len(f))
        a = spla.spsolve(asm.M.tocsc(), -asm.force(u)[f])             # as panel_fast.newmark
    else:
        prev = seg_stem(d, case, k, j - 1)
        if not prev.with_suffix(".json").exists():
            raise SystemExit(f"segment {j - 1} of {case} k{k} not complete")
        ck = np.load(str(prev) + "_ck.npz")
        if int(ck["end_step"]) != j * n_steps:
            raise SystemExit("checkpoint step does not match the segment start")
        u, v, a = ck["u"], ck["v"], ck["a"]
    d.mkdir(parents=True, exist_ok=True)
    Path(str(stem) + ".started").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    c = time.process_time()
    t, U, Vel, its, (ue, ve, ae) = newmark_seg(asm, n_steps, dt, j * n_steps, u, v, a, record_every=every)
    cpu = time.process_time() - c
    eps = asm.surface_strain(U, mdl.mask, H)
    idx = np.arange(0 if j == 0 else 8, len(U), 8)                     # global records 0, 8, 16, ... (segment records are a multiple of 8)
    energy = np.array([0.5 * Vel[i][f] @ (asm.M @ Vel[i][f]) + asm.strain_energy(U[i]) for i in idx])
    np.savez(str(stem) + "_ck.npz", u=ue, v=ve, a=ae, end_step=(j + 1) * n_steps)
    np.savez_compressed(stem.with_suffix(".npz"), t=t, strain=eps, center=-U[:, 5 * mdl.center + 2], q=U[:, f] @ (asm.M @ mdl.phi),
                        lam=mdl.lam, energy=energy)
    rec = {"case": case, "k": k, "segment": j, "dt_us": dt * 1e6, "seg_ms": seg_ms, "first_step": j * n_steps, "n_steps": int(len(its)),
           "cpu_s": cpu, "newton_iters_sum": int(its.sum()), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    Path(str(stem) + ".started").unlink()
    print(json.dumps(rec), flush=True)
    return rec


def join_arrays(parts):
    """parts: list of dicts (t, strain, center, q, lam, energy) in segment order. Checks seams; returns joined arrays and energy."""
    for j in range(1, len(parts)):
        a, b = parts[j - 1], parts[j]
        for key in ("t", "strain", "center", "q"):
            if not np.array_equal(a[key][-1], b[key][0]):
                raise SystemExit(f"seam {j - 1}/{j}: {key} differs")
        if not np.array_equal(a["lam"], b["lam"]):
            raise SystemExit(f"seam {j - 1}/{j}: FE mode eigenvalues differ")
    out = {key: np.concatenate([parts[0][key]] + [p[key][1:] for p in parts[1:]]) for key in ("t", "strain", "center", "q")}
    out["lam"] = parts[0]["lam"]
    energy = np.concatenate([p["energy"] for p in parts])
    return out, energy


def join(case, k, which=SET, d=None, nseg=None, target_dir=None):
    if which == SET:
        import freeze_panel3
        freeze_panel3.require()
    d = d or seg_dir(which)
    nseg = nseg or n_segments(k)
    target_dir = target_dir or pc.set_dir(which) / "reference"
    stem = target_dir / f"ref_{case}_k{k}"
    if stem.with_suffix(".npz").exists():
        raise SystemExit(f"{stem}.npz exists")
    recs = []
    for j in range(nseg):
        s = seg_stem(d, case, k, j)
        if not s.with_suffix(".json").exists():
            raise SystemExit(f"{case} k{k}: segment {j} missing")
        recs.append(json.loads(s.with_suffix(".json").read_text()))
    parts = [dict(np.load(seg_stem(d, case, k, j).with_suffix(".npz"))) for j in range(nseg)]
    out, energy = join_arrays(parts)
    n_out = int(round(sum(r["seg_ms"] for r in recs) * 1e-3 / OUTPUT_STEP)) + 1
    if len(out["t"]) != n_out:
        raise SystemExit(f"{case} k{k}: {len(out['t'])} records, expected {n_out}")
    np.savez_compressed(stem.with_suffix(".npz"), **out)
    n_steps = sum(r["n_steps"] for r in recs)
    rec = {"case": case, "k": k, "dt_us": recs[0]["dt_us"], "window_ms": sum(r["seg_ms"] for r in recs), "segments": nseg,
           "cpu_s": sum(r["cpu_s"] for r in recs), "cpu_s_segments": [r["cpu_s"] for r in recs], "n_steps": n_steps,
           "newton_iters_mean": sum(r["newton_iters_sum"] for r in recs) / n_steps,
           "energy_max_rel_dev": float(np.abs(energy - energy[0]).max() / energy[0])}
    stem.with_suffix(".json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)
    return rec


def gate_release():
    return json.loads((ct.OUT / "preflight3.json").read_text())["timestep_check_release"]


def gate_records():
    d, G = pc.set_dir(SET) / "reference", gate_release()
    f = lambda kc: d / f"gate_{G}_k{kc}_k{kc + 1}.json"
    return tuple(json.loads(f(kc).read_text()) if f(kc).exists() else None for kc in (5, 6))


def gate():
    import freeze_panel3
    import panel_r4_gate
    freeze_panel3.require()
    g56, g67 = gate_records()
    G = gate_release()
    if g56 is None:
        return panel_r4_gate.gate(SET, G, 5, 6)
    if not g56["pass"] and g67 is None:
        return panel_r4_gate.gate(SET, G, 6, 7)
    raise SystemExit(f"no gate pending (phase: {decide(g56, g67)['phase']})")


def state():
    """Per (case, k) chain of the current phase: number of segments done and whether one is running."""
    meta = json.loads((pc.set_dir(SET) / "startstates.json").read_text())
    dec = decide(*gate_records())
    d = seg_dir()
    out = []
    for case, k in chains(dec, gate_release(), list(meta["cases"])):
        done = sum(seg_stem(d, case, k, j).with_suffix(".json").exists() for j in range(n_segments(k)))
        running = any(Path(str(seg_stem(d, case, k, j)) + ".started").exists() for j in range(n_segments(k)))
        out.append((case, k, done, running))
    return out


def plan(n=5):
    """Up to n lanes: segments already running occupy lanes; the rest are filled with ready segments in priority order."""
    st = state()
    ready = [(c, k, done) for c, k, done, running in st if not running and done < n_segments(k)]
    for c, k, j in ready[:max(0, n - sum(running for *_, running in st))]:
        print(c, k, j)


def status():
    print("phase:", decide(*gate_records())["phase"])
    for c, k, done, running in state():
        print(f"{c} k{k}: {done}/{n_segments(k)} segments" + (" (running)" if running else ""))


def restartcheck():
    """P2 (pre-freeze): two 1.25 ms segments of R20 (fresh2 start state, k = 5), joined, against the continuous frozen reference."""
    d = ct.OUT / "panel3_dev" / "restart"
    d.mkdir(parents=True, exist_ok=True)
    mdl = Model()
    for j in range(2):
        run_segment(mdl, "fresh2", "R20", 5, j, 1.25, d)
    parts = [dict(np.load(seg_stem(d, "R20", 5, j).with_suffix(".npz"))) for j in range(2)]
    out, _ = join_arrays(parts)
    ref = np.load(pc.set_dir("fresh2") / "reference" / "ref_R20_k5.npz")
    n = len(out["t"])
    rel = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
    res = {"records_compared": n, "t_max_abs": float(np.abs(out["t"] - ref["t"][:n]).max()),
           **{key: rel(out[key], ref[key][:n]) for key in ("strain", "center", "q")}, "lam": rel(out["lam"], ref["lam"]),
           "bit_identical": {key: bool(np.array_equal(out[key], ref[key][:n])) for key in ("t", "strain", "center", "q")}}
    res["pass"] = bool(res["t_max_abs"] <= 1e-15 and all(res[key] <= 1e-12 for key in ("strain", "center", "q", "lam")))
    (d / "restart_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("restart check", json.dumps(res), flush=True)
    if not res["pass"]:
        raise SystemExit("restart check failed")


def selftest():
    rng = np.random.default_rng(0)
    full = {"t": np.arange(41) * 1.0, "strain": rng.random((41, 3)), "center": rng.random(41), "q": rng.random((41, 6))}
    lam = np.arange(6.0)
    parts = [{**{key: val[i * 10:i * 10 + 11] for key, val in full.items()}, "lam": lam, "energy": np.ones(2)} for i in range(4)]
    out, e = join_arrays(parts)
    assert all(np.array_equal(out[key], full[key]) for key in full) and len(e) == 8
    broken = [dict(p) for p in parts]
    broken[2] = dict(broken[2]); broken[2]["strain"] = broken[2]["strain"].copy(); broken[2]["strain"][0, 1] += 1e-15
    try:
        join_arrays(broken)
        raise AssertionError("broken seam not caught")
    except SystemExit:
        pass
    print("selftest passed")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "segment":
        import freeze_panel3
        freeze_panel3.require()
        case, k, j = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        if not 0 <= j < n_segments(k):
            raise SystemExit("segment index out of range")
        run_segment(Model(), SET, case, k, j, SEG_MS[k], seg_dir())
    elif cmd == "join":
        join(sys.argv[2], int(sys.argv[3]))
    elif cmd == "gate":
        gate()
    elif cmd == "plan":
        plan(*(int(x) for x in sys.argv[2:3]))
    elif cmd == "status":
        status()
    elif cmd == "restartcheck":
        restartcheck()
    else:
        selftest()
