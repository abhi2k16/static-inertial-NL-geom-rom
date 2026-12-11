"""Post-hoc diagnosis (9 Dec 2026): why static-only M2 misses 1% in mode 5 on E5 and E8 (no FE runs).

    python diagnose_e5_e8.py

For E5, E8 (misses) and E4, E7 (no initial mode 5, pass) it regenerates the static-only M2 (small, seed 1) history and compares mode 5 with
the saved FE reference: growth onset (first time the Hilbert envelope reaches 10% and 50% of its maximum), envelope error, phase drift
(slope of the unwrapped phase difference, as a frequency error), and the spectral lines of the FE mode-5 coordinate against combination
frequencies of the measured modes 1 and 3. It also projects the FE field on modes 1-9 (M-orthonormal) to show which omitted modes carry
energy, and the part of the field outside the M2 basis. Output: results/diagnosis/e5_e8.json and e5_e8.npz (histories for figures).
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

import flatbeam as F   # first: loads the BLAS runtime before fea_engine
import rom as R
import stage0 as S0
import stage3 as S3
import stage3_m2 as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "diagnosis"
CASES = ("E5", "E8", "E4", "E7")
DT = F.OUTPUT_STEP


def modes(beam, n=9):
    f, shapes = beam.system.solve_modal(n_modes=n)
    shapes = np.asarray(shapes)[:, :n].copy()
    for k in range(n):
        shapes[:, k] /= np.sqrt(shapes[:, k] @ beam.M @ shapes[:, k])
    return np.asarray(f[:n]), shapes[beam.free]


def onset(env, fraction):
    return float(np.argmax(env >= fraction * env.max()) * DT)


def lines(x, count=6):
    n = len(x)
    w = np.hanning(n)
    s = np.abs(np.fft.rfft(w * (x - x.mean())))
    f = np.fft.rfftfreq(n, DT)
    peaks = [i for i in range(1, len(s) - 1) if s[i] > s[i - 1] and s[i] >= s[i + 1]]
    peaks = sorted(peaks, key=lambda i: -s[i])[:count]
    return [(float(f[i]), float(s[i] / s[peaks[0]])) for i in sorted(peaks, key=lambda i: -s[i])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    op = M.Operators(F.FlatBeam())
    d = np.load(HERE / "results" / "stage3" / "m2_static" / "data.npz")
    b = d["basis"]
    m2, _ = M.model(op, b, d["ranges"], d["q_small_1"], d["theta_small_1"])
    freq, phi9 = modes(op.beam)
    projector9 = op.M @ phi9
    inside = b @ (b.T @ op.M)               # M-orthogonal projector on the M2 basis
    record, store = {"modal_frequencies_hz": freq.tolist()}, {}
    for name in CASES:
        ref = np.load(S3.OUT / "reference" / f"{name}_k3.npz")
        q_fe = ref["q"][:, S0.COLS]
        u0, v0 = op.beam.case_state(S3.case(name))
        q0, qd0 = m2.initial(u0[op.free], v0[op.free])
        out = m2.simulate(q0, qd0, op.beam.lam, F.WINDOW)
        q_m2 = out["q"][:, :3]
        x_fe, x_m2 = q_fe[:, 2], q_m2[:, 2]
        a_fe, a_m2 = hilbert(x_fe - x_fe.mean()), hilbert(x_m2 - x_m2.mean())
        e_fe, e_m2 = np.abs(a_fe), np.abs(a_m2)
        dphase = np.unwrap(np.angle(a_m2)) - np.unwrap(np.angle(a_fe))
        core = slice(len(x_fe) // 10, -len(x_fe) // 10)        # avoid Hilbert end effects
        tt = np.arange(len(x_fe)) * DT
        slope = np.polyfit(tt[core], dphase[core], 1)[0] / (2 * np.pi)
        f1, f3 = R.mean_transient_frequency(q_fe[:, 0]), R.mean_transient_frequency(q_fe[:, 1])
        u = ref["u"][:, op.free]                               # every 4th output step
        amp9 = np.abs(u @ projector9).max(axis=0)
        outside = u - u @ inside.T
        record[name] = {
            "errors_pct": R.own_peak_error_pct(q_m2, q_fe).tolist(),
            "mode5_peak_fe_over_mode3_peak": float(np.abs(x_fe).max() / np.abs(q_fe[:, 1]).max()),
            "onset_10_50pct_s": {"fe": [onset(e_fe, 0.1), onset(e_fe, 0.5)], "m2": [onset(e_m2, 0.1), onset(e_m2, 0.5)]},
            "envelope_rms_error_pct": float(100 * np.sqrt(np.mean((e_m2[core] - e_fe[core])**2)) / e_fe.max()),
            "envelope_peak_ratio_m2_over_fe": float(e_m2.max() / e_fe.max()),
            "phase_drift_hz": float(slope), "phase_drift_rad_end": float(dphase[core][-1] - dphase[core][0]),
            "measured_f1_f3_hz": [float(f1), float(f3)],
            "fe_mode5_lines_hz_rel": lines(x_fe), "m2_mode5_lines_hz_rel": lines(x_m2),
            "combinations_hz": {"f5_linear": float(freq[4]), "2f3-f1": 2 * f3 - f1, "f3+2f1": f3 + 2 * f1, "3f1": 3 * f1, "2f3+f1": 2 * f3 + f1,
                                "f3+f1": f3 + f1, "2f3": 2 * f3},
            "fe_modal_peak_amplitudes_modes1to9": amp9.tolist(),
            "fe_outside_m2_basis_rel": float(np.sqrt(np.mean(outside**2)) / np.sqrt(np.mean(u**2))),
        }
        store[f"{name}_t"], store[f"{name}_fe"], store[f"{name}_m2"] = tt, q_fe, q_m2
        r = record[name]
        print(name, "err", np.round(r["errors_pct"], 3), "| onset10/50 FE", np.round(r["onset_10_50pct_s"]["fe"], 4), "M2",
              np.round(r["onset_10_50pct_s"]["m2"], 4), "| env err %", round(r["envelope_rms_error_pct"], 2), "peak ratio",
              round(r["envelope_peak_ratio_m2_over_fe"], 4), "| drift Hz", round(r["phase_drift_hz"], 3))
        print("   FE lines", [(round(f), round(a, 2)) for f, a in r["fe_mode5_lines_hz_rel"]], "M2 lines",
              [(round(f), round(a, 2)) for f, a in r["m2_mode5_lines_hz_rel"]])
        print("   combos", {k: round(v) for k, v in r["combinations_hz"].items()}, "| modal peaks 1-9",
              np.array2string(amp9, precision=2), "| outside basis", round(r["fe_outside_m2_basis_rel"], 5))
    (OUT / "e5_e8.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / "e5_e8.npz", **store)


if __name__ == "__main__":
    main()
