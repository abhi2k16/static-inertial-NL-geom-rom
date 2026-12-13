"""Summarize the exploratory forced histories saved by forced_pilot.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


out = Path(__file__).resolve().parent / "results" / "forced_pilot"
data = json.loads((out / "summary.json").read_text())
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
labels = {"native_drive": "Mode 3 drive", "aligned_half": "Aligned, half load",
          "aligned": "Aligned", "detuned_low": "Receiver −5%", "detuned_high": "Receiver +5%"}
lines = ["# Forced beam pilot", "",
         "Exploratory point tests from rest on the 40-element beam. The force is proportional to the mass matrix times mode 3. Its sine amplitude rises on a half-cosine ramp over 20 cycles and then stays constant through cycle 160. The ROM uses the archived seven-dual basis and the original seed-1 static fit. No forced or decay data enter that fit.",
         "", "The aligned drive is one third of the linear mode-5 frequency. The controls change only the mode-5 linear stiffness in both models, keeping damping, forcing, and drive frequency fixed. The mode-3 drive uses a different load to match the nominal linear mode-3 amplitude. Compare detuning within the aligned full-load group.",
         "", "Harmonic amplitudes use the final ten cycles and mass-normalized modal coordinates. History errors use the maximum absolute ROM–FE difference over all 160 cycles divided by the FE peak for each mode, on the common 256-step grid.",
         "", "| Case | Drive Hz | Modal load | Mode 5 at 3Ω / mode 3 at Ω (%) | Mode 5 harmonic amplitude error (%) | Mode 5 phase error (deg) | History error modes 1 / 3 / 5 (%) |",
         "|---|---:|---:|---:|---:|---:|---|"]
checks = []
for name, case in data["cases"].items():
    d = np.load(out / (name + ".npz"))
    fe, rom = d["fe"], d["rom"]
    errors = 100*np.max(abs(rom-fe), axis=0)/np.max(abs(fe), axis=0)
    fine, coarse = case["256"], case["128"]
    receiver, prediction = (fine[key]["receiver"] for key in ("FE", "ROM"))
    ratio = 100*receiver["amplitude"]/fine["FE"]["drive"]["amplitude"]
    amplitude_error = 100*abs(prediction["amplitude"]/receiver["amplitude"]-1)
    phase = (prediction["phase_deg"]-receiver["phase_deg"]+180)%360-180
    history = " / ".join(f"{v:.3g}" for v in errors)
    lines.append(f"| {labels[name]} | {case['drive_hz']:.3f} | {case['modal_force']:.5g} | {ratio:.4g} | {amplitude_error:.3g} | {phase:.3g} | {history} |")
    prior = coarse["FE"]["receiver"]
    checks.append(f"| {labels[name]} | {100*abs(prior['amplitude']/receiver['amplitude']-1):.3g} | {(prior['phase_deg']-receiver['phase_deg']+180)%360-180:.3g} | {receiver['last_window_change_pct']:.3g} |")
    if name in ("aligned", "detuned_low", "detuned_high"):
        end = np.arange(10, 161, 5)
        weights = np.exp(-2j*np.pi*3*np.arange(2560)/256)
        def envelope(x):
            return [2*abs(np.mean(x[(i-10)*256:i*256, 2]*weights)) for i in end]
        line, = axes[0].plot(end, envelope(fe), label=labels[name])
        axes[0].plot(end, envelope(rom), "--", color=line.get_color())
    axes[1].scatter(errors[1], errors[2], label=labels[name])
axes[0].set(xlabel="Drive cycles", ylabel="Mode 5 amplitude at 3Ω (kg½ m)", title="Receiver buildup")
axes[0].legend(fontsize=8)
axes[1].set(xscale="log", yscale="log", xlabel="Mode 3 history error (%)",
            ylabel="Mode 5 history error (%)", title="Static ROM against FE")
axes[1].axhline(1, color="grey", linestyle=":")
axes[1].legend(fontsize=8)
fig.savefig(out / "forced_response.png", dpi=180)
lines += ["", "## Numerical checks", "",
          "Coarse and fine integrations use 128 and 256 steps per drive cycle. The last column compares complex FE harmonics over cycles 141–150 and 151–160, normalized by the final amplitude.",
          "", "| Case | FE receiver amplitude change (%) | FE receiver phase change (deg) | Last-window change (%) |",
          "|---|---:|---:|---:|", *checks, "",
          "![Receiver buildup and modal history errors](forced_response.png)", "",
          "Solid lines show FE and dashed lines show the static ROM. The dotted line marks 1% receiver history error.", "",
          "## Physical interpretation", "",
          "The force projects onto mode 5 by less than one part in 10¹⁵ relative to mode 3. A cubic restoring-force term in the driven displacement generates a third harmonic because sin³ θ = (3 sin θ − sin 3θ)/4. At 351.272 Hz the third harmonic coincides with the linear mode-5 frequency. Doubling the applied load increases the receiver amplitude 7.56-fold. Moving only the receiver frequency down or up by 5% reduces that amplitude by 78% or 80%, respectively. These observations support a forced superharmonic response. The native mode-frequency ratio is 2.47, and amplitude-dependent commensurability has yet to be demonstrated.",
          "", "The static ROM captures the directly driven and receiving histories at these five points. Applying a 1% own-peak criterion to every retained bending mode would fail all five points on weak mode 1. The pilot used one static-fit seed, selected frequencies, one mesh and starts from rest. A decay purchase, frequency sweep and acquisition-cost comparison remain open.", ""]
refinement = out / "aligned_refinement.json"
if refinement.exists():
    refined = json.loads(refinement.read_text())["cases"]["aligned"]
    lines += ["## Aligned full-load refinement", "",
              "| Steps per cycle | FE receiver amplitude (kg½ m) | FE phase (deg, cosine convention) | ROM amplitude error (%) | ROM phase error (deg) |",
              "|---:|---:|---:|---:|---:|"]
    for steps in ("128", "256", "512", "1024"):
        case = (refined if steps in refined else data["cases"]["aligned"])[steps]
        f, r = (case[k]["receiver"] for k in ("FE", "ROM"))
        phase = (r["phase_deg"] - f["phase_deg"] + 180)%360-180
        lines.append(f"| {steps} | {f['amplitude']:.7g} | {f['phase_deg']:.4f} | {100*abs(r['amplitude']/f['amplitude']-1):.4g} | {phase:.4g} |")
    lines.append("")
(out / "pilot.md").write_text("\n".join(lines), encoding="utf-8")
