"""Stage 1 supplement: does S (more static samples, higher force degree) reach tolerance? Static solves only; scored on T1-T6 and T5a.
Batches follow stage1_rules.md (seed 1 for the first 30, then seeds 2, 3, ... for batches of 10). Force degree 2-5 only with >= 3 samples
per coefficient (52 terms per mode -> at least 156 samples)."""
import json
import time

import numpy as np

import flatbeam as F
import rom as R
import stage0 as S0
import stage1 as S1

beam = F.FlatBeam()
data = R.condensation_samples(beam, 30, 1, S1.ENERGY)
cpu_total = 0.0
rows = []
seed = 2
for target in (30, 60, 120, 240):
    while len(data["q"]) < target:
        t = time.process_time()
        data = R.merge_samples(data, R.condensation_samples(beam, 10, seed, S1.ENERGY))
        cpu_total += time.process_time() - t
        seed += 1
    for degrees in ((2, 3), (2, 3, 4, 5)):
        if degrees[-1] == 5 and target < 156:
            continue
        rom = R.Condensation(beam, data, S1.ENERGY, force_degrees=degrees)
        for inertia in (False, True):
            worst, per = 0.0, {}
            for case in S1.H1_RELEASES + S1.REPORTED:
                ref = np.load(S0.OUT / "reference" / f"{case}_k3.npz")["q"][:, S0.COLS]
                m = S1.measures(S1.run(beam, rom.model(inertia), case), ref)
                per[case] = m.get("own_pct")
                if case in S1.H1_RELEASES and m["status"] == "ok":
                    worst = max(worst, max(m["own_pct"]))
            rows.append({"static_solves": target, "force_degrees": list(degrees), "inertia": inertia, "worst_own_pct_T1_T6": worst, "own_pct": per})
            print(f"{target:4d} solves, force degree {degrees[0]}-{degrees[-1]}, inertia {inertia!s:5s}: worst own-peak over T1-T6 {worst:.3f}%  "
                  f"T1 {np.round(per['T1'], 3).tolist()}  T2 {np.round(per['T2'], 3).tolist()}  T6 {np.round(per['T6'], 3).tolist()}", flush=True)
(S1.OUT / "static_check.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

# where is the kinetic energy of the relaxed deformation? largest eigenvalue of J'MJ along the S0 + I run of T5b
rom = R.Condensation(beam, data, S1.ENERGY)
out = S1.run(beam, rom.model(True), "T5b")
big = max(float(np.linalg.eigvalsh(R.polynomial_jet(rom.map, q)[1].T @ rom.mass @ R.polynomial_jet(rom.map, q)[1])[-1]) for q in out["q"][::50])
print(f"largest eigenvalue of J'MJ along T5b (S0 + I): {big:.6f}  (1 = no added kinetic energy)")
