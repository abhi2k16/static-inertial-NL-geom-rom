# Static-Inertia-Trajectory Allocation

**Cost-aware selection between static basis enrichment and trajectory correction for nonlinear structural reduced-order models**

<p align="center">
  <img src="beam-problem/paper/figures/graphical_abstract.png" alt="Beam allocation graphical abstract" width="720">
</p>

This repository studies a practical question in reduced-order modeling:

> When a nonlinear finite-element model is too expensive to improve repeatedly, is the next useful improvement a static solve, condensed inertia, or a dynamic trajectory?

The project contains two connected studies:

| Study | Structure | Core question | Target |
|---|---|---|---|
| [Beam study](beam-problem/) | Clamped-clamped flat beam | Static basis enrichment versus trajectory-based stiffness correction | 1% per-mode error |
| [Panel transfer study](panel-problem/) | Clamped shallow curved panel | Whether a static, strain-sensitive basis rule generalizes | 1% local-strain error |

---

## Why This Repository

Indirect ROMs are built from finite-element outputs rather than direct access to nonlinear operators. This makes the cost of *where to collect the next data* just as important as the cost of model construction.

The repository treats allocation as an experimental design problem:

1. Start from a frozen protocol and fixed accuracy threshold.
2. Evaluate candidate improvements against full-order FE references.
3. Measure construction and prediction cost.
4. Use prospective or previously unseen cases to test for overfitting.
5. Freeze the protocol, results, and integrity records.

---

## Beam Study

The beam study compares:

- **Static enrichment** — add dual modes obtained from static FE solutions.
- **Condensed inertia** — include a condensed representation of the deformation.
- **Trajectory correction** — use a dynamic FE release to identify nonlinear stiffness corrections.

Key findings:

- Coverage-guided trajectory selection reached all 16 test cases at 44% of the cost of the cheapest fixed strategy with the same success rate.
- A six-dual model missed two cases; distinct basis extensions resolved both and motivated a seven-dual static rule.
- On 16 new initial conditions, static enrichment passed all 16 cases at **0.153 CPU-hours**, while trajectory correction passed 15 cases at **0.256 CPU-hours**.
- For the tested beam workload, static enrichment met the accuracy target at lower cost.

<p align="center">
  <img src="beam-problem/paper/figures/matched_comparison.png" alt="Beam model comparison" width="720">
</p>

Manuscript source: [`beam-problem/paper/manuscript.tex`](beam-problem/paper/manuscript.tex)  
Study instructions: [`beam-problem/README.md`](beam-problem/README.md)

---

## Panel Transfer Study

The panel study asks whether information available from static FE solutions can anticipate when a reduced basis is inadequate for nonlinear transient strain prediction.

The indicator combines:

- the spatial distribution of the applied load,
- modal flexibility,
- and the sensitivity of a fixed local strain patch to each mode.

The clamped shallow panel uses a 48 x 48 MITC4 shell mesh and 20 ms free releases:

- **Protocol I:** the beam static rule and a 40-mode baseline were tested on R1-R16.
- **Protocol II:** a common strain-ranked basis met 14 of 16 held-out cases.
- **Protocol III:** load-specific bases and an adequacy indicator were tested on later cases.

<p align="center">
  <img src="panel-problem/paper/figures/fig_interior.png" alt="Panel basis and strain study" width="720">
</p>

Protocol source: [`panel-problem/protocol_panel4.md`](panel-problem/protocol_panel4.md)  
Study instructions: [`panel-problem/README.md`](panel-problem/README.md)

---

## Repository Layout

```text
.
├── beam-problem/                 # Beam allocation experiments and manuscript
│   ├── paper/                    # LaTeX manuscript and figures
│   ├── results/                  # Stage, prospective, diagnosis and freeze outputs
│   ├── flatbeam.py               # Full-order beam model
│   ├── rom.py                    # Reduced models and error measures
│   ├── stage*.py                 # Reproducible allocation stages
│   └── README.md
├── panel-problem/                # Shallow-panel transfer experiments
│   ├── panel/                    # FE, ROM, protocol and scoring scripts
│   ├── paper/                    # Panel manuscript and figures
│   ├── results/panel/            # Frozen and exploratory results
│   └── README.md
├── benchmarks/mixture-benchmark/ # Archived benchmark data used by the beam code
├── docs/experiment_report/       # Cross-study experiment report
└── docs/run_sheet.md             # Chronological project run record
```

Shared beam and panel files are intentionally kept synchronized:

- `rom.py`
- `static_rule.md`
- `deviations.md`

Changes to these copies must be applied consistently or recorded in `deviations.md`; frozen protocol records enforce the synchronization.

---

## Getting Started

### Requirements

- Python 3
- NumPy
- SciPy
- Numba
- `fea_engine` / `computation-suite`
- LaTeX + LuaLaTeX for rebuilding the manuscripts

The repository does not provide a package manifest. Dependencies are environment-specific to the finite-element computation suite used for the original runs.

### Run the Beam Study

Run scripts from the beam study directory:

```powershell
cd beam-problem

python freeze_protocol.py verify
python freeze_rule.py verify
python freeze_prospective.py verify

python stage0.py states
python stage0.py references workers
python stage0.py models
python stage0.py gate
```

The beam README documents the staged workflow and expected outputs in detail.

### Run the Panel Study

Run panel scripts from `panel-problem/panel`:

```powershell
cd panel-problem/panel

python freeze_panel4.py verify
```

Use [`panel-problem/README.md`](panel-problem/README.md) for protocol-specific build, prediction, and scoring commands.

### Verify Protocol Integrity

Frozen protocol records detect changes to the protocol, rule, and shared source files:

```powershell
python freeze_protocol.py verify
python freeze_rule.py verify
python freeze_prospective.py verify

# Panel, run from panel-problem/panel
python freeze_panel.py verify
python freeze_panel2.py verify
python freeze_panel4.py verify
```

---

## Reproducible Results

The `results/` directories contain JSON, CSV, NPZ, log, and freeze files generated by the scripts.

Important result locations:

| Result | Path |
|---|---|
| Beam stage 0 archive check | `beam-problem/results/stage0/` |
| Beam stage 3 allocation study | `beam-problem/results/stage3/` |
| Beam prospective comparison | `beam-problem/results/prospective/` |
| Beam matched seven-dual study | `beam-problem/results/matched7/` |
| Panel first-protocol scores | `panel-problem/results/panel/fresh/` |
| Panel second-protocol scores | `panel-problem/results/panel/fresh2/` |
| Panel exploratory diagnostics | `panel-problem/results/panel/explore/` |

For exact definitions of passes, thresholds, reference steps, amendments, and deviations, consult the frozen protocols rather than relying on this summary.

---

## Manuscripts

- [Beam manuscript](beam-problem/paper/manuscript.tex)
- [Beam graphical abstract](beam-problem/paper/figures/graphical_abstract.pdf)
- [Panel manuscript](panel-problem/paper/manuscript.tex)
- [Cross-study experiment report](docs/experiment_report/report.pdf)

Build the beam manuscript:

```powershell
cd beam-problem/paper
latexmk -lualatex manuscript.tex
python check_numbers.py
```

---

## Provenance and Integrity

This repository is the live copy of the study workspace. The copied workspace contains 2,513 files that were verified with SHA-256 at copy time. Protocol, rule, and shared-file hashes are preserved in each study's freeze records.

The `.gitignore` is intentionally strict: local manuscripts, generated reports, number-checking templates, and plotting outputs are excluded so that source and executable study files remain distinct from large generated artifacts.

---

## Contributing

Before changing a frozen protocol or a shared model file:

1. Record the rationale in `deviations.md`.
2. Update every synchronized copy.
3. Freeze the new protocol or rule.
4. Verify all integrity records.
5. Keep post hoc analyses separate from prospective scoring.

This separation is essential to prevent exploratory tuning from being mistaken for held-out validation.

---

## Documentation

- [Beam study guide](beam-problem/README.md)
- [Panel study guide](panel-problem/README.md)
- [Project run sheet](docs/run_sheet.md)
- [Beam protocol](beam-problem/protocol.md)
- [Panel protocol](panel-problem/protocol_panel.md)
- [Panel protocol v2](panel-problem/protocol_panel2.md)
