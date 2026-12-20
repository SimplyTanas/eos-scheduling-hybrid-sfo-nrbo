# Hybrid SFO–NRBO for Earth Observation Satellite Mission Scheduling

**English** | [Tiếng Việt](README.vi.md)

Reproducible optimization framework, **STEP 0 rigorous hybrid-evaluation study**, and **offline 3D Mission Control Dashboard** for **Imaging Mission Scheduling in Earth Observation Satellite (EOS) Constellations**, comparing `Greedy`, `GA`, `SFO`, `NRBO`, hybrid `SFO–NRBO` (`AB-F`), random-perturbation control (`AB-R`), and operator ablations (`no-NRSR`, `no-TAO`).

> [!IMPORTANT]
> **STEP 0 Research Verdict (`CONFIRM_v2`, N=30 seeds, 6 held-out `test_*` instances, 1,266 runs, 100% feasible):** **`ADJUST`**.
> `SFO–NRBO` outperforms `Greedy` on **6/6** held-out instances (`+7.23%` median profit) and beats `SFO` on **4/6** (`+0.39%`), **but** once shared heuristic seeding and bounded `NRSR` are applied fairly across all algorithms, standalone `NRBO` (`-0.61%` gap) and `GA` (`-2.44%` gap, Friedman rank `1.00`, `p = 0.00146`) outperform the current sequential `SFO–NRBO` schedule, and `AB-F` does not significantly exceed random-perturbation control `AB-R` (`p = 1.0`). Full honest evidence is documented in [docs/step0_decision_report.md](docs/step0_decision_report.md).

---

## Key Features

- **Core EOS Mathematical Model & Validator** ([docs/mathematical_model.md](docs/mathematical_model.md)): Maximizes Total Profit (`TP = Σ p_i · x_i`) subject to all 4 core hard constraints — **Visibility**, **Uniqueness**, **Non-overlap**, and **attitude-dependent Transition Time** — verified independently (`CV = 0.0` across all 2,118 logged runs).
- **Physically Grounded J2-Perturbed Keplerian Scenarios (`data/scenarios/`)**: 12 deterministic EOS-Bench-style instances (`6 dev` + `6 held-out test`) spanning **3–10 satellites** and **50–500 tasks** with hotspot contention and attitude angles, plus a 5-task exact brute-force toy instance (`data/toy/toy_manual_5tasks.json`) and a native `EOS-Bench` JSON adapter.
- **Shared Random-Key Encoding & Gap-Insertion Greedy Decoder**: Strictly fair comparison interface across all metaheuristics under exact `EvalBudgetTracker` (`max_fe`) accounting.
- **Verified Algorithm Suite** ([docs/algorithm_verification.md](docs/algorithm_verification.md)):
  - `Greedy` (`priority`, `density`, `earliest`, `scarcity`)
  - `GA` (real-coded Random-Key with `BLX-α` crossover, tournament selection, elitism)
  - `SFO` (Shadravan et al., 2019 — Eqs. 6–13, bound-aware `AP` option)
  - `NRBO` (Sowmya et al., 2024 — verified against official `NRBO.m`/`SearchRule.m`, optional Random-Key bounded convex-blended `NRSR`)
  - `SFO–NRBO (AB-F)`, `SFO–RandCtrl (AB-R)`, `SFO–NRBO (no TAO)`, `SFO–NRBO (no NRSR)`
- **STEP 0 Analysis & Publication Figures**: Friedman test, paired Wilcoxon signed-rank with Holm–Bonferroni correction, bootstrap 95% median CIs, Vargha–Delaney $A_{12}$ / Cliff's $\delta$, operator attribution, G0–G7 gate checks, and 5 mandatory figures.
- **Offline 3D Mission Control Dashboard**: Zero-CDN dark aerospace UI with CC0 Natural Earth continents, J2 Keplerian orbital arcs, moving satellites, active sensor footprint cones, target lifecycle animation (`Waiting → Scheduled → Capturing → Completed`), bidirectional Gantt ↔ Globe linking, live optimization runner, CSV/JSON export, algorithm comparison tables, and STEP 0 evidence viewer.

---

## Quickstart

Requires **Python ≥ 3.10** with `numpy`, `scipy`, `pandas`, `matplotlib` (and `pytest` for tests).

```bash
# Install in editable mode (optional, or set PYTHONPATH=src)
pip install -e ".[dev]"

# Run full verification suite (12 tests: exact toy oracle, 4 constraints, Sphere/Knapsack, API)
pytest -v

# Launch the offline 3D Mission Control Dashboard (opens browser at http://127.0.0.1:8765)
python -m eos_sched.dashboard
```

### Reproduce Benchmarks & Figures

```bash
# Regenerate all 12 dev/test scenarios + 5-task toy scenario
PYTHONPATH=src python -m eos_sched.cli generate-data

# Run Pilot v1 / Pilot v2 / Confirmation v2 (use --workers N for parallel CPU cores)
PYTHONPATH=src python -m eos_sched.cli run-experiment --protocol configs/protocol_step0_pilot.json --out results/pilot --workers 8
PYTHONPATH=src python -m eos_sched.cli run-experiment --protocol configs/protocol_step0_pilot_v2.json --out results/pilot_v2 --workers 8
PYTHONPATH=src python -m eos_sched.cli run-experiment --protocol configs/protocol_confirm.json --out results/confirm --workers 8

# Compute statistical tests, G0-G7 gates, and 5 STEP 0 figures
PYTHONPATH=src python -m eos_sched.cli analyze --results-dir results/confirm --focal sfo_nrbo
```

---

## Confirmation Summary (`CONFIRM_v2`, N = 30 Seeds, 1,500 FE)

| Algorithm | Friedman Rank ↓ | Wins/Ties/Losses (`SFO-NRBO` vs comp.) | Median Gain vs `SFO-NRBO` |
|---|---:|---:|---:|
| `GA` (Random-Key, BLX-α) | **1.00** | 0 / 0 / 6 | `GA` ahead `+2.44%` (`p_raw=0.031`) |
| `NRBO` (bounded NRSR + TAO) | **2.50** | 1 / 0 / 5 | `NRBO` ahead `+0.61%` (`p_raw=0.063`) |
| `SFO-NRBO (no TAO)` | 4.33 | 2 / 0 / 4 | `+0.18%` (`p_raw=1.0`) |
| `SFO-RandCtrl (AB-R)` | 4.50 | 2 / 0 / 4 | `+0.21%` (`p_raw=1.0`) |
| `SFO-NRBO (no NRSR)` | 4.75 | 1 / 1 / 4 | `+0.04%` (`p_raw=0.563`) |
| **`SFO-NRBO (AB-F)`** | **5.25** | — | — |
| `SFO` (Shadravan 2019) | 5.67 | 4 / 0 / 2 | `SFO-NRBO` ahead `+0.39%` (`p_raw=0.25`) |
| `Greedy (Priority)` | — | 6 / 0 / 0 | `SFO-NRBO` ahead **`+7.23%`** (`p_raw=0.031`) |

Key plots saved under `results/confirm/figures/`:
- `fig1_convergence_fe.png` · `fig2_convergence_time.png` · `fig3_distributions_box.png` · `fig4_operator_attribution.png` · `fig5_scale_and_pareto.png`

---

## Documentation

- [Mathematical Model & Core Constraints](docs/mathematical_model.md)
- [Algorithm Verification Sheet (STEP 0.1)](docs/algorithm_verification.md)
- [Problem & Complementarity Card (STEP 0.2)](docs/problem_complementarity.md)
- [STEP 0 Decision Report & Defense Summary](docs/step0_decision_report.md)

## Repository Layout

```text
├── configs/                 # Scenario spec & locked pilot/confirmation protocols
├── data/                    # 12 deterministic J2 Keplerian scenarios + 5-task toy instance
├── docs/                    # Public technical specifications & STEP 0 decision report
├── results/
│   ├── pilot/               # STEP0_PILOT_v1 raw logs, stats, schedules, 5 figures
│   ├── pilot_v2/            # STEP0_PILOT_v2 raw logs, stats, schedules, 5 figures
│   └── confirm/             # CONFIRM_v2 (N=30, held-out) raw logs, stats, schedules, 5 figures
├── src/eos_sched/
│   ├── models.py, decoder.py, validator.py, metrics.py, data_io.py, scenario_gen.py
│   ├── optimizers/          # greedy, ga, sfo, nrbo, hybrid_sfo_nrbo (+ AB-R, AB-Abl)
│   ├── experiments/         # runner, tuning, analysis (Wilcoxon/Friedman/Holm), plots
│   └── dashboard/           # Offline 3D Mission Control HTTP API + Canvas Globe UI
└── tests/                   # 12 automated pytest verification checks
```

## References

- Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). *The Sailfish Optimizer: A novel nature-inspired metaheuristic algorithm for solving constrained engineering optimization problems*. Engineering Applications of Artificial Intelligence, 80, 20–34. `DOI: 10.1016/j.engappai.2019.01.001`
- Sowmya, R., Premkumar, M., & Jangir, P. (2024). *Newton-Raphson-based optimizer: A new population-based metaheuristic algorithm for continuous optimization problems*. Engineering Applications of Artificial Intelligence, 128, 107532. `DOI: 10.1016/j.engappai.2023.107532`
- Yin, Q. et al. (2026). *EOS-Bench: A Comprehensive Benchmark for Earth Observation Satellite Scheduling*. `arXiv:2604.25782` · https://github.com/Ethan19YQ/EOS-Bench
