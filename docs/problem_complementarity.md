# Problem & Complementarity Card (STEP 0.2)

## 1. Hybrid Classification

- **Type:** **A–B** (two population-based metaheuristics sharing a continuous Random-Key representation and Greedy Decoder).
- **Algorithm A:** Sailfish Optimizer (SFO, Shadravan et al., 2019).
- **Algorithm B:** Newton-Raphson-Based Optimizer (NRBO, Sowmya et al., 2024).
- **Not A–L:** NRBO is a population-based metaheuristic combining NRSR and TAO, not a neighborhood-move local search operator.

## 2. Literature Matrix (Minimum Prior Art & Shortlist)

| Work / Method | Core Mechanism | Strengths / Limitations | Reference Code | Role Here |
|---|---|---|---|---|
| SFO — Shadravan et al. (2019) | Dual-population (sailfish/sardine) attack alternation with decaying Attack Power | Broad exploration; sensitive to parameter/bound scaling and late-stage refinement | Implemented from paper Eqs. (6)–(13) (`10.1016/j.engappai.2019.01.001`) | Component A |
| NRBO — Sowmya et al. (2024) | Newton-Raphson Search Rule (NRSR) + Trap Avoidance Operator (TAO) | Strong directional exploitation + stochastic escape; continuous-domain design requiring decoding for EOS | Verified against `mpremme/Newton-Raphson-Based-Optimizer-NRBO-` (`10.1016/j.engappai.2023.107532`) | Component B |
| GA — Holland (1992) | Selection, crossover, mutation over Random-Key vectors | Mature, strong baseline on permutation encodings | Implemented in `src/eos_sched/optimizers/ga.py` | Baseline comparator |
| Greedy Heuristics | Deterministic priority / earliest-window / value-density ordering | Instant runtime; myopic, easily trapped in suboptimal task-window conflicts | Implemented in `src/eos_sched/optimizers/greedy.py` | Fast baseline |
| Chen et al. (2019) | Mixed-integer linear programming for multi-satellite scheduling | Exact optimal guarantees on small instances; scales poorly as $M, N$ grow | Reference modeling literature | Modeling benchmark |
| Peng et al. (2019) | Agile EOS scheduling with sequence-dependent transition times and profits | Captures attitude slew timing coupling | Reference modeling literature | Transition constraint basis |
| EOS-Bench — Yin et al. (2026) | Standardized EOS constellation benchmark (13,900 instances, Orekit orbits, TP/TCR/BD/TM/RT metrics) | Reproducible multi-scale evaluation; compatible schema adapter provided | `https://github.com/Ethan19YQ/EOS-Bench` (`arXiv:2604.25782`) | Benchmark & metric standard |

### Why SFO + NRBO (Shortlist Consideration)

1. **Compatibility:** Both operate natively on bounded continuous vectors $\mathbb{R}^N$, so they share identical Random-Key encoding and Greedy Decoder with zero adapter bias.
2. **Complementary roles:** SFO maintains two interacting populations (sailfish + sardines) to diversify search across competing task-priority regions, while NRBO uses population spread $(X_{\text{best}} - X_{\text{worst}})$ and second-order-inspired step approximation (`NRSR`) plus `TAO` perturbation to refine elite vectors and break plateaus.
3. **Independently testable:** Both SFO and NRBO run standalone, and NRBO's sub-operators (`NRSR` and `TAO`) can be ablated independently against a matched random-perturbation control (`AB-R`).

## 3. Pre-Registered Falsifiable Hypotheses

- **H1 (Component fit):** `SFO`, `NRBO`, `GA`, and `SFO-NRBO` run stably with zero `NaN`/`Inf`, respect bounds $[0, 1]^N$ and exact `max_fe` budgets, match exact solutions on toy verification problems, and always emit 100% feasible EOS schedules (`CV == 0`).
- **H2 (Incremental value):** Under identical seeds, instances, and FE budgets across held-out Small/Medium/Large instances, `SFO-NRBO (AB-F)` achieves higher median `Total Profit` (lower `J = -TP`) than both standalone `SFO`, standalone `NRBO`, `GA`, and `Greedy` without disproportionate runtime overhead.
- **H3 (Mechanistic complementarity):** Operator-level phase logs and controls show that NRBO refinement generates measurable best-so-far and elite improvements during stagnation/mid-late phases, and outperforms `AB-R` (matched random elite perturbation) and single-operator ablations (`noTAO`, `noNRSR`) at equal FE budget.

### Falsification Condition

If `AB-F` fails to outperform the best single component or fails to beat `AB-R` under equal FE budgets, we do **not** claim verified synergy — we report **ADJUST** or **REJECT / INSUFFICIENT EVIDENCE** honestly in `docs/step0_decision_report.md` and analyze why.
