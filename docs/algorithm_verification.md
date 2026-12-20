# Algorithm Verification Sheet (STEP 0.1)

This document verifies the exact mathematical update rules, reference sources, numerical guards, and toy-problem sanity checks for `SFO`, `NRBO`, and the proposed hybrid `SFO-NRBO`.

## 1. Sailfish Optimizer (SFO)

- **Source:** Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). *The Sailfish Optimizer: A novel nature-inspired metaheuristic algorithm for solving constrained engineering optimization problems*. Engineering Applications of Artificial Intelligence, 80, 20–34. DOI: `10.1016/j.engappai.2019.01.001`.
- **Implementation:** Re-implemented directly from Eqs. (6)–(13) of the paper (no official author code repository accompanies the paper).

### Core Update Equations (Minimization Form)

1. **Dual populations:** Sailfish $SF \in \mathbb{R}^{N_{SF} \times D}$ and Sardines $S \in \mathbb{R}^{N_S \times D}$, with $N_{SF} = \max(1, \text{round}(N_S \cdot PP))$.
2. **Elitism:** Track $X_{\text{elite\_SF}}$ (global best sailfish) and $X_{\text{injured\_S}}$ (best sardine).
3. **Prey density & $\lambda$ (Eqs. 7–8):**
   $$PD = 1 - \frac{N_{SF}}{N_{SF} + N_S}, \qquad \lambda_i = 2 \cdot r \cdot PD - PD, \quad r \sim U(0, 1)$$
4. **Sailfish attack-alternation update (Eq. 6):**
   $$X_i^{\text{new\_SF}} = X_{\text{elite\_SF}} - \lambda_i \left( r \cdot \frac{X_{\text{elite\_SF}} + X_{\text{injured\_S}}}{2} - X_i^{\text{old\_SF}} \right)$$
5. **Attack Power (Eq. 10) & Sardine escape update (Eqs. 9, 11–12):**
   $$AP = A \cdot (1 - 2 \cdot t \cdot \varepsilon), \qquad X_j^{\text{new\_S}} = r \cdot \left( X_{\text{elite\_SF}} - X_j^{\text{old\_S}} + AP_{\text{eff}} \right)$$
   - If $AP \ge 0.5$: update all sardines and all dimensions.
   - If $AP < 0.5$: update $\alpha = \max(1, \text{round}(N_S \cdot \text{clip}(AP, 0, 1)))$ sardines and $\beta = \max(1, \text{round}(D \cdot \text{clip}(AP, 0, 1)))$ dimensions.
6. **Capture & replacement (Eq. 13):** When a sardine outperforms its paired sailfish ($f(S_j) < f(SF_i)$), copy $S_j$ into $SF_i$ and remove the captured sardine from $S$ (respawn safely if $N_S$ drops below `min_sardines`).

### Implementation Verification Notes

- **Bound-scale awareness for Random-Key $[0, 1]^D$:** In continuous paper benchmarks (e.g., $[-100, 100]$), $A = 4$ is 2% of the domain width. Directly adding $AP \in [0, 4]$ inside $[0, 1]^D$ saturates solutions to the upper bound `1.0`. We support `ap_scale_to_bounds=True` (scaling $AP_{\text{eff}} = AP \cdot \frac{UB - LB}{200}$ or normalized $AP_{\text{norm}} = AP / A \cdot \text{scale}$) when optimizing bounded unit-cube Random-Keys, while keeping the raw unscaled paper formula (`ap_scale_to_bounds=False`, `eps=0.001`) for exact benchmark verification on $[-100, 100]$.
- **AP decay schedule:** We support `ap_decay_mode="paper"` (`eps=0.001`) and `ap_decay_mode="scaled"` (`eps = 1 / (2 * est_iters)` so `AP` decays smoothly from `A` to `0` across any fixed FE budget).

## 2. Newton-Raphson-Based Optimizer (NRBO)

- **Source:** Sowmya, R., Premkumar, M., & Jangir, P. (2024). *Newton-Raphson-based optimizer: A new population-based metaheuristic algorithm for continuous optimization problems*. Engineering Applications of Artificial Intelligence, 128, 107532. DOI: `10.1016/j.engappai.2023.107532`.
- **Reference code verified:** `https://github.com/mpremme/Newton-Raphson-Based-Optimizer-NRBO-` (`NRBO.m`, `SearchRule.m`).

### Core Update Equations (Minimization Form)

- Deciding factor: $DF = 0.6$.
- Dynamic schedule: $\delta = \left(1 - \frac{2t}{T_{\max}}\right)^5$.
- For each agent $i$, draw two distinct indices $a_1, a_2 \ne i$:
  $$\rho = r_1 (X_{\text{best}} - X_i) + r_2 (X_{a_1} - X_{a_2})$$
- **Newton-Raphson Search Rule (`SearchRule`, `Flag=1`):**
  $$\Delta X = \text{rand}(D) \odot |X_{\text{best}} - X_i|$$
  $$NRSR_0 = z_1 \cdot \frac{(X_{\text{best}} - X_{\text{worst}}) \odot \Delta X}{\text{safe}(2(X_{\text{best}} + X_{\text{worst}} - 2X_i))}, \qquad X_a = X_i - NRSR_0 + \rho$$
  $$m = \text{mean}(X_a + X_i), \quad y_p = r_1 (m + r_1 \Delta X), \quad y_q = r_2 (m - r_2 \Delta X)$$
  $$NRSR = z_2 \cdot \frac{(y_p - y_q) \odot \Delta X}{\text{safe}(2(y_p + y_q - 2X_i))}$$
  where $z_1, z_2 \sim \mathcal{N}(0, 1)$, and `safe(d)` replaces $|d| < 10^{-12}$ with $\pm 10^{-12}$ to guarantee zero `NaN`/`Inf`.
  Note: in MATLAB `mean(row_vector)` returns a scalar mean across dimensions; we preserve this exact scalar reduction (`np.mean(Xa + X_i)`).
- **Position update:**
  $$X_1 = X_i - NRSR + \rho, \qquad X_2 = X_{\text{best}} - NRSR + \rho, \qquad X_3 = X_i - \delta (X_2 - X_1)$$
  $$X_{\text{update}, j} = \alpha_{1,j} (\alpha_{1,j} X_{1,j} + (1 - \alpha_{2,j}) X_{2,j}) + (1 - \alpha_{2,j}) X_{3,j}$$
- **Trap Avoidance Operator (TAO, triggered if $\text{rand} < DF$):**
  $$\theta_1 \sim U(-1, 1), \quad \theta_2 \sim U(-0.5, 0.5), \quad \beta \sim \text{Bernoulli}(0.5)$$
  $$u_1 = \beta \cdot 3 r_3 + (1 - \beta), \quad u_2 = \beta \cdot r_4 + (1 - \beta)$$
  $$\text{base} = \begin{cases} X_{\text{update}} & \text{if } u_1 < 0.5 \\ X_{\text{best}} & \text{otherwise} \end{cases}$$
  $$X_{\text{TAO}} = \text{base} + \theta_1 (u_1 X_{\text{best}} - u_2 X_i) + \theta_2 \delta (u_1 \bar{X} - u_2 X_i)$$
- Clip to $[LB, UB]$ and apply greedy acceptance into $X_i$; maintain accurate global $X_{\text{best}}$ and $X_{\text{worst}}$.

## 3. Hybrid SFO–NRBO (`AB-F`) and Experimental Controls

To satisfy STEP 0 Section 5.2 under a strictly equal `max_fe` budget:

| Code | Method | Description | Hypothesis Tested |
|---|---|---|---|
| `A` | `SFO` | Standalone Sailfish Optimizer | Correctness & standalone strength of A |
| `B` | `NRBO` | Standalone Newton-Raphson-Based Optimizer | Correctness & standalone strength of B |
| `AB-F` | `SFO-NRBO` | SFO main loop + periodic/stagnation-triggered NRBO (`NRSR + TAO`) refinement on top-$k$ elite pool (deduplicated from sailfish + sardines) | Does hybridization improve quality / convergence? |
| `AB-R` | `SFO-RandCtrl` | Identical SFO loop, elite pool, trigger schedule, and refinement FE share, but replaces `NRSR + TAO` with matched Gaussian/uniform random perturbation + greedy accept | Is gain caused by NRBO operators or merely extra elite local search? |
| `AB-Abl-noTAO` | `SFO-NRBO (no TAO)` | `AB-F` with `DF = 0` (NRSR only), full `max_fe` | Contribution of TAO |
| `AB-Abl-noNRSR` | `SFO-NRBO (no NRSR)` | `AB-F` with TAO only (skipping NRSR step), full `max_fe` | Contribution of NRSR |
| `Baseline` | `Greedy` / `GA` | Deterministic priority/window/density heuristics + continuous Random-Key GA | External competitiveness |

Every algorithm shares the exact same `Random-Key` bounds $[0, 1]^N$, `GreedyDecoder`, `validate_schedule`, seed list, and `EvalBudgetTracker` (`max_fe`).

## 4. Worked Manual Random-Key Example (5 Tasks)

Let keys be $k = [0.42, 0.15, 0.91, 0.37, 0.78]$ for tasks `[T1, T2, T3, T4, T5]`.
Sorting descending gives permutation:
`T3 (0.91) -> T5 (0.78) -> T1 (0.42) -> T4 (0.37) -> T2 (0.15)`.
Verified automatically in `tests/test_validator_and_decoder.py` against `data/toy/toy_manual_5tasks.json` and an exact brute-force permutation oracle.
