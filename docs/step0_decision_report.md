# STEP 0 Evaluation & Decision Report: Hybrid SFO–NRBO

**Status:** Completed (2,118 total runs across `STEP0_PILOT_v1`, `STEP0_PILOT_v2`, and `CONFIRM_v2`; **0 errors**, **100.0% feasible**, exact `1,500 FE` budget across all stochastic algorithms).

**Official Decision (`STEP0` §9.1):** **`ADJUST`** *(Do not claim verified superiority of sequential `SFO–NRBO` over standalone `NRBO` or `GA` at equal FE budget; retain the verified benchmark framework and revise hybridization design in the next research iteration.)*

---

## 1. Experiment Provenance & Reproducibility

| Phase | Protocol File | Instances | Split | Seeds | Budget | Total Runs | Errors | Feasible Rate | Commit |
|---|---|---|---|---|---:|---:|---:|---:|---|
| Pilot v1 (raw paper SFO/NRBO, uniform init) | `configs/protocol_step0_pilot.json` | 6 (`dev_*`) | dev | `0..9` (10) | 1,500 FE | 426 | 0 | 100.0% | `048d163` |
| Pilot v2 (fair heuristic init + bounded NRSR) | `configs/protocol_step0_pilot_v2.json` | 6 (`dev_*`) | dev | `0..9` (10) | 1,500 FE | 426 | 0 | 100.0% | `3638f7b` |
| **Confirmation v2** | `configs/protocol_confirm.json` | **6 (`test_*`)** | **held-out test** | **`100..129` (30)** | **1,500 FE** | **1,266** | **0** | **100.0%** | `3638f7b` |

- **Hardware / Environment:** Windows 11, Intel64 (12 logical CPUs), Python `3.13.14`, NumPy `2.2.6`, SciPy `1.17.1`.
- **Fairness Controls:** Identical `Random-Key` bounds $[0, 1]^N$, identical `GreedyDecoder`, identical independent `validate_schedule` (Visibility, Uniqueness, Non-overlap, Transition time), identical FE budget tracker (`max_fe = 1500`), equal 4-config dev-only tuning effort (`results/pilot/tuning_best_grid.csv`), and identical 4 shared heuristic seeds (`priority`, `density`, `earliest`, `scarcity`) across every stochastic algorithm in v2.

---

## 2. Confirmation Results (`CONFIRM_v2`, N = 30 Seeds, Held-Out `test_*`)

### 2.1 Median Total Profit (Higher is Better) & Runtime

| Instance | Scale | Sats / Tasks | Greedy | GA | NRBO | SFO | SFO–NRBO (AB-F) | SFO–RandCtrl (AB-R) | no-NRSR | no-TAO |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_small_01` | small | 3 / 60 | 212.0 | **244.0** | 239.0 | 236.0 | 235.5 | 236.0 | 235.5 | 236.5 |
| `test_small_02` | small | 4 / 90 | 447.0 | **486.5** | 481.0 | 480.0 | 482.0 | 483.0 | 480.5 | 483.5 |
| `test_medium_01` | medium | 5 / 160 | 494.0 | **538.0** | 531.0 | 525.0 | 527.0 | 528.5 | 527.5 | 528.5 |
| `test_medium_02` | medium | 7 / 250 | 715.0 | **759.5** | 745.0 | 740.0 | 738.0 | 740.0 | 739.0 | 738.5 |
| `test_large_01` | large | 8 / 400 | 919.0 | **1017.0** | 995.0 | 986.0 | 990.5 | 988.5 | 991.0 | 989.0 |
| `test_large_02` | large | 10 / 500 | 1346.0 | **1424.0** | 1398.0 | 1386.0 | 1391.5 | 1385.0 | 1392.0 | 1385.0 |

### 2.2 Multi-Instance Friedman Ranking (No Seed Pseudo-Replication)

- **Friedman test** across 7 stochastic algorithms on 6 instance medians: $\chi^2 = 21.5529$, **$p = 0.00146$**.
- Average ranks (`1` = best):
  1. `ga`: **1.00**
  2. `nrbo`: **2.50**
  3. `sfo_nrbo_notao`: `4.33`
  4. `sfo_rand_ctrl` (`AB-R`): `4.50`
  5. `sfo_nrbo_nonrsr`: `4.75`
  6. `sfo_nrbo` (`AB-F`): `5.25`
  7. `sfo`: `5.67`

### 2.3 Pairwise Wilcoxon Signed-Rank + Holm Correction (`sfo_nrbo` vs Comparator, Instance Medians)

| Comparator | W / T / L | Median Gain (%) | Median Abs Diff | Median RT Ratio | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Vargha-Delaney $A_{12}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `greedy` | 6 / 0 / 0 | **+7.23%** | +34.0 | 1630.7× | 0.03125 | 0.21875 | 0.583 |
| `sfo` | 4 / 0 / 2 | +0.39% | +2.0 | 0.955× | 0.25000 | 1.00000 | 0.528 |
| `nrbo` | 1 / 0 / 5 | −0.61% | −4.25 | 0.852× | 0.06250 | 0.31250 | 0.444 |
| `ga` | 0 / 0 / 6 | **−2.44%** | −16.25 | 0.950× | 0.03125 | 0.21875 | 0.417 |
| `sfo_rand_ctrl` (`AB-R`) | 2 / 0 / 4 | −0.21% | −0.75 | 1.044× | 1.00000 | 1.00000 | 0.472 |
| `sfo_nrbo_notao` | 2 / 0 / 4 | −0.18% | −0.75 | 1.014× | 1.00000 | 1.00000 | 0.472 |
| `sfo_nrbo_nonrsr` | 1 / 1 / 4 | −0.04% | −0.50 | 1.032× | 0.56250 | 1.00000 | 0.458 |

---

## 3. Evolution From Pilot v1 → Pilot v2 → Confirmation v2

| Finding | Pilot v1 (uniform init, raw NRSR) | Pilot v2 (shared heuristic init, bounded NRSR) | Confirm v2 (30 seeds, held-out `test_*`) |
|---|---|---|---|
| `SFO-NRBO` vs `SFO` | **6 / 6 wins** (+0.92%, `p_raw=0.031`) | 5 / 0 / 1 (+0.55%) | 4 / 0 / 2 (+0.39%) |
| `SFO-NRBO` vs `NRBO` | **6 / 6 wins** (+0.36%, `p_raw=0.031`) | 0 / 2 / 4 (−0.14%) | 1 / 0 / 5 (−0.61%) |
| `SFO-NRBO` vs `Greedy` | 4 / 0 / 2 (+3.36%) | **6 / 6 wins** (+5.10%) | **6 / 6 wins** (+7.23%) |
| `SFO-NRBO` vs `AB-R` | 3 / 0 / 3 (−0.15%) | 2 / 0 / 4 (−0.41%) | 2 / 0 / 4 (−0.21%) |
| `SFO-NRBO` vs `GA` | 0 / 1 / 5 (−1.91%) | 0 / 0 / 6 (−1.36%) | 0 / 0 / 6 (−2.44%) |
| `NRSR` total gain (`sfo_nrbo`) | 1,800 (1.65% improve rate) | 4,421 (2.5× higher) | 14,610 (5.84% improve rate) |
| `TAO` total gain (`sfo_nrbo`) | 34,578 (18.32% improve rate) | 33,840 | 119,713 (22.44% improve rate) |

### Mechanistic Interpretation

1. **Why Pilot v1 showed `SFO-NRBO > SFO, NRBO` but v2 favored standalone `NRBO`:** Raw unbounded `SearchRule` (`randn() / (2*(yp+yq-2*x))`) frequently clips Random-Key vectors to `{0, 1}`. In v1, SFO mitigated that damage slightly; once `step_clip=0.15` + convex blending fixed NRSR in v2, standalone `NRBO` improved dramatically and **beat `SFO` across every scenario**, so handing ~60% of the FE budget to `SFO` diluted `NRBO`!
2. **Why `GA` dominated rank `1.00` on all 6 held-out instances:** Continuous Random-Key scheduling has strong *building-block* structure (relative orderings of high-priority conflicting targets). `GA`'s `BLX-alpha` crossover recombines high-value task sub-orderings directly, whereas SFO's sardine update `r*(elite - old + AP)` injects global random rescaling and NRBO operates without crossover.
3. **Why `TAO` carried ~8× more accepted gain than `NRSR`:** Inside `sfo_nrbo`, `nrbo_tao` delivered `119,713` total accepted gain (`22.44%` improve rate, `387` global-best hits) versus `14,610` for `nrbo_nrsr` (`5.84%` improve rate, `203` global-best hits), while `sfo_sailfish` drove `596` global-best hits (`0.0389` global gain/eval) and `sfo_sardine` produced high local churn (`50.9%` improve rate) but only `38` global-best hits (`0.00116` global gain/eval).

---

## 4. Official Decision Gates (`STEP 0` §9)

| Gate | Status | Evidence |
|---|---|---|
| **G0** — Sources & Logic | **PASS** | Verified SFO Eqs. (6)–(13) (Shadravan 2019), NRBO `NRBO.m`/`SearchRule.m` (Sowmya 2024), EOS-Bench metrics. |
| **G1** — Correctness | **PASS** | `12/12` pytest checks passed; `1,266/1,266` confirmation runs finished with `0` errors and `100.0%` feasibility (`CV = 0`). |
| **G2** — Fairness | **PASS** | Equal `1,500 FE` budget across all stochastic algorithms, shared heuristic seeds, disjoint test split & seeds, equal tuning effort. |
| **G3** — Quality (`>= 5%` over best single on `>= 60%` test) | **FAIL** | Median `Gain_AB = -0.609%` (`16.7%` positive, `0% >= 5%`). Beats `Greedy` `+7.23%` (6/6), trails `NRBO` (`-0.61%`) and `GA` (`-2.44%`). |
| **G4** — Contribution | **PARTIAL** | Both `NRSR` (`+14,610`) and `TAO` (`+119,713`) produce positive accepted gain, but `AB-F` did not outperform `AB-R` (`-0.21%`, `p = 1.0`). |
| **G5** — Efficiency (`<= 1.5×`) | **PASS** | Median runtime ratio vs best single component is `0.955×`. |
| **G6** — Robustness | **PASS** | `0%` runs failed or dropped `> 10%` below best single component. |
| **G7** — Defensibility | **PASS** | Full raw CSV/JSONL logs, ablations, `AB-R` control, Holm-corrected Wilcoxon + Friedman tests, and 5 figures archived in `results/`. |

---

## 5. One-Page Defense Summary (Committee Ready — Template 3)

> *"We did not select `SFO–NRBO` based on publication year or a single best run. Both algorithms were verified against their primary sources (`Shadravan et al., 2019`; `Sowmya et al., 2024` reference code), paired under an identical Random-Key encoding, gap-insertion Greedy Decoder, independent 4-constraint validator (`CV = 0` across all 2,118 runs), and locked `1,500 FE` budget across 6 `dev` and 6 sealed held-out `test` EOS scenarios (`3–10` satellites, `50–500` tasks).*
>
> *Under pure random initialization (`STEP0_PILOT_v1`), `SFO–NRBO` outperformed both standalone `SFO` (6/6, `p_raw = 0.031`) and `NRBO` (6/6, `p_raw = 0.031`). However, after adding fair shared heuristic seeding and bounded convex-blended `NRSR` (`STEP0_PILOT_v2` → `CONFIRM_v2`, 30 seeds on held-out `test_*`), `SFO–NRBO` strongly outperformed `Greedy` (6/6, `+7.23%` median profit) and remained slightly ahead of `SFO` (4/6, `+0.39%`), **but trailed standalone `NRBO` (`-0.61%`, 1/5), matched random elite control `AB-R` (`-0.21%`, `p = 1.0`), and `GA` (`-2.44%`, 0/6; Friedman `p = 0.00146`).***
>
> *In accordance with STEP 0 scientific integrity rules, our decision is **`ADJUST`**: we do not claim unverified synergy for the current sequential `SFO–NRBO` schedule. Instead, operator telemetry explains exactly why (`TAO` drives 8× more gain than `NRSR`, `sfo_sardine` contributes few global-best hits, and Random-Key scheduling strongly rewards crossover). Our concrete next step is to redesign the hybridization around (1) discrete/permutation-preserving operators or **`GA–NRBO` / `NRBO + BLX crossover`**, (2) re-allocating budget away from low-yield `sfo_sardine` updates toward `NRBO-TAO`, and (3) extending to native EOS-Bench archives with per-orbit storage, energy, and cloud masks."*

---

## 6. Generated Figures (`results/confirm/figures/`)

- `fig1_convergence_fe.png` — Median convergence ± IQR by Function Evaluations (Small/Medium/Large).
- `fig2_convergence_time.png` — Median convergence ± IQR by Wall-Clock Time (s).
- `fig3_distributions_box.png` — Profit distributions across all 30 seeds per held-out instance.
- `fig4_operator_attribution.png` — Accepted gain/eval and global-best hits by operator.
- `fig5_scale_and_pareto.png` — Scalability vs Greedy and Quality–Runtime trade-off.
