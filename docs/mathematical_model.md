# Mathematical Model: EOS Constellation Imaging Mission Scheduling

This document formalizes the combinatorial optimization model used across all algorithms (`Greedy`, `GA`, `SFO`, `NRBO`, `SFO-NRBO`, and controls) in this repository.

## 1. Sets and Indices

- $\mathcal{S} = \{1, \dots, M\}$: Set of Earth Observation Satellites (EOS).
- $\mathcal{T} = \{1, \dots, N\}$: Set of imaging requests (tasks/targets).
- $\mathcal{W}_i$: Set of feasible observation visibility windows for task $i \in \mathcal{T}$.
- $\mathcal{W} = \bigcup_{i \in \mathcal{T}} \mathcal{W}_i$: All observation windows; each window $w \in \mathcal{W}$ specifies a unique satellite $s(w) \in \mathcal{S}$, task $i(w) \in \mathcal{T}$, start/end times $[a_w, b_w]$ (seconds relative to scenario horizon start $t_0$), and viewing off-nadir angles $(\phi_w^{\text{roll}}, \phi_w^{\text{pitch}})$ in degrees.

## 2. Parameters

- $p_i > 0$: Priority / profit weight of task $i \in \mathcal{T}$.
- $d_i > 0$: Required imaging duration (seconds) of task $i$.
- $[a_w, b_w]$: Feasible visibility window boundaries on satellite $s(w)$ with $b_w - a_w \ge d_{i(w)}$.
- $v_s > 0$: Attitude slew rate (deg/s) of satellite $s$.
- $\sigma_s \ge 0$: Stabilization/setup time (seconds) of satellite $s$.
- $\tau(w_u, w_v)$: Sequence-dependent transition time (seconds) between consecutive windows $w_u, w_v$ on the same satellite $s$:

$$\tau(w_u, w_v) = \sigma_s + \frac{\Delta \theta(w_u, w_v)}{v_s}$$

where $\Delta \theta(w_u, w_v) = \sqrt{(\phi_{w_v}^{\text{roll}} - \phi_{w_u}^{\text{roll}})^2 + (\phi_{w_v}^{\text{pitch}} - \phi_{w_u}^{\text{pitch}})^2}$ (with a configurable fixed fallback `default_transition_s` when attitude angles are absent in external EOS-Bench imports).

## 3. Decision Variables

For each task $i \in \mathcal{T}$ and window $w \in \mathcal{W}_i$:

- $x_{i,w} \in \{0, 1\}$: Equal to `1` if task $i$ is scheduled inside window $w$, `0` otherwise.
- $t_{i,w}^{\text{start}} \in \mathbb{R}$: Actual imaging start time (seconds from $t_0$) when $x_{i,w} = 1$.
- $t_{i,w}^{\text{end}} = t_{i,w}^{\text{start}} + d_i$: Actual imaging end time.
- $y_{u,v}^s \in \{0, 1\}$: Precedence indicator (`1` if window $u$ immediately precedes window $v$ on satellite $s$).

## 4. Objective Function

Maximize **Total Task Profit** ($TP$), equivalently minimizing $J = -TP$ inside continuous metaheuristics so every optimizer operates on an identical minimization criterion:

$$\max \; TP = \sum_{i \in \mathcal{T}} p_i \sum_{w \in \mathcal{W}_i} x_{i,w} \quad \Longleftrightarrow \quad \min \; J = -TP$$

## 5. Core Hard Constraints

In accordance with the core project scope (strictly verified before adding storage/energy/cloud extensions):

1. **Visibility:** Every scheduled assignment executes completely within a valid window for its task and satellite:
   $$a_w \le t_{i,w}^{\text{start}}, \qquad t_{i,w}^{\text{start}} + d_i \le b_w \qquad \forall w \in \mathcal{W}_i,\; x_{i,w} = 1$$
2. **Uniqueness:** Each imaging task is executed at most once across the entire constellation:
   $$\sum_{w \in \mathcal{W}_i} x_{i,w} \le 1 \qquad \forall i \in \mathcal{T}$$
3. **Non-overlap:** A satellite executes at most one task at any instant. For any two distinct scheduled assignments $u, v$ on the same satellite $s$, ordered so $t_u^{\text{start}} \le t_v^{\text{start}}$:
   $$t_u^{\text{end}} \le t_v^{\text{start}}$$
4. **Transition time:** Between consecutive scheduled assignments $u \prec v$ on the same satellite $s$:
   $$t_v^{\text{start}} - t_u^{\text{end}} \ge \tau(w_u, w_v)$$

## 6. Secondary Evaluation Metrics (EOS-Bench Aligned)

Reported alongside $TP$ (not merged into an arbitrary weighted sum during core optimization):

- **Task Completion Rate (TCR):** $|\text{Scheduled}| / |\mathcal{T}| \in [0, 1]$.
- **Workload Balance Degree (BD):** Aligned with EOS-Bench `balance_utils.py`:
  $$BD = \text{clip}\!\left(1 - \frac{\sum_{s \in \mathcal{S}} |L_s - \bar{L}|}{2 \sum_{i \in \mathcal{T}} d_i},\; 0,\; 1\right)$$
  where $L_s$ is total scheduled imaging duration on satellite $s$ and $\bar{L} = \frac{1}{M}\sum_s L_s$.
- **Timeliness Metric (TM) & Score (TS):** Aligned with EOS-Bench `timeliness_utils.py`:
  $$TM = \frac{\sum_{i \in \mathcal{T}} \tilde{t}_i}{H \cdot |\mathcal{T}|}, \qquad TS = 1 - TM$$
  where $H = t_{\text{end}} - t_0$ and $\tilde{t}_i = \max(0, t_i^{\text{start}})$ if scheduled else $H$.
- **Runtime (s)**, **Function Evaluations (FE)**, **Feasibility Rate**, and **Constraint Violation (CV)** (must equal `0` for all decoded schedules).

## 7. Continuous Encoding & Decoding Interface

All population-based optimizers search over the bounded continuous hypercube $\Omega = [0, 1]^N$ using **Random-Key Encoding**:

1. Sort task indices in **descending** order of key value (`argsort(-keys, kind="mergesort")`, deterministic index tie-break).
2. Pass the resulting permutation to the shared **Greedy Decoder** (`eos_sched.decoder.GreedyDecoder`).
3. For each task in order, scan its feasible windows across all satellites, find the earliest feasible gap start time respecting Visibility, Non-overlap, and Transition time with both predecessor and successor tasks on that satellite, and insert at the window minimizing **earliest finish time** (tie-breaking by lower satellite workload, then smaller `window_id`).
4. If no feasible window exists, skip the task.
5. Evaluate $TP$ on the decoded feasible schedule and increment the shared FE counter by `1`.
