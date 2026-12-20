# Hybrid SFO–NRBO for Earth Observation Satellite Mission Scheduling

**English** | [Tiếng Việt](README.vi.md)

Research and optimization specification for **Imaging Mission Scheduling in Earth Observation Satellite (EOS) Constellations** using a hybrid metaheuristic algorithm combining **Sailfish Optimizer (SFO)** and **Newton-Raphson-Based Optimizer (NRBO)**.

> [!NOTE]
> **Repository Status:** Currently in the **problem formulation and algorithm design** phase. Source code, benchmark instances, and experimental scripts have not been added yet.

---

## Problem Overview

In an Earth Observation Satellite constellation, imaging requests arrive with specific target locations, priorities, and feasible observation time windows. Because total demand frequently exceeds constellation capacity, the scheduler must determine:

1. **Task selection:** Which imaging requests to accept or defer.
2. **Satellite assignment:** Which satellite executes each selected task.
3. **Timing & feasibility:** Exact start/end observation times that satisfy visibility windows, non-overlap/transition constraints, and onboard operational limits.

The goal is to maximize total mission value (priority-weighted reward) while producing a fully feasible schedule. This project focuses strictly on combinatorial scheduling — satellite image processing and real-time flight control are outside scope.

---

## Proposed Methodology: Hybrid SFO–NRBO

- **Sailfish Optimizer (SFO):** Population-based metaheuristic inspired by cooperative hunting dynamics between sailfish and sardines, using an adaptive *Attack Power* parameter to balance global exploration and local exploitation while avoiding premature convergence.
- **Newton-Raphson-Based Optimizer (NRBO):** Search operator aimed at accelerating exploitation and solution refinement around promising regions of the search space.
- **Hybrid Design Principles (SFO–NRBO):**
  - Combine complementary global exploration and local refinement mechanisms.
  - Evaluate fairly against baseline and single-metaheuristic comparators under identical evaluation budgets and multi-seed statistical testing.
  - Separate algorithm design decisions from domain-specific feasibility repair and constraint handling.

---

## Planned Roadmap

- [ ] Formalize the mathematical optimization model (decision variables, objective function, hard/soft constraints).
- [ ] Build synthetic and benchmark EOS constellation scheduling scenarios (targets, priorities, visibility windows, slew/transition times).
- [ ] Implement feasible schedule encoding/decoding, constraint repair, and objective evaluator.
- [ ] Implement baseline schedulers alongside standalone `SFO`, standalone `NRBO`, and hybrid `SFO–NRBO`.
- [ ] Run fair multi-seed benchmarks with statistical significance tests and convergence analyses.

---

## Tech Stack (Planned)

- **Language:** Python >= 3.10
- **Core Libraries:** `numpy`, `scipy`, `pandas`, `matplotlib`

---

## References

- Shadravan, S., Naji, H. R., & Bardsiri, V. K. (2019). *The Sailfish Optimizer: A novel nature-inspired metaheuristic algorithm for solving constrained engineering optimization problems*. Engineering Applications of Artificial Intelligence, 80, 20–34.
