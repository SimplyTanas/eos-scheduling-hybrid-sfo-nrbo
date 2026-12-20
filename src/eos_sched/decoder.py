"""Random-Key Encoding and shared Greedy Decoder for EOS scheduling."""

from __future__ import annotations

from bisect import bisect_left
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .models import Assignment, Scenario, Schedule

_EPS = 1e-9


def _pair_tau(
    r1: float,
    p1: float,
    has1: bool,
    r2: float,
    p2: float,
    has2: bool,
    stab: float,
    inv_slew: float,
    default_tau: float,
) -> float:
    if has1 and has2 and inv_slew > 0.0:
        return stab + math.hypot(r2 - r1, p2 - p1) * inv_slew
    return default_tau


class GreedyDecoder:
    """Fast, strictly feasible gap-insertion Greedy Decoder shared by all optimizers.

    Encoding:
        Continuous vector ``keys`` in [0, 1]^N (one key per task).
        Descending argsort with deterministic index tie-break defines the task order.
    Window selection:
        Among all feasible (satellite, window, earliest_gap_start) placements respecting
        Visibility, Uniqueness, Non-overlap, and attitude-dependent Transition time,
        select the placement with minimum finish time (tie-break: lower satellite load,
        then smaller window_id).
    """

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.n_tasks = scenario.n_tasks
        self.n_sats = scenario.n_satellites
        self.default_tau = float(scenario.default_transition_s)

        self._task_ids: List[str] = [t.id for t in scenario.tasks]
        self._task_prio: List[float] = [float(t.priority) for t in scenario.tasks]
        self._task_dur: List[float] = [float(t.duration_s) for t in scenario.tasks]
        self._sat_ids: List[str] = [s.id for s in scenario.satellites]
        self._sat_stab: List[float] = [float(s.stabilization_time_s) for s in scenario.satellites]
        self._sat_inv_slew: List[float] = [
            (1.0 / float(s.slew_rate_deg_per_s)) if s.slew_rate_deg_per_s > 0.0 else 0.0
            for s in scenario.satellites
        ]

        # Conservative upper bound on transition time per satellite for safe binary-search windowing
        self._sat_max_tau: List[float] = [
            max(
                self.default_tau,
                float(s.stabilization_time_s)
                + (2.0 * math.sqrt(2.0) * float(s.max_off_nadir_deg)) * self._sat_inv_slew[idx],
            )
            for idx, s in enumerate(scenario.satellites)
        ]

        # Pre-index valid windows sorted by (start_s, end_s, window_id)
        # Tuple: (sat_idx, win_id, start_s, end_s, roll, pitch, has_att)
        self._task_wins: List[List[Tuple[int, int, float, float, float, float, bool]]] = []
        for t in scenario.tasks:
            raw_ws = scenario.windows_by_task.get(t.id, [])
            packed: List[Tuple[int, int, float, float, float, float, bool]] = []
            for w in raw_ws:
                if w.end_s - w.start_s + _EPS < t.duration_s:
                    continue
                sidx = scenario.sat_index.get(w.satellite_id)
                if sidx is None:
                    continue
                has_att = (w.off_nadir_roll_deg is not None) and (w.off_nadir_pitch_deg is not None)
                r = float(w.off_nadir_roll_deg) if has_att else 0.0
                p = float(w.off_nadir_pitch_deg) if has_att else 0.0
                packed.append((sidx, w.window_id, float(w.start_s), float(w.end_s), r, p, has_att))
            packed.sort(key=lambda item: (item[2], item[3], item[1]))
            self._task_wins.append(packed)

    def keys_to_order(self, keys: Sequence[float] | np.ndarray) -> List[int]:
        """Convert continuous random-key vector to deterministic task index permutation."""
        arr = np.asarray(keys, dtype=np.float64)
        if arr.shape != (self.n_tasks,):
            raise ValueError(f"Expected random-key vector of length {self.n_tasks}, got {arr.shape}")
        # Descending order: higher key value has higher scheduling priority
        return np.argsort(-arr, kind="mergesort").tolist()

    def _run_order(self, order: Sequence[int], build_schedule: bool) -> Tuple[float, Optional[Schedule]]:
        n_sats = self.n_sats
        sat_starts: List[List[float]] = [[] for _ in range(n_sats)]
        sat_ends: List[List[float]] = [[] for _ in range(n_sats)]
        sat_rolls: List[List[float]] = [[] for _ in range(n_sats)]
        sat_pitches: List[List[float]] = [[] for _ in range(n_sats)]
        sat_has_att: List[List[bool]] = [[] for _ in range(n_sats)]
        sat_load: List[float] = [0.0] * n_sats

        sat_stab = self._sat_stab
        sat_inv_slew = self._sat_inv_slew
        sat_max_tau = self._sat_max_tau
        def_tau = self.default_tau
        task_dur = self._task_dur
        task_prio = self._task_prio
        task_wins = self._task_wins

        assignments: Optional[List[Assignment]] = [] if build_schedule else None
        total_profit = 0.0
        inf = math.inf

        for ti in order:
            wins = task_wins[ti]
            if not wins:
                continue
            dur = task_dur[ti]

            best_finish = inf
            best_load = inf
            best_wid = -1
            best_sat = -1
            best_slot = -1
            best_start = 0.0
            best_roll = 0.0
            best_pitch = 0.0
            best_has_att = False

            for s, wid, ws, we, r, p, has_att in wins:
                # Exact pruning: wins sorted ascending by ws, earliest possible finish >= ws + dur
                if ws + dur > best_finish + _EPS:
                    break
                max_start = we - dur
                starts = sat_starts[s]
                m = len(starts)

                if m == 0:
                    cand_start = ws
                    cand_slot = 0
                else:
                    ends = sat_ends[s]
                    rolls = sat_rolls[s]
                    pitches = sat_pitches[s]
                    hatts = sat_has_att[s]
                    stab = sat_stab[s]
                    inv_slew = sat_inv_slew[s]
                    max_tau = sat_max_tau[s]

                    # Only slots near [ws - max_tau, we + max_tau] can interact with window [ws, we]
                    k_lo = bisect_left(ends, ws - max_tau)
                    cand_slot = -1
                    cand_start = 0.0

                    for k in range(k_lo, m + 1):
                        if k == 0:
                            earliest = ws
                        else:
                            tau_prev = _pair_tau(
                                rolls[k - 1],
                                pitches[k - 1],
                                hatts[k - 1],
                                r,
                                p,
                                has_att,
                                stab,
                                inv_slew,
                                def_tau,
                            )
                            t_after_prev = ends[k - 1] + tau_prev
                            earliest = ws if ws >= t_after_prev else t_after_prev

                        if earliest > max_start + _EPS:
                            # Subsequent k have strictly larger ends[k-1]; stop once past window end
                            if k > 0 and ends[k - 1] > we:
                                break
                            continue

                        if k == m:
                            latest = max_start
                        else:
                            tau_next = _pair_tau(
                                r,
                                p,
                                has_att,
                                rolls[k],
                                pitches[k],
                                hatts[k],
                                stab,
                                inv_slew,
                                def_tau,
                            )
                            t_before_next = starts[k] - tau_next - dur
                            latest = max_start if max_start <= t_before_next else t_before_next

                        if earliest <= latest + _EPS:
                            cand_slot = k
                            cand_start = earliest
                            break

                        # Once the next task starts well past we + max_tau, no gap remains to check
                        if k < m and starts[k] > we + max_tau:
                            break

                    if cand_slot < 0:
                        continue

                cand_finish = cand_start + dur
                cand_load = sat_load[s]
                better = False
                if cand_finish < best_finish - _EPS:
                    better = True
                elif abs(cand_finish - best_finish) <= _EPS:
                    if cand_load < best_load - _EPS:
                        better = True
                    elif abs(cand_load - best_load) <= _EPS and wid < best_wid:
                        better = True

                if better:
                    best_finish = cand_finish
                    best_load = cand_load
                    best_wid = wid
                    best_sat = s
                    best_slot = cand_slot
                    best_start = cand_start
                    best_roll = r
                    best_pitch = p
                    best_has_att = has_att

            if best_sat >= 0:
                sat_starts[best_sat].insert(best_slot, best_start)
                sat_ends[best_sat].insert(best_slot, best_finish)
                sat_rolls[best_sat].insert(best_slot, best_roll)
                sat_pitches[best_sat].insert(best_slot, best_pitch)
                sat_has_att[best_sat].insert(best_slot, best_has_att)
                sat_load[best_sat] += dur
                prio = task_prio[ti]
                total_profit += prio
                if assignments is not None:
                    assignments.append(
                        Assignment(
                            task_id=self._task_ids[ti],
                            satellite_id=self._sat_ids[best_sat],
                            window_id=best_wid,
                            start_s=best_start,
                            end_s=best_finish,
                            priority=prio,
                        )
                    )

        if assignments is not None:
            return total_profit, Schedule(assignments=assignments, scenario_id=self.scenario.scenario_id)
        return total_profit, None

    def decode_order(self, order: Sequence[int]) -> Schedule:
        """Decode an explicit task index permutation into a feasible Schedule."""
        _, sched = self._run_order(order, build_schedule=True)
        assert sched is not None
        return sched

    def decode_keys(self, keys: Sequence[float] | np.ndarray) -> Schedule:
        """Decode a continuous random-key vector into a feasible Schedule."""
        return self.decode_order(self.keys_to_order(keys))

    def evaluate_profit_only(self, keys: Sequence[float] | np.ndarray) -> float:
        """Fast objective evaluation (returns Total Profit TP = -J) without allocating Assignment objects."""
        profit, _ = self._run_order(self.keys_to_order(keys), build_schedule=False)
        return profit

    def evaluate_objective(self, keys: Sequence[float] | np.ndarray) -> float:
        """Minimization objective J = -Total Profit."""
        return -self.evaluate_profit_only(keys)
