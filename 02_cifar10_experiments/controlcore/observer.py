from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, replace

import numpy as np


def causal_midrank(history: list[float], value: float) -> float:
    """Causal percentile with tied values assigned their mid-rank."""
    if not np.isfinite(value):
        return float("nan")
    if history:
        left = bisect_left(history, float(value))
        right = bisect_right(history, float(value))
        rank = 0.5 * (left + right) / len(history)
    else:
        rank = float("nan")
    insort(history, float(value))
    return float(rank)


def rolling_causal_midrank(history: list[float], value: float, window: int) -> float:
    """Rank ``value`` against a finite causal window without mutating history."""
    if not np.isfinite(value):
        return float("nan")
    width = max(1, int(window))
    recent = sorted(float(item) for item in history[-width:] if np.isfinite(item))
    if not recent:
        return float("nan")
    left = bisect_left(recent, float(value))
    right = bisect_right(recent, float(value))
    return float(0.5 * (left + right) / len(recent))


@dataclass(frozen=True)
class RoundOrderParameters:
    round: int
    transverse_rms: float
    drift_ratio: float
    si: float
    alignment: float
    aligned_sync: float
    pseudo_sync: float
    tfle_proxy: float
    directed_step: float
    signed_directed_step: float
    path_efficiency: float


@dataclass(frozen=True)
class ObserverOutput:
    readiness_score: float = float("nan")
    readiness_transverse_rank: float = float("nan")
    readiness_pseudo_rank: float = float("nan")
    readiness_transport_deficit_rank: float = float("nan")
    readiness_trigger: bool = False
    readiness_age: int = -1
    packet_score: float = float("nan")
    packet_rank: float = float("nan")
    partial_recoherence: float = float("nan")
    drift_collapse: float = float("nan")
    critical_stability: float = float("nan")
    directed_transport: float = float("nan")
    packet_trigger: bool = False
    packet_candidate: bool = False
    packet_hits_in_window: int = 0
    structural_score: float = float("nan")
    structural_rank: float = float("nan")
    signed_transport_mean: float = float("nan")
    signed_transport_balance: float = float("nan")
    productive_candidate: bool = False
    pseudo_candidate: bool = False
    productive_trigger: bool = False
    pseudo_trigger: bool = False
    event_type: str = "none"


class SelfCalibratedObserver:
    def __init__(
        self,
        *,
        monitoring_start_round: int,
        fast_window: int,
        packet_min_age: int,
        packet_cadence: int,
        packet_rank: float,
        packet_component_floor: float,
        packet_persistence: int,
        packet_hit_window: int,
    ) -> None:
        self.monitoring_start_round = int(monitoring_start_round)
        self.fast_window = int(fast_window)
        self.packet_min_age = int(packet_min_age)
        self.packet_cadence = int(packet_cadence)
        self.packet_rank = float(packet_rank)
        self.packet_component_floor = float(packet_component_floor)
        self.packet_persistence = int(packet_persistence)
        self.packet_hit_window = int(packet_hit_window)
        self.reset()

    def reset(self) -> None:
        self.ready = False
        self.readiness_round: int | None = self.monitoring_start_round
        self.packet_triggered = False
        self.productive_triggered = False
        self.pseudo_triggered = False
        self.productive_trigger_round = -1
        self.pseudo_trigger_round = -1
        self._tsi: list[float] = []
        self._drift: list[float] = []
        self._tfle: list[float] = []
        self._signed: list[float] = []
        self._histories = {"partial": [], "collapse": [], "critical": [], "structural": []}
        self._productive_hits: list[bool] = []
        self._pseudo_hits: list[bool] = []
        self.last = ObserverOutput()

    def observe(self, metrics: RoundOrderParameters) -> ObserverOutput:
        if metrics.round < self.monitoring_start_round:
            return self.last
        monitoring_trigger = not self.ready
        self.ready = True
        age = int(metrics.round) - self.monitoring_start_round
        self._tsi.append(float(metrics.aligned_sync))
        self._drift.append(float(metrics.drift_ratio))
        self._tfle.append(float(metrics.tfle_proxy))
        self._signed.append(float(metrics.signed_directed_step))

        window = self.fast_window
        partial_raw = float(np.mean(self._tsi[-window:])) if len(self._tsi) >= window else float("nan")
        recent_drift = float(np.mean(self._drift[-window:])) if len(self._drift) >= window else float("nan")
        prior_drift = (
            float(np.mean(self._drift[-2 * window : -window]))
            if len(self._drift) >= 2 * window
            else float("nan")
        )
        collapse_raw = prior_drift - recent_drift if np.isfinite(prior_drift) else float("nan")
        tfle_mean = float(np.mean(self._tfle[-window:])) if len(self._tfle) >= window else float("nan")
        critical_raw = -abs(tfle_mean) if np.isfinite(tfle_mean) else float("nan")
        signed_window = np.asarray(self._signed[-window:], dtype=float)
        signed_mean = float(np.mean(signed_window)) if len(signed_window) >= window else float("nan")
        signed_balance = (
            float(np.sum(signed_window) / (np.sum(np.abs(signed_window)) + 1e-12))
            if len(signed_window) >= window
            else float("nan")
        )

        partial = causal_midrank(self._histories["partial"], partial_raw)
        collapse = causal_midrank(self._histories["collapse"], collapse_raw)
        critical = causal_midrank(self._histories["critical"], critical_raw)
        components = np.asarray([partial, collapse, critical], dtype=float)
        structural_score = float(np.mean(components)) if np.isfinite(components).all() else float("nan")
        structural_rank = causal_midrank(self._histories["structural"], structural_score)
        eligible = bool(
            age >= self.packet_min_age
            and age % max(1, self.packet_cadence) == 0
            and np.isfinite(structural_rank)
            and np.isfinite(signed_balance)
        )
        component_ok = bool(np.sum(components >= self.packet_component_floor) >= 2) if np.isfinite(components).all() else False
        structural_candidate = bool(eligible and structural_rank >= self.packet_rank and component_ok)
        productive_candidate = bool(structural_candidate and signed_balance > 0.0)
        pseudo_candidate = bool(structural_candidate and signed_balance <= 0.0)
        productive_trigger = False
        pseudo_trigger = False
        if eligible:
            self._productive_hits.append(productive_candidate)
            self._pseudo_hits.append(pseudo_candidate)
            self._productive_hits = self._productive_hits[-max(1, self.packet_hit_window) :]
            self._pseudo_hits = self._pseudo_hits[-max(1, self.packet_hit_window) :]
            if not self.productive_triggered and sum(self._productive_hits) >= max(1, self.packet_persistence):
                self.productive_triggered = True
                self.productive_trigger_round = int(metrics.round)
                productive_trigger = True
            if not self.pseudo_triggered and sum(self._pseudo_hits) >= max(1, self.packet_persistence):
                self.pseudo_triggered = True
                self.pseudo_trigger_round = int(metrics.round)
                pseudo_trigger = True
        event_type = "productive" if productive_trigger else "pseudo" if pseudo_trigger else "none"
        any_trigger = bool(productive_trigger or pseudo_trigger)
        self.packet_triggered = bool(self.productive_triggered or self.pseudo_triggered)
        active_hits = sum(self._productive_hits) if signed_balance > 0 else sum(self._pseudo_hits)

        self.last = ObserverOutput(
            readiness_trigger=monitoring_trigger,
            readiness_age=age,
            packet_score=structural_score,
            packet_rank=structural_rank,
            partial_recoherence=partial,
            drift_collapse=collapse,
            critical_stability=critical,
            directed_transport=signed_balance,
            packet_trigger=any_trigger,
            packet_candidate=structural_candidate,
            packet_hits_in_window=int(active_hits),
            structural_score=structural_score,
            structural_rank=structural_rank,
            signed_transport_mean=signed_mean,
            signed_transport_balance=signed_balance,
            productive_candidate=productive_candidate,
            pseudo_candidate=pseudo_candidate,
            productive_trigger=productive_trigger,
            pseudo_trigger=pseudo_trigger,
            event_type=event_type,
        )
        return self.last


class EpochInterventionPolicy:
    """Schedule one common-history pseudo-transition intervention."""

    METHODS = {
        "pseudo_sham",
        "current_cross_fixed",
        "current_task_only_fixed",
        "current_task_fixed",
        "current_task_safe",
        "current_cross_task_fixed",
        "current_cross_task_safe",
        "current_safe_no_cross",
        "current_cross_binary_safe",
        "current_cross_soft_safe",
        "current_cross_lagged_soft_safe",
    }

    def __init__(
        self,
        *,
        method: str,
        seed: int,
        scenario: str,
        base_epochs: int,
        reduced_epochs: int,
        intervention_rounds: int,
        random_age_choices: list[int],
        observer: SelfCalibratedObserver,
        latest_trigger_round: int,
        forced_trigger_round: int | None = None,
    ) -> None:
        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.base_epochs = int(base_epochs)
        self.intervention_rounds = int(intervention_rounds)
        self.observer = observer
        self.random_age = -1
        self.latest_trigger_round = int(latest_trigger_round)
        self.forced_trigger_round = (
            None if forced_trigger_round is None else int(forced_trigger_round)
        )
        self.action_start_round: int | None = None
        self.action_end_round: int | None = None
        self.action_reason = "none"
        self.late_pseudo_trigger_round = -1
        self.gate_accepted = False
        self.gate_reason = "not_evaluated"
        self.cross_gate_accepted = False
        self.task_gate_accepted = False
        self.safe_gate_accepted = False
        self.trigger_cross_signal = float("nan")
        self.trigger_cross_snr = float("nan")
        self.trigger_task_alignment = float("nan")

    @property
    def uses_transport_compensation(self) -> bool:
        return False

    @property
    def restoration_dose(self) -> float:
        return 0.0 if self.method == "pseudo_sham" else 1.0

    @property
    def uses_gated_restoration(self) -> bool:
        return self.method != "pseudo_sham"

    @property
    def restoration_enabled(self) -> bool:
        return bool(self.gate_accepted and self.method != "pseudo_sham")

    def set_gate(
        self,
        *,
        accepted: bool,
        reason: str,
        cross_accepted: bool,
        task_accepted: bool,
        cross_signal: float,
        cross_snr: float,
        task_alignment: float,
    ) -> None:
        self.gate_accepted = bool(accepted)
        self.gate_reason = str(reason)
        self.cross_gate_accepted = bool(cross_accepted)
        self.task_gate_accepted = bool(task_accepted)
        self.trigger_cross_signal = float(cross_signal)
        self.trigger_cross_snr = float(cross_snr)
        self.trigger_task_alignment = float(task_alignment)

    def record_safe_acceptance(self, accepted: bool) -> None:
        self.safe_gate_accepted = bool(self.safe_gate_accepted or accepted)

    def epochs_for_round(self, round_index: int) -> tuple[int, bool]:
        active = bool(
            self.action_start_round is not None
            and self.action_end_round is not None
            and self.action_start_round <= round_index <= self.action_end_round
        )
        return self.base_epochs, active

    def observe(self, metrics: RoundOrderParameters) -> ObserverOutput:
        output = self.observer.observe(metrics)
        forced = bool(
            self.forced_trigger_round is not None
            and int(metrics.round) == self.forced_trigger_round
            and self.action_start_round is None
        )
        if forced:
            self.observer.pseudo_triggered = True
            self.observer.pseudo_trigger_round = int(metrics.round)
            self.observer.packet_triggered = True
            output = replace(
                output,
                packet_trigger=True,
                pseudo_trigger=True,
                event_type="pseudo",
            )
        if output.pseudo_trigger and self.action_start_round is None:
            if int(metrics.round) <= self.latest_trigger_round:
                self.action_start_round = int(metrics.round) + 1
                self.action_end_round = self.action_start_round + max(1, self.intervention_rounds) - 1
                self.action_reason = "pseudo_transition"
            else:
                self.late_pseudo_trigger_round = int(metrics.round)
        return output
