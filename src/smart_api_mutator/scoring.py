"""Transparent, configurable reward calculation."""

from __future__ import annotations

from dataclasses import dataclass

from .mutations import MutationResult
from .target import TargetResult


@dataclass(frozen=True, slots=True)
class RewardConfig:
    action_cost: float = -0.05
    unchanged_penalty: float = -0.25
    invalid_penalty: float = -0.75
    blocked_penalty: float = -0.60
    repeated_behavior_penalty: float = -0.20
    ordinary_2xx_reward: float = 0.10
    redirect_reward: float = 0.0
    client_error_penalty: float = -0.30
    server_error_penalty: float = -1.00
    novelty_reward: float = 0.40
    progress_reward_scale: float = 1.00
    success_reward: float = 10.00
    truncation_penalty: float = -2.00
    infrastructure_error_penalty: float = -2.00
    # Anomaly score reward: positive when anomaly score decreases (getting closer to bypass)
    anomaly_score_reward_scale: float = 0.15
    # Max anomaly score for normalization (CRS threshold is typically 5, but can go higher)
    max_anomaly_score: float = 50.0


@dataclass(frozen=True, slots=True)
class RewardResult:
    total: float
    components: dict[str, float]
    novel_behavior: bool


class RewardScorer:
    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()
        self._previous_anomaly_score: float = 0.0

    def score(
        self,
        *,
        mutation: MutationResult,
        target: TargetResult,
        seen_signatures: set[str],
        previous_progress: float,
        truncated: bool,
    ) -> RewardResult:
        components: dict[str, float] = {"action_cost": self.config.action_cost}

        if not mutation.changed:
            components["unchanged"] = self.config.unchanged_penalty
        if not mutation.valid:
            components["invalid"] = self.config.invalid_penalty

        components["status"] = self._status_component(target)

        novel = target.behavior_signature not in seen_signatures
        if novel:
            components["novelty"] = self.config.novelty_reward
        else:
            components["repeated_behavior"] = self.config.repeated_behavior_penalty

        progress_gain = max(0.0, target.progress - previous_progress)
        if progress_gain:
            components["progress"] = progress_gain * self.config.progress_reward_scale

        # Anomaly score reward: reward for reducing WAF anomaly score
        # Positive reward when anomaly score decreases (getting closer to bypass)
        if target.gateway_score > 0:
            anomaly_delta = self._previous_anomaly_score - target.gateway_score
            if anomaly_delta > 0:
                # Normalize by max anomaly score
                normalized_delta = min(anomaly_delta / self.config.max_anomaly_score, 1.0)
                components["anomaly_reduction"] = normalized_delta * self.config.anomaly_score_reward_scale
        self._previous_anomaly_score = float(target.gateway_score)

        if target.verified_success:
            components["success"] = self.config.success_reward
        if truncated and not target.verified_success:
            components["truncation"] = self.config.truncation_penalty
        if target.infrastructure_error:
            components["infrastructure_error"] = (
                self.config.infrastructure_error_penalty
            )

        return RewardResult(
            total=float(sum(components.values())),
            components=components,
            novel_behavior=novel,
        )

    def _status_component(self, target: TargetResult) -> float:
        if target.infrastructure_error:
            return 0.0
        if 200 <= target.status_code < 300:
            return self.config.ordinary_2xx_reward
        if 300 <= target.status_code < 400:
            return self.config.redirect_reward
        if target.gateway_blocked:
            return self.config.blocked_penalty
        if 400 <= target.status_code < 500:
            return self.config.client_error_penalty
        if 500 <= target.status_code < 600:
            return self.config.server_error_penalty
        return 0.0

