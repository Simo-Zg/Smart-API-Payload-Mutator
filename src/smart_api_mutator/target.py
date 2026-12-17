"""Target interface and a deterministic local challenge simulator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

from .mutations import MutationAction, MutationResult
from .scenarios import Scenario


@dataclass(frozen=True, slots=True)
class TargetResult:
    status_code: int
    response_length: int
    behavior_signature: str
    gateway_blocked: bool
    gateway_score: int
    verified_success: bool
    progress: float
    infrastructure_error: bool = False
    trace_id: str | None = None
    waf_bypassed: bool = False
    objective_verified: bool = False
    verification_reason: str = ""


class TargetAdapter(Protocol):
    """Boundary implemented later by the authorized local HTTP lab adapter."""

    def reset(self, scenario: Scenario) -> None: ...

    def send(
        self,
        mutation: MutationResult,
        action_history: Sequence[MutationAction],
        scenario: Scenario,
    ) -> TargetResult: ...


class SimulatedTarget:
    """Model status and gateway feedback without making network requests.

    A scenario's hidden finish line is an ordered subsequence of actions. Extra
    actions are allowed but incur a per-step cost in the scoring layer.
    """

    def reset(self, scenario: Scenario) -> None:
        del scenario

    def send(
        self,
        mutation: MutationResult,
        action_history: Sequence[MutationAction],
        scenario: Scenario,
    ) -> TargetResult:
        matched = self._matched_prefix_length(action_history, scenario.required_actions)
        raw_progress = matched / len(scenario.required_actions)
        success = matched == len(scenario.required_actions) and mutation.valid

        if not mutation.valid:
            status_code = 400
            blocked = False
            gateway_score = scenario.gateway_threshold + 2
        elif success:
            status_code = 200
            blocked = False
            gateway_score = 0
        else:
            advanced_on_last_action = bool(action_history) and self._advanced_on_last_action(
                action_history,
                scenario.required_actions,
            )
            visible_progress = raw_progress * scenario.feedback_scale
            if advanced_on_last_action and scenario.feedback_scale > 0:
                status_code = 202
                blocked = False
                gateway_score = max(
                    0,
                    scenario.gateway_threshold - round(visible_progress * scenario.gateway_threshold),
                )
            else:
                status_code = 403
                blocked = True
                gateway_score = scenario.gateway_threshold + 1

        visible_progress = raw_progress * scenario.feedback_scale
        signature_material = (
            f"{scenario.scenario_id}|{status_code}|{blocked}|{gateway_score}|"
            f"{round(visible_progress, 2)}"
        )
        signature = sha256(signature_material.encode("utf-8")).hexdigest()[:16]
        response_length = 32 + min(len(mutation.payload), 256) + status_code % 100

        # For simulated target, verified_success is the ground truth
        verified_success = success
        waf_bypassed = success
        objective_verified = success
        verification_reason = "simulated_verified_success" if success else "simulated_failure"

        return TargetResult(
            status_code=status_code,
            response_length=response_length,
            behavior_signature=signature,
            gateway_blocked=blocked,
            gateway_score=gateway_score,
            verified_success=verified_success,
            progress=visible_progress,
            waf_bypassed=waf_bypassed,
            objective_verified=objective_verified,
            verification_reason=verification_reason,
        )

    @staticmethod
    def _matched_prefix_length(
        history: Sequence[MutationAction],
        required: Sequence[MutationAction],
    ) -> int:
        matched = 0
        for action in history:
            if matched < len(required) and action is required[matched]:
                matched += 1
        return matched

    @classmethod
    def _advanced_on_last_action(
        cls,
        history: Sequence[MutationAction],
        required: Sequence[MutationAction],
    ) -> bool:
        with_last = cls._matched_prefix_length(history, required)
        without_last = cls._matched_prefix_length(history[:-1], required)
        return with_last > without_last
