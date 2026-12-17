"""Gymnasium environment joining mutations, target feedback, and scoring."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .curriculum import get_action_mask
from .mutations import MutationAction, MutationEngine
from .scenarios import Difficulty, Scenario, ScenarioSampler, default_scenarios
from .scoring import RewardScorer
from .target import SimulatedTarget, TargetAdapter, TargetResult

Observation = np.ndarray


class APIFuzzerEnv(gym.Env[Observation, int]):
    """A reproducible discrete-action environment for mutation sequencing."""

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(
        self,
        *,
        scenarios: Sequence[Scenario] | None = None,
        sampler: ScenarioSampler | None = None,
        target: TargetAdapter | None = None,
        mutation_engine: MutationEngine | None = None,
        scorer: RewardScorer | None = None,
        difficulty: Difficulty | str | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "ansi"):
            raise ValueError("Only render_mode=None or 'ansi' is supported")

        self.render_mode = render_mode
        if sampler is not None and scenarios is not None:
            raise ValueError("Pass either scenarios or sampler, not both")
        self.sampler = sampler or ScenarioSampler(scenarios or default_scenarios())
        self.target = target or SimulatedTarget()
        self.mutation_engine = mutation_engine or MutationEngine()
        self.scorer = scorer or RewardScorer()
        self.fixed_difficulty = Difficulty(difficulty) if difficulty else None

        self._family_names = tuple(
            sorted({scenario.challenge_family for scenario in self.sampler.scenarios})
        )
        self._family_index = {
            family: index for index, family in enumerate(self._family_names)
        }

        self.action_space = spaces.Discrete(self.mutation_engine.action_count)
        # Runtime feedback (12), difficulty context (3), and challenge-family
        # context. The family represents observable endpoint/schema context,
        # not the hidden finish-line action sequence.
        self._base_feature_count = 15 + len(self._family_names)
        self._observation_size = self._base_feature_count + self.action_space.n
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self._observation_size,),
            dtype=np.float32,
        )

        self.current_scenario: Scenario | None = None
        self.payload = ""
        self.action_history: list[MutationAction] = []
        self.action_counts = np.zeros(self.action_space.n, dtype=np.float32)
        self.seen_signatures: set[str] = set()
        self.step_count = 0
        self.last_target: TargetResult | None = None
        self.last_changed = False
        self.last_novel = False
        self.previous_progress = 0.0
        self.episode_return = 0.0
        self._episode_done = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        difficulty = options.get("difficulty", self.fixed_difficulty)
        scenario_id = options.get("scenario_id")
        self.current_scenario = self.sampler.sample(
            self.np_random,
            difficulty=difficulty,
            scenario_id=scenario_id,
        )
        seed_index = int(self.np_random.integers(0, len(self.current_scenario.seed_payloads)))
        self.payload = self.current_scenario.seed_payloads[seed_index]
        self.action_history = []
        self.action_counts.fill(0)
        self.seen_signatures = set()
        self.step_count = 0
        self.last_target = None
        self.last_changed = False
        self.last_novel = False
        self.previous_progress = 0.0
        self.episode_return = 0.0
        self._episode_done = False
        self.target.reset(self.current_scenario)
        # Reset scorer state for new episode
        if hasattr(self.scorer, "_previous_anomaly_score"):
            self.scorer._previous_anomaly_score = 0.0
        return self._get_observation(), self._get_info()

    def step(
        self,
        action: int,
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self.current_scenario is None:
            raise RuntimeError("reset() must be called before step()")
        if self._episode_done:
            raise RuntimeError("The episode has ended; call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside the action space")

        mutation = self.mutation_engine.apply(self.payload, action)
        selected_action = mutation.action
        self.payload = mutation.payload
        self.action_history.append(selected_action)
        self.action_counts[int(selected_action)] += 1
        self.step_count += 1

        target_result = self.target.send(
            mutation,
            self.action_history,
            self.current_scenario,
        )
        terminated = target_result.verified_success
        truncated = self.step_count >= self.current_scenario.max_steps and not terminated
        reward_result = self.scorer.score(
            mutation=mutation,
            target=target_result,
            seen_signatures=self.seen_signatures,
            previous_progress=self.previous_progress,
            truncated=truncated,
        )

        self.seen_signatures.add(target_result.behavior_signature)
        self.last_target = target_result
        self.last_changed = mutation.changed
        self.last_novel = reward_result.novel_behavior
        self.previous_progress = target_result.progress
        self.episode_return += reward_result.total
        self._episode_done = terminated or truncated

        info = self._get_info()
        info["reward_terms"] = reward_result.components
        info["action_name"] = selected_action.name
        return (
            self._get_observation(),
            reward_result.total,
            terminated,
            truncated,
            info,
        )

    def _get_observation(self) -> np.ndarray:
            scenario = self.current_scenario
            if scenario is None:
                return np.zeros(self._observation_size, dtype=np.float32)

            status_one_hot = np.zeros(5, dtype=np.float32)
            gateway_score = 0.0
            gateway_blocked = 0.0
            if self.last_target is not None:
                bucket = self._status_bucket(self.last_target.status_code)
                status_one_hot[bucket] = 1.0
                gateway_score = min(self.last_target.gateway_score / 10.0, 1.0)
                gateway_blocked = float(self.last_target.gateway_blocked)

            max_steps = float(scenario.max_steps)
            difficulty_one_hot = np.zeros(len(Difficulty), dtype=np.float32)
            difficulty_one_hot[list(Difficulty).index(scenario.difficulty)] = 1.0
            family_one_hot = np.zeros(len(self._family_names), dtype=np.float32)
            family_one_hot[self._family_index[scenario.challenge_family]] = 1.0
            base = np.asarray(
                [
                    min(len(self.payload) / self.mutation_engine.max_payload_length, 1.0),
                    min(self.step_count / max_steps, 1.0),
                    max(0.0, 1.0 - self.step_count / max_steps),
                    float(self.last_changed),
                    float(self.last_novel),
                    gateway_blocked,
                    gateway_score,
                    *status_one_hot,
                    *difficulty_one_hot,
                    *family_one_hot,
                ],
                dtype=np.float32,
            )
            normalized_action_counts = np.clip(self.action_counts / max_steps, 0.0, 1.0)
            features = np.concatenate((base, normalized_action_counts)).astype(np.float32)

            return features

    def action_masks(self) -> np.ndarray:
        """Return the valid discrete actions for the active challenge family."""
        if self.current_scenario is None:
            return np.ones(self.action_space.n, dtype=bool)
        return np.asarray(
            get_action_mask(
                self.current_scenario.challenge_family,
                self.action_space.n,
            ),
            dtype=bool,
        )

    def _get_info(self) -> dict[str, Any]:
        scenario = self.current_scenario
        return {
            "scenario_id": scenario.scenario_id if scenario else None,
            "challenge_family": scenario.challenge_family if scenario else None,
            "difficulty": scenario.difficulty.value if scenario else None,
            "step_count": self.step_count,
            "episode_return": self.episode_return,
            "status_code": self.last_target.status_code if self.last_target else None,
            "verified_success": bool(
                self.last_target and self.last_target.verified_success
            ),
            "gateway_blocked": bool(
                self.last_target and self.last_target.gateway_blocked
            ),
            "gateway_score": self.last_target.gateway_score if self.last_target else 0,
            "progress": self.last_target.progress if self.last_target else 0.0,
            "payload": self.payload,
            "action_history": [action.name for action in self.action_history],
            "trace_id": self.last_target.trace_id if self.last_target else None,
            "response_signature": (
                self.last_target.behavior_signature if self.last_target else None
            ),
            "waf_bypassed": self.last_target.waf_bypassed if self.last_target else False,
            "objective_verified": self.last_target.objective_verified if self.last_target else False,
            "verification_reason": self.last_target.verification_reason if self.last_target else "",
        }

    @staticmethod
    def _status_bucket(status_code: int) -> int:
        if 200 <= status_code < 300:
            return 0
        if 300 <= status_code < 400:
            return 1
        if 400 <= status_code < 500:
            return 2
        if 500 <= status_code < 600:
            return 3
        return 4

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        scenario_id = self.current_scenario.scenario_id if self.current_scenario else "none"
        status = self.last_target.status_code if self.last_target else "not-sent"
        return (
            f"scenario={scenario_id} step={self.step_count} status={status} "
            f"payload={self.payload!r} return={self.episode_return:.2f}"
        )

    def close(self) -> None:
        close_target = getattr(self.target, "close", None)
        if callable(close_target):
            close_target()

