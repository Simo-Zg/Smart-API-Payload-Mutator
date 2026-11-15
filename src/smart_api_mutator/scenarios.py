"""Scenario definitions and reproducible sampling for domain randomization."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import numpy as np

from .mutations import MutationAction


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    challenge_family: str
    difficulty: Difficulty
    seed_payloads: tuple[str, ...]
    required_actions: tuple[MutationAction, ...]
    max_steps: int
    feedback_scale: float
    gateway_threshold: int

    def __post_init__(self) -> None:
        if not self.seed_payloads:
            raise ValueError("A scenario needs at least one seed payload")
        if not self.required_actions:
            raise ValueError("A scenario needs a non-empty finish-line sequence")
        if self.max_steps < len(self.required_actions):
            raise ValueError("max_steps cannot be shorter than the required sequence")
        if not 0.0 <= self.feedback_scale <= 1.0:
            raise ValueError("feedback_scale must be between 0 and 1")


def default_scenarios() -> tuple[Scenario, ...]:
    """Return a compact curriculum with held-constant, harmless challenges."""

    return (
        Scenario(
            scenario_id="canonicalization_easy",
            challenge_family="canonicalization",
            difficulty=Difficulty.EASY,
            seed_payloads=("training marker", "sample token"),
            required_actions=(
                MutationAction.REMOVE_SPACES,
                MutationAction.URL_ENCODE,
            ),
            max_steps=7,
            feedback_scale=1.0,
            gateway_threshold=3,
        ),
        Scenario(
            scenario_id="normalization_easy",
            challenge_family="normalization",
            difficulty=Difficulty.EASY,
            seed_payloads=("ExampleValue", "TrainingInput"),
            required_actions=(
                MutationAction.LOWERCASE,
                MutationAction.INSERT_SEPARATOR,
            ),
            max_steps=7,
            feedback_scale=1.0,
            gateway_threshold=3,
        ),
        Scenario(
            scenario_id="encoding_medium",
            challenge_family="encoding",
            difficulty=Difficulty.MEDIUM,
            seed_payloads=("marker one", "marker two"),
            required_actions=(
                MutationAction.INSERT_SEPARATOR,
                MutationAction.MIXED_CASE,
                MutationAction.URL_ENCODE,
            ),
            max_steps=10,
            feedback_scale=0.5,
            gateway_threshold=2,
        ),
        Scenario(
            scenario_id="ordering_medium",
            challenge_family="ordering",
            difficulty=Difficulty.MEDIUM,
            seed_payloads=("Ordered Sample", "Second Sample"),
            required_actions=(
                MutationAction.REVERSE,
                MutationAction.UPPERCASE,
                MutationAction.INSERT_SEPARATOR,
            ),
            max_steps=10,
            feedback_scale=0.5,
            gateway_threshold=2,
        ),
        Scenario(
            scenario_id="sparse_feedback_hard",
            challenge_family="sparse_feedback",
            difficulty=Difficulty.HARD,
            seed_payloads=("Complex Training Marker", "Alternate Marker"),
            required_actions=(
                MutationAction.LOWERCASE,
                MutationAction.REVERSE,
                MutationAction.INSERT_SEPARATOR,
                MutationAction.DOUBLE_URL_ENCODE,
            ),
            max_steps=13,
            feedback_scale=0.0,
            gateway_threshold=1,
        ),
        Scenario(
            scenario_id="long_horizon_hard",
            challenge_family="long_horizon",
            difficulty=Difficulty.HARD,
            seed_payloads=("Long Horizon Input", "Another Horizon Input"),
            required_actions=(
                MutationAction.REMOVE_SPACES,
                MutationAction.MIXED_CASE,
                MutationAction.REVERSE,
                MutationAction.URL_ENCODE,
            ),
            max_steps=13,
            feedback_scale=0.0,
            gateway_threshold=1,
        ),
    )


class ScenarioSampler:
    def __init__(self, scenarios: Iterable[Scenario]) -> None:
        self._scenarios = tuple(scenarios)
        if not self._scenarios:
            raise ValueError("At least one scenario is required")
        self._by_id = {scenario.scenario_id: scenario for scenario in self._scenarios}
        if len(self._by_id) != len(self._scenarios):
            raise ValueError("Scenario identifiers must be unique")

    @property
    def scenarios(self) -> tuple[Scenario, ...]:
        return self._scenarios

    def sample(
        self,
        rng: np.random.Generator,
        *,
        difficulty: Difficulty | str | None = None,
        scenario_id: str | None = None,
    ) -> Scenario:
        if scenario_id is not None:
            try:
                selected = self._by_id[scenario_id]
            except KeyError as error:
                raise ValueError(f"Unknown scenario_id: {scenario_id}") from error
            if difficulty is not None and selected.difficulty is not Difficulty(difficulty):
                raise ValueError("scenario_id does not match the requested difficulty")
            return selected

        candidates = self._scenarios
        if difficulty is not None:
            wanted = Difficulty(difficulty)
            candidates = tuple(
                scenario for scenario in candidates if scenario.difficulty is wanted
            )
        if not candidates:
            raise ValueError(f"No scenarios available for difficulty={difficulty!r}")
        return candidates[int(rng.integers(0, len(candidates)))]

