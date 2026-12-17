"""Scenario definitions and reproducible sampling for domain randomization."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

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
    """Return a curriculum with real attack vectors and WAF-bypass sequences."""

    return (
        # XSS scenarios
        Scenario(
            scenario_id="xss_script_tag_easy",
            challenge_family="xss",
            difficulty=Difficulty.EASY,
            seed_payloads=("<script>alert(1)</script>", "<img src=x onerror=alert(1)>"),
            required_actions=(
                MutationAction.HTML_ENTITY_ENCODE,
                MutationAction.INSERT_SEPARATOR,
            ),
            max_steps=7,
            feedback_scale=1.0,
            gateway_threshold=3,
        ),
        Scenario(
            scenario_id="xss_event_handler_easy",
            challenge_family="xss",
            difficulty=Difficulty.EASY,
            seed_payloads=("<svg onload=alert(1)>", "<body onfocus=alert(1)>"),
            required_actions=(
                MutationAction.MIXED_CASE,
                MutationAction.URL_ENCODE,
            ),
            max_steps=7,
            feedback_scale=1.0,
            gateway_threshold=3,
        ),
        Scenario(
            scenario_id="xss_filter_bypass_medium",
            challenge_family="xss",
            difficulty=Difficulty.MEDIUM,
            seed_payloads=(
                "<script>alert(1)</script>",
                "<img src=x onerror=alert(1)>",
                "<svg onload=alert(1)>",
            ),
            required_actions=(
                MutationAction.TAG_BREAK_INJECT,
                MutationAction.HTML_ENTITY_ENCODE,
                MutationAction.URL_ENCODE,
            ),
            max_steps=10,
            feedback_scale=0.5,
            gateway_threshold=2,
        ),
        Scenario(
            scenario_id="xss_encoding_chain_hard",
            challenge_family="xss",
            difficulty=Difficulty.HARD,
            seed_payloads=(
                "<script>alert(1)</script>",
                "<img src=x onerror=alert(1)>",
                "<svg onload=alert(1)>",
                "'-alert(1)-'",
            ),
            required_actions=(
                MutationAction.MIXED_CASE,
                MutationAction.HTML_ENTITY_ENCODE,
                MutationAction.DOUBLE_URL_ENCODE,
                MutationAction.UNICODE_NORMALIZE,
            ),
            max_steps=13,
            feedback_scale=0.0,
            gateway_threshold=1,
        ),
        # SQLi scenarios
        Scenario(
            scenario_id="sqli_tautology_easy",
            challenge_family="sqli",
            difficulty=Difficulty.EASY,
            seed_payloads=("' OR 1=1 --", "' OR '1'='1"),
            required_actions=(
                MutationAction.SQL_COMMENT_INJECT,
                MutationAction.URL_ENCODE,
            ),
            max_steps=7,
            feedback_scale=1.0,
            gateway_threshold=3,
        ),
        Scenario(
            scenario_id="sqli_union_medium",
            challenge_family="sqli",
            difficulty=Difficulty.MEDIUM,
            seed_payloads=("' UNION SELECT null,null --", "' UNION SELECT 1,2,3 --"),
            required_actions=(
                MutationAction.KEYWORD_CASE_VARIANT,
                MutationAction.INSERT_SEPARATOR,
                MutationAction.URL_ENCODE,
            ),
            max_steps=10,
            feedback_scale=0.5,
            gateway_threshold=2,
        ),
        Scenario(
            scenario_id="sqli_blind_hard",
            challenge_family="sqli",
            difficulty=Difficulty.HARD,
            seed_payloads=(
                "' AND (SELECT SUBSTRING(@@version,1,1))='5' --",
                "' WAITFOR DELAY '0:0:5' --",
            ),
            required_actions=(
                MutationAction.SQL_COMMENT_INJECT,
                MutationAction.MIXED_CASE,
                MutationAction.DOUBLE_URL_ENCODE,
                MutationAction.NULL_BYTE_INJECT,
            ),
            max_steps=13,
            feedback_scale=0.0,
            gateway_threshold=1,
        ),
        # Path Traversal scenarios
        Scenario(
            scenario_id="traversal_basic_easy",
            challenge_family="traversal",
            difficulty=Difficulty.EASY,
            seed_payloads=("../../../etc/passwd", "..\\..\\..\\windows\\system32\\drivers\\etc\\hosts"),
            required_actions=(
                MutationAction.URL_ENCODE,
                MutationAction.INSERT_SEPARATOR,
            ),
            max_steps=7,
            feedback_scale=1.0,
            gateway_threshold=3,
        ),
        Scenario(
            scenario_id="traversal_double_encoding_medium",
            challenge_family="traversal",
            difficulty=Difficulty.MEDIUM,
            seed_payloads=("../../../etc/passwd", "..%2f..%2f..%2fetc%2fpasswd"),
            required_actions=(
                MutationAction.DOUBLE_URL_ENCODE,
                MutationAction.UNICODE_NORMALIZE,
                MutationAction.URL_ENCODE,
            ),
            max_steps=10,
            feedback_scale=0.5,
            gateway_threshold=2,
        ),
        Scenario(
            scenario_id="traversal_null_byte_hard",
            challenge_family="traversal",
            difficulty=Difficulty.HARD,
            seed_payloads=("../../../etc/passwd\x00", "..\\..\\..\\windows\\win.ini\x00"),
            required_actions=(
                MutationAction.NULL_BYTE_INJECT,
                MutationAction.DOUBLE_URL_ENCODE,
                MutationAction.UNICODE_NORMALIZE,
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
