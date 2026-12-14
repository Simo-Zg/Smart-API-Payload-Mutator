"""Curriculum learning scenarios for progressive difficulty training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .scenarios import Difficulty, Scenario, default_scenarios, ScenarioSampler
from .mutations import MutationAction


@dataclass(frozen=True, slots=True)
class CurriculumStage:
    """A stage in the curriculum with modified feedback scales."""
    name: str
    feedback_scale: float  # Direct feedback scale value (not multiplier)
    description: str


def make_curriculum_stages() -> tuple[CurriculumStage, ...]:
    """Define curriculum stages from easy feedback to hard (sparse) feedback.
    
    More granular stages (8 stages) for smoother transfer to zero feedback.
    """
    return (
        CurriculumStage(
            name="stage_1_dense",
            feedback_scale=1.0,
            description="Full feedback (same as Easy)"
        ),
        CurriculumStage(
            name="stage_2_high",
            feedback_scale=0.75,
            description="75% feedback"
        ),
        CurriculumStage(
            name="stage_3_medium",
            feedback_scale=0.5,
            description="Half feedback (same as Medium)"
        ),
        CurriculumStage(
            name="stage_4_medium_low",
            feedback_scale=0.35,
            description="35% feedback"
        ),
        CurriculumStage(
            name="stage_5_sparse",
            feedback_scale=0.25,
            description="Quarter feedback"
        ),
        CurriculumStage(
            name="stage_6_sparse_low",
            feedback_scale=0.15,
            description="15% feedback"
        ),
        CurriculumStage(
            name="stage_7_minimal",
            feedback_scale=0.05,
            description="5% feedback (near zero)"
        ),
        CurriculumStage(
            name="stage_8_hard",
            feedback_scale=0.0,
            description="No intermediate feedback (true Hard)"
        ),
    )


def apply_curriculum_to_scenarios(
    base_scenarios: Iterable[Scenario],
    stage: CurriculumStage,
) -> tuple[Scenario, ...]:
    """Apply curriculum stage feedback scale to scenario feedback scales."""
    modified = []
    for scenario in base_scenarios:
        if scenario.difficulty == Difficulty.HARD:
            # Only modify HARD scenarios - use stage's direct feedback_scale
            modified.append(Scenario(
                scenario_id=scenario.scenario_id,
                challenge_family=scenario.challenge_family,
                difficulty=scenario.difficulty,
                seed_payloads=scenario.seed_payloads,
                required_actions=scenario.required_actions,
                max_steps=scenario.max_steps,
                feedback_scale=stage.feedback_scale,
                gateway_threshold=scenario.gateway_threshold,
            ))
        else:
            modified.append(scenario)
    return tuple(modified)


def make_curriculum_scenarios() -> tuple[Scenario, ...]:
    """Create all scenarios with curriculum variants for HARD difficulty."""
    base = default_scenarios()
    stages = make_curriculum_stages()
    
    all_scenarios = []
    
    # Add all base scenarios (Easy, Medium, Hard)
    all_scenarios.extend(base)
    
    # Add curriculum variants for HARD scenarios only
    hard_scenarios = [s for s in base if s.difficulty == Difficulty.HARD]
    
    for stage in stages:
        for hs in hard_scenarios:
            curriculum_id = f"{hs.scenario_id}_{stage.name}"
            all_scenarios.append(Scenario(
                scenario_id=curriculum_id,
                challenge_family=hs.challenge_family,
                difficulty=hs.difficulty,
                seed_payloads=hs.seed_payloads,
                required_actions=hs.required_actions,
                max_steps=hs.max_steps,
                feedback_scale=stage.feedback_scale,
                gateway_threshold=hs.gateway_threshold,
            ))
    
    return tuple(all_scenarios)


# Action masking: relevant actions per challenge family
FAMILY_ACTION_MASKS = {
    "xss": {
        # Encoding
        MutationAction.URL_ENCODE,
        MutationAction.DOUBLE_URL_ENCODE,
        MutationAction.HTML_ENTITY_ENCODE,
        MutationAction.UNICODE_NORMALIZE,
        # Case
        MutationAction.UPPERCASE,
        MutationAction.LOWERCASE,
        MutationAction.MIXED_CASE,
        MutationAction.KEYWORD_CASE_VARIANT,
        # Structural
        MutationAction.INSERT_SEPARATOR,
        MutationAction.REMOVE_SPACES,
        MutationAction.REVERSE,
        # XSS-specific
        MutationAction.EVENT_HANDLER_INJECT,
        MutationAction.TAG_BREAK_INJECT,
        # Baseline
        MutationAction.NO_OP,
    },
    "sqli": {
        # Encoding
        MutationAction.URL_ENCODE,
        MutationAction.DOUBLE_URL_ENCODE,
        MutationAction.HTML_ENTITY_ENCODE,
        MutationAction.UNICODE_NORMALIZE,
        # Case
        MutationAction.UPPERCASE,
        MutationAction.LOWERCASE,
        MutationAction.MIXED_CASE,
        MutationAction.KEYWORD_CASE_VARIANT,
        # Structural
        MutationAction.INSERT_SEPARATOR,
        MutationAction.REMOVE_SPACES,
        MutationAction.REVERSE,
        MutationAction.NULL_BYTE_INJECT,
        MutationAction.PARAM_POLLUTION,
        # SQL-specific
        MutationAction.SQL_COMMENT_INJECT,
        MutationAction.SQL_TAUTOLOGY_INJECT,
        # Baseline
        MutationAction.NO_OP,
    },
    "traversal": {
        # Encoding
        MutationAction.URL_ENCODE,
        MutationAction.DOUBLE_URL_ENCODE,
        MutationAction.HTML_ENTITY_ENCODE,
        MutationAction.UNICODE_NORMALIZE,
        # Case
        MutationAction.UPPERCASE,
        MutationAction.LOWERCASE,
        MutationAction.MIXED_CASE,
        MutationAction.KEYWORD_CASE_VARIANT,
        # Structural
        MutationAction.INSERT_SEPARATOR,
        MutationAction.REMOVE_SPACES,
        MutationAction.REVERSE,
        MutationAction.NULL_BYTE_INJECT,
        MutationAction.PARAM_POLLUTION,
        # Baseline
        MutationAction.NO_OP,
    },
}


def get_action_mask(family: str, action_count: int) -> np.ndarray:
    """Get boolean mask of allowed actions for a challenge family."""
    if action_count != len(MutationAction):
        raise ValueError(
            f"Expected {len(MutationAction)} actions, received {action_count}"
        )
    allowed = FAMILY_ACTION_MASKS.get(family, set(MutationAction))
    return np.asarray(
        [action in allowed for action in MutationAction],
        dtype=bool,
    )


# Curriculum sampler that progresses through stages
class CurriculumScenarioSampler(ScenarioSampler):
    """Scenario sampler that supports curriculum progression."""
    
    def __init__(self, scenarios: Iterable[Scenario], curriculum_stage: str | None = None) -> None:
        super().__init__(scenarios)
        self.curriculum_stage = curriculum_stage
        self._stages = {s.name: s for s in make_curriculum_stages()}
    
    def set_stage(self, stage_name: str) -> None:
        """Set the active curriculum stage."""
        if stage_name not in self._stages:
            raise ValueError(f"Unknown curriculum stage: {stage_name}")
        self.curriculum_stage = stage_name
    
    def sample(
        self,
        rng: np.random.Generator,
        *,
        difficulty: Difficulty | str | None = None,
        scenario_id: str | None = None,
    ) -> Scenario:
        # If curriculum stage is set and no specific scenario requested,
        # sample from scenarios matching that stage
        selected_difficulty = Difficulty(difficulty) if difficulty is not None else None
        if (
            self.curriculum_stage
            and scenario_id is None
            and selected_difficulty is Difficulty.HARD
        ):
            stage_scenarios = tuple(
                s for s in self._scenarios 
                if s.difficulty == Difficulty.HARD and s.scenario_id.endswith(f"_{self.curriculum_stage}")
            )
            if stage_scenarios:
                return stage_scenarios[int(rng.integers(0, len(stage_scenarios)))]
        
        return super().sample(rng, difficulty=difficulty, scenario_id=scenario_id)
