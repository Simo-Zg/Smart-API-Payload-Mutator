"""Initial reinforcement-learning environment for the Smart API Mutator."""

import gymnasium as gym


from .environment import APIFuzzerEnv
from .http_target import HTTPTargetAdapter, HTTPTargetConfig
from .mutations import MutationAction, MutationEngine
from .scenarios import Difficulty, Scenario, default_scenarios
from .scoring import RewardConfig, RewardScorer
from .target import SimulatedTarget, TargetAdapter, TargetResult


def _register_gymnasium_env() -> None:
    """Register the APIFuzzerEnv with Gymnasium."""
    gym.register(
        id="APIFuzzerEnv-v0",
        entry_point="smart_api_mutator.environment:APIFuzzerEnv",
        kwargs={},
    )


# Auto-register on import
_register_gymnasium_env()


__all__ = [
    "APIFuzzerEnv",
    "Difficulty",
    "HTTPTargetAdapter",
    "HTTPTargetConfig",
    "MutationAction",
    "MutationEngine",
    "RewardConfig",
    "RewardScorer",
    "Scenario",
    "SimulatedTarget",
    "TargetAdapter",
    "TargetResult",
    "default_scenarios",
]
