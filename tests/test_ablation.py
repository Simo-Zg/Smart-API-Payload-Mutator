"""Tests for ablation experiment runner."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

# Skip if plotting dependencies not available
pytestmark = pytest.mark.skipif(
    False,  # We'll check at runtime
    reason="Plotting dependencies not available"
)


def test_ablation_imports() -> None:
    """Test that ablation module can be imported."""
    from smart_api_mutator import ablation
    assert ablation is not None


def test_ablation_result_dataclass() -> None:
    """Test AblationResult dataclass creation."""
    from smart_api_mutator.ablation import AblationResult

    result = AblationResult(
        config_name="test",
        algorithm="ppo",
        timesteps=1000,
        difficulty="hard",
        seed=2026,
        verified_objective_rate=0.5,
        waf_bypass_rate=0.6,
        mean_return=10.0,
        median_return=8.0,
        mean_steps=15.0,
        median_steps=12.0,
        unique_successful_payloads=5,
        unique_successful_sequences=3,
        scenario_coverage=0.8,
        steps_to_success_mean=10.0,
        steps_to_success_median=8.0,
        results_by_family={"xss": {"mean_return": 12.0}},
        results_by_difficulty={"hard": {"mean_return": 10.0}},
        episode_returns=[5.0, 10.0, 15.0],
        episode_steps=[10, 15, 20],
        episode_successes=[True, False, True],
        episode_scenarios=["xss_hard", "sqli_hard", "xss_hard"],
        timestamp="2024-01-01T00:00:00Z",
        git_commit="abc123",
        training_time_seconds=60.0,
        model_path="models/test.zip",
    )

    assert result.config_name == "test"
    assert result.verified_objective_rate == 0.5


def test_ablation_runner_creation() -> None:
    """Test AblationExperimentRunner creation."""
    from smart_api_mutator.ablation import AblationExperimentRunner
    from smart_api_mutator.config import ExperimentConfig

    with tempfile.TemporaryDirectory() as tmpdir:
        base_config = ExperimentConfig(
            timesteps=1000,
            difficulty="hard",
        )

        runner = AblationExperimentRunner(
            output_dir=Path(tmpdir) / "output",
            base_config=base_config,
            seeds=[2026, 2027],
            episodes_per_scenario=2,
        )

        assert runner.output_dir.exists()
        assert len(runner.seeds) == 2


def test_config_variants() -> None:
    """Test config variant creation."""
    from smart_api_mutator.ablation import AblationExperimentRunner
    from smart_api_mutator.config import ExperimentConfig

    with tempfile.TemporaryDirectory() as tmpdir:
        base_config = ExperimentConfig(
            timesteps=1000,
            difficulty="hard",
        )

        runner = AblationExperimentRunner(
            output_dir=Path(tmpdir) / "output",
            base_config=base_config,
            seeds=[2026],
            episodes_per_scenario=2,
        )

        # Test each variant
        for variant in ["shaped", "sparse", "sparse_curriculum", "no_entropy", "no_masking"]:
            args = runner._create_args_for_variant(variant)
            assert args.algorithm == "ppo"
            assert args.timesteps == 1000
            assert args.difficulty == "hard"


if __name__ == "__main__":
    test_ablation_imports()
    test_ablation_result_dataclass()
    test_ablation_runner_creation()
    test_config_variants()
    print("All ablation tests passed!")