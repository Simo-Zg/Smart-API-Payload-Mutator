"""Smoke tests for training pipelines (DQN, PPO, MaskablePPO).

These tests verify that models can be constructed, trained for a minimal
number of timesteps, saved, loaded, and evaluated without errors.
They are marked as slow/integration tests.
"""

import tempfile
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.integration
def test_dqn_smoke_train_save_load_evaluate() -> None:
    """Test DQN construction, training, saving, loading, and evaluation."""
    from stable_baselines3 import DQN
    from smart_api_mutator.environment import APIFuzzerEnv
    from smart_api_mutator.evaluate import evaluate_policy
    from smart_api_mutator.scenarios import Difficulty

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "smoke_dqn"

        env = APIFuzzerEnv(difficulty="easy")
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            buffer_size=1000,
            learning_starts=10,
            batch_size=32,
            gamma=0.97,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=100,
            exploration_fraction=0.1,
            exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [64, 64]},
            seed=42,
            verbose=0,
        )

        # Train for minimal timesteps
        model.learn(total_timesteps=256, progress_bar=False)

        # Save
        model.save(model_path)
        assert model_path.with_suffix(".zip").exists()

        # Load
        loaded_model = DQN.load(model_path)

        # Evaluate
        summary = evaluate_policy(
            episodes=5,
            seed=100,
            difficulty="easy",
            model=loaded_model,
        )

        assert summary.episodes == 5
        assert 0 <= summary.successes <= 5
        env.close()


@pytest.mark.slow
@pytest.mark.integration
def test_ppo_smoke_train_save_load_evaluate() -> None:
    """Test PPO (without action masking) construction, training, saving, loading, and evaluation."""
    from stable_baselines3 import PPO
    from smart_api_mutator.environment import APIFuzzerEnv
    from smart_api_mutator.evaluate import evaluate_policy
    from smart_api_mutator.scenarios import Difficulty

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "smoke_ppo"

        env = APIFuzzerEnv(difficulty="easy")
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=128,
            batch_size=32,
            n_epochs=3,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [64, 64]},
            seed=42,
            verbose=0,
        )

        # Train for minimal timesteps
        model.learn(total_timesteps=256, progress_bar=False)

        # Save
        model.save(model_path)
        assert model_path.with_suffix(".zip").exists()

        # Load
        loaded_model = PPO.load(model_path)

        # Evaluate
        summary = evaluate_policy(
            episodes=5,
            seed=100,
            difficulty="easy",
            model=loaded_model,
        )

        assert summary.episodes == 5
        assert 0 <= summary.successes <= 5
        env.close()


@pytest.mark.slow
@pytest.mark.integration
def test_maskable_ppo_smoke_train_save_load_evaluate() -> None:
    """Test MaskablePPO (with action masking) construction, training, saving, loading, and evaluation."""
    pytest.importorskip("sb3_contrib")
    from sb3_contrib import MaskablePPO
    from smart_api_mutator.environment import APIFuzzerEnv
    from smart_api_mutator.evaluate import evaluate_policy
    from smart_api_mutator.scenarios import Difficulty

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "smoke_maskable_ppo"

        env = APIFuzzerEnv(difficulty="easy")
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=128,
            batch_size=32,
            n_epochs=3,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.05,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs={"net_arch": [64, 64]},
            seed=42,
            verbose=0,
        )

        # Train for minimal timesteps
        model.learn(total_timesteps=256, progress_bar=False)

        # Save
        model.save(model_path)
        assert model_path.with_suffix(".zip").exists()

        # Load
        loaded_model = MaskablePPO.load(model_path)

        # Evaluate with action masks
        summary = evaluate_policy(
            episodes=5,
            seed=100,
            difficulty="easy",
            model=loaded_model,
        )

        assert summary.episodes == 5
        assert 0 <= summary.successes <= 5
        env.close()


@pytest.mark.slow
@pytest.mark.integration
def test_model_save_load_preserves_behavior() -> None:
    """Test that saved and loaded models produce identical predictions."""
    from stable_baselines3 import DQN
    from smart_api_mutator.environment import APIFuzzerEnv
    import numpy as np

    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "behavior_test"

        env = APIFuzzerEnv(difficulty="easy")
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-3,
            buffer_size=1000,
            learning_starts=10,
            batch_size=32,
            gamma=0.97,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=100,
            exploration_fraction=0.1,
            exploration_final_eps=0.05,
            policy_kwargs={"net_arch": [64, 64]},
            seed=42,
            verbose=0,
        )

        # Train briefly
        model.learn(total_timesteps=256, progress_bar=False)

        # Get predictions before save
        obs, _ = env.reset(seed=123)
        action_before = model.predict(obs, deterministic=True)[0]

        # Save and load
        model.save(model_path)
        loaded_model = DQN.load(model_path)

        # Get predictions after load
        obs, _ = env.reset(seed=123)
        action_after = loaded_model.predict(obs, deterministic=True)[0]

        # Actions should be identical
        assert action_before == action_after

        env.close()