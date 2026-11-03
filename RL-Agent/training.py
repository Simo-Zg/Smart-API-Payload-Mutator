#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
Training Pipeline: Smart API Payload Mutator (RL-Agent)
================================================================================

This module manages the training of PPO and DQN agents using
Stable-Baselines3 and the custom Gymnasium APIFuzzerEnv.

Responsibilities:
- Load YAML training configuration.
- Initialize training and evaluation environments.
- Configure PPO or DQN models.
- Set up checkpoint and evaluation callbacks.
- Execute training.
- Save the trained model.

Environment integration:
The APIFuzzerEnv import path and constructor must be updated once
the Gymnasium environment interface is finalized.

Usage:
    python training.py --config training_config.yaml
    python training.py --config training_config.yaml --algo DQN
    python training.py --config training_config.yaml --timesteps 200000
================================================================================
"""

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import yaml

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed


# ==============================================================================
# Logging Configuration
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger("APIFuzzerTrainer")


# ==============================================================================
# Command-Line Arguments
# ==============================================================================

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Train an RL agent for Smart API Payload Mutation."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="training_config.yaml",
        help="Path to the training configuration YAML file.",
    )

    parser.add_argument(
        "--algo",
        type=str,
        choices=["PPO", "DQN"],
        default=None,
        help="RL algorithm. Overrides the YAML configuration if provided.",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total training timesteps. Overrides YAML configuration.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for trained models and checkpoints.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed. Overrides YAML configuration.",
    )

    return parser.parse_args()


# ==============================================================================
# Configuration Loading
# ==============================================================================

def load_configuration(config_path: str) -> dict:
    """Load and validate the YAML configuration."""

    config_file = Path(config_path)

    if not config_file.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_file}"
        )

    logger.info("Loading configuration from %s", config_file)

    with config_file.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration structure.")

    required_sections = ["env", "model", "training"]

    for section in required_sections:
        if section not in config:
            raise ValueError(
                f"Missing required configuration section: {section}"
            )

    return config


def apply_cli_overrides(
    config: dict,
    args: argparse.Namespace,
) -> dict:
    """Apply command-line overrides to the configuration."""

    if args.algo is not None:
        config["model"]["algorithm"] = args.algo

    if args.timesteps is not None:
        config["training"]["total_timesteps"] = args.timesteps

    if args.seed is not None:
        config["training"]["seed"] = args.seed

    if args.output_dir is not None:
        config["training"]["checkpoint_dir"] = str(
            Path(args.output_dir) / "checkpoints"
        )

    return config


# ==============================================================================
# Reproducibility
# ==============================================================================

def initialize_random_seed(seed: int) -> None:
    """Initialize random seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    set_random_seed(seed)

    logger.info("Random seed initialized: %d", seed)


# ==============================================================================
# Environment Initialization
# ==============================================================================

def initialize_environment(config: dict, seed: int):
    """
    Initialize the custom Gymnasium environment.

    IMPORTANT:
    Replace the placeholder import below with the actual APIFuzzerEnv
    import path and constructor agreed upon with the environment developer.
    """

    logger.info("Initializing APIFuzzerEnv...")

    # TODO: Update this import when the environment implementation is ready.
    #
    # Example:
    # from environment.api_fuzzer_env import APIFuzzerEnv
    #
    # env = APIFuzzerEnv(
    #     target_url=config["env"]["target_url"],
    #     max_episode_steps=config["env"]["max_episode_steps"],
    #     reward_strategy=config["env"]["reward_strategy"],
    # )
    #
    # env.reset(seed=seed)
    # return Monitor(env)

    raise NotImplementedError(
        "APIFuzzerEnv integration is pending confirmation of the "
        "environment import path and constructor."
    )


# ==============================================================================
# Model Initialization
# ==============================================================================

def setup_model(algo_name: str, env, config: dict, seed: int):
    """Initialize a PPO or DQN model using SB3."""

    logger.info("Setting up %s model...", algo_name)

    model_config = config["model"]
    common_params = model_config.get("common", {})
    algorithm_params = model_config.get(algo_name.lower(), {})

    model_params = {
        **common_params,
        **algorithm_params,
    }

    model_params.update({
        "policy": model_config.get("policy", "MlpPolicy"),
        "env": env,
        "seed": seed,
        "verbose": 1,
        "tensorboard_log": config["training"].get(
            "tensorboard_log", "./logs/tensorboard"
        ),
    })

    if algo_name == "PPO":
        model = PPO(**model_params)

    elif algo_name == "DQN":
        model = DQN(**model_params)

    else:
        raise ValueError(f"Unsupported algorithm: {algo_name}")

    logger.info("%s model initialized successfully.", algo_name)

    return model


# ==============================================================================
# Callback Configuration
# ==============================================================================

def setup_callbacks(
    train_env,
    eval_env,
    config: dict,
    output_dir: Path,
):
    """Configure checkpointing and periodic model evaluation."""

    training_config = config["training"]

    checkpoint_dir = Path(
        training_config.get(
            "checkpoint_dir",
            str(output_dir / "checkpoints")
        )
    )

    best_model_dir = output_dir / "best_model"
    evaluation_log_dir = output_dir / "evaluation_logs"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_dir.mkdir(parents=True, exist_ok=True)
    evaluation_log_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(
            training_config.get("save_frequency", 10000),
            1
        ),
        save_path=str(checkpoint_dir),
        name_prefix="rl_agent",
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(evaluation_log_dir),
        eval_freq=max(
            training_config.get("eval_frequency", 5000),
            1
        ),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    logger.info("Training callbacks configured.")

    return [checkpoint_callback, eval_callback]


# ==============================================================================
# Training Execution
# ==============================================================================

def train_model(
    model,
    callbacks: list,
    total_timesteps: int,
    seed: int,
):
    """Execute the Stable-Baselines3 training process."""

    logger.info(
        "Starting training for %d timesteps...",
        total_timesteps
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=callbacks,
        tb_log_name="APIFuzzer",
        progress_bar=True,
    )

    logger.info("Training completed.")

    return model


# ==============================================================================
# Model Saving
# ==============================================================================

def save_model(model, output_dir: Path, algo_name: str) -> Path:
    """Save the final trained model."""

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f"{algo_name.lower()}_final"

    model.save(str(model_path))

    logger.info("Final model saved to %s.zip", model_path)

    return model_path


# ==============================================================================
# Main Pipeline
# ==============================================================================

def main() -> None:
    """Execute the RL training pipeline."""

    args = parse_arguments()

    logger.info("=" * 70)
    logger.info("SMART API PAYLOAD MUTATOR - RL TRAINING")
    logger.info("=" * 70)

    try:
        # 1. Load configuration
        config = load_configuration(args.config)

        # 2. Apply CLI overrides
        config = apply_cli_overrides(config, args)

        algo_name = config["model"].get("algorithm", "PPO").upper()

        if algo_name not in ("PPO", "DQN"):
            raise ValueError(f"Unsupported algorithm: {algo_name}")

        total_timesteps = config["training"].get(
            "total_timesteps", 100000
        )

        seed = config["training"].get("seed", 42)

        if total_timesteps <= 0:
            raise ValueError("Total timesteps must be positive.")

        # 3. Prepare output directory
        output_dir = Path(
            args.output_dir
            if args.output_dir
            else config["training"].get("checkpoint_dir", "./models/checkpoints")
        ).parent

        output_dir.mkdir(parents=True, exist_ok=True)

        # 4. Initialize reproducibility
        initialize_random_seed(seed)

        # 5. Initialize training and evaluation environments
        train_env = initialize_environment(config, seed)
        eval_env = initialize_environment(config, seed + 1)

        # 6. Initialize RL model
        model = setup_model(
            algo_name,
            train_env,
            config,
            seed
        )

        # 7. Configure callbacks
        callbacks = setup_callbacks(
            train_env,
            eval_env,
            config,
            output_dir
        )

        # 8. Execute training
        model = train_model(
            model,
            callbacks,
            total_timesteps,
            seed
        )

        # 9. Save final model
        save_model(model, output_dir, algo_name)

        logger.info("Training pipeline completed successfully.")

        train_env.close()
        eval_env.close()

    except NotImplementedError as error:
        logger.warning("%s", error)
        logger.info(
            "Training cannot start until the Gymnasium environment "
            "integration is finalized."
        )

    except Exception:
        logger.exception("Training pipeline failed.")
        raise


if __name__ == "__main__":
    main()