"""YAML configuration loader for experiments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, asdict
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    name: str = "smart_api_mutator_experiment"
    description: str = ""

    # Algorithm settings
    algorithm: str = "ppo"  # dqn, ppo
    timesteps: int = 80000
    seed: int = 2026

    # Environment settings
    difficulty: str = "hard"  # easy, medium, hard, or "mixed"
    curriculum: bool = True
    curriculum_stage: Optional[str] = None

    # Algorithm hyperparameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.05
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    exploration_fraction: float = 0.35
    exploration_final_eps: float = 0.05
    buffer_size: int = 50000
    learning_starts: int = 1000
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 500

    # Features
    action_masking: bool = True
    dense_reward: bool = True
    anomaly_reward_scale: float = 0.02
    entropy_coef: float = 0.05

    # Curriculum
    adaptive_curriculum: bool = True
    success_threshold: float = 0.7
    min_episodes_per_stage: int = 100
    curriculum_steps: int = 10000

    # HER (experimental)
    her: bool = False
    her_n_sampled_goal: int = 4
    her_goal_strategy: str = "future"  # future, final, episode
    her_min_episode_length: int = 2
    her_ratio: float = 0.3

    # Multi-task (experimental)
    multi_task: bool = False
    shared_encoder_dim: int = 256
    head_dim: int = 128

    # Target
    target_mode: str = "simulated"  # simulated, local-http
    base_url: str = "http://127.0.0.1:8080"
    request_timeout: float = 10.0
    audit_log_path: str = "logs/coraza/audit.jsonl"
    allow_authorized_remote_target: bool = False

    # Evaluation
    evaluation_episodes: int = 20
    evaluation_seeds: list[int] | None = None
    output_dir: str = "results"

    # Checkpointing
    checkpoint_freq: int = 10000
    save_best: bool = True

    # Logging
    verbose: int = 1
    log_level: str = "INFO"

    def __post_init__(self):
        if self.evaluation_seeds is None:
            self.evaluation_seeds = [2026, 2027, 2028]


def load_config_from_yaml(path: str | Path) -> ExperimentConfig:
    """Load experiment configuration from YAML file."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        data = {}

    # Filter to only valid fields
    valid_fields = {f.name for f in fields(ExperimentConfig)}
    filtered_data = {k: v for k, v in data.items() if k in valid_fields}

    return ExperimentConfig(**filtered_data)


def save_config_to_yaml(config: ExperimentConfig, path: str | Path) -> None:
    """Save experiment configuration to YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = asdict(config)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def apply_cli_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    """Apply CLI argument overrides to config."""
    data = asdict(config)

    # Map CLI args to config fields
    cli_to_config = {
        "timesteps": "timesteps",
        "seed": "seed",
        "difficulty": "difficulty",
        "algorithm": "algorithm",
        "output": "output_dir",
        "evaluation_episodes": "evaluation_episodes",
        "verbose": "verbose",
        "curriculum": "curriculum",
        "adaptive_curriculum": "adaptive_curriculum",
        "entropy_coef": "entropy_coef",
        "dense_reward": "dense_reward",
        "action_masking": "action_masking",
        "learning_rate": "learning_rate",
        "gae_lambda": "gae_lambda",
        "clip_range": "clip_range",
        "n_epochs": "n_epochs",
        "anomaly_reward_scale": "anomaly_reward_scale",
        "entropy_coef": "entropy_coef",
        "her": "her",
        "her_n_sampled_goal": "her_n_sampled_goal",
        "her_goal_strategy": "her_goal_strategy",
        "her_min_episode_length": "her_min_episode_length",
        "her_ratio": "her_ratio",
        "multi_task": "multi_task",
        "shared_encoder_dim": "shared_encoder_dim",
        "head_dim": "head_dim",
        "adaptive_curriculum": "adaptive_curriculum",
        "success_threshold": "success_threshold",
        "min_episodes_per_stage": "min_episodes_per_stage",
        "dense_reward": "dense_reward",
        "anomaly_reward_scale": "anomaly_reward_scale",
        "target": "target_mode",
        "base_url": "base_url",
        "request_timeout": "request_timeout",
        "audit_log_path": "audit_log_path",
        "allow_authorized_remote_target": "allow_authorized_remote_target",
    }

    for cli_arg, config_field in cli_to_config.items():
        if hasattr(args, cli_arg):
            value = getattr(args, cli_arg)
            if value is not None:
                data[config_field] = value

    return ExperimentConfig(**data)


def add_config_args(parser: argparse.ArgumentParser) -> None:
    """Add YAML config file argument to parser."""
    group = parser.add_argument_group("Configuration File")
    group.add_argument(
        "--config",
        type=Path,
        help="Path to YAML configuration file",
    )
    group.add_argument(
        "--save-config",
        type=Path,
        help="Save resolved configuration to YAML file",
    )