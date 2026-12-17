"""Train DQN/PPO policies with curriculum learning and dense rewards."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .adaptive_curriculum import AdaptiveCurriculumCallback, AdaptiveCurriculumConfig
from .config import ExperimentConfig, add_config_args, apply_cli_overrides, load_config_from_yaml, save_config_to_yaml
from .curriculum import (
    FAMILY_ACTION_MASKS,
    CurriculumScenarioSampler,
    get_action_mask,
    make_curriculum_scenarios,
    make_curriculum_stages,
)
from .environment import APIFuzzerEnv
from .evaluate import evaluate_policy
from .multi_task import MultiTaskConfig, make_multi_task_policy
from .scenarios import Difficulty
from .target_factory import (
    add_target_args,
    create_target,
    target_config_from_args,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("dqn", "ppo"), default="ppo")
    parser.add_argument("--timesteps", type=int, default=80_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--difficulty", choices=tuple(item.value for item in Difficulty))
    parser.add_argument("--output", type=Path, default=Path("models/rl_api_mutator"))
    parser.add_argument("--evaluation-episodes", type=int, default=30)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable Stable-Baselines3 training logs",
    )
    # Curriculum arguments
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Enable curriculum learning for Hard difficulty",
    )
    parser.add_argument(
        "--curriculum-stage",
        choices=("stage_1_dense", "stage_2_high", "stage_3_medium", "stage_4_medium_low",
                 "stage_5_sparse", "stage_6_sparse_low", "stage_7_minimal", "stage_8_hard"),
        help="Specific curriculum stage to train on (for Hard difficulty)",
    )
    parser.add_argument(
        "--curriculum-steps",
        type=int,
        default=0,
        help="Timesteps per curriculum stage (0 = auto-split total timesteps)",
    )
    # PPO-specific arguments
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.05,
        help="Entropy coefficient for PPO (encourages exploration)",
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="GAE lambda for PPO",
    )
    parser.add_argument(
        "--clip-range",
        type=float,
        default=0.2,
        help="PPO clip range",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=10,
        help="PPO epochs per update",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate",
    )
    # Action masking
    parser.add_argument(
        "--action-masking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable action masking per challenge family",
    )
    # HER arguments (experimental - not yet production ready)
    # parser.add_argument(
    #     "--her",
    #     action=argparse.BooleanOptionalAction,
    #     default=False,
    #     help="Enable Hindsight Experience Replay (HER) for relabeling failed episodes (EXPERIMENTAL)",
    # )
    # parser.add_argument(
    #     "--her-n-sampled-goal",
    #     type=int,
    #     default=4,
    #     help="Number of alternative goals to sample per transition (EXPERIMENTAL)",
    # )
    # parser.add_argument(
    #     "--her-goal-strategy",
    #     choices=("future", "final", "episode"),
    #     default="future",
    #     help="Goal selection strategy for HER (EXPERIMENTAL)",
    # )
    # parser.add_argument(
    #     "--her-min-episode-length",
    #     type=int,
    #     default=2,
    #     help="Minimum episode length for HER relabeling (EXPERIMENTAL)",
    # )
    # parser.add_argument(
    #     "--her-ratio",
    #     type=float,
    #     default=0.3,
    #     help="Fraction of HER relabeled samples per batch (for DQN) (EXPERIMENTAL)",
    # )
    # Multi-task arguments
    parser.add_argument(
    "--multi-task",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Enable multi-task training with shared encoder and difficulty-specific heads",
    )
    parser.add_argument(
    "--shared-encoder-dim",
    type=int,
    default=256,
    help="Shared encoder dimension for multi-task training",
    )
    parser.add_argument(
    "--head-dim",
    type=int,
    default=128,
    help="Difficulty head dimension for multi-task training",
    )
    # Adaptive curriculum arguments
    parser.add_argument(
    "--adaptive-curriculum",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Enable adaptive curriculum that auto-advances based on success rate",
    )
    parser.add_argument(
    "--success-threshold",
    type=float,
    default=0.7,
    help="Success rate threshold for curriculum advancement",
    )
    parser.add_argument(
    "--min-episodes-per-stage",
    type=int,
    default=100,
    help="Minimum episodes per curriculum stage before advancement",
    )
# # Dense reward from WAF anomaly score
    parser.add_argument(
    "--dense-reward",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Use WAF anomaly score as dense reward component",
    )
    parser.add_argument(
        "--anomaly-reward-scale",
        type=float,
        default=0.02,
        help="Scale factor for anomaly score reward (per point)",
    )
    add_config_args(parser)
    return parser.parse_args()


class ActionMaskingWrapper(gym.Wrapper):
    """Gymnasium wrapper that provides action masks per challenge family."""

    def __init__(self, env: gym.Env, family_masks: dict[str, list[bool]]):
        super().__init__(env)
        self.family_masks = family_masks
        self._current_mask = np.ones(env.action_space.n, dtype=bool)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Ensure obs is numpy array
        if not isinstance(obs, np.ndarray):
            obs = np.asarray(obs, dtype=np.float32)
        # Update mask based on current scenario family
        family = info.get("challenge_family", "xss")
        self._current_mask = get_action_mask(family, self.action_space.n)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Ensure obs is numpy array
        if not isinstance(obs, np.ndarray):
            obs = np.asarray(obs, dtype=np.float32)
        family = info.get("challenge_family", "xss")
        self._current_mask = get_action_mask(family, self.action_space.n)
        return obs, reward, terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return self._current_mask


class HERReplayBufferWrapper:
    """Simple HER implementation: relabel failed episodes with achieved subgoals."""

    def __init__(self, env, her_ratio: float = 0.3):
        self.env = env
        self.her_ratio = her_ratio
        self.episode_buffer: list[dict] = []
        self.her_buffer: list[dict] = []

    def add_transition(self, obs, action, reward, next_obs, done, info):
        """Store transition in episode buffer."""
        transition = {
            "obs": obs,
            "action": action,
            "reward": reward,
            "next_obs": next_obs,
            "done": done,
            "info": info,
            "action_history": list(info.get("action_history", [])),
        }
        self.episode_buffer.append(transition)

        if done:
            self._process_episode()
            self.episode_buffer.clear()

    def _process_episode(self):
        """Apply HER: relabel failed transitions with achieved subgoals."""
        if not self.episode_buffer:
            return

        # Check if episode achieved any subgoals (progress > 0)
        achieved_progress = [t["info"].get("progress", 0) for t in self.episode_buffer]
        max_progress = max(achieved_progress) if achieved_progress else 0

        if max_progress > 0:
            # Episode made some progress - relabel earlier transitions
            for i, t in enumerate(self.episode_buffer):
                if t["info"].get("progress", 0) < max_progress:
                    # Create HER relabeled transition
                    her_transition = t.copy()
                    her_transition["reward"] = t["reward"] + 2.0  # Bonus for subgoal achievement
                    her_transition["her"] = True
                    self.her_buffer.append(her_transition)

    def sample_her_batch(self, batch_size: int) -> list[dict]:
        """Sample HER transitions for training."""
        if not self.her_buffer:
            return []
        n_her = min(int(batch_size * self.her_ratio), len(self.her_buffer))
        return np.random.choice(self.her_buffer, n_her, replace=False).tolist()


class DenseRewardWrapper(gym.Wrapper):
    """Wrapper that adds WAF anomaly score as dense reward component."""

    def __init__(self, env: gym.Env, scale: float = 0.02):
        super().__init__(env)
        self.scale = scale
        self.last_anomaly_score = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if not isinstance(obs, np.ndarray):
            obs = np.asarray(obs, dtype=np.float32)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not isinstance(obs, np.ndarray):
            obs = np.asarray(obs, dtype=np.float32)

        # Extract anomaly score from info (gateway_score)
        anomaly_score = info.get("gateway_score", 0)

        # Dense reward: negative anomaly score scaled
        # Lower anomaly score = better (closer to bypass)
        if anomaly_score > 0:
            dense_reward = -anomaly_score * self.scale
        else:
            dense_reward = 0.1 * self.scale  # Small bonus for no anomaly

        # Bonus for progress
        progress = info.get("progress", 0)
        if progress > 0:
            dense_reward += progress * 0.5

        # Combine with original reward
        reward += dense_reward

        # Store for logging
        info["dense_reward"] = dense_reward
        info["anomaly_score"] = anomaly_score

        return obs, reward, terminated, truncated, info


def create_env(args: argparse.Namespace) -> gym.Env:
    """Create the Gymnasium environment with all wrappers."""
    scenarios = make_curriculum_scenarios() if args.curriculum else None

    sampler = None
    if scenarios is not None:
        initial_stage = args.curriculum_stage or make_curriculum_stages()[0].name
        sampler = CurriculumScenarioSampler(
            scenarios,
            curriculum_stage=initial_stage,
        )

    # Create target adapter
    target_config = target_config_from_args(args)
    target = create_target(target_config)

    env = APIFuzzerEnv(difficulty=args.difficulty, sampler=sampler, target=target)

    # Apply wrappers in order
    if args.action_masking and args.algorithm == "ppo":
        env = ActionMaskingWrapper(env, FAMILY_ACTION_MASKS)

    if args.dense_reward:
        env = DenseRewardWrapper(env, scale=args.anomaly_reward_scale)

    return env


def train_ppo(env: gym.Env, args: argparse.Namespace, verbose: int) -> Any:
    """Train PPO model with entropy bonus and callbacks."""
    if args.action_masking:
        try:
            from sb3_contrib import MaskablePPO as PPO
        except ImportError as error:
            raise SystemExit(
                "Action masking requires sb3-contrib: pip install -e '.[rl]'"
            ) from error
    else:
        from stable_baselines3 import PPO

    # Wrap for SB3
    env = Monitor(env)
    env = DummyVecEnv([lambda: env])

    # Create callbacks
    callbacks = []

    # Create adaptive curriculum callback if enabled
    if args.adaptive_curriculum and args.difficulty == "hard":
        adaptive_config = AdaptiveCurriculumConfig(
            success_threshold=args.success_threshold,
            min_episodes_per_stage=args.min_episodes_per_stage,
        )
        callbacks.append(AdaptiveCurriculumCallback(
            env.envs[0].unwrapped,
            config=adaptive_config,
            verbose=verbose,
        ))

    # Combine callbacks
    from stable_baselines3.common.callbacks import CallbackList
    callback = CallbackList(callbacks) if callbacks else None

    # Prepare policy kwargs
    policy_kwargs = {"net_arch": [256, 256]}

    # Determine policy class
    if args.multi_task:
        policy_class = make_multi_task_policy(MultiTaskConfig(
                    shared_encoder_dim=args.shared_encoder_dim,
                    difficulty_head_dim=args.head_dim,
                ))
    else:
        policy_class = "MlpPolicy"

    model = PPO(
            policy_class,
            env,
            learning_rate=args.learning_rate,
            n_steps=2048,
            batch_size=64,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.entropy_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            seed=args.seed,
            verbose=verbose,
        )

    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callback)
    return model


def train_dqn(env: gym.Env, args: argparse.Namespace, verbose: int) -> Any:
    """Train DQN model."""
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import CallbackList

    env = Monitor(env)

    # Create callbacks
    callbacks = []

    # Combine callbacks
    callback = CallbackList(callbacks) if callbacks else None

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=min(1_000, max(100, args.timesteps // 20)),
        batch_size=64,
        gamma=0.97,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.35,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        verbose=verbose,
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False, callback=callback)
    return model


def main() -> None:
    args = parse_args()

    # Load config from YAML if provided
    if args.config:
        config = load_config_from_yaml(args.config)
        config = apply_cli_overrides(config, args)
        # Apply config to args
        for field_name in vars(config):
            if hasattr(args, field_name):
                setattr(args, field_name, getattr(config, field_name))
        # Also update target config
        args.target = config.target_mode
        args.base_url = config.base_url
        args.request_timeout = config.request_timeout
        args.audit_log_path = config.audit_log_path
        args.allow_authorized_remote_target = config.allow_authorized_remote_target
    else:
        # Create config from CLI args
        config = ExperimentConfig()
        # Ensure target is set from config
        args.target = config.target_mode
        args.base_url = config.base_url
        args.request_timeout = config.request_timeout
        args.audit_log_path = config.audit_log_path
        args.allow_authorized_remote_target = config.allow_authorized_remote_target

    try:
        from stable_baselines3 import DQN, PPO
        from stable_baselines3.common.env_checker import check_env
    except ImportError as error:
        raise SystemExit(
            "Stable-Baselines3 is required: pip install -e '.[rl]'"
        ) from error

    # Build environment
    raw_env = create_env(args)
    check_env(raw_env, warn=True)

    # Save resolved config if requested
    if args.save_config:
        config = ExperimentConfig()
        for field_name in vars(args):
            if hasattr(config, field_name):
                setattr(config, field_name, getattr(args, field_name))
        save_config_to_yaml(config, args.save_config)

    # Train
    if args.algorithm == "dqn":
        model = train_dqn(raw_env, args, int(args.verbose))
    else:
        model = train_ppo(raw_env, args, int(args.verbose))

    # Save
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    raw_env.close()

    # Evaluate with target config
    target_config = target_config_from_args(args)
    summary = evaluate_policy(
        episodes=args.evaluation_episodes,
        seed=args.seed + 100_000,
        difficulty=args.difficulty,
        model=model,
        target_config=target_config,
    )
    print(f"\nmodel={args.output}")
    print(summary.format())


if __name__ == "__main__":
    main()
