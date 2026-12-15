"""Train the initial Stable-Baselines3 DQN policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from .environment import APIFuzzerEnv
from .evaluate import evaluate_policy
from .scenarios import Difficulty
from .target_factory import TargetFactoryConfig, add_target_args, target_config_from_args, create_target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--difficulty", choices=tuple(item.value for item in Difficulty))
    parser.add_argument("--output", type=Path, default=Path("models/dqn_api_mutator"))
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable Stable-Baselines3 training logs",
    )
    add_target_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from stable_baselines3 import DQN
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.monitor import Monitor
    except ImportError as error:
        raise SystemExit(
            "Stable-Baselines3 is required: pip install -e '.[rl]'"
        ) from error

    # Create target adapter
    target_config = target_config_from_args(args)
    target = create_target(target_config)

    raw_env = APIFuzzerEnv(difficulty=args.difficulty, target=target)
    check_env(raw_env, warn=True)
    env = Monitor(raw_env)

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
        verbose=int(args.verbose),
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    env.close()

    summary = evaluate_policy(
        episodes=args.evaluation_episodes,
        seed=args.seed + 100_000,
        difficulty=args.difficulty,
        model=model,
    )
    print(f"model={args.output}")
    print(summary.format())


if __name__ == "__main__":
    main()

