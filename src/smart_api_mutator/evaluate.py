"""Evaluate a random policy or a saved DQN/PPO checkpoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .environment import APIFuzzerEnv
from .scenarios import Difficulty


@dataclass(slots=True)
class EvaluationSummary:
    episodes: int
    successes: int
    returns: list[float]
    steps: list[int]
    by_difficulty: dict[str, list[bool]]

    def format(self) -> str:
        rate = self.successes / self.episodes if self.episodes else 0.0
        lines = [
            f"episodes={self.episodes}",
            f"successes={self.successes}",
            f"success_rate={rate:.1%}",
            f"mean_return={np.mean(self.returns):.3f}",
            f"mean_steps={np.mean(self.steps):.2f}",
        ]
        for difficulty, outcomes in sorted(self.by_difficulty.items()):
            lines.append(
                f"{difficulty}_success_rate={sum(outcomes) / len(outcomes):.1%}"
            )
        return "\n".join(lines)


def evaluate_policy(
    *,
    episodes: int,
    seed: int,
    difficulty: Difficulty | str | None,
    model: Any | None = None,
) -> EvaluationSummary:
    env = APIFuzzerEnv(difficulty=difficulty)
    successes = 0
    returns: list[float] = []
    steps: list[int] = []
    by_difficulty: dict[str, list[bool]] = defaultdict(list)
    
    # Check if model supports action masking (MaskablePPO)
    use_action_masks = hasattr(model, "predict") and "action_masks" in model.predict.__code__.co_varnames if model else False

    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        env.action_space.seed(seed + episode)
        terminated = truncated = False
        episode_return = 0.0
        while not (terminated or truncated):
            if model is None:
                action = int(env.action_space.sample())
            else:
                if use_action_masks:
                    action_masks = env.action_masks()
                    predicted, _ = model.predict(observation, deterministic=True, action_masks=action_masks)
                else:
                    predicted, _ = model.predict(observation, deterministic=True)
                action = int(predicted)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += reward

        success = bool(info["verified_success"])
        successes += int(success)
        returns.append(episode_return)
        steps.append(int(info["step_count"]))
        by_difficulty[str(info["difficulty"])].append(success)

    env.close()
    return EvaluationSummary(
        episodes=episodes,
        successes=successes,
        returns=returns,
        steps=steps,
        by_difficulty=dict(by_difficulty),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("random", "dqn", "ppo"), default="random")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--difficulty", choices=tuple(item.value for item in Difficulty))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = None
    if args.policy in ("dqn", "ppo"):
        if args.model is None:
            raise SystemExit("--model is required when --policy=dqn or --policy=ppo")
        try:
            from stable_baselines3 import DQN, PPO
            from sb3_contrib import MaskablePPO
        except ImportError as error:
            raise SystemExit(
                "Stable-Baselines3 is required: pip install -e '.[rl]'"
            ) from error
        
        # Try to load as MaskablePPO first (for action masking models), then fall back
        try:
            model = MaskablePPO.load(args.model, device="auto")
        except Exception as e:
            print(f"MaskablePPO load failed: {e}, trying PPO/DQN...")
            model_class = DQN if args.policy == "dqn" else PPO
            model = model_class.load(args.model, device="auto")

    summary = evaluate_policy(
        episodes=args.episodes,
        seed=args.seed,
        difficulty=args.difficulty,
        model=model,
    )
    print(summary.format())


if __name__ == "__main__":
    main()

