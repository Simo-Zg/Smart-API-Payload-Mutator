"""Reward ablation experiment runner.

Compares different reward configurations:
- Current shaped reward (anomaly_reward_scale=0.02 + curriculum)
- Sparse reward (feedback_scale=0.0, no dense shaping)
- Random policy baseline
- Optional heuristic baseline
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig
from .environment import APIFuzzerEnv
from .scenarios import default_scenarios
from .target_factory import TargetFactoryConfig, create_target
from .train_curriculum import create_env

logger = logging.getLogger(__name__)


@dataclass
class AblationResult:
    """Result of a single ablation experiment."""

    config_name: str
    algorithm: str
    timesteps: int
    difficulty: str
    seed: int

    # Metrics
    verified_objective_rate: float
    waf_bypass_rate: float
    mean_return: float
    median_return: float
    mean_steps: float
    median_steps: float
    unique_successful_payloads: int
    unique_successful_sequences: int
    scenario_coverage: float
    steps_to_success_mean: float
    steps_to_success_median: float

    # Per-family results
    results_by_family: dict[str, dict[str, float]]
    results_by_difficulty: dict[str, dict[str, float]]

    # Raw data
    episode_returns: list[float]
    episode_steps: list[int]
    episode_successes: list[bool]
    episode_scenarios: list[str]

    # Metadata
    timestamp: str
    git_commit: str
    training_time_seconds: float
    model_path: str


class AblationExperimentRunner:
    """Runs reward ablation experiments with matched scenarios, seeds, and budgets."""

    def __init__(
        self,
        output_dir: str | Path,
        base_config: ExperimentConfig,
        seeds: list[int],
        episodes_per_scenario: int = 5,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base_config = base_config
        self.seeds = seeds
        self.episodes_per_scenario = episodes_per_scenario

    def _create_args_for_variant(self, variant_name: str) -> argparse.Namespace:
        """Create argparse.Namespace for a variant."""
        config = self.base_config
        base_dict = asdict(config)

        if variant_name == "shaped":
            # Current shaped reward (default)
            base_dict.update(
                {
                    "dense_reward": True,
                    "anomaly_reward_scale": 0.02,
                    "curriculum": True,
                    "adaptive_curriculum": True,
                    "entropy_coef": 0.05,
                    "action_masking": True,
                }
            )
        elif variant_name == "sparse":
            # Sparse reward baseline
            base_dict.update(
                {
                    "dense_reward": False,
                    "anomaly_reward_scale": 0.0,
                    "curriculum": False,
                    "adaptive_curriculum": False,
                    "entropy_coef": 0.05,
                    "action_masking": True,
                }
            )
        elif variant_name == "sparse_curriculum":
            # Sparse with curriculum only
            base_dict.update(
                {
                    "dense_reward": False,
                    "anomaly_reward_scale": 0.0,
                    "curriculum": True,
                    "adaptive_curriculum": True,
                    "entropy_coef": 0.05,
                    "action_masking": True,
                }
            )
        elif variant_name == "no_entropy":
            # No entropy bonus
            base_dict.update(
                {
                    "dense_reward": True,
                    "anomaly_reward_scale": 0.02,
                    "curriculum": True,
                    "adaptive_curriculum": True,
                    "entropy_coef": 0.0,
                    "action_masking": True,
                }
            )
        elif variant_name == "no_masking":
            # No action masking
            base_dict.update(
                {
                    "dense_reward": True,
                    "anomaly_reward_scale": 0.02,
                    "curriculum": True,
                    "adaptive_curriculum": True,
                    "entropy_coef": 0.05,
                    "action_masking": False,
                }
            )
        else:
            raise ValueError(f"Unknown variant: {variant_name}")

        base_dict["output"] = Path(f"models/ablation_{variant_name}_seed{self.seeds[0]}.zip")
        # Add target args
        base_dict.update(
            {
                "target": "simulated",
                "base_url": "http://127.0.0.1:8080",
                "request_timeout": 10.0,
                "audit_log_path": Path("logs/coraza/audit.jsonl"),
                "allow_authorized_remote_target": False,
            }
        )
        return argparse.Namespace(**base_dict)

    def _train_model(self, args: argparse.Namespace, seed: int) -> tuple[Any, str]:
        """Train a model with given args and return model path."""
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv

        # Create environment
        raw_env = create_env(args)
        check_env(raw_env, warn=True)
        env = Monitor(raw_env)
        env = DummyVecEnv([lambda: env])

        # Train
        if args.action_masking:
            try:
                from sb3_contrib import MaskablePPO as PPO
            except ImportError as error:
                raise SystemExit(
                    "Action masking requires sb3-contrib: pip install -e '.[rl]'"
                ) from error
        else:
            from stable_baselines3 import PPO

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.entropy_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            policy_kwargs={"net_arch": [256, 256]},
            seed=seed,
            verbose=0,
        )

        model.learn(total_timesteps=args.timesteps, progress_bar=False)

        # Save model
        model_path = Path(args.output)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)
        env.close()

        return model, str(model_path)

    def _evaluate_model(
        self, model: Any, config: argparse.Namespace, seeds: list[int]
    ) -> dict[str, Any]:
        """Evaluate model across seeds and scenarios."""
        # Select scenarios based on difficulty
        if config.difficulty == "mixed":
            scenarios = default_scenarios()
        else:
            scenarios = [s for s in default_scenarios() if s.difficulty.value == config.difficulty]

        results = {
            "episode_returns": [],
            "episode_steps": [],
            "episode_successes": [],
            "episode_scenarios": [],
            "returns_by_family": {},
            "returns_by_difficulty": {},
            "steps_by_family": {},
            "steps_by_difficulty": {},
            "successes_by_family": {},
            "successes_by_difficulty": {},
        }

        use_action_masks = (
            hasattr(model, "predict") and "action_masks" in model.predict.__code__.co_varnames
        )

        target_config = TargetFactoryConfig(mode="simulated")

        for scenario in scenarios:
            for seed_offset, seed in enumerate(seeds):
                env = APIFuzzerEnv(
                    difficulty=config.difficulty, target=create_target(target_config, scenario)
                )
                obs, info = env.reset(seed=seed + seed_offset * 1000)
                env.action_space.seed(seed + seed_offset * 1000)

                terminated = truncated = False
                episode_return = 0.0
                steps = 0

                while not (terminated or truncated):
                    if use_action_masks:
                        action_masks = env.action_masks()
                        action, _ = model.predict(
                            obs, deterministic=True, action_masks=action_masks
                        )
                    else:
                        action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(int(action))
                    episode_return += reward
                    steps += 1

                success = bool(info.get("verified_success", False))

                results["episode_returns"].append(episode_return)
                results["episode_steps"].append(steps)
                results["episode_successes"].append(success)
                results["episode_scenarios"].append(scenario.scenario_id)

                family = scenario.challenge_family
                diff = scenario.difficulty.value

                for cat, subkey, val in [
                    ("returns_by_family", family, episode_return),
                    ("returns_by_difficulty", diff, episode_return),
                    ("steps_by_family", family, steps),
                    ("steps_by_difficulty", diff, steps),
                    ("successes_by_family", family, success),
                    ("successes_by_difficulty", diff, success),
                ]:
                    if cat not in results:
                        results[cat] = {}
                    if subkey not in results[cat]:
                        results[cat][subkey] = []
                    results[cat][subkey].append(val)

                env.close()

        return results

    def _compute_metrics(self, results: dict[str, Any]) -> dict[str, float | int]:
        """Compute aggregate metrics from raw results."""
        returns = results["episode_returns"]
        steps = results["episode_steps"]
        successes = results["episode_successes"]

        metrics = {
            "verified_objective_rate": sum(successes) / len(successes) if successes else 0.0,
            "mean_return": float(np.mean(returns)) if returns else 0.0,
            "median_return": float(np.median(returns)) if returns else 0.0,
            "mean_steps": float(np.mean(steps)) if steps else 0.0,
            "median_steps": float(np.median(steps)) if steps else 0.0,
        }

        # WAF bypass rate (simplified - same as success for now)
        metrics["waf_bypass_rate"] = metrics["verified_objective_rate"]

        # Unique successful payloads/sequences - simplified
        metrics["unique_successful_payloads"] = 0
        metrics["unique_successful_sequences"] = 0

        # Scenario coverage
        scenarios_tested = set(results.get("episode_scenarios", []))
        metrics["scenario_coverage"] = len(scenarios_tested) / 10  # 10 total scenarios

        # Steps to success
        success_steps = [s for s, succ in zip(steps, successes, strict=False) if succ]
        if success_steps:
            metrics["steps_to_success_mean"] = float(np.mean(success_steps))
            metrics["steps_to_success_median"] = float(np.median(success_steps))
        else:
            metrics["steps_to_success_mean"] = 0.0
            metrics["steps_to_success_median"] = 0.0

        return metrics

    def _get_git_commit(self) -> str:
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass
        return "unknown"

    def run_ablation(self, variant_name: str) -> AblationResult:
        """Run a single ablation variant."""
        args = self._create_args_for_variant(variant_name)
        logger.info(f"Running ablation: {variant_name}")

        # Train model (using first seed for training)
        train_seed = self.seeds[0]
        start_time = time.time()
        model, model_path = self._train_model(args, train_seed)

        # Evaluate across all seeds
        results = self._evaluate_model(model, args, self.seeds)
        training_time = time.time() - start_time

        metrics = self._compute_metrics(results)

        return AblationResult(
            config_name=variant_name,
            algorithm="ppo",
            timesteps=self.base_config.timesteps,
            difficulty=self.base_config.difficulty,
            seed=self.seeds[0],
            training_time_seconds=training_time,
            timestamp=datetime.now(timezone.utc).isoformat(),
            git_commit=self._get_git_commit(),
            model_path=model_path,
            unique_successful_payloads=int(metrics.get("unique_successful_payloads", 0)),
            unique_successful_sequences=int(metrics.get("unique_successful_sequences", 0)),
            verified_objective_rate=metrics["verified_objective_rate"],
            waf_bypass_rate=metrics["waf_bypass_rate"],
            mean_return=metrics["mean_return"],
            median_return=metrics["median_return"],
            mean_steps=metrics["mean_steps"],
            median_steps=metrics["median_steps"],
            scenario_coverage=metrics["scenario_coverage"],
            steps_to_success_mean=metrics["steps_to_success_mean"],
            steps_to_success_median=metrics["steps_to_success_median"],
            results_by_family={
                k: {"mean_return": float(np.mean(v))}
                for k, v in results.get("returns_by_family", {}).items()
            },
            results_by_difficulty={
                k: {"mean_return": float(np.mean(v))}
                for k, v in results.get("returns_by_difficulty", {}).items()
            },
            episode_returns=results["episode_returns"],
            episode_steps=results["episode_steps"],
            episode_successes=results["episode_successes"],
            episode_scenarios=results["episode_scenarios"],
        )

    def run_all(self, variants: list[str]) -> list[AblationResult]:
        """Run all ablation variants."""
        results = []
        for variant in variants:
            result = self.run_ablation(variant)
            results.append(result)
            self._save_result(result)
        return results

    def _save_result(self, result: AblationResult) -> None:
        """Save individual result to JSONL."""
        output_path = self.output_dir / "ablation_results.jsonl"
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(result)) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reward ablation experiments")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["shaped", "sparse", "sparse_curriculum", "no_entropy", "no_masking"],
    )
    parser.add_argument("--timesteps", type=int, default=80000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--output-dir", type=Path, default=Path("results/ablation"))
    parser.add_argument("--episodes-per-scenario", type=int, default=5)
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    base_config = ExperimentConfig(timesteps=args.timesteps, difficulty=args.difficulty)

    runner = AblationExperimentRunner(
        output_dir=args.output_dir,
        base_config=base_config,
        seeds=args.seeds,
        episodes_per_scenario=args.episodes_per_scenario,
    )

    results = runner.run_all(args.variants)

    # Print summary
    print("\n=== Ablation Results Summary ===")
    for r in results:
        print(
            f"{r.config_name:20s} | Success: {r.verified_objective_rate:.1%} | Return: {r.mean_return:.3f} | Steps: {r.mean_steps:.1f}"
        )


if __name__ == "__main__":
    main()
