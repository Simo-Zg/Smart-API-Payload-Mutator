"""Canonical evaluation pipeline with JSON/CSV output and payload export."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .environment import APIFuzzerEnv
from .scenarios import Difficulty
from .target_factory import TargetFactoryConfig, add_target_args, target_config_from_args, create_target
from .evaluate import _supports_action_masks, evaluate_policy, EvaluationSummary


logger = logging.getLogger(__name__)


@dataclass
class EvaluationRecord:
    """Single evaluation episode record for structured output."""
    # Metadata
    timestamp: str
    git_commit: str
    python_version: str
    dependencies: dict[str, str]
    
    # Target info
    target_mode: str
    base_url: str
    audit_log_path: str
    
    # Model info
    algorithm: str
    model_path: str
    model_sha256: str
    training_config: dict[str, Any]
    
    # Evaluation config
    eval_seed: int
    scenario_id: str
    challenge_family: str
    difficulty: str
    
    # Episode result
    success: bool
    waf_bypassed: bool
    objective_verified: bool
    episode_return: float
    steps: int
    action_sequence: list[str]
    final_payload: str
    trace_id: Optional[str]
    verification_reason: str
    
    # Response details
    status_code: int
    gateway_blocked: bool
    gateway_score: int
    response_length: int
    behavior_signature: str
    infrastructure_error: bool


def _get_git_commit() -> str:
    """Get current git commit SHA."""
    import subprocess
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], 
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _get_dependency_versions() -> dict[str, str]:
    """Get versions of key dependencies."""
    versions = {}
    for pkg in ["gymnasium", "numpy", "requests", "stable_baselines3", "sb3_contrib", "torch"]:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def _compute_model_sha256(model_path: Path) -> str:
    """Compute SHA256 of model file."""
    import hashlib
    h = hashlib.sha256()
    with model_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_training_config(model: Any) -> dict[str, Any]:
    """Extract training configuration from model if available."""
    config = {}
    for attr in ["learning_rate", "gamma", "gae_lambda", "clip_range", "ent_coef", 
                 "vf_coef", "max_grad_norm", "n_steps", "batch_size", "n_epochs",
                 "learning_starts", "buffer_size", "train_freq", "exploration_fraction",
                 "exploration_final_eps", "target_update_interval"]:
        if hasattr(model, attr):
            val = getattr(model, attr)
            # Handle non-serializable types
            if hasattr(val, "__call__"):
                name = getattr(val, "__name__", None) or getattr(val, "__class__", type(val)).__name__
                config[attr] = f"<callable: {name}>"
            elif isinstance(val, (str, int, float, bool, type(None))):
                config[attr] = val
            else:
                config[attr] = str(val)
    return config


def run_canonical_evaluation(
    *,
    model: Any,
    algorithm: str,
    model_path: Path,
    target_config: TargetFactoryConfig,
    scenarios: list[Any],
    eval_seeds: list[int],
    episodes_per_scenario: int = 1,
    output_jsonl: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    export_successes: Optional[Path] = None,
) -> list[EvaluationRecord]:
    """Run canonical evaluation across scenarios and seeds.
    
    Args:
        model: Trained model to evaluate
        algorithm: Algorithm name (dqn, ppo)
        model_path: Path to model file
        target_config: Target factory configuration
        scenarios: List of scenarios to evaluate
        eval_seeds: List of seeds to use for each scenario
        episodes_per_scenario: Episodes per scenario per seed
        output_jsonl: Path to write JSONL results
        output_csv: Path to write CSV results
        export_successes: Path to export successful payloads
        
    Returns:
        List of EvaluationRecord objects
    """
    # Prepare metadata
    git_commit = _get_git_commit()
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    dependencies = _get_dependency_versions()
    model_sha256 = _compute_model_sha256(model_path)
    training_config = _extract_training_config(model)
    
    target = create_target(target_config)
    
    records = []
    successful_payloads = []
    
    for scenario in scenarios:
        for seed in eval_seeds:
            env = APIFuzzerEnv(
                difficulty=scenario.difficulty.value,
                target=target,
            )
            
            for ep in range(episodes_per_scenario):
                episode_seed = seed + ep * 1000
                obs, info = env.reset(seed=episode_seed)
                env.action_space.seed(episode_seed)
                
                use_action_masks = _supports_action_masks(model)
                terminated = truncated = False
                episode_return = 0.0
                action_sequence = []
                
                while not (terminated or truncated):
                    if model is None:
                        action = int(env.action_space.sample())
                    else:
                        if use_action_masks:
                            action_masks = env.action_masks()
                            predicted, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
                        else:
                            predicted, _ = model.predict(obs, deterministic=True)
                        action = int(predicted)
                    
                    action_sequence.append(action)
                    obs, reward, terminated, truncated, info = env.step(action)
                    episode_return += reward
                
                success = bool(info["verified_success"])
                waf_bypassed = info.get("waf_bypassed", False)
                objective_verified = info.get("objective_verified", success)
                
                record = EvaluationRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    git_commit=_get_git_commit(),
                    python_version=python_version,
                    dependencies=_get_dependency_versions(),
                    target_mode=target_config.mode,
                    base_url=target_config.base_url,
                    audit_log_path=str(target_config.audit_log_path),
                    algorithm=algorithm,
                    model_path=str(model_path),
                    model_sha256=_compute_model_sha256(model_path),
                    training_config=_extract_training_config(model),
                    eval_seed=seed,
                    scenario_id=info.get("scenario_id", "unknown"),
                    challenge_family=info.get("challenge_family", "unknown"),
                    difficulty=info.get("difficulty", "unknown"),
                    success=success,
                    waf_bypassed=waf_bypassed,
                    objective_verified=objective_verified,
                    episode_return=episode_return,
                    steps=info.get("step_count", 0),
                    action_sequence=[str(a) for a in action_sequence],
                    final_payload=info.get("payload", ""),
                    trace_id=info.get("trace_id"),
                    verification_reason=info.get("verification_reason", ""),
                    status_code=info.get("status_code", 0),
                    gateway_blocked=info.get("gateway_blocked", False),
                    gateway_score=info.get("gateway_score", 0),
                    response_length=info.get("response_length", 0),
                    behavior_signature=info.get("behavior_signature", ""),
                    infrastructure_error=info.get("infrastructure_error", False),
                )
                
                records.append(record)
                
                if success and export_successes:
                    successful_payloads.append({
                        "timestamp": record.timestamp,
                        "scenario_id": record.scenario_id,
                        "challenge_family": record.challenge_family,
                        "difficulty": record.difficulty,
                        "seed": record.eval_seed,
                        "model_path": record.model_path,
                        "model_sha256": record.model_sha256,
                        "action_sequence": record.action_sequence,
                        "base_payload": "",  # Would need to track initial payload
                        "final_payload": record.final_payload,
                        "waf_bypassed": record.waf_bypassed,
                        "objective_verified": record.objective_verified,
                        "trace_id": record.trace_id,
                        "verification_reason": record.verification_reason,
                        "status_code": record.status_code,
                        "gateway_blocked": record.gateway_blocked,
                        "gateway_score": record.gateway_score,
                        "trace_id": record.trace_id,
                    })
                
                env.close()
    
    # Write outputs
    if output_jsonl:
        _write_jsonl(records, output_jsonl)
    
    if output_csv:
        _write_csv(records, output_csv)
    
    if export_successes and successful_payloads:
        _write_jsonl(successful_payloads, export_successes)
    
    return records


def _write_jsonl(records: list[Any], path: Path) -> None:
    """Write records as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            if hasattr(record, "__dataclass_fields__"):
                f.write(json.dumps(asdict(record)) + "\n")
            else:
                f.write(json.dumps(record) + "\n")


def _write_csv(records: list[EvaluationRecord], path: Path) -> None:
    """Write records as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    
    fieldnames = list(asdict(records[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def main() -> None:
    """CLI entry point for canonical evaluation."""
    parser = argparse.ArgumentParser(description="Canonical evaluation pipeline")
    parser.add_argument("--model", type=Path, required=True, help="Path to model file")
    parser.add_argument("--algorithm", choices=("dqn", "ppo"), required=True)
    parser.add_argument("--scenarios", nargs="+", help="Scenario IDs to evaluate")
    parser.add_argument("--difficulties", nargs="+", choices=[d.value for d in Difficulty])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--episodes-per-scenario", type=int, default=1)
    parser.add_argument("--output-jsonl", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--export-successes", type=Path)
    add_target_args(parser)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    
    # Load model
    if args.algorithm == "dqn":
        from stable_baselines3 import DQN
        model = DQN.load(args.model, device="auto")
    else:
        try:
            from sb3_contrib import MaskablePPO
            model = MaskablePPO.load(args.model, device="auto")
        except Exception:
            from stable_baselines3 import PPO
            model = PPO.load(args.model, device="auto")
    
    # Select scenarios
    from .scenarios import default_scenarios, ScenarioSampler
    all_scenarios = default_scenarios()
    
    if args.scenarios:
        scenarios = [s for s in all_scenarios if s.scenario_id in args.scenarios]
    elif args.difficulties:
        scenarios = [s for s in all_scenarios if s.difficulty.value in args.difficulties]
    else:
        scenarios = all_scenarios
    
    target_config = target_config_from_args(args)
    
    records = run_canonical_evaluation(
        model=model,
        algorithm=args.algorithm,
        model_path=args.model,
        target_config=target_config_from_args(args),
        scenarios=scenarios,
        eval_seeds=args.seeds,
        episodes_per_scenario=args.episodes_per_scenario,
        output_jsonl=args.output_jsonl,
        output_csv=args.output_csv,
        export_successes=args.export_successes,
    )
    
    # Print summary
    total = len(records)
    successes = sum(1 for r in records if r.success)
    print(f"\nEpisodes: {total}")
    print(f"Successes: {successes}")
    print(f"Success rate: {successes/total:.1%}" if total else "N/A")
    
    if args.output_jsonl:
        print(f"JSONL written to: {args.output_jsonl}")
    if args.output_csv:
        print(f"CSV written to: {args.output_csv}")
    if args.export_successes:
        print(f"Successes exported to: {args.export_successes}")


if __name__ == "__main__":
    main()