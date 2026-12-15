"""Adaptive curriculum learning that auto-advances stages based on success rate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import logging
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .curriculum import CurriculumStage, CurriculumScenarioSampler, make_curriculum_stages

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AdaptiveCurriculumConfig:
    """Configuration for adaptive curriculum learning."""
    success_threshold: float = 0.7  # Advance when success rate exceeds this
    min_episodes_per_stage: int = 100  # Minimum episodes before considering advance
    window_size: int = 50  # Rolling window for success rate calculation
    max_stages: int = 8  # Maximum number of curriculum stages
    evaluate_every: int = 10  # Check for advancement every N episodes


class AdaptiveCurriculumCallback(BaseCallback):
    """
    Callback that automatically advances curriculum stages based on success rate.
    
    Monitors episode success rate and advances to the next curriculum stage
    when the success rate exceeds a threshold for a minimum number of episodes.
    """
    
    def __init__(
        self,
        env: Any,
        config: AdaptiveCurriculumConfig | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.config = config or AdaptiveCurriculumConfig()
        self.env = env
        
        # Get curriculum stages
        self.stages = list(make_curriculum_stages())
        self.current_stage_idx = 0
        
        # Episode tracking
        self.episode_successes = []
        self.episodes_since_check = 0
        self.total_episodes = 0
        
        # Find the environment's sampler
        self._sampler = None
    
    def _on_training_start(self) -> None:
        """Initialize the sampler reference."""
        # Find the CurriculumScenarioSampler in the environment
        env_unwrapped = self.env
        while hasattr(env_unwrapped, "env"):
            env_unwrapped = env_unwrapped.env
        
        if hasattr(env_unwrapped, "sampler") and isinstance(env_unwrapped.sampler, CurriculumScenarioSampler):
            self._sampler = env_unwrapped.sampler
    
    def _on_step(self) -> bool:
        # Check if episode ended
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        
        if dones is None or infos is None:
            return True
        
        # Handle both vectorized and single env
        if isinstance(dones, (list, np.ndarray)):
            done = dones[0] if len(dones) > 0 else False
            info = infos[0] if len(infos) > 0 else {}
        else:
            done = bool(dones)
            info = infos
        
        if done:
            self._on_episode_end(info)
        
        return True
    
    def _on_episode_end(self, info: dict) -> None:
        """Process completed episode."""
        self.total_episodes += 1
        self.episodes_since_check += 1
        
        # Record success
        success = bool(info.get("verified_success", False))
        self.episode_successes.append(success)
        
        # Keep rolling window
        if len(self.episode_successes) > self.config.window_size:
            self.episode_successes.pop(0)
        
        # Check for curriculum advancement
        if self.episodes_since_check >= self.config.evaluate_every:
            self._check_advancement()
            self.episodes_since_check = 0
    
    def _check_advancement(self) -> None:
        """Check if we should advance to the next curriculum stage."""
        if self.current_stage_idx >= len(self.stages) - 1:
            # Already at final stage
            return
        
        if len(self.episode_successes) < self.config.min_episodes_per_stage:
            return
        
        success_rate = sum(self.episode_successes) / len(self.episode_successes)
        
        if success_rate >= self.config.success_threshold:
            # Advance to next stage
            self.current_stage_idx += 1
            new_stage = self.stages[self.current_stage_idx]
            
            if self._sampler:
                self._sampler.set_stage(new_stage.name)
            
            if self.verbose > 0:
                logger.info(
                    "\n%s\nADAPTIVE CURRICULUM ADVANCED: %s\n  Success rate: %.1f%%\n  Episodes: %d\n  Stage %d/%d\n  Feedback scale: %s\n%s",
                    "=" * 60,
                    new_stage.name,
                    success_rate * 100,
                    len(self.episode_successes),
                    self.current_stage_idx + 1,
                    len(self.stages),
                    new_stage.feedback_scale,
                    "=" * 60,
                )
            
            # Reset episode tracking for new stage
            self.episode_successes.clear()


def make_adaptive_curriculum_callback(
    env: Any,
    config: AdaptiveCurriculumConfig | None = None,
    verbose: int = 0,
) -> BaseCallback:
    """Factory to create adaptive curriculum callback."""
    return AdaptiveCurriculumCallback(env, config, verbose)