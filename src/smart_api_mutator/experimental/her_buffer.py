"""Custom Rollout Buffer with HER support for MaskablePPO.

WARNING: This implementation is EXPERIMENTAL and not production-ready.

Known issues:
- Incomplete episode processing in _process_episode() (just has 'pass')
- Debug print statements instead of proper logging
- _process_episode() doesn't actually process episodes - just has 'pass'
- add_her_transitions() tries to use predict_values/get_log_prob which may not exist
- Debug print statements in add() and compute_returns_and_advantage()
- May violate on-policy assumptions for PPO
- Does not properly handle action masks for HER transitions
- _process_episode() is incomplete - just has 'pass'

This implementation is kept for research purposes only.
Do not use in production.

This implements a proper RolloutBuffer that:
1. Stores episode transitions
2. After episode completion, generates HER relabeled transitions
3. Recomputes values and log_probs for HER transitions using current policy
4. Computes GAE correctly with mixed original + HER transitions
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generator, Optional

import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.type_aliases import RolloutBufferSamples
from stable_baselines3.common.vec_env import VecNormalize

# Try to import MaskableRolloutBuffer for action masking support
try:
    from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
    BASE_BUFFER: type = MaskableRolloutBuffer
except ImportError:
    from stable_baselines3.common.buffers import RolloutBuffer
    BASE_BUFFER: type = RolloutBuffer

from .scenarios import MutationAction


@dataclass(frozen=True, slots=True)
class HERConfig:
    """Configuration for HER replay."""
    n_sampled_goal: int = 4
    goal_selection_strategy: str = "future"  # "future", "final", "episode"
    min_episode_length: int = 2


class MaskableRolloutBufferWithHER(BASE_BUFFER):
    """
    RolloutBuffer with HER support for on-policy algorithms (MaskablePPO).
    
    This buffer:
    1. Stores transitions during rollout collection
    2. After each episode, generates HER relabeled transitions for achieved subgoals
    3. Recomputes values and log_probs for HER transitions using current policy
    4. Computes GAE correctly with mixed original + HER transitions
    """
    
    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device: torch.device | str = "cpu",
        gae_lambda: float = 1.0,
        gamma: float = 0.99,
        n_envs: int = 1,
        her_config: HERConfig | None = None,
    ):
        # Initialize HER attributes before calling super().__init__() because super().__init__ calls reset()
        self.her_config = her_config or HERConfig()
        self.her_masks = np.zeros(buffer_size, dtype=bool)
        self._episode_start_idx = 0
        self._episode_transitions = []
        self._policy = None  # Will be set by callback
        
        super().__init__(
            buffer_size=buffer_size,
            observation_space=observation_space,
            action_space=action_space,
            device=device,
            gae_lambda=gae_lambda,
            gamma=gamma,
            n_envs=n_envs,
        )
        
        # HER tracking
        self._episode_start_idx = 0
        self._episode_transitions = []
        self._policy = None  # Will be set by callback
        
    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float | np.ndarray,
        episode_start: np.ndarray,
        value: torch.Tensor,
        log_prob: torch.Tensor,
        action_masks: np.ndarray | None = None,
    ) -> None:
        """Add transition to buffer."""
        # DEBUG
        print(f"DEBUG add: reward={reward}, type={type(reward)}, shape={reward.shape if isinstance(reward, np.ndarray) else 'N/A'}")
        # Track episode boundaries
        if episode_start and self.pos > 0:
            # Previous episode ended - process for HER
            self._process_episode()
            self._episode_start_idx = self.pos
            self._episode_transitions = []
        
        # Store HER info if provided
        self._episode_transitions.append({
            "obs": obs.copy(),
            "action": action.copy() if isinstance(action, np.ndarray) else action,
            "reward": float(reward.flat[0]) if isinstance(reward, np.ndarray) else float(reward),
            "episode_start": bool(episode_start),
            "value": float(value.flatten()[0].item()) if isinstance(value, torch.Tensor) else value,
            "log_prob": float(log_prob.flatten()[0].item()) if isinstance(log_prob, torch.Tensor) else log_prob,
            "pos": self.pos,
        })
        
        # Store in base buffers
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = float(reward.flat[0]) if isinstance(reward, np.ndarray) else float(reward)
        self.episode_starts[self.pos] = episode_start
        val = float(value.flatten()[0].item()) if isinstance(value, torch.Tensor) else float(value)
        lp = float(log_prob.flatten()[0].item()) if isinstance(log_prob, torch.Tensor) else float(log_prob)
        print(f"DEBUG add: storing value={val}, type={type(val)}, log_prob={lp}, type={type(lp)}")
        self.values[self.pos] = val
        self.log_probs[self.pos] = lp
        
        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
    
    def set_policy(self, policy) -> None:
        """Set the policy for computing values and log_probs for HER transitions."""
        self._policy = policy
    
    def _process_episode(self) -> None:
        """Process completed episode for HER relabeling."""
        if len(self._episode_transitions) < self.her_config.min_episode_length:
            return
            
        episode_length = len(self._episode_transitions)
        
        # Find achieved subgoals (states with progress > 0)
        achieved_states = []
        for i, t in enumerate(self._episode_transitions):
            # We need to check info from the original env step
            # Since we don't store info here, we check if progress was made
            # by looking at the original transition's reward or position
            pass
        
        # For HER, we need the action history and progress from the environment
        # This is stored in the callback's episode buffer, not here
        # The callback will call _generate_her_transitions after processing
        pass
    
    def add_her_transitions(
        self,
        her_transitions: list[dict],
    ) -> None:
        """
        Add HER relabeled transitions to the buffer.
        
        Args:
            her_transitions: List of dicts with obs, action, reward, done, next_obs
        """
        if self._policy is None:
            return
        
        for ht in her_transitions:
            if self.pos >= self.buffer_size:
                return
            
            pos = self.pos
            
            # Store the HER transition
            self.observations[pos] = ht["obs"]
            self.actions[pos] = np.array([ht["action"]])
            self.rewards[pos] = float(ht["reward"].item()) if isinstance(ht["reward"], np.ndarray) else float(ht["reward"])
            self.episode_starts[pos] = False  # Not episode start
            self.her_masks[pos] = True
            
            # Compute value and log_prob using current policy
            with torch.no_grad():
                obs_tensor = torch.tensor(ht["obs"], device=self.device).unsqueeze(0)
                action_tensor = torch.tensor([ht["action"]], device=self.device)
                
                # Get value and log_prob from policy
                value = self._policy.predict_values(obs_tensor)
                log_prob = self._policy.get_log_prob(obs_tensor, action_tensor)
                
                self.values[pos] = value.item()
                self.log_probs[pos] = log_prob.item()
            
            # Episode start is False for HER transitions (continuation)
            self.episode_starts[pos] = 0.0
            
            self.pos += 1
            if self.pos == self.buffer_size:
                self.full = True
    
    def compute_returns_and_advantage(
        self,
        last_values: torch.Tensor,
        dones: np.ndarray,
    ) -> None:
        """
        Compute returns and advantages using GAE.
        
        Handles both original and HER transitions correctly.
        """
        # Convert to numpy
        last_values_np = last_values.cpu().numpy().flatten()
        dones_np = dones.astype(np.float32)
        
        # Get actual number of steps
        n_steps = self.buffer_size if self.full else self.pos
        
        # Create arrays for computation
        rewards = self.rewards[:n_steps]
        values = self.values[:n_steps]
        episode_starts = self.episode_starts[:n_steps]
        
        # DEBUG: Check for non-scalar elements
        for i, r in enumerate(rewards):
            if isinstance(r, np.ndarray):
                print(f"DEBUG: rewards[{i}] is array: {r}, shape: {r.shape}")
                rewards[i] = float(r.flat[0]) if isinstance(r, np.ndarray) else float(r)
        for i, v in enumerate(values):
            if isinstance(v, np.ndarray):
                print(f"DEBUG: values[{i}] is array: {v}, shape: {v.shape}")
                values[i] = float(v.flat[0]) if isinstance(v, np.ndarray) else float(v)
        
        # Append bootstrap values
        values = np.append(values, last_values_np[-1])
        episode_starts = np.append(episode_starts, dones[-1])
        
        # GAE computation
        advantages = np.zeros(n_steps, dtype=np.float32)
        last_gae = 0.0
        
        for step in reversed(range(n_steps)):
            if step == n_steps - 1:
                next_non_terminal = 1.0 - episode_starts[step + 1]
                next_value = values[step + 1]
            else:
                next_non_terminal = 1.0 - episode_starts[step + 1]
                next_value = values[step + 1]
            
            delta = rewards[step] + self.gamma * next_value * next_non_terminal - values[step]
            advantages[step] = last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
        
        # Returns = advantages + values
        returns = advantages + values[:n_steps]
        
        # Store
        self.advantages[:n_steps] = advantages
        self.returns[:n_steps] = returns
    
    def get(self, batch_size: Optional[int] = None) -> Generator[RolloutBufferSamples, None, None]:
        """Yield batches of data."""
        n_steps = self.buffer_size if self.full else self.pos
        
        indices = np.random.permutation(n_steps)
        
        if batch_size is None:
            batch_size = n_steps
            
        for start in range(0, n_steps, batch_size):
            end = min(start + batch_size, n_steps)
            batch_indices = indices[start:end]
            
            yield RolloutBufferSamples(
                observations=torch.tensor(self.observations[batch_indices], device=self.device),
                actions=torch.tensor(self.actions[batch_indices], device=self.device),
                old_values=torch.tensor(self.values[batch_indices], device=self.device),
                old_log_prob=torch.tensor(self.log_probs[batch_indices], device=self.device),
                advantages=torch.tensor(self.advantages[batch_indices], device=self.device),
                returns=torch.tensor(self.returns[batch_indices], device=self.device),
            )
    
    def reset(self) -> None:
        super().reset()
        self.her_masks.fill(False)
        self._episode_start_idx = 0
        self._episode_transitions = []


def make_her_rollout_buffer(
    buffer_size: int,
    observation_space,
    action_space,
    device: torch.device | str = "cpu",
    gae_lambda: float = 1.0,
    gamma: float = 0.99,
    n_envs: int = 1,
    her_config: HERConfig | None = None,
) -> MaskableRolloutBufferWithHER:
    """Factory to create HER-enabled rollout buffer."""
    return MaskableRolloutBufferWithHER(
        buffer_size=buffer_size,
        observation_space=observation_space,
        action_space=action_space,
        device=device,
        gae_lambda=gae_lambda,
        gamma=gamma,
        n_envs=n_envs,
        her_config=her_config,
    )
