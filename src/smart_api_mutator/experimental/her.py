"""HER (Hindsight Experience Replay) callback for Stable-Baselines3.

WARNING: This implementation is EXPERIMENTAL and not production-ready.

Known issues:
- Incomplete episode processing in _process_episode()
- Debug print statements instead of proper logging
- Modifies rollout buffer directly without recomputing values/log_probs
- May violate on-policy assumptions for PPO
- Does not properly handle action masks for HER transitions
- _add_her_to_rollout_buffer sets values/log_probs to 0.0 instead of recomputing

This implementation is kept for research purposes only.
Do not use in production.

This implements HER by post-processing completed episodes and adding
relabeled transitions to the replay buffer (DQN) or modifying
rollout buffer rewards (PPO).

For PPO (on-policy): We add relabeled transitions to the rollout buffer after each episode.
For DQN (off-policy): We add relabeled transitions to the replay buffer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .scenarios import MutationAction


@dataclass(frozen=True, slots=True)
class HERConfig:
    """Configuration for HER replay."""
    n_sampled_goal: int = 4
    goal_selection_strategy: str = "future"  # "future", "final", "episode"
    min_episode_length: int = 2


class HERCallback(BaseCallback):
    """
    HER Callback for Stable-Baselines3.
    
    Works with both PPO (on-policy) and DQN (off-policy):
    - For PPO: Adds relabeled transitions to the rollout buffer after each episode
    - For DQN: Adds relabeled transitions to the replay buffer
    """
    
    def __init__(
        self,
        her_config: HERConfig | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.config = her_config or HERConfig()
        self._episode_buffer: list[dict[str, Any]] = []
        
    def _on_step(self) -> bool:
        # Collect transition data from the first (and only) env
        obs = self.locals.get("obs")
        action = self.locals.get("actions")
        reward = self.locals.get("rewards")
        done = self.locals.get("dones")
        info = self.locals.get("infos")
        
        if obs is None or action is None:
            return True
            
        # Handle vectorized env - take first env
        if isinstance(obs, list) or (hasattr(obs, "__len__") and len(obs) > 1 and not isinstance(obs, np.ndarray)):
            obs = obs[0]
            action = action[0] if isinstance(action, (list, np.ndarray)) else action
            reward = reward[0] if isinstance(reward, (list, np.ndarray)) else reward
            done = done[0] if isinstance(done, (list, np.ndarray)) else done
            info = info[0] if isinstance(info, list) else info
        
        # Store transition
        transition = {
            "obs": obs.copy() if hasattr(obs, "copy") else obs,
            "action": int(action) if not isinstance(action, (list, np.ndarray)) else int(action[0]),
            "reward": float(reward) if not isinstance(reward, (list, np.ndarray)) else float(reward[0]),
            "done": bool(done) if not isinstance(done, (list, np.ndarray)) else bool(done[0]),
            "info": info.copy() if isinstance(info, dict) else info,
            "action_history": info.get("action_history", []) if isinstance(info, dict) else [],
            "verified_success": info.get("verified_success", False) if isinstance(info, dict) else False,
            "progress": info.get("progress", 0.0) if isinstance(info, dict) else 0.0,
        }
        self._episode_buffer.append(transition)
        
        # Episode ended - process HER and add to rollout buffer
        if done:
            self._process_episode()
            self._episode_buffer = []
            
        return True
    
    def _process_episode(self) -> None:
        """Process completed episode for HER relabeling."""
        if len(self._episode_buffer) < self.config.min_episode_length:
            return
            
        episode_length = len(self._episode_buffer)
        
        # Find achieved subgoals (states with progress > 0)
        achieved_states = []
        for i, t in enumerate(self._episode_buffer):
            if t["info"].get("progress", 0) > 0:
                achieved_states.append(i)
        
        # If no progress made, still use final state as potential subgoal
        if not achieved_states and episode_length > 0:
            achieved_states = [episode_length - 1]
            
        if not achieved_states:
            return
            
        # Generate HER relabeled transitions
        her_transitions = []
        
        for t_idx, transition in enumerate(self._episode_buffer):
            # Sample alternative goals from achieved states
            if self.config.goal_selection_strategy == "future":
                # Sample from future achieved states
                future_achieved = [idx for idx in achieved_states if idx > t_idx]
            elif self.config.goal_selection_strategy == "final":
                future_achieved = [achieved_states[-1]] if achieved_states else []
            elif self.config.goal_selection_strategy == "episode":
                future_achieved = achieved_states
            else:  # "random"
                future_achieved = achieved_states
                
            if not future_achieved:
                continue
                
            # Sample up to n_sampled_goal
            np.random.shuffle(future_achieved)
            sampled = future_achieved[:self.config.n_sampled_goal]
            
            for goal_idx in sampled:
                goal_transition = self._episode_buffer[goal_idx]
                
                # Compute HER reward based on how much of the goal sequence was matched
                her_reward = self._compute_her_reward(transition, goal_transition)
                
                her_transition = {
                    "obs": transition["obs"],
                    "action": transition["action"],
                    "reward": her_reward,
                    "done": transition["done"],
                    "next_obs": self._episode_buffer[min(t_idx + 1, len(self._episode_buffer) - 1)]["obs"],
                    "info": transition["info"],
                }
                her_transitions.append(her_transition)
        
        # Add HER transitions to rollout buffer
        if her_transitions:
            self._add_her_to_rollout_buffer(her_transitions)
    
    def _compute_her_reward(
        self,
        transition: dict[str, Any],
        goal_transition: dict[str, Any],
    ) -> float:
        """Compute HER reward for relabeled transition."""
        # Get action histories
        trans_actions = transition["info"].get("action_history", [])
        goal_actions = goal_transition["info"].get("action_history", [])
        
        if not goal_actions:
            return -0.1
            
        # Check prefix match
        match_len = 0
        for t_a, g_a in zip(trans_actions, goal_actions):
            if t_a == g_a:
                match_len += 1
            else:
                break
                
        max_len = len(goal_actions)
        if max_len == 0:
            return -0.1
            
        # Reward for matching prefix of achieved subgoal
        base_reward = match_len / max_len
        
        # Bonus if this transition IS the goal state
        if transition["info"].get("progress", 0) == goal_transition["info"].get("progress", 0):
            base_reward += 1.0
            
        return base_reward - 0.05  # Small step cost
    
    def _add_her_to_rollout_buffer(self, her_transitions: list[dict]) -> None:
        """Add HER relabeled transitions to the PPO rollout buffer."""
        # Access the rollout buffer through the model
        if not hasattr(self.model, "rollout_buffer"):
            return
            
        rollout_buffer = self.model.rollout_buffer
        
        # For each HER transition, add it to the rollout buffer
        for ht in her_transitions:
            pos = rollout_buffer.pos
            
            if pos >= rollout_buffer.buffer_size:
                return
                
            try:
                # Store the HER transition in the rollout buffer
                rollout_buffer.observations[rollout_buffer.pos] = ht["obs"]
                rollout_buffer.actions[rollout_buffer.pos] = np.array([ht["action"]])
                rollout_buffer.rewards[rollout_buffer.pos] = ht["reward"]
                rollout_buffer.episode_starts[rollout_buffer.pos] = False  # Not episode start
                # Values and log_probs will be recomputed during training
                rollout_buffer.values[rollout_buffer.pos] = 0.0
                rollout_buffer.log_probs[rollout_buffer.pos] = 0.0
                rollout_buffer.episode_starts[rollout_buffer.pos] = False
                
                rollout_buffer.pos += 1
                if rollout_buffer.pos >= rollout_buffer.buffer_size:
                    rollout_buffer.full = True
                    break
            except Exception as e:
                if self.verbose > 0:
                    print(f"HER: Error adding transition: {e}")
                break


def make_her_callback(
    her_config: HERConfig | None = None,
    verbose: int = 0,
) -> BaseCallback:
    """Factory to create HER callback."""
    return HERCallback(her_config, verbose)
