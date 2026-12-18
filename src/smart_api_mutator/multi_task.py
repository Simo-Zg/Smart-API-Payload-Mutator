"""Multi-task training with shared encoder and difficulty-specific heads.

This enables transfer learning across difficulties by sharing a common
feature encoder while having difficulty-specific policy/value heads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy

# Try to import MaskableActorCriticPolicy for action masking support
try:
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

    BASE_ACTOR_CRITIC_POLICY = MaskableActorCriticPolicy
except ImportError:
    from stable_baselines3.common.policies import ActorCriticPolicy

    BASE_ACTOR_CRITIC_POLICY = ActorCriticPolicy

from .scenarios import Difficulty


@dataclass(frozen=True, slots=True)
class MultiTaskConfig:
    """Configuration for multi-task architecture."""

    shared_encoder_dim: int = 256
    difficulty_head_dim: int = 128
    shared_layers: int = 2
    head_layers: int = 1
    dropout: float = 0.1


class SharedEncoder(nn.Module):
    """Shared feature encoder across all difficulties."""

    def __init__(
        self, input_dim: int, encoder_dim: int = 256, num_layers: int = 2, dropout: float = 0.1
    ):
        super().__init__()

        layers = []
        current_dim = input_dim

        for _i in range(num_layers):
            layers.append(nn.Linear(current_dim, encoder_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = encoder_dim

        self.encoder = nn.Sequential(*layers)
        self.output_dim = encoder_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class DifficultyHead(nn.Module):
    """Difficulty-specific policy/value head."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        head_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        current_dim = input_dim

        for _i in range(num_layers):
            layers.append(nn.Linear(current_dim, head_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            current_dim = head_dim

        self.features = nn.Sequential(*layers)

        # Policy head
        self.policy_head = nn.Linear(head_dim, action_dim)

        # Value head
        self.value_head = nn.Linear(head_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(x)
        policy_logits = self.policy_head(features)
        value = self.value_head(features)
        return policy_logits, value


class MultiTaskMLPExtractor(nn.Module):
    """MLP extractor with separate actor and critic heads for multi-task learning.

    Does NOT store a reference to the policy to avoid circular references
    during weight initialization.
    """

    def __init__(
        self,
        shared_encoder: SharedEncoder,
        difficulty_heads: nn.ModuleDict,
        difficulty_embedding: nn.Embedding,
        difficulty_head_dim: int,
    ):
        super().__init__()
        self.shared_encoder = shared_encoder
        self.difficulty_heads = difficulty_heads
        self.difficulty_embedding = difficulty_embedding
        self.latent_dim_pi = difficulty_head_dim
        self.latent_dim_vf = difficulty_head_dim

    def _get_conditioned_features(self, obs: torch.Tensor) -> torch.Tensor:
        """Get shared features with difficulty embedding."""
        shared_features = self.shared_encoder(obs)
        diff_emb = self.difficulty_embedding(obs[:, -1].long() % 3)
        return shared_features + diff_emb

    def _get_head_output(
        self, conditioned_features: torch.Tensor, diff_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get policy logits and value from a specific head."""
        diff_name = list(Difficulty)[diff_idx].value
        head = self.difficulty_heads[diff_name]
        return head(conditioned_features)

    def forward_actor(self, obs: torch.Tensor) -> torch.Tensor:
        conditioned_features = self._get_conditioned_features(obs)

        policy_logits_list = []
        for i in range(obs.shape[0]):
            diff_idx = obs[i, -1].long().item() % 3
            pol_logits, _ = self._get_head_output(conditioned_features[i : i + 1], diff_idx)
            policy_logits_list.append(pol_logits)

        return torch.cat(policy_logits_list, dim=0)

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        conditioned_features = self._get_conditioned_features(obs)

        value_features_list = []
        for i in range(obs.shape[0]):
            diff_idx = obs[i, -1].long().item() % 3
            diff_name = list(Difficulty)[diff_idx].value
            head = self.difficulty_heads[diff_name]
            # Return the features before value_head projection (latent_dim_vf = 128)
            features = head.features(conditioned_features[i : i + 1])
            value_features_list.append(features)

        return torch.cat(value_features_list, dim=0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward_actor(obs), self.forward_critic(obs)


class MultiTaskActorCriticPolicy(BASE_ACTOR_CRITIC_POLICY):
    """Multi-task Actor-Critic Policy with shared encoder and difficulty-specific heads.

    Architecture:
    - Shared encoder (same for all difficulties)
    - Difficulty-specific policy/value heads
    - Difficulty embedding for conditioning
    """

    def __init__(self, *args, multi_task_config: MultiTaskConfig | None = None, **kwargs):
        self.multi_task_config = multi_task_config or MultiTaskConfig()
        self._difficulty_heads: nn.ModuleDict | None = None
        self._shared_encoder: SharedEncoder | None = None
        self._difficulty_embedding: nn.Embedding | None = None
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        """Build the multi-task ML extractor."""
        # Get input dimension from observation space
        self.observation_space.shape[0]

        # Shared encoder
        self._shared_encoder = SharedEncoder(
            input_dim=self.observation_space.shape[0],
            encoder_dim=self.multi_task_config.shared_encoder_dim,
            num_layers=self.multi_task_config.shared_layers,
            dropout=self.multi_task_config.dropout,
        )

        # Difficulty-specific heads
        self._difficulty_heads = nn.ModuleDict(
            {
                diff.value: DifficultyHead(
                    input_dim=self.multi_task_config.shared_encoder_dim,
                    action_dim=self.action_space.n,
                    head_dim=self.multi_task_config.difficulty_head_dim,
                    num_layers=self.multi_task_config.head_layers,
                    dropout=self.multi_task_config.dropout,
                )
                for diff in Difficulty
            }
        )

        # Difficulty embedding
        self._difficulty_embedding = nn.Embedding(
            len(Difficulty), self.multi_task_config.shared_encoder_dim
        )

        # Create a proper MLP extractor with forward_actor and forward_critic
        # Pass components directly to avoid circular reference
        self.mlp_extractor = MultiTaskMLPExtractor(
            shared_encoder=self._shared_encoder,
            difficulty_heads=self._difficulty_heads,
            difficulty_embedding=self._difficulty_embedding,
            difficulty_head_dim=self.multi_task_config.difficulty_head_dim,
        )
        self.mlp_extractor.latent_dim_pi = self.multi_task_config.difficulty_head_dim
        self.mlp_extractor.latent_dim_vf = self.multi_task_config.difficulty_head_dim

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        action_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with difficulty conditioning."""
        assert self._shared_encoder is not None
        assert self._difficulty_heads is not None
        assert self._difficulty_embedding is not None
        # Extract difficulty from observation
        # Assuming last 3 features encode difficulty (one-hot)
        # Or we can pass difficulty separately
        # For now, infer from observation features

        # Shared encoding
        shared_features = self._shared_encoder(obs)

        # Get difficulty (from last 3 features or separate input)
        # For now, infer from observation features
        # For simplicity, use the last feature as difficulty indicator
        difficulty_idx = obs[:, -1].long() % 3

        # Add difficulty embedding
        diff_emb = self._difficulty_embedding(difficulty_idx)
        shared_features = shared_features + diff_emb

        # Route through appropriate head
        policy_logits_list = []
        value_list = []

        for i in range(obs.shape[0]):
            diff_idx = obs[i, -1].long().item() % 3
            diff_name = list(Difficulty)[diff_idx].value
            head = self._difficulty_heads[diff_name]
            pol_logits, val = head(
                self._shared_encoder(obs[i : i + 1])
                + self._difficulty_embedding(obs[i, -1].long() % 3)
            )
            policy_logits_list.append(pol_logits)
            value_list.append(val)

        policy_logits = torch.cat(policy_logits_list, dim=0)
        values = torch.cat(value_list, dim=0)

        # Apply action masks if provided
        if action_masks is not None:
            if isinstance(action_masks, np.ndarray):
                action_masks = torch.from_numpy(action_masks)
            # action_masks is now guaranteed to be torch.Tensor
            policy_logits = policy_logits.masked_fill(~action_masks.bool(), -1e8)  # type: ignore[union-attr]

        # Sample actions from categorical distribution
        if deterministic:
            actions = policy_logits.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(logits=policy_logits)
            actions = dist.sample()

        # Compute log probabilities
        log_prob = torch.nn.functional.log_softmax(policy_logits, dim=-1)
        action_log_probs = log_prob.gather(1, actions.unsqueeze(-1)).squeeze(-1)

        return actions, values, action_log_probs

    def _predict(
        self,
        observation: torch.Tensor,
        deterministic: bool = False,
        action_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert self._shared_encoder is not None
        assert self._difficulty_heads is not None
        assert self._difficulty_embedding is not None
        policy_logits, _, _ = self.forward(observation, deterministic, action_masks=action_masks)
        if deterministic:
            return policy_logits.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(logits=policy_logits)
            return dist.sample()

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor, action_masks: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Forward pass to get policy_logits and values
        assert self._shared_encoder is not None
        assert self._difficulty_heads is not None
        assert self._difficulty_embedding is not None
        _, values, _ = self.forward(obs, action_masks=action_masks)
        # We need to recompute logits with masks for log_prob calculation
        shared_features = self._shared_encoder(obs)
        difficulty_idx = obs[:, -1].long() % 3
        diff_emb = self._difficulty_embedding(difficulty_idx)
        conditioned_features = shared_features + diff_emb

        policy_logits_list = []
        for i in range(obs.shape[0]):
            diff_idx_i = obs[i, -1].long().item() % 3
            diff_name = list(Difficulty)[diff_idx_i].value
            head = self._difficulty_heads[diff_name]
            pol_logits, _ = head(conditioned_features[i : i + 1])
            policy_logits_list.append(pol_logits)

        policy_logits = torch.cat(policy_logits_list, dim=0)

        if action_masks is not None:
            if isinstance(action_masks, np.ndarray):
                action_masks = torch.from_numpy(action_masks)
            # action_masks is now guaranteed to be torch.Tensor
            policy_logits = policy_logits.masked_fill(~action_masks.bool(), -1e8)  # type: ignore[union-attr]

        log_prob = torch.nn.functional.log_softmax(policy_logits, dim=-1)
        action_log_probs = log_prob.gather(1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(torch.softmax(policy_logits, dim=-1) * log_prob).sum(-1)
        return values, action_log_probs, entropy


def make_multi_task_policy(multi_task_config: MultiTaskConfig | None = None) -> type:
    """Factory to create multi-task policy class."""
    config = multi_task_config or MultiTaskConfig()

    class MultiTaskPolicy(MultiTaskActorCriticPolicy):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, multi_task_config=config, **kwargs)

    return MultiTaskPolicy
