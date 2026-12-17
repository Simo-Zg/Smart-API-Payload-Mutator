"""Experimental features - not for production use.

This module contains experimental features that are not yet production-ready:
- HER (Hindsight Experience Replay) for relabeling failed episodes
- Custom rollout buffers with HER support

These features are incomplete and may violate on-policy assumptions.
They are kept for research purposes only.
"""

from __future__ import annotations

from .her import HERCallback, HERConfig, make_her_callback
from .her_buffer import HERConfig as HERBufferConfig
from .her_buffer import (
    MaskableRolloutBufferWithHER,
    make_her_rollout_buffer,
)

__all__ = [
    "HERCallback",
    "HERConfig",
    "make_her_callback",
    "HERBufferConfig",
    "MaskableRolloutBufferWithHER",
    "make_her_rollout_buffer",
]

# WARNING: These features are EXPERIMENTAL and not production-ready.
# - HER implementation is incomplete and may violate on-policy assumptions
# - Custom rollout buffers may break GAE computation
# - Not recommended for production use
# - Use at your own risk
