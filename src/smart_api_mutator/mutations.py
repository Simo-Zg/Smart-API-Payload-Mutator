"""Deterministic mutation actions used by the initial discrete action space."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from urllib.parse import quote


class MutationAction(IntEnum):
    """Stable action identifiers saved in model checkpoints and experiment logs."""

    URL_ENCODE = 0
    DOUBLE_URL_ENCODE = 1
    UPPERCASE = 2
    LOWERCASE = 3
    MIXED_CASE = 4
    INSERT_SEPARATOR = 5
    REMOVE_SPACES = 6
    REVERSE = 7
    NO_OP = 8


@dataclass(frozen=True, slots=True)
class MutationResult:
    payload: str
    action: MutationAction
    changed: bool
    valid: bool


class MutationEngine:
    """Apply small, context-free transformations to a string.

    The engine is deliberately independent from HTTP and the Gymnasium
    environment, making every transformation straightforward to unit test.
    """

    def __init__(self, max_payload_length: int = 512) -> None:
        self.max_payload_length = max_payload_length

    @property
    def action_count(self) -> int:
        return len(MutationAction)

    def apply(self, payload: str, action: int | MutationAction) -> MutationResult:
        selected = MutationAction(int(action))
        transformed = self._transform(payload, selected)
        valid = 0 < len(transformed) <= self.max_payload_length
        return MutationResult(
            payload=transformed,
            action=selected,
            changed=transformed != payload,
            valid=valid,
        )

    @staticmethod
    def _transform(payload: str, action: MutationAction) -> str:
        if action is MutationAction.URL_ENCODE:
            return quote(payload, safe="")
        if action is MutationAction.DOUBLE_URL_ENCODE:
            return quote(quote(payload, safe=""), safe="")
        if action is MutationAction.UPPERCASE:
            return payload.upper()
        if action is MutationAction.LOWERCASE:
            return payload.lower()
        if action is MutationAction.MIXED_CASE:
            return "".join(
                character.upper() if index % 2 == 0 else character.lower()
                for index, character in enumerate(payload)
            )
        if action is MutationAction.INSERT_SEPARATOR:
            if not payload:
                return payload
            midpoint = max(1, len(payload) // 2)
            return f"{payload[:midpoint]}_{payload[midpoint:]}"
        if action is MutationAction.REMOVE_SPACES:
            return "".join(payload.split())
        if action is MutationAction.REVERSE:
            return payload[::-1]
        return payload

