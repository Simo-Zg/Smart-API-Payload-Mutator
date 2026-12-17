"""Deterministic mutation actions used by the initial discrete action space."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from urllib.parse import quote


class MutationAction(IntEnum):
    """Stable action identifiers saved in model checkpoints and experiment logs."""

    # Encoding / canonicalization
    URL_ENCODE = 0
    DOUBLE_URL_ENCODE = 1
    HTML_ENTITY_ENCODE = 2
    UNICODE_NORMALIZE = 3

    # Case transformation
    UPPERCASE = 4
    LOWERCASE = 5
    MIXED_CASE = 6
    KEYWORD_CASE_VARIANT = 7  # e.g., SeLeCt, UnIoN

    # Structural manipulation
    INSERT_SEPARATOR = 8
    REMOVE_SPACES = 9
    REVERSE = 10
    NULL_BYTE_INJECT = 11
    PARAM_POLLUTION = 12  # duplicate parameter: ?q=foo&q=bar

    # SQL-specific
    SQL_COMMENT_INJECT = 13  # --, #, /**/
    SQL_TAUTOLOGY_INJECT = 14  # OR 1=1, AND 1=1

    # XSS-specific
    EVENT_HANDLER_INJECT = 15  # onerror=, onload=
    TAG_BREAK_INJECT = 16  # ><, ></

    # No-op (baseline)
    NO_OP = 17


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
        # Encoding / canonicalization
        if action is MutationAction.URL_ENCODE:
            return quote(payload, safe="")
        if action is MutationAction.DOUBLE_URL_ENCODE:
            return quote(quote(payload, safe=""), safe="")
        if action is MutationAction.HTML_ENTITY_ENCODE:
            return "".join(f"&#x{ord(c):x};" if c in "<>\"'&" else c for c in payload)
        if action is MutationAction.UNICODE_NORMALIZE:
            # Replace ASCII with fullwidth variants
            return "".join(
                chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7E else c for c in payload
            )

        # Case transformation
        if action is MutationAction.UPPERCASE:
            return payload.upper()
        if action is MutationAction.LOWERCASE:
            return payload.lower()
        if action is MutationAction.MIXED_CASE:
            return "".join(
                c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(payload)
            )
        if action is MutationAction.KEYWORD_CASE_VARIANT:
            # Flip case of SQL/XSS keywords
            import re

            keywords = [
                "select",
                "union",
                "insert",
                "update",
                "delete",
                "drop",
                "script",
                "alert",
                "onerror",
                "onload",
            ]
            result = payload
            for kw in keywords:
                result = re.sub(
                    kw,
                    "".join(c.upper() if i % 2 == 0 else c.lower() for i, c in enumerate(kw)),
                    result,
                    flags=re.IGNORECASE,
                )
            return result

        # Structural manipulation
        if action is MutationAction.INSERT_SEPARATOR:
            if not payload:
                return payload
            midpoint = max(1, len(payload) // 2)
            return f"{payload[:midpoint]}_{payload[midpoint:]}"
        if action is MutationAction.REMOVE_SPACES:
            return "".join(payload.split())
        if action is MutationAction.REVERSE:
            return payload[::-1]
        if action is MutationAction.NULL_BYTE_INJECT:
            if not payload:
                return payload
            midpoint = max(1, len(payload) // 2)
            return f"{payload[:midpoint]}\x00{payload[midpoint:]}"
        if action is MutationAction.PARAM_POLLUTION:
            # Simulate param pollution by appending duplicate marker
            return f"{payload}&{payload}" if "&" not in payload else payload

        # SQL-specific
        if action is MutationAction.SQL_COMMENT_INJECT:
            if not payload:
                return payload
            comments = ["--", "#", "/**/"]
            import hashlib

            idx = int(hashlib.md5(payload.encode()).hexdigest(), 16) % len(comments)
            return f"{payload}{comments[idx]}"
        if action is MutationAction.SQL_TAUTOLOGY_INJECT:
            if not payload:
                return payload
            tautologies = [" OR 1=1", " AND 1=1", " OR '1'='1"]
            import hashlib

            idx = int(hashlib.md5(payload.encode()).hexdigest(), 16) % len(tautologies)
            return f"{payload}{tautologies[idx]}"

        # XSS-specific
        if action is MutationAction.EVENT_HANDLER_INJECT:
            if not payload:
                return payload
            handlers = [' onerror="1"', ' onload="1"', ' onmouseover="1"']
            import hashlib

            idx = int(hashlib.md5(payload.encode()).hexdigest(), 16) % len(handlers)
            return f"{payload}{handlers[idx]}"
        if action is MutationAction.TAG_BREAK_INJECT:
            if not payload:
                return payload
            breaks = ["><", "></", "/>"]
            import hashlib

            idx = int(hashlib.md5(payload.encode()).hexdigest(), 16) % len(breaks)
            return f"{payload}{breaks[idx]}"

        return payload
