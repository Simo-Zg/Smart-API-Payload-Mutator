"""Target factory for creating simulated or HTTP targets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .http_target import HTTPTargetAdapter, HTTPTargetConfig
from .target import SimulatedTarget, TargetAdapter
from .scenarios import Scenario


@dataclass(frozen=True, slots=True)
class TargetFactoryConfig:
    """Configuration for target factory."""
    mode: Literal["simulated", "local-http"] = "simulated"
    base_url: str = "http://127.0.0.1:8080"
    timeout: float = 10.0
    audit_log_path: Path = Path("logs/coraza/audit.jsonl")
    allow_remote: bool = False


def create_target(
    config: TargetFactoryConfig,
    scenario: Scenario | None = None,
) -> TargetAdapter:
    """Create a target adapter based on configuration."""
    if config.mode == "simulated":
        return SimulatedTarget()
    
    if config.mode == "local-http":
        # Security check: reject non-loopback unless explicitly allowed
        from urllib.parse import urlparse
        parsed = urlparse(config.base_url)
        host = parsed.hostname or ""
        is_loopback = host in ("127.0.0.1", "localhost", "::1")
        
        if not is_loopback and not config.allow_remote:
            raise ValueError(
                f"Non-loopback target {config.base_url} requires --allow-authorized-remote-target "
                "flag. Only loopback targets (127.0.0.1, localhost) are allowed by default."
            )
        
        http_config = HTTPTargetConfig(
            base_url=config.base_url,
            timeout=config.timeout,
            audit_log_path=config.audit_log_path,
        )
        adapter = HTTPTargetAdapter(http_config)
        if scenario is not None:
            adapter.reset(scenario)
        return adapter
    
    raise ValueError(f"Unknown target mode: {config.mode}")


def add_target_args(parser) -> None:
    """Add target selection arguments to an argument parser."""
    group = parser.add_argument_group("Target Selection")
    group.add_argument(
        "--target",
        choices=("simulated", "local-http"),
        default="simulated",
        help="Target mode: simulated (default) or local-http (Coraza/Juice Shop lab)",
    )
    group.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="Base URL for local-http target (default: http://127.0.0.1:8080)",
    )
    group.add_argument(
        "--request-timeout",
        type=float,
        default=10.0,
        help="Request timeout in seconds for local-http target",
    )
    group.add_argument(
        "--audit-log-path",
        type=Path,
        default=Path("logs/coraza/audit.jsonl"),
        help="Path to Coraza audit log for local-http target",
    )
    group.add_argument(
        "--allow-authorized-remote-target",
        action="store_true",
        help="Allow non-loopback targets (UNSAFE - only for authorized testing)",
    )


def target_config_from_args(args) -> TargetFactoryConfig:
    """Create TargetFactoryConfig from parsed CLI arguments."""
    return TargetFactoryConfig(
        mode=args.target,
        base_url=args.base_url,
        timeout=args.request_timeout,
        audit_log_path=args.audit_log_path,
        allow_remote=args.allow_authorized_remote_target,
    )