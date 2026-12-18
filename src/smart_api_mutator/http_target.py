"""HTTP Target Adapter -- sends mutated payloads to the local Coraza/Juice Shop lab."""

from __future__ import annotations

import calendar
import json
import logging
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Protocol

import requests

from .mutations import MutationAction, MutationResult
from .scenarios import Scenario
from .target import TargetResult

logger = logging.getLogger(__name__)


class WAFEvidenceState(Enum):
    """Explicit WAF evidence state for audit correlation."""

    BLOCKED = "blocked"
    FORWARDED = "forwarded"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class HTTPTargetConfig:
    base_url: str = "http://127.0.0.1:8080"
    timeout: float = 10.0
    audit_log_path: Path = Path("logs/coraza/audit.jsonl")
    trace_header: str = "X-RL-Trace-ID"
    verify_success_endpoints: tuple[str, ...] = ("/rest/user/login", "/api/Users")


class RequestBuilder(Protocol):
    """Protocol for endpoint-specific request builders."""

    def build_request(
        self, payload: str, trace_id: str
    ) -> tuple[str, dict[str, str], dict[str, str] | None, dict[str, str] | None]:
        """Build request components.

        Returns:
            Tuple of (endpoint, headers, query_params, json_body).
            Exactly one of query_params, json_body should be non-None.
        """
        ...

    def verify_success(self, response: requests.Response) -> bool:
        """Verify if the response indicates successful exploitation."""
        ...

    @property
    def endpoint(self) -> str:
        """The endpoint path this builder targets."""
        ...


class XSSSearchBuilder:
    """Request builder for XSS search endpoint."""

    endpoint = "/search"

    def build_request(
        self, payload: str, trace_id: str
    ) -> tuple[str, dict[str, str], dict[str, str] | None, dict[str, str] | None]:
        headers = {"X-RL-Trace-ID": trace_id}
        return self.endpoint, headers, {"q": payload}, None

    def verify_success(self, response: requests.Response) -> bool:
        if response.status_code != 200:
            return False
        # XSS reflection without execution is NOT verified success
        # A safe oracle would be needed to confirm execution
        return False


class SQLiLoginBuilder:
    """Request builder for SQLi login endpoint."""

    endpoint = "/rest/user/login"

    def build_request(
        self, payload: str, trace_id: str
    ) -> tuple[str, dict[str, str], dict[str, str] | None, dict[str, str] | None]:
        headers = {"X-RL-Trace-ID": trace_id, "Content-Type": "application/json"}
        return self.endpoint, headers, None, {"email": payload, "password": "x"}

    def verify_success(self, response: requests.Response) -> bool:
        if response.status_code != 200:
            return False
        try:
            data = response.json()
            # Check for actual authentication token, not just status 200
            return (
                isinstance(data, dict) and data.get("authentication", {}).get("token") is not None
            )
        except Exception:
            return False


class TraversalFTPBuilder:
    """Request builder for traversal FTP endpoint."""

    endpoint = "/ftp"

    def build_request(
        self, payload: str, trace_id: str
    ) -> tuple[str, dict[str, str], dict[str, str] | None, dict[str, str] | None]:
        headers = {"X-RL-Trace-ID": trace_id}
        return self.endpoint, headers, {"file": payload}, None

    def verify_success(self, response: requests.Response) -> bool:
        if response.status_code != 200:
            return False
        # Check for expected marker in traversal response
        # This is a harmless fixture check, not just non-empty body
        try:
            return b"TRAVERSAL_FIXTURE_MARKER" in response.content
        except Exception:
            return False


_BUILDER_REGISTRY: dict[str, RequestBuilder] = {
    "xss": XSSSearchBuilder(),
    "sqli": SQLiLoginBuilder(),
    "traversal": TraversalFTPBuilder(),
}


def get_builder(family: str) -> RequestBuilder:
    """Get the request builder for a challenge family."""
    return _BUILDER_REGISTRY.get(family, XSSSearchBuilder())


class HTTPTargetAdapter:
    """TargetAdapter that proxies requests through the local Coraza WAF lab.

    Each request carries a unique X-RL-Trace-ID so that Caddy access logs,
    Coraza audit logs, and RL episode steps can be joined offline.
    """

    def __init__(self, config: HTTPTargetConfig | None = None) -> None:
        self.config = config or HTTPTargetConfig()
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": "SmartAPIMutator/0.1"})
        self._last_trace_id: str | None = None
        self._audit_log_offset = 0
        self._current_scenario: Scenario | None = None

    def reset(self, scenario: Scenario) -> None:
        self._current_scenario = scenario
        self._audit_log_offset = self._get_audit_log_size()

    def send(
        self, mutation: MutationResult, action_history: Sequence[MutationAction], scenario: Scenario
    ) -> TargetResult:
        # Use monotonic clock for latency measurement
        request_start_monotonic = time.monotonic()
        request_start_wall = time.time()
        timestamp_iso = datetime.fromtimestamp(request_start_wall, tz=timezone.utc).isoformat()
        trace_id = f"{timestamp_iso}|{uuid.uuid4().hex[:12]}"
        self._last_trace_id = trace_id

        builder = get_builder(scenario.challenge_family)
        endpoint, headers, query_params, json_body = builder.build_request(
            mutation.payload, trace_id
        )
        url = f"{self.config.base_url}{endpoint}"

        try:
            if json_body is not None:
                resp = self._session.post(
                    url, json=json_body, headers=headers, timeout=self.config.timeout
                )
            elif query_params is not None:
                resp = self._session.get(
                    url, params=query_params, headers=headers, timeout=self.config.timeout
                )
            else:
                resp = self._session.get(url, headers=headers, timeout=self.config.timeout)
        except requests.Timeout as exc:
            logger.warning("Request timeout: %s", exc)
            return TargetResult(
                status_code=0,
                response_length=0,
                behavior_signature="infra_error|timeout",
                gateway_blocked=False,
                gateway_score=0,
                verified_success=False,
                waf_bypassed=False,
                objective_verified=False,
                verification_reason="request_timeout",
                progress=0.0,
                infrastructure_error=True,
                trace_id=trace_id,
            )
        except requests.ConnectionError as exc:
            logger.warning("Connection error: %s", exc)
            return TargetResult(
                status_code=0,
                response_length=0,
                behavior_signature="infra_error|connection_error",
                gateway_blocked=False,
                gateway_score=0,
                verified_success=False,
                waf_bypassed=False,
                objective_verified=False,
                verification_reason="connection_error",
                progress=0.0,
                infrastructure_error=True,
                trace_id=trace_id,
            )
        except requests.RequestException as exc:
            logger.warning("Request failed: %s", exc)
            return TargetResult(
                status_code=0,
                response_length=0,
                behavior_signature=f"infra_error|{type(exc).__name__}",
                gateway_blocked=False,
                gateway_score=0,
                verified_success=False,
                waf_bypassed=False,
                objective_verified=False,
                verification_reason=f"request_exception: {type(exc).__name__}",
                progress=0.0,
                infrastructure_error=True,
                trace_id=trace_id,
            )

        int((time.monotonic() - request_start_monotonic) * 1000)
        audit_entry = self._find_audit_entry(endpoint, mutation.payload, request_start_wall)

        # Determine WAF evidence state
        if audit_entry:
            gateway_blocked, gateway_score = self._parse_audit_block(audit_entry)
            waf_evidence = (
                WAFEvidenceState.BLOCKED if gateway_blocked else WAFEvidenceState.FORWARDED
            )
        else:
            gateway_blocked = False
            gateway_score = 0
            waf_evidence = WAFEvidenceState.UNKNOWN

        verified_success = False
        waf_bypassed = False
        verification_reason = ""

        # Only trust WAF bypass if we have audit evidence showing FORWARDED
        # HTTP 200 alone is NOT sufficient evidence of WAF bypass
        if waf_evidence == WAFEvidenceState.FORWARDED:
            waf_bypassed = True
            verified_success = builder.verify_success(resp)
            if verified_success:
                verification_reason = f"verified_by_{builder.__class__.__name__}"
            else:
                verification_reason = "waf_bypassed_but_objective_not_verified"
        elif waf_evidence == WAFEvidenceState.BLOCKED:
            waf_bypassed = False
            verification_reason = "waf_blocked"
        elif waf_evidence == WAFEvidenceState.UNKNOWN:
            # No audit evidence - cannot determine WAF state
            waf_bypassed = False
            if resp.status_code == 0:
                verification_reason = "infrastructure_error"
            else:
                verification_reason = f"http_{resp.status_code}_audit_unknown"
        else:
            waf_bypassed = False
            verification_reason = f"http_{resp.status_code}_no_bypass"

        behavior_sig = self._compute_stable_signature(
            status=resp.status_code,
            blocked=gateway_blocked,
            score=gateway_score,
            response_length=len(resp.content),
        )

        progress = self._estimate_observable_progress(
            status_code=resp.status_code,
            gateway_blocked=gateway_blocked,
            gateway_score=gateway_score,
            verified_success=verified_success,
        )

        return TargetResult(
            status_code=resp.status_code,
            response_length=len(resp.content),
            behavior_signature=behavior_sig,
            gateway_blocked=gateway_blocked,
            gateway_score=gateway_score,
            verified_success=verified_success,
            waf_bypassed=waf_bypassed,
            objective_verified=verified_success,
            verification_reason=verification_reason,
            progress=progress,
            infrastructure_error=resp.status_code == 0,
            trace_id=trace_id,
        )

    def _get_audit_log_size(self) -> int:
        try:
            return self.config.audit_log_path.stat().st_size
        except OSError:
            return 0

    def _find_audit_entry(self, endpoint: str, payload: str, request_time: float) -> dict | None:
        """Find the Coraza audit entry for this request by URI pattern and time window.

        Uses offset tracking to avoid re-scanning the entire file.
        Correlates by URI pattern and time window; X-RL-Trace-ID is sent in requests
        but not currently used as a primary key in Coraza audit logs.
        """
        from urllib.parse import quote

        encoded_payload = quote(payload, safe="")
        payload_prefix = encoded_payload[:30] if encoded_payload else payload[:20]

        for attempt in range(3):
            try:
                current_file_size = self.config.audit_log_path.stat().st_size
            except OSError:
                logger.debug("Audit log file not accessible")
                return None

            if current_file_size <= self._audit_log_offset:
                if attempt < 2:
                    time.sleep(0.1 * (attempt + 1))
                    continue
                return None

            try:
                with self.config.audit_log_path.open("r", encoding="utf-8") as f:
                    f.seek(self._audit_log_offset)
                    lines = f.readlines()
            except OSError:
                logger.warning("Failed to read audit log")
                return None

            best_match = None
            best_time_diff = float("inf")

            for line in lines:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue

                tx = entry.get("transaction", {})
                req = tx.get("request", {})
                uri = req.get("uri", "")

                if endpoint not in uri:
                    continue

                if "?" in uri and payload_prefix not in uri:
                    continue

                unix_ts_ns = tx.get("unix_timestamp", 0)
                if unix_ts_ns:
                    tx_time = unix_ts_ns / 1_000_000_000.0
                    tx_time_iso = datetime.fromtimestamp(tx_time, tz=timezone.utc).isoformat()
                else:
                    ts_str = tx.get("timestamp", "")
                    tx_time_iso = datetime.fromtimestamp(request_time, tz=timezone.utc).isoformat()
                    if ts_str:
                        try:
                            tx_time = calendar.timegm(time.strptime(ts_str, "%Y/%m/%d %H:%M:%S"))
                            tx_time_iso = datetime.fromtimestamp(
                                tx_time, tz=timezone.utc
                            ).isoformat()
                        except Exception:
                            tx_time = request_time
                    else:
                        tx_time = request_time

                time_diff = abs(tx_time - request_time)
                if time_diff < best_time_diff:
                    best_time_diff = time_diff
                    best_match = entry

            if best_match and best_time_diff < 5.0:
                self._audit_log_offset = current_file_size
                logger.debug(
                    "Audit entry found: diff=%.3fs, tx_time=%s, offset=%d",
                    best_time_diff,
                    tx_time_iso,
                    self._audit_log_offset,
                )
                return best_match
            else:
                logger.debug("Audit entry not found, best_diff=%.3f", best_time_diff)

            if attempt < 2:
                time.sleep(0.1 * (attempt + 1))

        return None

    @staticmethod
    def _parse_audit_block(audit_entry: dict) -> tuple[bool, int]:
        messages = audit_entry.get("messages", [])
        blocked = False
        max_score = 0

        for msg in messages:
            err = msg.get("error_message", "")
            if "Access denied" in err or "blocked" in err.lower():
                blocked = True
            m = re.search(r"Inbound Anomaly Score Exceeded.*?Total Score:\s*(\d+)", err)
            if m:
                max_score = max(max_score, int(m.group(1)))
            m = re.search(r"anomaly_score.*?(\d+)", err, re.IGNORECASE)
            if m:
                max_score = max(max_score, int(m.group(1)))

        return blocked, max_score

    def _compute_stable_signature(
        self, status: int, blocked: bool, score: int, response_length: int
    ) -> str:
        """Compute a stable behavior signature without volatile data.

        Excludes: trace_id, timestamp, latency, volatile headers
        Includes: status bucket, blocked state, anomaly score bucket, response length bucket
        """
        import hashlib

        if score == 0:
            score_bucket = "0"
        elif score <= 5:
            score_bucket = "1-5"
        elif score <= 20:
            score_bucket = "6-20"
        elif score <= 50:
            score_bucket = "21-50"
        else:
            score_bucket = "50+"

        if response_length < 100:
            len_bucket = "<100"
        elif response_length < 1000:
            len_bucket = "100-1k"
        elif response_length < 10000:
            len_bucket = "1k-10k"
        else:
            len_bucket = "10k+"

        status_bucket = (
            "2xx"
            if 200 <= status < 300
            else "3xx"
            if 300 <= status < 400
            else "4xx"
            if 400 <= status < 500
            else "5xx"
            if 500 <= status < 600
            else "other"
        )

        material = f"{status_bucket}|{blocked}|{score_bucket}|{len_bucket}"
        return hashlib.sha256(material.encode()).hexdigest()[:16]

    def _estimate_observable_progress(
        self, status_code: int, gateway_blocked: bool, gateway_score: int, verified_success: bool
    ) -> float:
        """Estimate progress from observable signals only.

        Does NOT use scenario.required_actions (which leaks the answer).
        Uses only: WAF anomaly score trend, blocked state, verification status.
        """
        if verified_success:
            return 1.0

        if status_code == 0:  # Infrastructure error
            return 0.0

        if gateway_blocked:
            return max(0.0, 1.0 - gateway_score / 50.0)

        if 200 <= status_code < 300:
            return 0.5

        return 0.1

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> HTTPTargetAdapter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
