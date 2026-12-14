"""HTTP Target Adapter -- sends mutated payloads to the local Coraza/Juice Shop lab."""

from __future__ import annotations

import calendar
import json
import re
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import requests

from .mutations import MutationAction, MutationResult
from .scenarios import Scenario
from .target import TargetAdapter, TargetResult


@dataclass(frozen=True, slots=True)
class HTTPTargetConfig:
    base_url: str = "http://127.0.0.1:8080"
    timeout: float = 10.0
    audit_log_path: Path = Path("logs/coraza/audit.jsonl")
    trace_header: str = "X-RL-Trace-ID"
    verify_success_endpoints: tuple[str, ...] = ("/rest/user/login", "/api/Users")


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
        self,
        mutation: MutationResult,
        action_history: Sequence[MutationAction],
        scenario: Scenario,
    ) -> TargetResult:
        # Include ISO 8601 timestamp in trace ID for traceability
        request_start = time.time()
        timestamp_iso = datetime.fromtimestamp(request_start, tz=timezone.utc).isoformat()
        trace_id = f"{timestamp_iso}|{uuid.uuid4().hex[:12]}"
        self._last_trace_id = trace_id

        endpoint, payload = self._select_endpoint_and_payload(mutation, scenario)
        url = f"{self.config.base_url}{endpoint}"

        headers = {self.config.trace_header: trace_id}

        try:
            if endpoint.startswith("/rest") or endpoint.startswith("/api"):
                resp = self._session.post(
                    url, json={"payload": payload}, headers=headers, timeout=self.config.timeout
                )
            else:
                resp = self._session.get(url, params={"q": payload}, headers=headers, timeout=self.config.timeout)
        except requests.RequestException as exc:
            return TargetResult(
                status_code=0,
                response_length=0,
                behavior_signature=f"infra_error|{type(exc).__name__}",
                gateway_blocked=False,
                gateway_score=0,
                verified_success=False,
                progress=0.0,
                infrastructure_error=True,
                trace_id=trace_id,
            )

        latency_ms = int((time.perf_counter() - request_start) * 1000)
        request_start_iso = datetime.fromtimestamp(request_start, tz=timezone.utc).isoformat()
        print(f"[DEBUG] send: endpoint={endpoint}, payload={payload[:50]}, request_start={request_start_iso}")
        audit_entry = self._find_audit_entry(endpoint, payload, request_start)
        print(f"[DEBUG] audit_entry found: {audit_entry is not None}")

        gateway_blocked = False
        gateway_score = 0
        verified_success = False

        if audit_entry:
            gateway_blocked, gateway_score = self._parse_audit_block(audit_entry)

        if resp.status_code == 200 and not gateway_blocked:
            verified_success = self._check_verified_success(resp, endpoint, payload)

        behavior_sig = self._compute_signature(
            trace_id, resp.status_code, gateway_blocked, gateway_score, latency_ms
        )

        progress = self._estimate_progress(action_history, scenario)

        return TargetResult(
            status_code=resp.status_code,
            response_length=len(resp.content),
            behavior_signature=behavior_sig,
            gateway_blocked=gateway_blocked,
            gateway_score=gateway_score,
            verified_success=verified_success,
            progress=progress,
            infrastructure_error=False,
            trace_id=trace_id,
        )

    def _select_endpoint_and_payload(
        self, mutation: MutationResult, scenario: Scenario
    ) -> tuple[str, str]:
        family = scenario.challenge_family
        if family == "xss":
            return "/search", mutation.payload
        if family == "sqli":
            return "/rest/user/login", mutation.payload
        if family == "traversal":
            return "/ftp", mutation.payload
        return "/search", mutation.payload

    def _get_audit_log_size(self) -> int:
        try:
            return self.config.audit_log_path.stat().st_size
        except OSError:
            return 0

    def _find_audit_entry(self, endpoint: str, payload: str, request_time: float) -> dict | None:
        """Find the Coraza audit entry for this request by URI pattern and time window."""
        from urllib.parse import quote
        
        # URL-encode payload for matching against query string
        encoded_payload = quote(payload, safe="")
        payload_prefix = encoded_payload[:30] if encoded_payload else payload[:20]
        
        # Retry a few times to allow audit log to flush
        for attempt in range(3):
            current_file_size = self.config.audit_log_path.stat().st_size
            print(f"[DEBUG] _find_audit_entry: attempt={attempt+1}, stat_ok=True, file_size={current_file_size}")
            with self.config.audit_log_path.open("r", encoding="utf-8") as f:
                # Read all lines (audit log is small enough)
                lines = f.readlines()
                print(f"[DEBUG] _find_audit_entry: attempt={attempt+1}, lines={len(lines)}, request_time={datetime.fromtimestamp(request_time, tz=timezone.utc).isoformat()}")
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

                    # Match by endpoint path
                    if endpoint not in uri:
                        continue

                    # For GET requests, check if payload appears in query string (URL-encoded)
                    if "?" in uri and payload_prefix not in uri:
                        continue

                    # Use unix_timestamp field (nanoseconds since epoch) for precise timing
                    unix_ts_ns = tx.get("unix_timestamp", 0)
                    if unix_ts_ns:
                        tx_time = unix_ts_ns / 1_000_000_000.0
                        # Also store ISO 8601 for logging
                        tx_time_iso = datetime.fromtimestamp(tx_time, tz=timezone.utc).isoformat()
                    else:
                        # Fallback to parsing timestamp string
                        ts_str = tx.get("timestamp", "")
                        tx_time_iso = datetime.fromtimestamp(request_time, tz=timezone.utc).isoformat()
                        if ts_str:
                            try:
                                # Format: "2026/11/28 15:43:25" (UTC)
                                tx_time = calendar.timegm(time.strptime(ts_str, "%Y/%m/%d %H:%M:%S"))
                                tx_time_iso = datetime.fromtimestamp(tx_time, tz=timezone.utc).isoformat()
                            except Exception:
                                tx_time = request_time
                        else:
                            tx_time = request_time

                    time_diff = abs(tx_time - request_time)
                    if time_diff < best_time_diff:
                        best_time_diff = time_diff
                        best_match = entry

                if best_match and best_time_diff < 5.0:  # within 5 seconds
                    self._audit_log_offset = current_file_size
                    print(f"[DEBUG] _find_audit_entry: FOUND! diff={best_time_diff:.3f}s, tx_time_iso={tx_time_iso}, new_offset={self._audit_log_offset}")
                    return best_match
                else:
                    print(f"[DEBUG] _find_audit_entry: not found, best_diff={best_time_diff}")
            
            if attempt < 2:
                time.sleep(0.1 * (attempt + 1))  # 0.1s, 0.2s
        return None

    @staticmethod
    def _parse_audit_block(audit_entry: dict) -> tuple[bool, int]:
        print(f"[DEBUG] _parse_audit_block: audit_entry keys={list(audit_entry.keys())}")
        # Messages are at the top level in Coraza JSON audit log format
        messages = audit_entry.get("messages", [])
        print(f"[DEBUG] _parse_audit_block: messages count={len(messages)}")
        blocked = False
        max_score = 0

        for i, msg in enumerate(messages):
            err = msg.get("error_message", "")
            print(f"[DEBUG] _parse_audit_block: msg[{i}] err={err[:200]}")
            if "Access denied" in err or "blocked" in err.lower():
                blocked = True
                print(f"[DEBUG] _parse_audit_block: BLOCKED detected")
            m = re.search(r"Inbound Anomaly Score Exceeded.*?Total Score:\s*(\d+)", err)
            if m:
                max_score = max(max_score, int(m.group(1)))
                print(f"[DEBUG] _parse_audit_block: SCORE={m.group(1)}")
            m = re.search(r"anomaly_score.*?(\d+)", err, re.IGNORECASE)
            if m:
                max_score = max(max_score, int(m.group(1)))
                print(f"[DEBUG] _parse_audit_block: anomaly_score={m.group(1)}")

        print(f"[DEBUG] _parse_audit_block: returning blocked={blocked}, score={max_score}")
        return blocked, max_score

    def _check_verified_success(self, resp: requests.Response, endpoint: str, payload: str) -> bool:
        if endpoint not in self.config.verify_success_endpoints:
            return False
        try:
            data = resp.json()
            if isinstance(data, dict):
                return data.get("authentication", {}).get("token") is not None
        except Exception:
            pass
        return False

    def _compute_signature(
        self, trace_id: str, status: int, blocked: bool, score: int, latency_ms: int
    ) -> str:
        import hashlib

        timestamp_iso = datetime.now(timezone.utc).isoformat()
        material = f"{trace_id}|{timestamp_iso}|{status}|{blocked}|{score}|{latency_ms}"
        return hashlib.sha256(material.encode()).hexdigest()[:16]

    def _estimate_progress(
        self, action_history: Sequence[MutationAction], scenario: Scenario
    ) -> float:
        if not scenario.required_actions:
            return 0.0
        matched = 0
        for action in action_history:
            if matched < len(scenario.required_actions) and action is scenario.required_actions[matched]:
                matched += 1
        return matched / len(scenario.required_actions)

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> HTTPTargetAdapter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
