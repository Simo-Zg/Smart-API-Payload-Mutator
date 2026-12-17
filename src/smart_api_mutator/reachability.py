"""Reachability analysis for mutation space exploration.

Determines whether each simulated scenario can be solved within its action
and step limits by systematically searching bounded mutation sequences.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .mutations import MutationAction, MutationEngine
from .scenarios import Scenario, default_scenarios


@dataclass(frozen=True, slots=True)
class ReachabilityResult:
    """Result of reachability analysis for a single scenario."""
    scenario_id: str
    family: str
    difficulty: str
    max_depth: int
    states_explored: int
    reachable: bool
    successful_states: int
    min_success_length: int | None
    example_sequences: list[list[int]]
    truncation_reason: str | None


class ReachabilityAnalyzer:
    """Analyzes reachability of success states in mutation space."""

    def __init__(
        self,
        max_depth: int = 13,
        max_states: int = 100000,
        deduplicate: bool = True,
    ) -> None:
        self.max_depth = max_depth
        self.max_states = max_states
        self.deduplicate = deduplicate
        self.engine = MutationEngine()

    def analyze(self, scenario: Scenario) -> ReachabilityResult:
        """Analyze reachability for a single scenario."""
        initial_payload = scenario.seed_payloads[0]
        # Convert required actions to their integer values for comparison
        required_actions = [int(a) for a in scenario.required_actions]

        # BFS with state deduplication
        visited: set[str] = set()
        queue = deque()
        queue.append((initial_payload, 0, []))  # (payload, depth, action_sequence)

        states_explored = 0
        successful_states = 0
        min_success_length: int | None = None
        example_sequences: list[list[int]] = []
        truncation_reason: str | None = None

        # Add initial state
        visited.add(initial_payload)

        while queue and states_explored < self.max_states:
            current_payload, depth, action_seq = queue.popleft()
            states_explored += 1

            # Check if we've found a solution
            if depth > 0 and depth <= len(required_actions):
                if action_seq == required_actions[:depth]:
                    # Valid prefix
                    if depth == len(required_actions):
                        successful_states += 1
                        if min_success_length is None or depth < min_success_length:
                            min_success_length = depth
                        example_sequences.append(action_seq.copy())
                        # Don't expand further from success states
                        continue

            # Stop if at max depth
            if depth >= self.max_depth:
                continue

            # Get valid actions for this scenario's family
            valid_actions = self._get_valid_actions(scenario.challenge_family)

            # Try each valid action
            for action in valid_actions:
                result = self.engine.apply(current_payload, MutationAction(action))
                if not result.valid:
                    continue

                new_payload = result.payload
                new_seq = action_seq + [action]

                if self.deduplicate:
                    if new_payload in visited:
                        continue
                    visited.add(new_payload)

                if len(queue) < self.max_states:
                    queue.append((new_payload, depth + 1, new_seq))

        # Determine truncation reason
        if states_explored >= self.max_states:
            truncation_reason = f"max_states ({self.max_states}) reached"
        elif not queue:
            truncation_reason = "search space exhausted"
        else:
            truncation_reason = "max_depth reached"

        reachable = successful_states > 0

        return ReachabilityResult(
            scenario_id=scenario.scenario_id,
            family=scenario.challenge_family,
            difficulty=scenario.difficulty.value,
            max_depth=self.max_depth,
            states_explored=states_explored,
            reachable=reachable,
            successful_states=successful_states,
            min_success_length=min_success_length,
            example_sequences=example_sequences,
            truncation_reason=truncation_reason,
        )

    def _get_valid_actions(self, family: str) -> list[int]:
        """Get valid actions for a challenge family."""
        # Use the action masks from curriculum
        from .curriculum import FAMILY_ACTION_MASKS
        mask = FAMILY_ACTION_MASKS.get(family, np.ones(18, dtype=bool))
        return [i for i, valid in enumerate(mask) if valid]


def analyze_all_scenarios(
    max_depth: int = 13,
    max_states: int = 100000,
) -> list[ReachabilityResult]:
    """Analyze reachability for all default scenarios."""
    analyzer = ReachabilityAnalyzer(max_depth=max_depth, max_states=max_states)
    scenarios = default_scenarios()
    results = []

    for scenario in scenarios:
        result = analyzer.analyze(scenario)
        results.append(result)

    return results


def export_reachability_results(
    results: list[ReachabilityResult],
    output_path: str,
) -> None:
    """Export reachability results as JSONL."""
    import json
    from pathlib import Path

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            record = {
                "scenario_id": result.scenario_id,
                "family": result.family,
                "difficulty": result.difficulty,
                "max_depth": result.max_depth,
                "states_explored": result.states_explored,
                "reachable": result.reachable,
                "successful_states": result.successful_states,
                "min_success_length": result.min_success_length,
                "example_sequences": result.example_sequences,
                "truncation_reason": result.truncation_reason,
            }
            f.write(json.dumps(record) + "\n")