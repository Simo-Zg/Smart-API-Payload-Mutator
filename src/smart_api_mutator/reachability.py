"""Reachability analysis for mutation space exploration.

Determines whether each simulated scenario can be solved within its action
and step limits by systematically searching bounded mutation sequences
using the public simulator interface.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .mutations import MutationAction, MutationEngine
from .scenarios import Scenario, default_scenarios
from .target import SimulatedTarget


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
    final_payloads: list[str]
    truncation_reason: str | None
    action_masking_removed_solutions: bool = False


class ReachabilityAnalyzer:
    """Analyzes reachability of success states in mutation space using the simulator."""

    def __init__(
        self, max_depth: int = 13, max_states: int = 100000, use_action_masking: bool = True
    ) -> None:
        self.max_depth = max_depth
        self.max_states = max_states
        self.use_action_masking = use_action_masking
        self.engine = MutationEngine()
        self._success_cache: dict[tuple[int, ...], bool] = {}
        self._current_scenario_id: str = ""

    def analyze(self, scenario: Scenario) -> ReachabilityResult:
        """Analyze reachability for a single scenario using the simulator."""
        initial_payload = scenario.seed_payloads[0]
        self._current_scenario_id = scenario.scenario_id

        # Create a fresh target for this scenario
        target = SimulatedTarget()
        target.reset(scenario)

        # BFS with state deduplication
        # State key includes: payload, step count, action history hash, scenario_id
        visited: set[tuple[str, int, str, str]] = set()
        queue = deque()
        queue.append((initial_payload, 0, []))

        states_explored = 0
        successful_states = 0
        min_success_length: int | None = None
        example_sequences: list[list[int]] = []
        final_payloads: list[str] = []
        truncation_reason: str | None = None
        action_masking_removed_solutions = False

        # Add initial state
        initial_key = self._make_state_key(initial_payload, 0, [], scenario.scenario_id)
        visited.add(initial_key)

        while queue and states_explored < self.max_states:
            current_payload, depth, action_seq = queue.popleft()
            states_explored += 1

            # Check if we've found a solution using cached target interaction
            success = self._check_sequence_success(target, action_seq)

            if success:
                successful_states += 1
                if min_success_length is None or depth < min_success_length:
                    min_success_length = depth
                example_sequences.append(action_seq.copy())
                final_payloads.append(current_payload)
                # Don't expand further from success states
                continue

            # Stop if at max depth
            if depth >= self.max_depth:
                continue

            # Get valid actions - use action masking if enabled
            if self.use_action_masking:
                valid_actions = self._get_valid_actions_masked(scenario.challenge_family)
                if len(valid_actions) != self._get_valid_actions_unmasked(
                    scenario.challenge_family
                ):
                    # Check if masking removed potential solutions
                    action_masking_removed_solutions = True
            else:
                valid_actions = self._get_valid_actions_unmasked(scenario.challenge_family)

            # Try each valid action
            for action in valid_actions:
                # Apply mutation
                result = self.engine.apply(current_payload, MutationAction(action))
                if not result.valid:
                    continue

                new_payload = result.payload
                new_seq = action_seq + [action]

                # State deduplication using composite key
                new_key = self._make_state_key(
                    new_payload, depth + 1, new_seq, scenario.scenario_id
                )

                if new_key in visited:
                    continue
                visited.add(new_key)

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
            final_payloads=final_payloads,
            truncation_reason=truncation_reason,
            action_masking_removed_solutions=action_masking_removed_solutions,
        )

    def _make_state_key(
        self, payload: str, step_count: int, action_seq: list[int], scenario_id: str
    ) -> tuple[str, int, str, str]:
        """Create a stable deduplication key from observable state."""
        # Include action history hash for distinguishing same payload from different paths
        action_hash = hash(tuple(action_seq)) if action_seq else 0
        return (payload, step_count, str(action_hash), scenario_id)

    def _get_valid_actions_unmasked(self, family: str) -> list[int]:
        """Get valid actions for a challenge family without masking."""
        from .curriculum import FAMILY_ACTION_MASKS

        mask = FAMILY_ACTION_MASKS.get(family, np.ones(18, dtype=bool))
        # pyright infers union type from dict values; both set and ndarray are iterable
        return [i for i, valid in enumerate(mask) if valid]  # type: ignore[return-value]

    def _get_valid_actions_masked(self, family: str) -> list[int]:
        """Get valid actions using the action mask for the family."""
        from .curriculum import get_action_mask

        # Use the same masking logic as the environment
        mask = get_action_mask(family, 18)
        return [i for i, valid in enumerate(mask) if valid]

    def _check_sequence_success(self, target: SimulatedTarget, action_seq: list[int]) -> bool:
        """Check if an action sequence succeeds by replaying it on the target."""
        # Use cache to avoid recomputing
        cache_key = tuple(action_seq)
        if cache_key in self._success_cache:
            return self._success_cache[cache_key]

        # Use the environment-based check but only once per unique sequence
        from .environment import APIFuzzerEnv
        from .scenarios import default_scenarios

        # Find the scenario (we need it for the environment)
        scenario = next(
            s for s in default_scenarios() if s.scenario_id == self._current_scenario_id
        )
        check_target = SimulatedTarget()
        env = APIFuzzerEnv(difficulty=scenario.difficulty, target=check_target)
        obs, info = env.reset(options={"scenario_id": self._current_scenario_id})
        env.action_space.seed(42)

        terminated = truncated = False
        success = False

        for action in action_seq:
            if terminated or truncated:
                break
            obs, reward, terminated, truncated, info = env.step(action)
            if info.get("objective_verified", False):
                success = True
                break

        self._success_cache[cache_key] = success
        return success


def analyze_all_scenarios(
    max_depth: int = 13,
    max_states: int = 100000,
    use_action_masking: bool = True,
    scenario_filter: str | None = None,
    family_filter: str | None = None,
    difficulty_filter: str | None = None,
) -> list[ReachabilityResult]:
    """Analyze reachability for all default scenarios with optional filters."""
    analyzer = ReachabilityAnalyzer(
        max_depth=max_depth, max_states=max_states, use_action_masking=use_action_masking
    )
    scenarios = default_scenarios()

    # Apply filters
    if scenario_filter:
        scenarios = [s for s in scenarios if s.scenario_id == scenario_filter]
    if family_filter:
        scenarios = [s for s in scenarios if s.challenge_family == family_filter]
    if difficulty_filter:
        scenarios = [s for s in scenarios if s.difficulty.value == difficulty_filter]

    results = []
    for scenario in scenarios:
        result = analyzer.analyze(scenario)
        results.append(result)

    return results


def export_reachability_results(results: list[ReachabilityResult], output_path: str) -> None:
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
                "final_payloads": result.final_payloads,
                "truncation_reason": result.truncation_reason,
                "action_masking_removed_solutions": result.action_masking_removed_solutions,
            }
            f.write(json.dumps(record) + "\n")
