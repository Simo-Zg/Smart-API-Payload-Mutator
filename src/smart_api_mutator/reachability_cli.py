"""CLI for reachability analysis of mutation space."""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

from .reachability import ReachabilityAnalyzer, analyze_all_scenarios, export_reachability_results
from .scenarios import default_scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze reachability of success states in mutation space"
    )
    parser.add_argument("--max-depth", type=int, default=13, help="Maximum search depth")
    parser.add_argument("--max-states", type=int, default=50000, help="Maximum states to explore")
    parser.add_argument("--scenario", type=str, help="Specific scenario ID to analyze")
    parser.add_argument(
        "--difficulty", choices=["easy", "medium", "hard"], help="Filter scenarios by difficulty"
    )
    parser.add_argument(
        "--family", choices=["xss", "sqli", "traversal"], help="Filter scenarios by family"
    )
    parser.add_argument(
        "--action-masking", action="store_true", default=True, help="Use action masking"
    )
    parser.add_argument(
        "--no-action-masking",
        dest="action_masking",
        action="store_false",
        help="Disable action masking",
    )
    parser.add_argument("--output", type=Path, help="Output JSONL file path")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    return parser.parse_args()


def main() -> None:
    # Ensure unbuffered output for CLI usage

    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

    args = parse_args()

    if args.scenario:
        # Analyze single scenario
        default_scenarios()
        scenario = next((s for s in default_scenarios() if s.scenario_id == args.scenario), None)
        if scenario is None:
            print(f"Scenario '{args.scenario}' not found", file=sys.stderr)
            sys.exit(1)

        analyzer = ReachabilityAnalyzer(max_depth=args.max_depth, max_states=args.max_states)
        result = analyzer.analyze(scenario)

        print(f"Scenario: {result.scenario_id}", flush=True)
        print(f"  Family: {result.family}", flush=True)
        print(f"  Difficulty: {result.difficulty}", flush=True)
        print(f"  Reachable: {result.reachable}", flush=True)
        print(f"  States explored: {result.states_explored}", flush=True)
        print(f"  Successful states: {result.successful_states}", flush=True)
        print(f"  Min success length: {result.min_success_length}", flush=True)
        print(f"  Truncation reason: {result.truncation_reason}", flush=True)
        if result.example_sequences:
            print(f"  Example sequences: {result.example_sequences}", flush=True)
    else:
        # Analyze all scenarios
        results = analyze_all_scenarios(
            max_depth=args.max_depth,
            max_states=args.max_states,
            use_action_masking=args.action_masking,
            difficulty_filter=args.difficulty,
            family_filter=args.family,
        )
        for r in results:
            print(
                f"{r.scenario_id}: reachable={r.reachable}, explored={r.states_explored}, "
                f"success={r.successful_states}, min_len={r.min_success_length}, "
                f"trunc={r.truncation_reason}",
                flush=True,
            )

        if args.output:
            export_reachability_results(results, args.output)
            print(f"Results exported to {args.output}", flush=True)


if __name__ == "__main__":
    main()
