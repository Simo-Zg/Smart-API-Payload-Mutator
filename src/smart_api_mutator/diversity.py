"""Diversity metrics for mutation sequences and payloads."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class DiversityMetrics:
    """Diversity metrics for a set of episodes."""

    # Sequence diversity
    unique_sequences: int
    total_sequences: int
    sequence_entropy: float
    top_sequences: list[tuple[tuple[str, ...], int]]
    sequence_diversity_index: float  # Simpson's diversity index

    # Payload diversity
    unique_payloads: int
    total_payloads: int
    payload_entropy: float
    top_payloads: list[tuple[str, int]]
    payload_diversity_index: float

    # Per-family diversity
    diversity_by_family: dict[str, dict[str, float]]

    # Per-difficulty diversity
    diversity_by_difficulty: dict[str, dict[str, float]]

    # Mutation action diversity
    action_usage: dict[str, int]
    action_entropy: float


def calculate_entropy(counts: dict[Any, int]) -> float:
    """Calculate Shannon entropy from counts."""
    import math

    total = sum(counts.values())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    return entropy


def calculate_simpson_index(counts: dict[Any, int]) -> float:
    """Calculate Simpson's diversity index (1 - D)."""
    total = sum(counts.values())
    if total <= 1:
        return 0.0
    # D = sum(n_i * (n_i - 1)) / (N * (N - 1))
    numerator = sum(c * (c - 1) for c in counts.values())
    denominator = total * (total - 1)
    if denominator == 0:
        return 0.0
    return 1.0 - (numerator / denominator)


def compute_diversity_metrics(episodes: list[dict[str, Any]]) -> DiversityMetrics:
    """Compute diversity metrics from episode data.

    Episodes should contain:
    - 'mutation_sequence': list of action names
    - 'final_payload': string
    - 'scenario_family': string
    - 'scenario_difficulty': string
    - 'actions_taken': list of action indices
    """
    sequences = []
    payloads = []
    actions_all = []

    family_sequences = {}
    family_payloads = {}
    difficulty_sequences = {}
    difficulty_payloads = {}

    for ep in episodes:
        seq = tuple(ep.get("mutation_sequence", []))
        payload = ep.get("final_payload", "")
        family = ep.get("scenario_family", "unknown")
        difficulty = ep.get("scenario_difficulty", "unknown")
        actions = ep.get("actions_taken", [])

        sequences.append(seq)
        payloads.append(payload)
        actions_all.extend(actions)

        # Per-family
        if family not in family_sequences:
            family_sequences[family] = []
            family_payloads[family] = []
        family_sequences[family].append(seq)
        family_payloads[family].append(payload)

        # Per-difficulty
        if difficulty not in difficulty_sequences:
            difficulty_sequences[difficulty] = []
            difficulty_payloads[difficulty] = []
        difficulty_sequences[difficulty].append(seq)
        difficulty_payloads[difficulty].append(payload)

    # Sequence metrics
    seq_counter = Counter(sequences)
    unique_sequences = len(seq_counter)
    total_sequences = len(sequences)
    sequence_entropy = calculate_entropy(seq_counter)
    sequence_diversity_index = calculate_simpson_index(seq_counter)
    top_sequences = seq_counter.most_common(10)

    # Payload metrics
    payload_counter = Counter(payloads)
    unique_payloads = len(payload_counter)
    total_payloads = len(payloads)
    payload_entropy = calculate_entropy(payload_counter)
    payload_diversity_index = calculate_simpson_index(payload_counter)
    top_payloads = payload_counter.most_common(10)

    # Action metrics
    action_counter = Counter(actions_all)
    action_usage = dict(action_counter)
    action_entropy = calculate_entropy(action_counter)

    # Per-family diversity
    diversity_by_family = {}
    for fam in family_sequences:
        seq_counts = Counter(family_sequences[fam])
        payload_counts = Counter(family_payloads[fam])
        diversity_by_family[fam] = {
            "unique_sequences": len(seq_counts),
            "total_sequences": len(family_sequences[fam]),
            "sequence_entropy": calculate_entropy(seq_counts),
            "sequence_diversity_index": calculate_simpson_index(seq_counts),
            "unique_payloads": len(payload_counts),
            "total_payloads": len(family_payloads[fam]),
            "payload_entropy": calculate_entropy(payload_counts),
            "payload_diversity_index": calculate_simpson_index(payload_counts),
        }

    # Per-difficulty diversity
    diversity_by_difficulty = {}
    for diff in difficulty_sequences:
        seq_counts = Counter(difficulty_sequences[diff])
        payload_counts = Counter(difficulty_payloads[diff])
        diversity_by_difficulty[diff] = {
            "unique_sequences": len(seq_counts),
            "total_sequences": len(difficulty_sequences[diff]),
            "sequence_entropy": calculate_entropy(seq_counts),
            "sequence_diversity_index": calculate_simpson_index(seq_counts),
            "unique_payloads": len(payload_counts),
            "total_payloads": len(difficulty_payloads[diff]),
            "payload_entropy": calculate_entropy(payload_counts),
            "payload_diversity_index": calculate_simpson_index(payload_counts),
        }

    return DiversityMetrics(
        unique_sequences=unique_sequences,
        total_sequences=total_sequences,
        sequence_entropy=sequence_entropy,
        top_sequences=top_sequences,
        sequence_diversity_index=sequence_diversity_index,
        unique_payloads=unique_payloads,
        total_payloads=total_payloads,
        payload_entropy=payload_entropy,
        top_payloads=top_payloads,
        payload_diversity_index=payload_diversity_index,
        diversity_by_family=diversity_by_family,
        diversity_by_difficulty=diversity_by_difficulty,
        action_usage=action_usage,
        action_entropy=action_entropy,
    )


def save_diversity_report(metrics: DiversityMetrics, output_path: Path) -> None:
    """Save diversity metrics to JSON file."""
    data = {
        "unique_sequences": metrics.unique_sequences,
        "total_sequences": metrics.total_sequences,
        "sequence_entropy": metrics.sequence_entropy,
        "top_sequences": metrics.top_sequences,
        "sequence_diversity_index": metrics.sequence_diversity_index,
        "unique_payloads": metrics.unique_payloads,
        "total_payloads": metrics.total_payloads,
        "payload_entropy": metrics.payload_entropy,
        "top_payloads": metrics.top_payloads,
        "payload_diversity_index": metrics.payload_diversity_index,
        "diversity_by_family": metrics.diversity_by_family,
        "diversity_by_difficulty": metrics.diversity_by_difficulty,
        "action_usage": metrics.action_usage,
        "action_entropy": metrics.action_entropy,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_episodes_from_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load episodes from JSONL file."""
    episodes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                episodes.append(json.loads(line))
    return episodes


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute diversity metrics from evaluation results"
    )
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file with episodes")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file for metrics")
    args = parser.parse_args()

    episodes = load_episodes_from_jsonl(args.input)
    metrics = compute_diversity_metrics(episodes)
    save_diversity_report(metrics, args.output)

    print(f"Unique sequences: {metrics.unique_sequences}/{metrics.total_sequences}")
    print(f"Sequence entropy: {metrics.sequence_entropy:.3f}")
    print(f"Sequence diversity index: {metrics.sequence_diversity_index:.3f}")
    print(f"Unique payloads: {metrics.unique_payloads}/{metrics.total_payloads}")
    print(f"Payload entropy: {metrics.payload_entropy:.3f}")
    print(f"Payload diversity index: {metrics.payload_diversity_index:.3f}")
    print(f"Action entropy: {metrics.action_entropy:.3f}")


if __name__ == "__main__":
    main()
