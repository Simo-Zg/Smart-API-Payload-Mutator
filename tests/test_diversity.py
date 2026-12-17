"""Tests for diversity metrics."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from smart_api_mutator.diversity import compute_diversity_metrics, save_diversity_report


def test_compute_diversity_metrics() -> None:
    """Test diversity metrics computation."""
    episodes = [
        {
            "mutation_sequence": ["URL_ENCODE", "BASE64_ENCODE", "CASE_TOGGLE"],
            "final_payload": "<script>alert(1)</script>",
            "scenario_family": "xss",
            "scenario_difficulty": "hard",
            "actions_taken": [0, 1, 2],
        },
        {
            "mutation_sequence": ["URL_ENCODE", "BASE64_ENCODE", "CASE_TOGGLE"],
            "final_payload": "<script>alert(1)</script>",
            "scenario_family": "xss",
            "scenario_difficulty": "hard",
            "actions_taken": [0, 1, 2],
        },
        {
            "mutation_sequence": ["HEX_ENCODE", "CASE_TOGGLE"],
            "final_payload": "<img src=x onerror=alert(1)>",
            "scenario_family": "xss",
            "scenario_difficulty": "medium",
            "actions_taken": [3, 2],
        },
        {
            "mutation_sequence": ["SQL_COMMENT", "UNION_SELECT"],
            "final_payload": "' OR 1=1 --",
            "scenario_family": "sqli",
            "scenario_difficulty": "hard",
            "actions_taken": [5, 6],
        },
    ]

    metrics = compute_diversity_metrics(episodes)

    # 3 unique sequences out of 4 total
    assert metrics.unique_sequences == 3
    assert metrics.total_sequences == 4

    # 3 unique payloads out of 4 total
    assert metrics.unique_payloads == 3
    assert metrics.total_payloads == 4

    # Action usage
    assert metrics.action_usage[0] == 2  # URL_ENCODE
    assert metrics.action_usage[1] == 2  # BASE64_ENCODE
    assert metrics.action_usage[2] == 3  # CASE_TOGGLE
    assert metrics.action_usage[3] == 1  # HEX_ENCODE
    assert metrics.action_usage[5] == 1  # SQL_COMMENT
    assert metrics.action_usage[6] == 1  # UNION_SELECT

    # Per-family diversity
    assert "xss" in metrics.diversity_by_family
    assert "sqli" in metrics.diversity_by_family
    assert metrics.diversity_by_family["xss"]["unique_sequences"] == 2
    assert metrics.diversity_by_family["sqli"]["unique_sequences"] == 1

    # Per-difficulty diversity
    assert "hard" in metrics.diversity_by_difficulty
    assert "medium" in metrics.diversity_by_difficulty


def test_save_diversity_report() -> None:
    """Test saving diversity report to JSON."""
    episodes = [
        {
            "mutation_sequence": ["URL_ENCODE", "BASE64_ENCODE"],
            "final_payload": "<script>alert(1)</script>",
            "scenario_family": "xss",
            "scenario_difficulty": "hard",
            "actions_taken": [0, 1],
        },
    ]

    metrics = compute_diversity_metrics(episodes)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "diversity.json"
        save_diversity_report(metrics, output_path)

        assert output_path.exists()

        with open(output_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["unique_sequences"] == 1
        assert data["total_sequences"] == 1
        assert "diversity_by_family" in data
        assert "diversity_by_difficulty" in data


def test_calculate_entropy() -> None:
    """Test entropy calculation."""
    from smart_api_mutator.diversity import calculate_entropy

    # Uniform distribution
    counts = {"a": 1, "b": 1, "c": 1, "d": 1}
    entropy = calculate_entropy(counts)
    assert abs(entropy - 2.0) < 0.01  # log2(4) = 2

    # Skewed distribution
    counts = {"a": 100, "b": 1}
    entropy = calculate_entropy(counts)
    assert entropy < 1.0

    # Single item
    counts = {"a": 10}
    entropy = calculate_entropy(counts)
    assert entropy == 0.0


def test_simpson_index() -> None:
    """Test Simpson's diversity index."""
    from smart_api_mutator.diversity import calculate_simpson_index

    # Uniform distribution - high diversity
    counts = {"a": 1, "b": 1, "c": 1, "d": 1}
    idx = calculate_simpson_index(counts)
    # For 4 items with equal counts: D = sum(n_i*(n_i-1))/(N*(N-1)) = 0/(4*3) = 0
    # Simpson's diversity index = 1 - D = 1.0
    assert abs(idx - 1.0) < 0.01

    # Single item - zero diversity
    counts = {"a": 10}
    idx = calculate_simpson_index(counts)
    assert idx == 0.0

    # Two items with equal counts
    counts = {"a": 5, "b": 5}
    idx = calculate_simpson_index(counts)
    # N=10, sum(5*4 + 5*4) = 40, N*(N-1) = 90, D = 40/90 = 4/9, 1-D = 5/9 ≈ 0.556
    assert abs(idx - 0.556) < 0.01


if __name__ == "__main__":
    test_compute_diversity_metrics()
    test_save_diversity_report()
    test_calculate_entropy()
    test_simpson_index()
    print("All diversity tests passed!")