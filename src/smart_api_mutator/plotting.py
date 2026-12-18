"""Plotting utilities for experiment results."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
    import pandas as pd
    import seaborn as sns

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
    import pandas as pd
    import seaborn as sns

    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    if not TYPE_CHECKING:
        plt = None  # type: ignore[assignment]
        mticker = None  # type: ignore[assignment]
        sns = None  # type: ignore[assignment]
        pd = None  # type: ignore[assignment]
        np = None  # type: ignore[assignment]


def check_plotting() -> None:
    """Check if plotting dependencies are available."""
    if not PLOTTING_AVAILABLE:
        raise ImportError(
            "Plotting requires matplotlib and seaborn: pip install matplotlib seaborn"
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL file."""
    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_csv(path: Path) -> list[dict[str, Any]]:
    """Load CSV file."""
    import csv

    data = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)
    return data


def plot_ablation_comparison(
    ablation_jsonl: Path, output_path: Path, metrics: list[str] | None = None
) -> None:
    """Plot ablation experiment comparison."""
    check_plotting()

    if metrics is None:
        metrics = [
            "verified_objective_rate",
            "mean_return",
            "mean_steps",
            "sequence_diversity_index",
        ]

    data = load_jsonl(ablation_jsonl)
    if not data:
        warnings.warn("No data in ablation results", stacklevel=2)
        return

    configs = [d["config_name"] for d in data]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for ax, metric in zip(axes, metrics, strict=False):
        values = [d.get(metric, 0) for d in data]

        bars = ax.bar(configs, values, color=sns.color_palette("husl", len(configs)))
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=45)

        for bar, val in zip(bars, values, strict=False):
            ax.annotate(
                f"{val:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_curves(
    csv_path: Path,
    output_path: Path,
    x_col: str = "total_timesteps",
    y_cols: list[str] | None = None,
) -> None:
    """Plot training curves from CSV."""
    check_plotting()

    if y_cols is None:
        y_cols = ["rollout/ep_rew_mean", "rollout/ep_len_mean", "train/loss", "train/entropy_loss"]

    import pandas as pd

    df = pd.read_csv(csv_path)

    if x_col not in df.columns:
        warnings.warn(f"Column {x_col} not found in CSV", stacklevel=2)
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for ax, y_col in zip(axes, y_cols, strict=False):
        if y_col not in df.columns:
            ax.text(
                0.5,
                0.5,
                f"Column {y_col} not found",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        ax.plot(df[x_col], df[y_col], linewidth=1.5)
        ax.set_xlabel(x_col.replace("_", " ").title())
        ax.set_ylabel(y_col.replace("/", " ").title())
        ax.set_title(y_col.replace("/", " ").title())
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_success_heatmap(eval_jsonl: Path, output_path: Path, group_by: str = "family") -> None:
    """Plot success rate heatmap by family/difficulty."""
    check_plotting()

    data = load_jsonl(eval_jsonl)
    if not data:
        warnings.warn("No data in evaluation results", stacklevel=2)
        return

    import pandas as pd

    df = pd.DataFrame(data)

    if group_by == "family":
        if "challenge_family" not in df.columns:
            warnings.warn("No challenge_family column in data", stacklevel=2)
            return
        group_col = "challenge_family"
    elif group_by == "difficulty":
        if "difficulty" not in df.columns:
            warnings.warn("No difficulty column in data", stacklevel=2)
            return
        group_col = "difficulty"
    else:
        raise ValueError(f"Unknown group_by: {group_by}")

    success_col = "verified_success"
    if success_col not in df.columns:
        success_col = "objective_verified"
    if success_col not in df.columns:
        warnings.warn(f"No success column found ({success_col})", stacklevel=2)
        return

    pivot = df.groupby(group_col)[success_col].mean().reset_index()
    pivot.columns = [group_col, "success_rate"]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(
        pivot[group_col], pivot["success_rate"], color=sns.color_palette("viridis", len(pivot))
    )
    ax.set_xlabel("Success Rate")
    ax.set_title(f"Success Rate by {group_by.title()}")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    for bar, rate in zip(bars, pivot["success_rate"], strict=False):
        ax.annotate(
            f"{rate:.1%}",
            xy=(rate, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=10,
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_scenario_comparison(eval_jsonl: Path, output_path: Path) -> None:
    """Plot per-scenario success rates."""
    check_plotting()

    data = load_jsonl(eval_jsonl)
    if not data:
        warnings.warn("No data in evaluation results", stacklevel=2)
        return

    import pandas as pd

    df = pd.DataFrame(data)

    if "scenario_id" not in df.columns or "verified_success" not in df.columns:
        warnings.warn("Required columns not found", stacklevel=2)
        return

    success_rates = df.groupby("scenario_id")["verified_success"].mean().reset_index()
    success_rates.columns = ["scenario_id", "success_rate"]
    success_rates = success_rates.sort_values("success_rate", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        success_rates["scenario_id"],
        success_rates["success_rate"],
        color=sns.color_palette("RdYlGn", len(success_rates)),
    )
    ax.set_xlabel("Success Rate")
    ax.set_title("Success Rate by Scenario")
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))

    for bar, rate in zip(bars, success_rates["success_rate"], strict=False):
        ax.annotate(
            f"{rate:.1%}",
            xy=(rate, bar.get_y() + bar.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9,
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_diversity_comparison(diversity_json: Path, output_path: Path) -> None:
    """Plot diversity metrics comparison."""
    check_plotting()

    with open(diversity_json, encoding="utf-8") as f:
        data = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    metrics = [
        ("sequence_entropy", "Sequence Entropy"),
        ("sequence_diversity_index", "Sequence Diversity Index"),
        ("payload_entropy", "Payload Entropy"),
        ("payload_diversity_index", "Payload Diversity Index"),
    ]

    for ax, (key, title) in zip(axes, metrics, strict=False):
        val = data.get(key, 0)
        ax.bar([key], [val], color=sns.color_palette("husl")[0])
        ax.set_title(title)
        ax.set_ylabel("Value")
        ax.annotate(
            f"{val:.3f}",
            xy=(0, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_reward_ablation_summary(ablation_jsonl: Path, output_path: Path) -> None:
    """Create a comprehensive reward ablation summary plot."""
    check_plotting()

    data = load_jsonl(ablation_jsonl)
    if not data:
        warnings.warn("No data in ablation results", stacklevel=2)
        return

    import pandas as pd

    df = pd.DataFrame(data)

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    # 1. Success rate comparison
    ax1 = fig.add_subplot(gs[0, 0])
    configs = df["config_name"].tolist()
    rates = df["verified_objective_rate"].tolist()
    colors = sns.color_palette("RdYlGn", len(configs))
    bars = ax1.bar(configs, rates, color=colors)
    ax1.set_ylabel("Success Rate")
    ax1.set_title("Verified Objective Rate by Config")
    ax1.set_ylim(0, 1)
    ax1.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax1.tick_params(axis="x", rotation=45)
    for bar, rate in zip(bars, rates, strict=False):
        ax1.annotate(
            f"{rate:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, rate),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 2. Mean return
    ax2 = fig.add_subplot(gs[0, 1])
    returns = df["mean_return"].tolist()
    bars = ax2.bar(configs, returns, color=sns.color_palette("viridis", len(configs)))
    ax2.set_ylabel("Mean Return")
    ax2.set_title("Mean Episode Return")
    ax2.tick_params(axis="x", rotation=45)
    for bar, ret in zip(bars, returns, strict=False):
        ax2.annotate(
            f"{ret:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, ret),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 3. Mean steps
    ax3 = fig.add_subplot(gs[0, 2])
    steps = df["mean_steps"].tolist()
    bars = ax3.bar(configs, steps, color=sns.color_palette("plasma", len(configs)))
    ax3.set_ylabel("Mean Steps")
    ax3.set_title("Mean Episode Length")
    ax3.tick_params(axis="x", rotation=45)
    for bar, step in zip(bars, steps, strict=False):
        ax3.annotate(
            f"{step:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, step),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 4. Per-family success rates (heatmap-style)
    ax4 = fig.add_subplot(gs[1, :])
    families = set()
    for d in data:
        if "results_by_family" in d:
            families.update(d["results_by_family"].keys())

    if families:
        fam_list = sorted(families)
        n_fam = len(fam_list)
        n_conf = len(configs)

        matrix = np.zeros((n_fam, n_conf))
        for j, d in enumerate(data):
            if "results_by_family" in d:
                for i, fam in enumerate(fam_list):
                    if fam in d["results_by_family"]:
                        matrix[i, j] = d["results_by_family"][fam].get("mean_return", 0)

        im = ax4.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=-5, vmax=5)
        ax4.set_xticks(range(n_conf))
        ax4.set_xticklabels(configs, rotation=45, ha="right")
        ax4.set_yticks(range(n_fam))
        ax4.set_yticklabels(fam_list)
        ax4.set_title("Mean Return by Family and Config")
        plt.colorbar(im, ax=ax4)

    # 5. Training time
    ax5 = fig.add_subplot(gs[2, 0])
    times = df["training_time_seconds"].tolist()
    bars = ax5.bar(configs, times, color=sns.color_palette("coolwarm", len(configs)))
    ax5.set_ylabel("Time (seconds)")
    ax5.set_title("Training Time")
    ax5.tick_params(axis="x", rotation=45)
    for bar, t in zip(bars, times, strict=False):
        ax5.annotate(
            f"{t:.0f}s",
            xy=(bar.get_x() + bar.get_width() / 2, t),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 6. Scenario coverage
    ax6 = fig.add_subplot(gs[2, 1])
    coverage = df["scenario_coverage"].tolist()
    bars = ax6.bar(configs, coverage, color=sns.color_palette("cividis", len(configs)))
    ax6.set_ylabel("Coverage")
    ax6.set_title("Scenario Coverage")
    ax6.set_ylim(0, 1)
    ax6.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax6.tick_params(axis="x", rotation=45)
    for bar, cov in zip(bars, coverage, strict=False):
        ax6.annotate(
            f"{cov:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, cov),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 7. Steps to success
    ax7 = fig.add_subplot(gs[2, 2])
    steps_succ = df["steps_to_success_mean"].tolist()
    bars = ax7.bar(configs, steps_succ, color=sns.color_palette("magma", len(configs)))
    ax7.set_ylabel("Steps")
    ax7.set_title("Mean Steps to Success")
    ax7.tick_params(axis="x", rotation=45)
    for bar, s in zip(bars, steps_succ, strict=False):
        ax7.annotate(
            f"{s:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, s),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_plots(results_dir: Path, output_dir: Path) -> dict[str, Path]:
    """Generate all standard plots from results directory."""
    check_plotting()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plots = {}

    ablation_path = results_dir / "ablation_results.jsonl"
    if ablation_path.exists():
        out = output_dir / "ablation_comparison.png"
        plot_ablation_comparison(ablation_path, out)
        plots["ablation_comparison"] = out

        out = output_dir / "ablation_summary.png"
        plot_reward_ablation_summary(ablation_path, out)
        plots["ablation_summary"] = out

    eval_path = results_dir / "eval.jsonl"
    if eval_path.exists():
        out = output_dir / "success_heatmap_family.png"
        plot_success_heatmap(eval_path, out, group_by="family")
        plots["success_heatmap_family"] = out

        out = output_dir / "success_heatmap_difficulty.png"
        plot_success_heatmap(eval_path, out, group_by="difficulty")
        plots["success_heatmap_difficulty"] = out

        out = output_dir / "scenario_comparison.png"
        plot_scenario_comparison(eval_path, out)
        plots["scenario_comparison"] = out

    diversity_path = results_dir / "diversity.json"
    if diversity_path.exists():
        out = output_dir / "diversity_metrics.png"
        plot_diversity_comparison(diversity_path, out)
        plots["diversity_metrics"] = out

    for csv_file in results_dir.glob("*.csv"):
        if "progress" in csv_file.name or "monitor" in csv_file.name:
            out = output_dir / f"training_curves_{csv_file.stem}.png"
            plot_training_curves(csv_file, out)
            plots[f"training_curves_{csv_file.stem}"] = out

    return plots


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate plots from experiment results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    if not PLOTTING_AVAILABLE:
        print("Plotting dependencies not available. Install with: pip install matplotlib seaborn")
        return

    plots = generate_all_plots(args.results_dir, args.output_dir)
    for name, path in plots.items():
        print(f"Generated: {name} -> {path}")


if __name__ == "__main__":
    main()
