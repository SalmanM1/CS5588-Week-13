"""Reporting utilities: CSV + comparison grid images + markdown summary."""

from __future__ import annotations

import csv
import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # headless backend; avoids Tk/tcl issues on Windows
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402


def write_metrics_csv(rows: List[Dict], path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_comparison_grid(
    scenario_id: str,
    scenario_label: str,
    naive_images: List[Image.Image],
    structured_images: List[Image.Image],
    out_path: str,
) -> None:
    """Render a naive vs structured grid for one scenario."""

    n_cols = max(len(naive_images), len(structured_images), 1)
    fig, axes = plt.subplots(2, n_cols, figsize=(3 * n_cols, 6.5))
    if n_cols == 1:
        axes = [[axes[0]], [axes[1]]]

    for row, (label, imgs) in enumerate(
        [("Naive prompt", naive_images), ("Structured + negative", structured_images)]
    ):
        for col in range(n_cols):
            ax = axes[row][col]
            ax.axis("off")
            if col < len(imgs):
                ax.imshow(imgs[col])
            if col == 0:
                ax.set_title(label, loc="left", fontsize=11)

    fig.suptitle(f"{scenario_id}: {scenario_label}", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_summary_bar_chart(
    summary: Dict[str, Dict[str, float]],
    out_path: str,
) -> None:
    """Bar chart comparing averaged metrics across strategies."""

    metrics = ["prompt_alignment", "consistency", "diversity", "visual_quality"]
    strategies = list(summary.keys())

    x = range(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, strategy in enumerate(strategies):
        values = [summary[strategy][m] for m in metrics]
        offsets = [xi + (i - 0.5) * width for xi in x]
        ax.bar(offsets, values, width, label=strategy)

    ax.set_xticks(list(x))
    ax.set_xticklabels(metrics, rotation=15)
    ax.set_ylabel("score")
    ax.set_title("Naive vs Structured prompts - averaged CLIP metrics")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(
    summary: Dict[str, Dict[str, float]],
    rows: List[Dict],
    scenario_labels: Dict[str, str],
    out_path: str,
) -> None:
    """Produce a short markdown summary suitable for the PPT/GitHub."""

    lines: List[str] = []
    lines.append("# Pet Health Diffusion - Evaluation Report\n")
    lines.append(
        "All images are **AI-generated educational illustrations**. "
        "They are not real photographs and must not be used for clinical diagnosis.\n"
    )

    lines.append("## Aggregate metrics (averaged across scenarios)\n")
    lines.append("| strategy | prompt_alignment | consistency | diversity | visual_quality | n_scenarios |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for strategy, s in summary.items():
        lines.append(
            f"| {strategy} | {s['prompt_alignment']:.4f} | {s['consistency']:.4f} | "
            f"{s['diversity']:.4f} | {s['visual_quality']:.4f} | {int(s['n_scenarios'])} |"
        )

    lines.append("\n## Per-scenario metrics\n")
    lines.append("| scenario | strategy | prompt_alignment | consistency | diversity | visual_quality |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in rows:
        label = scenario_labels.get(r["scenario_id"], "")
        lines.append(
            f"| {r['scenario_id']} {label} | {r['strategy']} | "
            f"{r['prompt_alignment']:.4f} | {r['consistency']:.4f} | "
            f"{r['diversity']:.4f} | {r['visual_quality']:.4f} |"
        )

    lines.append(
        "\n## Interpretation guide\n"
        "- **prompt_alignment**: CLIP cosine similarity between each generated image "
        "and its text prompt. Higher is better (subject fidelity).\n"
        "- **consistency**: mean pairwise CLIP similarity between samples of the same "
        "scenario/strategy. Higher means the controller produces stable outputs.\n"
        "- **diversity**: 1 - consistency. Healthy generation needs a balance.\n"
        "- **visual_quality**: CLIP similarity to a generic 'high quality photograph' "
        "reference prompt; a cheap no-reference quality proxy.\n"
    )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
