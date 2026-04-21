"""End-to-end experiment runner.

Reads ``data/inputs.json``, builds naive + structured prompts for every
scenario, runs Stable Diffusion to generate a batch of images for each
(scenario, strategy) combination, evaluates them with CLIP-based metrics,
and writes a full report to ``reports/`` plus the raw images to
``outputs/``.

Usage (from the project folder)::

    python main.py                         # default settings
    python main.py --num-images 2 --steps 2  # faster smoke test
    python main.py --model runwayml/stable-diffusion-v1-5 --steps 25 --guidance 7.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

# Make ``src`` importable whether or not the project is pip-installed.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.evaluation import (  # noqa: E402
    CLIPScorer,
    ScenarioMetrics,
    evaluate_batch,
    metrics_to_rows,
    summarize_by_strategy,
)
from src.pipeline import (  # noqa: E402
    DEFAULT_MODEL_ID,
    GenerationConfig,
    StableDiffusionRunner,
)
from src.prompts import build_prompts  # noqa: E402
from src.report import (  # noqa: E402
    save_comparison_grid,
    save_summary_bar_chart,
    write_markdown_report,
    write_metrics_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pet Health Diffusion experiment")
    parser.add_argument(
        "--inputs",
        default=os.path.join(HERE, "data", "inputs.json"),
        help="Path to the structured-input JSON file.",
    )
    parser.add_argument(
        "--outputs",
        default=os.path.join(HERE, "outputs"),
        help="Directory to write generated PNGs to.",
    )
    parser.add_argument(
        "--reports",
        default=os.path.join(HERE, "reports"),
        help="Directory to write CSV/markdown/plots to.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--num-images", type=int, default=3)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=0.0)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Generate images only, skip CLIP evaluation (no extra model download).",
    )
    return parser.parse_args()


def scenario_label(scenario: Dict) -> str:
    return f"{scenario['breed']} {scenario['animal_type']} - {scenario['condition']}"


def run() -> None:
    args = parse_args()

    with open(args.inputs, "r", encoding="utf-8") as fh:
        scenarios = json.load(fh)["scenarios"]

    print(f"[main] Loaded {len(scenarios)} scenarios from {args.inputs}")
    print(f"[main] Model: {args.model}")

    runner = StableDiffusionRunner(model_id=args.model)
    gen_cfg = GenerationConfig(
        num_images=args.num_images,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        base_seed=args.seed,
    )

    scorer = None if args.skip_eval else CLIPScorer()
    all_metrics: List[ScenarioMetrics] = []
    scenario_labels: Dict[str, str] = {}

    for scenario in scenarios:
        sid = scenario["id"]
        label = scenario_label(scenario)
        scenario_labels[sid] = label
        print(f"\n[main] Scenario {sid}: {label}")

        prompts = build_prompts(scenario)
        images_by_strategy: Dict[str, list] = {}

        for strategy, pair in prompts.items():
            print(f"  - [{strategy}] prompt: {pair.prompt[:110]}{'...' if len(pair.prompt) > 110 else ''}")
            images = runner.generate(
                prompt=pair.prompt,
                negative_prompt=pair.negative_prompt,
                config=gen_cfg,
            )
            out_dir = os.path.join(args.outputs, sid, strategy)
            StableDiffusionRunner.save_images(images, out_dir, prefix=f"{sid}_{strategy}")
            images_by_strategy[strategy] = images

            if scorer is not None:
                m = evaluate_batch(scorer, sid, strategy, pair.prompt, images)
                all_metrics.append(m)
                print(
                    f"    metrics: align={m.prompt_alignment:.3f} "
                    f"consist={m.consistency:.3f} "
                    f"div={m.diversity:.3f} "
                    f"qual={m.visual_quality:.3f}"
                )

        grid_path = os.path.join(args.reports, "grids", f"{sid}_comparison.png")
        save_comparison_grid(
            scenario_id=sid,
            scenario_label=label,
            naive_images=images_by_strategy["naive"],
            structured_images=images_by_strategy["structured"],
            out_path=grid_path,
        )
        print(f"    grid -> {grid_path}")

    if all_metrics:
        rows = metrics_to_rows(all_metrics)
        summary = summarize_by_strategy(all_metrics)

        csv_path = os.path.join(args.reports, "metrics.csv")
        write_metrics_csv(rows, csv_path)

        chart_path = os.path.join(args.reports, "summary_bar_chart.png")
        save_summary_bar_chart(summary, chart_path)

        md_path = os.path.join(args.reports, "report.md")
        write_markdown_report(summary, rows, scenario_labels, md_path)

        print("\n[main] Summary (averaged across scenarios):")
        for strategy, s in summary.items():
            print(
                f"  {strategy}: align={s['prompt_alignment']:.3f} "
                f"consist={s['consistency']:.3f} "
                f"div={s['diversity']:.3f} "
                f"qual={s['visual_quality']:.3f}"
            )
        print(f"[main] Wrote {csv_path}")
        print(f"[main] Wrote {chart_path}")
        print(f"[main] Wrote {md_path}")

    print("\n[main] Done.")


if __name__ == "__main__":
    run()
