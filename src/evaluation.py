"""Evaluation metrics for generated images.

We implement four metrics, all leveraging OpenAI CLIP (ViT-B/32) as a shared
embedding space for text and images:

  1. Prompt alignment  - cosine(image, prompt) averaged across samples.
  2. Consistency       - mean pairwise cosine(image_i, image_j) for samples of
                         the SAME scenario + strategy. Higher means the
                         pipeline produces visually consistent outputs for
                         the same input.
  3. Diversity         - 1 - consistency. Higher means more varied outputs.
  4. Visual quality    - mean cosine(image, "a high quality photograph,
                         sharp, well lit, professional") as a cheap proxy
                         for perceived quality.

A single CLIP model is loaded once and reused across metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image


CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
QUALITY_REFERENCE_PROMPT = (
    "a high quality photograph, sharp focus, well lit, professional, clear subject"
)


@dataclass
class ScenarioMetrics:
    scenario_id: str
    strategy: str
    prompt_alignment: float
    consistency: float
    diversity: float
    visual_quality: float
    num_images: int


class CLIPScorer:
    """Lightweight wrapper around a CLIP model for batched scoring."""

    def __init__(self, device: Optional[str] = None) -> None:
        from transformers import CLIPModel, CLIPProcessor  # local import

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(self.device)
        self.model.eval()
        self.processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)

    @staticmethod
    def _as_tensor(out) -> torch.Tensor:
        """Normalize return type across transformers <5 (tensor) and >=5 (output object)."""

        if isinstance(out, torch.Tensor):
            return out
        for attr in ("image_embeds", "text_embeds", "pooler_output"):
            value = getattr(out, attr, None)
            if isinstance(value, torch.Tensor):
                return value
        last_hidden = getattr(out, "last_hidden_state", None)
        if isinstance(last_hidden, torch.Tensor):
            return last_hidden[:, 0, :]
        raise TypeError(f"Unexpected CLIP output type: {type(out)!r}")

    @torch.no_grad()
    def embed_images(self, images: List[Image.Image]) -> torch.Tensor:
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        feats = self._as_tensor(self.model.get_image_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    @torch.no_grad()
    def embed_text(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(self.device)
        feats = self._as_tensor(self.model.get_text_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats


def _pairwise_mean_cosine(embeds: torch.Tensor) -> float:
    """Mean of the upper-triangular off-diagonal of the cosine similarity matrix."""

    if embeds.shape[0] < 2:
        return 1.0  # single sample: trivially consistent
    sim = embeds @ embeds.T
    n = sim.shape[0]
    iu = torch.triu_indices(n, n, offset=1)
    values = sim[iu[0], iu[1]]
    return float(values.mean().item())


def evaluate_batch(
    scorer: CLIPScorer,
    scenario_id: str,
    strategy: str,
    prompt: str,
    images: List[Image.Image],
) -> ScenarioMetrics:
    """Compute all four metrics for a single (scenario, strategy) batch."""

    if not images:
        return ScenarioMetrics(scenario_id, strategy, 0.0, 0.0, 0.0, 0.0, 0)

    img_embeds = scorer.embed_images(images)
    prompt_embed = scorer.embed_text([prompt])
    quality_embed = scorer.embed_text([QUALITY_REFERENCE_PROMPT])

    prompt_alignment = float((img_embeds @ prompt_embed.T).mean().item())
    visual_quality = float((img_embeds @ quality_embed.T).mean().item())
    consistency = _pairwise_mean_cosine(img_embeds)
    diversity = 1.0 - consistency

    return ScenarioMetrics(
        scenario_id=scenario_id,
        strategy=strategy,
        prompt_alignment=prompt_alignment,
        consistency=consistency,
        diversity=diversity,
        visual_quality=visual_quality,
        num_images=len(images),
    )


def metrics_to_rows(metrics: List[ScenarioMetrics]) -> List[Dict]:
    return [
        {
            "scenario_id": m.scenario_id,
            "strategy": m.strategy,
            "num_images": m.num_images,
            "prompt_alignment": round(m.prompt_alignment, 4),
            "consistency": round(m.consistency, 4),
            "diversity": round(m.diversity, 4),
            "visual_quality": round(m.visual_quality, 4),
        }
        for m in metrics
    ]


def summarize_by_strategy(metrics: List[ScenarioMetrics]) -> Dict[str, Dict[str, float]]:
    """Aggregate metrics per strategy (naive vs structured)."""

    by_strategy: Dict[str, List[ScenarioMetrics]] = {}
    for m in metrics:
        by_strategy.setdefault(m.strategy, []).append(m)

    summary: Dict[str, Dict[str, float]] = {}
    for strategy, items in by_strategy.items():
        summary[strategy] = {
            "prompt_alignment": float(np.mean([x.prompt_alignment for x in items])),
            "consistency": float(np.mean([x.consistency for x in items])),
            "diversity": float(np.mean([x.diversity for x in items])),
            "visual_quality": float(np.mean([x.visual_quality for x in items])),
            "n_scenarios": len(items),
        }
    return summary
