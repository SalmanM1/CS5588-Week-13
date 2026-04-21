"""Data-to-prompt mapping for the Pet Health Visualization pipeline.

This module converts structured scenario inputs (animal_type, breed, condition,
environment) into text prompts. Two prompt strategies are implemented so we can
compare them side by side:

  1. NAIVE  - a minimal prompt that mentions only the animal type and breed.
  2. STRUCTURED - a carefully composed template that injects subject,
     condition, environment, composition/lighting/style hints and quality
     modifiers, plus a paired negative prompt used as a control mechanism.

The structured strategy + negative prompt together form the "control
mechanism" required by the assignment (structured prompt templates + negative
prompts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


SUBJECT_TEMPLATE = (
    "a {breed} {animal_type}, {condition}"
)

STYLE_TEMPLATE = (
    "photorealistic educational illustration, soft natural lighting, "
    "shallow depth of field, sharp focus on the {animal_type}, "
    "balanced composition, centered subject, calm and respectful tone, "
    "veterinary documentation style"
)

QUALITY_TAGS = (
    "high detail, 4k, clear fur texture, lifelike eyes, anatomically correct, "
    "AI-generated illustration"
)

SCENE_TEMPLATE = "scene: {environment}"

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, deformed, extra limbs, extra legs, extra tails, "
    "fused limbs, mutated paws, bad anatomy, distorted face, asymmetric eyes, "
    "text, watermark, signature, logo, frame, border, cartoonish, oversaturated, "
    "gore, injury detail, blood, disturbing imagery, humanized features"
)


@dataclass
class PromptPair:
    """A full prompt + matching negative prompt."""

    prompt: str
    negative_prompt: str
    strategy: str


def build_naive_prompt(scenario: Dict) -> PromptPair:
    """Return a minimal prompt that only mentions the subject.

    This represents a baseline / unstructured approach: no style, no
    environment, no quality tags, no negative prompt. Used to benchmark
    against the structured approach.
    """

    prompt = f"a {scenario['breed']} {scenario['animal_type']}"
    return PromptPair(prompt=prompt, negative_prompt="", strategy="naive")


def build_structured_prompt(scenario: Dict) -> PromptPair:
    """Compose a structured prompt from the scenario record.

    Structure (in order, separated by commas):
      1. Subject    : breed + animal_type + condition
      2. Scene      : environment
      3. Style      : photorealism + composition + lighting
      4. Quality    : detail tags + AI-generated disclosure

    The paired negative prompt suppresses common Stable Diffusion failure
    modes (bad anatomy, extra limbs, watermarks) which acts as an explicit
    control mechanism.
    """

    subject = SUBJECT_TEMPLATE.format(
        breed=scenario["breed"],
        animal_type=scenario["animal_type"],
        condition=scenario["condition"],
    )
    scene = SCENE_TEMPLATE.format(environment=scenario["environment"])
    style = STYLE_TEMPLATE.format(animal_type=scenario["animal_type"])
    prompt = f"{subject}, {scene}, {style}, {QUALITY_TAGS}"
    return PromptPair(
        prompt=prompt,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        strategy="structured",
    )


def build_prompts(scenario: Dict) -> Dict[str, PromptPair]:
    """Return both prompt variants for a scenario."""

    return {
        "naive": build_naive_prompt(scenario),
        "structured": build_structured_prompt(scenario),
    }
