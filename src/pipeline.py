"""Stable Diffusion generation pipeline wrapper.

Wraps the HuggingFace ``diffusers`` ``StableDiffusionPipeline`` so that the
rest of the project can just pass prompts in and get PIL images out.

Design choices
--------------
- Defaults to ``stabilityai/sd-turbo`` which runs in ~1-4 steps and works on
  both CPU and GPU, so the project is actually runnable on a student laptop.
- Falls back to ``runwayml/stable-diffusion-v1-5`` if ``sd-turbo`` is not
  available in the local cache and no internet is reachable.
- Automatically picks ``cuda`` if available, otherwise ``cpu``.
- Deterministic per-sample seeds so experiments are reproducible.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import torch
from PIL import Image


# We keep these as module-level constants so they are easy to tweak / document
DEFAULT_MODEL_ID = "stabilityai/sd-turbo"
FALLBACK_MODEL_ID = "runwayml/stable-diffusion-v1-5"


@dataclass
class GenerationConfig:
    """Config bundle for a single generation request."""

    num_images: int = 3
    height: int = 512
    width: int = 512
    num_inference_steps: int = 4
    guidance_scale: float = 0.0
    base_seed: int = 1234


class StableDiffusionRunner:
    """Lazy wrapper around ``StableDiffusionPipeline``.

    The model is loaded on first ``generate()`` call to avoid paying the
    load cost if the caller just wants to inspect prompts.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cache_dir = cache_dir
        self._pipe = None

    def _load(self) -> None:
        if self._pipe is not None:
            return

        from diffusers import StableDiffusionPipeline  # local import for speed

        dtype = torch.float16 if self.device == "cuda" else torch.float32

        try:
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                cache_dir=self.cache_dir,
                safety_checker=None,
            )
        except Exception as exc:  # pragma: no cover - network / auth issues
            print(
                f"[pipeline] Could not load '{self.model_id}' ({exc.__class__.__name__}). "
                f"Falling back to '{FALLBACK_MODEL_ID}'."
            )
            self.model_id = FALLBACK_MODEL_ID
            pipe = StableDiffusionPipeline.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                cache_dir=self.cache_dir,
                safety_checker=None,
            )

        pipe = pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        # Attention slicing dramatically reduces VRAM/RAM cost on small
        # hardware, at a small speed penalty. Safe on both CPU and GPU.
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass

        self._pipe = pipe

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        config: Optional[GenerationConfig] = None,
    ) -> List[Image.Image]:
        """Generate ``config.num_images`` images for a single prompt."""

        self._load()
        config = config or GenerationConfig()
        images: List[Image.Image] = []

        for i in range(config.num_images):
            generator = torch.Generator(device=self.device).manual_seed(
                config.base_seed + i
            )
            out = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                num_inference_steps=config.num_inference_steps,
                guidance_scale=config.guidance_scale,
                height=config.height,
                width=config.width,
                generator=generator,
            )
            images.append(out.images[0])

        return images

    @staticmethod
    def save_images(
        images: List[Image.Image],
        out_dir: str,
        prefix: str,
    ) -> List[str]:
        """Persist PIL images and return their file paths."""

        os.makedirs(out_dir, exist_ok=True)
        paths: List[str] = []
        for i, img in enumerate(images):
            path = os.path.join(out_dir, f"{prefix}_{i:02d}.png")
            img.save(path)
            paths.append(path)
        return paths
