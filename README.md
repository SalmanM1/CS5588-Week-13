# Pet Health Diffusion — Controlled Image Generation with Stable Diffusion

**Course:** CS 5588 — Week 13 Hands-on
**Scenario chosen:** Option 2 — AI Animal Care & Pet Health Visualization
**Submission format:** Individual

---

## 1. What this project does

Given a structured description of a pet-care scenario —

```json
{
  "animal_type": "dog",
  "breed": "French Bulldog",
  "condition": "mild skin irritation on the back, calm demeanor",
  "environment": "veterinary dermatology consultation table"
}
```

— the pipeline:

1. Builds **two prompt variants** from the same structured input:
   * a **naive** baseline (only the subject), and
   * a **structured** prompt using a fixed template + **negative prompt**
     (the required *control mechanism*).
2. Runs **Stable Diffusion** (`diffusers`) to generate *N* images per variant
   with reproducible per-sample seeds.
3. Scores the outputs with four **CLIP-based metrics**: prompt alignment,
   consistency, diversity, and a visual-quality proxy.
4. Writes a full report: per-scenario comparison grids, an aggregate bar
   chart, a CSV of raw metrics, and a markdown summary.

---

## 2. Repository layout

```
pet_health_diffusion/
├── data/
│   └── inputs.json          # structured scenarios (animal, breed, condition, env)
├── outputs/                 # generated PNGs (created at runtime)
├── reports/                 # metrics.csv, report.md, comparison grids, bar chart
├── src/
│   ├── prompts.py           # data -> prompt mapping (naive vs structured + negatives)
│   ├── pipeline.py          # StableDiffusionRunner wrapper over diffusers
│   ├── evaluation.py        # CLIP-based metrics
│   └── report.py            # CSV / markdown / figure writers
├── main.py                  # end-to-end experiment runner (CLI)
├── requirements.txt
└── README.md
```

---

## 3. Setup

Tested on Windows 11 with Python 3.10+.

```powershell
cd pet_health_diffusion
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU (optional but recommended):** if you have CUDA, install the matching
`torch` / `torchvision` build *before* running `pip install -r requirements.txt`
using the selector at <https://pytorch.org/get-started/locally/>. The pipeline
will auto-detect CUDA. On CPU the default model (`sd-turbo`, 4 steps) still
runs, just slower.

The first run downloads the Stable Diffusion checkpoint (~2 GB) and the CLIP
model (~600 MB) from HuggingFace into your local cache.

---

## 4. Running the experiment

From the `pet_health_diffusion/` folder:

```powershell
python main.py
```

Useful flags:

| Flag             | Default                        | Meaning                                              |
|------------------|--------------------------------|------------------------------------------------------|
| `--model`        | `stabilityai/sd-turbo`         | Any HF Stable Diffusion checkpoint.                  |
| `--num-images`   | `3`                            | Samples per (scenario, strategy).                    |
| `--steps`        | `4`                            | Diffusion steps (SD-Turbo works at 1–4).             |
| `--guidance`     | `0.0`                          | CFG scale. Use ~7.5 when switching to vanilla SD-1.5.|
| `--height/--width` | `512 / 512`                  | Image size.                                          |
| `--seed`         | `1234`                         | Base seed; sample *i* uses `seed + i`.               |
| `--skip-eval`    | off                            | Skip CLIP scoring (no second model download).        |

Example for higher-quality generation with SD-1.5:

```powershell
python main.py --model runwayml/stable-diffusion-v1-5 --steps 25 --guidance 7.5 --num-images 4
```

When the run finishes you will have:

* `outputs/<scenario_id>/<strategy>/*.png` — all generated images.
* `reports/grids/<scenario_id>_comparison.png` — naive-vs-structured grid per scenario.
* `reports/summary_bar_chart.png` — averaged metrics, naive vs structured.
* `reports/metrics.csv` — raw per-scenario numbers.
* `reports/report.md` — markdown summary, ready to paste into the PPT.

---

## 5. Dataset

This work uses the **Oxford-IIIT Pet Dataset**
(<https://www.robots.ox.ac.uk/~vgg/data/pets/>) as the reference distribution
for breeds and species categories. No real images are trained on or
redistributed in this repository — the dataset is only used as a *source of
realistic structured attributes* (breeds, species) that we feed into the
prompt templates. This keeps the repository lightweight and avoids any
license/redistribution issues.

The five scenarios in `data/inputs.json` were hand-authored using those
reference attributes to cover healthy, post-procedure, and mild-condition
cases across dogs, cats, and rabbits.

---

## 6. Methodology

### 6.1 Pipeline (Stable Diffusion)

`src/pipeline.py` wraps `diffusers.StableDiffusionPipeline`:

* Default model: `stabilityai/sd-turbo` (fast, CPU-friendly, 1–4 steps).
* Fallback model: `runwayml/stable-diffusion-v1-5`.
* Attention slicing enabled to keep RAM/VRAM low.
* Safety checker disabled only to prevent the checker from silently blanking
  educational images; **the negative prompt still explicitly forbids graphic
  injury, gore, and humanized features**, preserving the ethics intent.
* Seeds are deterministic: image *i* always uses `base_seed + i`, so results
  are reproducible across runs.

### 6.2 Data-to-prompt mapping

Defined in `src/prompts.py`.

**Naive template:**

```
"a {breed} {animal_type}"
```

**Structured template:**

```
"a {breed} {animal_type}, {condition},
 scene: {environment},
 photorealistic educational illustration, soft natural lighting,
 shallow depth of field, sharp focus on the {animal_type},
 balanced composition, centered subject,
 calm and respectful tone, veterinary documentation style,
 high detail, 4k, clear fur texture, lifelike eyes,
 anatomically correct, AI-generated illustration"
```

**Negative prompt (control mechanism):** suppresses blurry output, extra
limbs, bad anatomy, watermarks, cartoonish tone, humanized features, and
graphic injury imagery. See `DEFAULT_NEGATIVE_PROMPT` in `src/prompts.py`.

### 6.3 Control strategy

The assignment requires *at least one* control mechanism. This project uses
**two** stacked control mechanisms:

1. **Structured prompt template** — forces a fixed ordering of
   subject → scene → style → quality tags so the model always receives the
   same type of information in the same position.
2. **Paired negative prompt** — steers the sampler *away* from the most
   common Stable Diffusion failure modes for animals (anatomy, paw count,
   humanized eyes) and from ethically undesirable outputs (gore, injury
   close-ups).

ControlNet is supported as a natural extension point (the runner uses
`diffusers`, so dropping in `StableDiffusionControlNetPipeline` is a
few-line change) but is not required to demonstrate the control effect.

### 6.4 Evaluation

`src/evaluation.py` uses OpenAI CLIP (`openai/clip-vit-base-patch32`) as a
shared text/image embedding space:

| Metric              | Definition                                                                      | Higher means                     |
|---------------------|---------------------------------------------------------------------------------|----------------------------------|
| `prompt_alignment`  | mean cosine(image, prompt)                                                      | subject fidelity                 |
| `consistency`       | mean pairwise cosine(image_i, image_j) inside a (scenario, strategy) batch      | stable controller                |
| `diversity`         | `1 - consistency`                                                               | more varied samples              |
| `visual_quality`    | mean cosine(image, *"a high quality photograph, sharp focus, well lit, ..."*) | nicer-looking generations        |

Aggregate numbers are computed per strategy and written to
`reports/report.md` and `reports/summary_bar_chart.png`.

**Baseline vs improved comparison:** naive prompt = baseline, structured +
negative prompt = improved. The per-scenario grid in `reports/grids/` gives
the qualitative side-by-side; the bar chart gives the quantitative one.

---

## 7. Expected findings (what to look for in the report)

Based on the design of the two strategies, we expect:

* **Higher `prompt_alignment` for structured prompts** — the condition and
  environment tokens make the model place the pet in the intended context.
* **Higher `visual_quality` for structured prompts** — style + quality tags
  push generations toward clean, well-lit compositions.
* **Slightly *lower* `diversity` for structured prompts** — this is the
  **control-vs-diversity trade-off** the assignment explicitly asks us to
  discuss: more control → less variation across samples.
* **Failure cases** (document whichever actually appear in your run):
  extra paws on small dogs, fused ears on rabbits, text-like artifacts on
  the consultation table in S2, or over-saturated color on the Maine Coon
  in S3. These are captured in the grids and should be called out in slide
  "Findings and limitations".

---