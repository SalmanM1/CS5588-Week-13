# Pet Health Diffusion - Evaluation Report

All images are **AI-generated educational illustrations**. They are not real photographs and must not be used for clinical diagnosis.

## Aggregate metrics (averaged across scenarios)

| strategy | prompt_alignment | consistency | diversity | visual_quality | n_scenarios |
|---|---:|---:|---:|---:|---:|
| naive | 0.3287 | 0.8975 | 0.1025 | 0.2123 | 5 |
| structured | 0.3083 | 0.9154 | 0.0846 | 0.2177 | 5 |

## Per-scenario metrics

| scenario | strategy | prompt_alignment | consistency | diversity | visual_quality |
|---|---|---:|---:|---:|---:|
| S1 Golden Retriever dog - healthy adult, alert posture, glossy coat | naive | 0.3225 | 0.8563 | 0.1437 | 0.2079 |
| S1 Golden Retriever dog - healthy adult, alert posture, glossy coat | structured | 0.3050 | 0.9182 | 0.0818 | 0.2209 |
| S2 French Bulldog dog - mild skin irritation on the back, calm demeanor | naive | 0.3247 | 0.8877 | 0.1123 | 0.2037 |
| S2 French Bulldog dog - mild skin irritation on the back, calm demeanor | structured | 0.2884 | 0.8955 | 0.1045 | 0.1990 |
| S3 Maine Coon cat - post-grooming, well-hydrated, relaxed | naive | 0.3366 | 0.9366 | 0.0634 | 0.2188 |
| S3 Maine Coon cat - post-grooming, well-hydrated, relaxed | structured | 0.3221 | 0.9524 | 0.0476 | 0.2238 |
| S4 Siamese cat - recovering from minor surgery, wearing soft recovery collar | naive | 0.3313 | 0.9001 | 0.0999 | 0.2155 |
| S4 Siamese cat - recovering from minor surgery, wearing soft recovery collar | structured | 0.3209 | 0.9588 | 0.0412 | 0.2283 |
| S5 Holland Lop rabbit - healthy juvenile, ears perked up | naive | 0.3286 | 0.9066 | 0.0934 | 0.2155 |
| S5 Holland Lop rabbit - healthy juvenile, ears perked up | structured | 0.3053 | 0.8523 | 0.1477 | 0.2165 |

## Interpretation guide
- **prompt_alignment**: CLIP cosine similarity between each generated image and its text prompt. Higher is better (subject fidelity).
- **consistency**: mean pairwise CLIP similarity between samples of the same scenario/strategy. Higher means the controller produces stable outputs.
- **diversity**: 1 - consistency. Healthy generation needs a balance.
- **visual_quality**: CLIP similarity to a generic 'high quality photograph' reference prompt; a cheap no-reference quality proxy.
