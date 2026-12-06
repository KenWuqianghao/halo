# CLEVR-CoGenT visual counting

Each image supplies one count question. Both model arms score the same A–K answer tokens, which represent counts zero through ten. The text-only control removes the image and keeps the question and answer labels fixed.

## Development

| Arm | Correct | Accuracy | Mean absolute count error |
|---|---:|---:|---:|
| Muse Glimmer 30B | 65/200 | 32.50% | 1.050 |
| Halo attention LoRA | 154/200 | 77.00% | 0.265 |
| Halo attention LoRA, text only | 88/200 | 44.00% | 1.035 |

One B200 scored the base model, trained rank-16 attention LoRA for one epoch and evaluated the adapter. Always predicting zero, the most frequent training answer, scores 83/200 on development. [Pilot job](https://modal.com/apps/jiayou-zhong/main/ap-gALzsQ1sSlKzgOZMZt0NPJ)

## Held-out validation conditions

Three paired passes used one frozen adapter and one B200. Each condition used 360 official labeled validation images. [Held-out job](https://modal.com/apps/jiayou-zhong/main/ap-zGbCtVEzJRJz64ByNJiKrz)

| Condition and arm | Correct | Accuracy | Mean absolute count error |
|---|---:|---:|---:|
| A, base, seed 42 | 123/360 | 34.17% | 1.097 |
| A, LoRA, seed 42 | 260/360 | 72.22% | 0.367 |
| A, base, seed 43 | 123/360 | 34.17% | 1.097 |
| A, LoRA, seed 43 | 260/360 | 72.22% | 0.367 |
| A, base, seed 44 | 123/360 | 34.17% | 1.097 |
| A, LoRA, seed 44 | 260/360 | 72.22% | 0.367 |
| A, base, text only | 132/360 | 36.67% | 1.342 |
| A, LoRA, text only | 143/360 | 39.72% | 1.164 |
| B, base, seed 42 | 122/360 | 33.89% | 1.025 |
| B, LoRA, seed 42 | 276/360 | 76.67% | 0.281 |
| B, base, seed 43 | 122/360 | 33.89% | 1.025 |
| B, LoRA, seed 43 | 276/360 | 76.67% | 0.281 |
| B, base, seed 44 | 122/360 | 33.89% | 1.025 |
| B, LoRA, seed 44 | 276/360 | 76.67% | 0.281 |
| B, base, text only | 147/360 | 40.83% | 1.158 |
| B, LoRA, text only | 154/360 | 42.78% | 0.956 |

The pinned ARC-Challenge diagnostic scored 96/100 for the base and 96/100 for the adapter.

On condition A, seed 42 corrected 166 base errors and introduced 29 misses. The paired 95% bootstrap interval for the three-pass accuracy gain was +31.39 to +44.44 percentage points. Removing the 2 questions with text shared with training gave a gain of 37.99 percentage points.

On condition B, seed 42 corrected 171 base errors and introduced 17 misses. The paired 95% bootstrap interval for the three-pass accuracy gain was +36.67 to +48.89 percentage points. Removing the 2 questions with text shared with training gave a gain of 42.46 percentage points.

The clean-checkout replay scored all 360 condition B images for both model arms on official base and candidate Halo. [Replay job](https://modal.com/apps/jiayou-zhong/main/ap-Nd6o1j2eH9dgjiCH2EWA76)

| Halo checkout and model arm | Predictions matching held-out run | Maximum absolute logit difference |
|---|---:|---:|
| Competition base, base model | 360/360 | 0 |
| Competition base, trained adapter | 360/360 | 0 |
| Candidate, base model | 360/360 | 0 |
| Candidate, trained adapter | 360/360 | 0 |

## Data and environment

The builder selected 1,200 training images, 200 development images and 360 images per held-out condition. It produced one question per image. The independent audit checked all 2,120 image hashes and found zero exact duplicates. The closest cross-split dHash pair differed by four bits. Train shares one exact question with development and two with each held-out split. One condition B question repeats both text and answer on a different scene. Counts are concentrated at zero and one. [CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/)

The public Halo Blackwell 1.3.0 image used the Muse image processor's bicubic fallback because its torchvision version lacks CPU Lanczos support. Both arms ran with this same processor.

The public image passed 30 project tests and 185 hosted conventions. All 24 broader CPU convention failures and 19 errors reproduced on integration base b3d22b3b with identical test IDs. [Candidate checks](https://modal.com/apps/jiayou-zhong/main/ap-MOjAROUnQwOwX6RXuZ66S1) · [Base checks](https://modal.com/apps/jiayou-zhong/main/ap-gADnwlOjr7z9lumPCnsjsS)

The first held-out launch failed locally because a test file had changed since the pilot commit. The retry used a clean checkout of 710ab83a and staged the same frozen validation images.
