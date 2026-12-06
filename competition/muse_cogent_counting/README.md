# Visual counting across CLEVR-CoGenT conditions

The task is to count the objects described by a question about a rendered scene. Condition A and condition B use different color combinations for cubes and cylinders. The training and development cases come from separate images in trainA. The held-out cases come from valA and valB, which provide official answers. Each selected image supplies one count question. [CLEVR-CoGenT](https://cs.stanford.edu/people/jcjohns/clevr/)

Both Muse Glimmer arms score the same eleven next-token labels for counts zero through ten. The evaluator saves the logits, references and image hashes. The text-only run uses the same questions with the image removed. The training data uses the same prompts and answer letters.

## Prepare the data

Run the builder with Python 3.12, HTTPX 0.28.1, Pillow 13.0.0 and PyArrow 24.0.0. It downloads the public annotation archive and fetches selected images from the public image archive. It writes image files, train parquet, evaluation JSONL and an audit to a fresh directory outside the checkout.

```bash
python -m competition.muse_cogent_counting.cases \
  --sources /tmp/muse-cogent-sources --destination /tmp/muse-cogent-data
```

## Train and score

Use one B200 with the public Halo Blackwell 1.3.0 image and this checkout mounted at `/workspace`. The recipe reads the prepared training parquet at `/tmp/muse-cogent-data/train.parquet`.

```bash
python scripts/training/sft.py competition/muse_cogent_counting/train.yaml
```

Score the base model with the command below. Supply `--adapter /path/to/checkpoint` and a fresh output path for the training arm. Use `--text-only` to score the same split without images. The scorer accepts `dev`, `holdout-a` and `holdout-b`.

```bash
python -m competition.muse_cogent_counting.evaluate \
  --data /tmp/muse-cogent-data/dev.jsonl --split dev \
  --batch-size 4 --seed 42 --output /tmp/muse-cogent-base.json
```

The Modal pilot stages development images and the training parquet. It trains when the base score leaves room for a gain of at least five points. The held-out run verifies that the frozen checkpoint gained five points over the base and fifteen points over its text-only control on development. It stages the two held-out image sets after that gate and uses three paired seeds.

```bash
export PYTHONPATH="$PWD"
export COGENT_DATA=/tmp/muse-cogent-data
modal run --detach competition/muse_cogent_counting/modal_run.py \
  --run-id cogent-dev --output /tmp/muse-cogent-dev.json
COGENT_STAGE=heldout modal run --detach competition/muse_cogent_counting/modal_run.py \
  --run-id cogent-heldout --train-from cogent-dev --output /tmp/muse-cogent-heldout.json
```
