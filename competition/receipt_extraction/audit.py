"""Check CORD training examples with the Gemma processor and Halo completion mask."""

import argparse
from io import BytesIO
from pathlib import Path

import yaml
from PIL import Image, ImageOps
from pyarrow import parquet
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from halo.data.collators.vlm import VLMDataCollator
from halo.data.vlm_render import render_vlm_text

RECIPE = Path(__file__).with_name("train.yaml")


def _history(messages: list[dict]) -> list[dict]:
    user, assistant = messages
    return [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user["content"]}]},
        {"role": "assistant", "content": [{"type": "text", "text": assistant["content"]}]},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    args = parser.parse_args()
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    model = recipe["model_name_or_path"]
    revision = recipe["model_revision"]
    processor = AutoProcessor.from_pretrained(model, revision=revision)
    config = AutoConfig.from_pretrained(model, revision=revision)
    generation = GenerationConfig.from_pretrained(model, revision=revision)
    collator = VLMDataCollator(
        processor,
        processor.tokenizer,
        recipe["max_length"],
        train_on_completions_only=True,
        response_prompt_template=recipe["assistant_message_template"],
        model_config=config,
        generation_config=generation,
    )
    source = parquet.ParquetFile(args.parquet)
    longest = 0
    examples = 0
    for column in source.iter_batches(batch_size=32, columns=["messages"]):
        rendered = [render_vlm_text(processor, _history(row["messages"])) for row in column.to_pylist()]
        ids = processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        longest = max(longest, *(len(tokens) for tokens in ids))
        examples += len(rendered)
    image_budget = processor.image_processor.max_soft_tokens + 3
    if longest + image_budget >= recipe["max_length"]:
        raise ValueError(f"Training text length {longest} plus {image_budget} vision tokens may exceed the recipe.")

    (row,) = next(source.iter_batches(batch_size=1)).to_pylist()
    with Image.open(BytesIO(row["image"]["bytes"])) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    batch = collator([{"history": _history(row["messages"]), "images": [image]}])
    supervised = int((batch["labels"] >= 0).sum())
    if supervised <= 2 or "pixel_values" not in batch:
        raise ValueError("The receipt collator must retain the image and assistant tokens.")
    print(  # noqa: T201
        f"Audited {examples} rows. Longest rendered text has {longest} tokens before image expansion. "
        f"The first processed receipt has {batch['input_ids'].shape[-1]} tokens and {supervised} supervised tokens."
    )


if __name__ == "__main__":
    main()
