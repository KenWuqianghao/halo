"""Generate piece placements for frozen chessboard images with Muse Glimmer."""

import argparse
import json
import logging
from contextlib import ExitStack, nullcontext
from hashlib import file_digest
from io import BytesIO
from itertools import batched
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor

from competition.muse_chess.boards import PROMPT, board_image_bytes, load_manifest
from competition.muse_chess.score import load_jsonl, score_run
from halo.data.vlm_render import render_vlm_text, run_vlm_processor
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

logger = logging.getLogger(__name__)

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
ASSISTANT = "<|start|>assistant"
USER_REPLY = "to=user<|message|>"
TURN_END = ("<|eot|>", "<|eom|>", "<|end_of_text|>")


def answer_text(generation: str) -> str:
    """Keep the sole user-facing segment and its output formatting."""
    text = generation.strip()
    if text.startswith((ASSISTANT, "to=")):
        replies = [
            part.strip().removeprefix(USER_REPLY)
            for part in text.removeprefix(ASSISTANT).split(ASSISTANT)
            if part.strip().startswith(USER_REPLY)
        ]
        if len(replies) != 1:
            return ""
        text = replies[0]
    for marker in TURN_END:
        text = text.split(marker, 1)[0]
    return text.strip()


def sha256_for(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_model(adapter: Path | None, device: torch.device):
    model = auto_load_model(
        MODEL, revision=REVISION, device_map={"": device}, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    finalize_loaded_model(model)
    if adapter is not None:
        settings = json.loads((adapter / "adapter_config.json").read_bytes())
        if settings["base_model_name_or_path"] != MODEL or settings.get("revision") not in (None, REVISION):
            raise ValueError("The adapter must name the pinned Muse Glimmer base.")
        model = PeftModel.from_pretrained(model, str(adapter), strict_adapter_check="error")
    return model.eval()


def run(args) -> None:
    cases = load_manifest(args.data, args.split)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.chat_template = TEMPLATE.read_text(encoding="utf-8")
    processor.tokenizer.padding_side = "left"
    configure_float32_matmul_precision()
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    model = load_model(args.adapter, device)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    if processor.tokenizer.convert_tokens_to_ids("<|eot|>") not in eos or (
        processor.tokenizer.convert_tokens_to_ids("<|eom|>") in eos
    ):
        raise ValueError("The model must stop at the completed assistant turn.")

    prompt = render_vlm_text(
        processor,
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    args.output.mkdir(parents=True, exist_ok=False)
    sides = ("adapter",) if args.adapter_only else ("base", "adapter") if args.adapter else ("base",)
    with torch.inference_mode(), ExitStack() as stack:
        predictions = {
            side: stack.enter_context((args.output / f"{side}.jsonl").open("x", buffering=1, encoding="utf-8"))
            for side in sides
        }
        details = stack.enter_context((args.output / "generation.jsonl").open("x", buffering=1, encoding="utf-8"))
        for index, batch in enumerate(batched(cases, args.batch_size), 1):
            images = []
            for row in batch:
                with Image.open(BytesIO(board_image_bytes(args.data.parent, row))) as board:
                    images.append([board.convert("RGB")])
            inputs = run_vlm_processor(processor, [prompt] * len(batch), images, padding=True).to(
                device, dtype=torch.bfloat16
            )
            width = inputs["input_ids"].size(1)
            for side in sides:
                context = model.disable_adapter() if args.adapter and side == "base" else nullcontext()
                with context:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    generated = (
                        model.generate(
                            **inputs,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                            max_new_tokens=args.max_new_tokens,
                            return_dict_in_generate=False,
                        )[:, width:]
                        .cpu()
                        .tolist()
                    )
                    duration = perf_counter() - start
                for row, tokens in zip(batch, generated, strict=True):
                    stop = next((offset for offset, token in enumerate(tokens) if token in eos), None)
                    if stop is not None:
                        tokens = tokens[: stop + 1]
                    raw = processor.tokenizer.decode(
                        tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
                    )
                    predictions[side].write(json.dumps({"id": row["id"], "text": answer_text(raw)}) + "\n")
                    details.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "side": side,
                                "batch": index,
                                "batch_seconds": duration,
                                "tokens": len(tokens),
                                "hit_limit": stop is None and len(tokens) == args.max_new_tokens,
                                "raw": raw,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                logger.info("Finished %s batch %d in %.2f s", side, index, duration)
    with (args.output / "protocol.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "model": MODEL,
                "revision": REVISION,
                "template_sha256": sha256_for(TEMPLATE),
                "split_sha256": sha256_for(args.data),
                "adapter_sha256": sha256_for(args.adapter / "adapter_model.safetensors") if args.adapter else None,
                "split": args.split,
                "batch_size": args.batch_size,
                "reasoning_effort": "low",
                "decoding": "greedy",
                "seed": args.seed,
                "max_new_tokens": args.max_new_tokens,
            },
            stream,
            indent=2,
        )

    output_side = "adapter" if args.adapter else "base"
    base = load_jsonl(args.output / "base.jsonl") if sides == ("base", "adapter") else None
    metrics = score_run(cases, load_jsonl(args.output / f"{output_side}.jsonl"), base)
    with (args.output / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.adapter_only and args.adapter is None):
        parser.error("Positive batch and token sizes are required, and --adapter-only needs --adapter.")
    logging.basicConfig(level=logging.INFO, force=True)
    run(args)


if __name__ == "__main__":
    main()
