"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import json
import re
import unicodedata
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from tokenizers import Tokenizer, models, normalizers
from transformers import PreTrainedTokenizer, TokenizersBackend
from transformers.tokenization_utils_base import TruncationStrategy
from transformers.utils import PaddingStrategy

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.log import info_logger
from halo.models.introspection.context_window import is_bounded_length

logger = info_logger(__name__)

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

# Strided vocabulary entries checked before materializing the full vocab dict, so conflicting BPEs reject in <1 ms.
_IGNORE_MERGES_PRECHECK_SAMPLES = 256
# Byte-level pre-tokenizer regexes (o200k, Tekken, Qwen2) under which a space between an ASCII letter or digit and an
# ASCII letter always starts a pre-token: no alternative matches a space after a letter or a digit, and none looks
# further than the next character. A text cut at such a space encodes to the ids of its two parts joined.
_WORD_BOUNDARY_SPLIT_PATTERNS = frozenset(
    {
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
        r"|\s+(?!\S)|\s+",
    }
)
_WORD_BOUNDARY = re.compile(r"(?<=[A-Za-z0-9]) (?=[A-Za-z])")
# Characters encoded per id a pack keeps before the rest of a long text is left out. Web text runs about 4 to 5 characters
# per id, so the part before the cut seldom falls short; a text whose part falls short encodes its rest too.
_PREFIX_CHARACTERS_PER_KEPT_ID = 6


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


_STOCK_FAST_ENCODE_METHODS = ("__call__", "_encode_plus", "set_truncation_and_padding")


def _is_stock_fast_encode(tokenizer: PreTrainedTokenizer) -> bool:
    """``tokenizer`` runs the stock fast ``_encode_plus``: no model override, no gigatoken proxy, no slow tokenizer."""
    cls = type(tokenizer)
    instance_dict = getattr(tokenizer, "__dict__", ())
    return not hasattr(tokenizer, "_switch_to_input_mode") and all(
        name not in instance_dict and getattr(cls, name, None) is getattr(TokenizersBackend, name)
        for name in _STOCK_FAST_ENCODE_METHODS
    )


def can_ignore_bpe_merges(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether enabling ``backend_tokenizer.model.ignore_merges`` is proven to emit the exact same token IDs on every
    input. Exhaustively checks ``model.tokenize(word) == [tid]`` over the base BPE vocabulary; returns ``False`` when
    ``ignore_merges`` is already on, the model is not a deterministic affix-free BPE, or any vocab entry conflicts."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    model = getattr(backend, "model", None)
    if model is None or getattr(model, "ignore_merges", None) is not False:
        return False
    if getattr(model, "dropout", None) is not None:
        return False
    if getattr(model, "continuing_subword_prefix", None) or getattr(model, "end_of_word_suffix", None):
        return False
    tokenize = getattr(model, "tokenize", None)
    get_vocab = getattr(backend, "get_vocab", None)
    if not callable(tokenize) or not callable(get_vocab):
        return False

    # Fail fast on conflicting BPE models before materializing the full vocabulary dictionary.
    id_to_token = getattr(model, "id_to_token", None)
    get_vocab_size = getattr(backend, "get_vocab_size", None)
    if callable(id_to_token) and callable(get_vocab_size):
        vocab_size = get_vocab_size(with_added_tokens=False)
        step = max(1, vocab_size // _IGNORE_MERGES_PRECHECK_SAMPLES)
        for tid in range(0, vocab_size, step):
            word = id_to_token(tid)
            if word is None:
                continue
            tokens = tokenize(word)
            if len(tokens) != 1 or tokens[0].id != tid:
                return False

    vocab = get_vocab(with_added_tokens=False)
    if not vocab:
        return False
    for word, tid in vocab.items():
        tokens = tokenize(word)
        if len(tokens) != 1 or tokens[0].id != tid:
            return False
    return True


def _keep_if_nfc(text: str) -> str | None:
    """``text`` where it is already in NFC, else None. The backend's NFC returns such text unchanged: its Unicode data
    (9.0) is older than Python's, and the normalization stability policy keeps NFC text NFC in an older version."""
    return text if unicodedata.is_normalized("NFC", text) else None


def _replace_character(text: str, *, pattern: str, content: str) -> str:
    return text.replace(pattern, content)


def find_python_normalizer(tokenizer: PreTrainedTokenizer) -> Callable[[str], str | None] | None:
    """A function that returns a text as the backend's whole normalizer would, or None where it cannot tell: for an NFC
    normalizer, and for a one-character ``Replace`` no added token matched before normalization can tell apart. None
    for any other normalizer."""
    backend = tokenizer.backend_tokenizer
    normalizer = getattr(backend, "normalizer", None)
    if isinstance(normalizer, normalizers.NFC):
        return _keep_if_nfc
    if not isinstance(normalizer, normalizers.Replace):
        return None
    state = json.loads(normalizer.__getstate__())
    pattern, content = state["pattern"].get("String"), state["content"]
    if pattern is None or len(pattern) != 1 or len(content) != 1:
        return None
    # A token matched on the raw text would see the replaced characters, or the whitespace beside it, change.
    raw_matched = [token for token in backend.get_added_tokens_decoder().values() if not token.normalized]
    if any(
        token.single_word or token.lstrip or token.rstrip or pattern in token.content or content in token.content
        for token in raw_matched
    ):
        return None
    return functools.partial(_replace_character, pattern=pattern, content=content)


def can_encode_by_prefix(tokenizer: PreTrainedTokenizer) -> bool:
    """Whether ``tokenizer``'s backend encodes a text cut at a space between an ASCII letter or digit and an ASCII
    letter to the ids of the part before the cut followed by those of the part after it. True only for a BPE model
    with no dropout, an NFC normalizer or none, a pre-tokenizer that splits on one of
    :data:`_WORD_BOUNDARY_SPLIT_PATTERNS` and then maps bytes with no prefix space, and added tokens that hold no
    whitespace and strip none. NFC composes no pair across such a space, and an added token cannot match across it."""
    backend = tokenizer.backend_tokenizer
    if backend.normalizer is not None and not isinstance(backend.normalizer, normalizers.NFC):
        return False
    if not isinstance(backend.model, models.BPE) or backend.model.dropout is not None or backend.pre_tokenizer is None:
        return False
    state = json.loads(backend.pre_tokenizer.__getstate__())
    if state.get("type") != "Sequence" or len(state["pretokenizers"]) != 2:
        return False
    split, byte_level = state["pretokenizers"]
    if (
        split
        != {
            "type": "Split",
            "pattern": {"Regex": split.get("pattern", {}).get("Regex")},
            "behavior": "Isolated",
            "invert": False,
        }
        or split["pattern"]["Regex"] not in _WORD_BOUNDARY_SPLIT_PATTERNS
    ):
        return False
    if byte_level.get("type") != "ByteLevel" or byte_level.get("add_prefix_space") or byte_level.get("use_regex"):
        return False
    return not any(
        token.lstrip or token.rstrip or token.single_word or any(character.isspace() for character in token.content)
        for token in backend.get_added_tokens_decoder().values()
    )


def _encode_kept_prefixes(
    encode: Callable[[PreTrainedTokenizer, list[str]], list[list[int]]],
    tokenizer: PreTrainedTokenizer,
    texts: list[str],
    *,
    kept_ids: int,
) -> list[list[int]]:
    """Each text's ids as ``encode`` gives them, up to at least the first ``kept_ids``. A text over ``kept_ids`` *
    :data:`_PREFIX_CHARACTERS_PER_KEPT_ID` characters encodes only up to the next word boundary past that, and the rest
    only where the part before gave fewer than ``kept_ids`` ids. Only for a tokenizer :func:`can_encode_by_prefix`
    accepts."""
    budget = kept_ids * _PREFIX_CHARACTERS_PER_KEPT_ID
    cuts = [_WORD_BOUNDARY.search(text, budget) if len(text) > budget else None for text in texts]
    ids = encode(tokenizer, [text[: cut.start()] if cut else text for text, cut in zip(texts, cuts, strict=True)])
    short = [row for row, cut in enumerate(cuts) if cut and len(ids[row]) < kept_ids]
    if short:
        rests = encode(tokenizer, [texts[row][cuts[row].start() :] for row in short])
        for row, rest in zip(short, rests, strict=True):
            ids[row] = ids[row] + rest
    return ids


def _encode_batch(backend: Tokenizer, texts: list[str]) -> list[list[int]]:
    return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


def _encode_python_normalized(
    backend: Tokenizer, texts: list[str], normalize: Callable[[str], str | None]
) -> list[list[int]]:
    """:func:`_encode_batch` with each text ``normalize`` returns encoded through no normalizer; a text it returns None
    for keeps the backend's."""
    normalized = [normalize(text) for text in texts]
    held = backend.normalizer
    backend.normalizer = None
    try:
        done = iter(_encode_batch(backend, [text for text in normalized if text is not None]))
    finally:
        backend.normalizer = held
    if all(text is not None for text in normalized):
        return list(done)
    rest = iter(_encode_batch(backend, [text for text, kept in zip(texts, normalized, strict=True) if kept is None]))
    return [next(rest) if kept is None else next(done) for kept in normalized]


def _encode_in_one_call(
    tokenizer: PreTrainedTokenizer,
    texts: list[str],
    *,
    ignore_merges: bool = False,
    normalize: Callable[[str], str | None] | None = None,
) -> list[list[int]]:
    """Each text's ids as ``tokenizer(text, add_special_tokens=False, truncation=False)`` returns them, from one backend
    call that skips the character offsets. Only for a tokenizer :func:`_is_stock_fast_encode` accepts, and with
    ``normalize`` only from :func:`find_python_normalizer`."""
    # The backend state the stock path sets before it encodes.
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    backend = tokenizer.backend_tokenizer
    backend.encode_special_tokens = tokenizer.split_special_tokens
    encode = functools.partial(_encode_python_normalized, normalize=normalize) if normalize else _encode_batch
    if not ignore_merges:
        return encode(backend, texts)
    model = backend.model
    previous = model.ignore_merges
    model.ignore_merges = True
    try:
        return encode(backend, texts)
    finally:
        model.ignore_merges = previous


def _encode_each(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """Each text's ids from its own ``tokenizer(text, add_special_tokens=False, truncation=False)`` call."""
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def count_text_characters(dataset: Dataset, text_field: str) -> np.ndarray:
    """Each row's ``text_field`` length in characters, 0 for a null or a non-string column: the work a raw-text row
    costs to tokenize."""
    column = dataset.select_columns([text_field]).with_format("arrow")[:].column(text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return np.zeros(len(column), dtype=np.int64)
    return pc.fill_null(pc.utf8_length(column), 0).to_numpy().astype(np.int64)


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    kept_ids: int | None = None,
) -> Callable[[pa.Table], pa.Table]:
    """Batch map over Arrow for raw-text (pretraining) documents: each document's ids with a trailing EOS, so packing
    keeps boundaries, and an all-ones mask. A document the rejected-row filter would drop (an empty or non-string text,
    or no ids at all) is left out, so the output can hold fewer rows than the input and needs no filter pass. The ids
    are ``int32`` and the mask ``int8``, the types ``datasets`` stores those columns in. ``truncate=False`` when packing
    leaves the overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it). Under a pack that keeps only each
    row's first ``kept_ids`` ids (:func:`find_packed_row_budget`), each row is cut there, and where
    :func:`can_encode_by_prefix` holds a long document encodes only up to a word boundary past them."""
    if truncate and kept_ids is not None:
        raise ValueError("kept_ids is the budget of a pack that follows; a truncated row is not packed")
    if _is_stock_fast_encode(tokenizer):
        use_ignore_merges = can_ignore_bpe_merges(tokenizer)
        normalize = find_python_normalizer(tokenizer)
        encode = functools.partial(_encode_in_one_call, ignore_merges=use_ignore_merges, normalize=normalize)
        by_prefix = kept_ids is not None and can_encode_by_prefix(tokenizer)
        if by_prefix:
            encode = functools.partial(_encode_kept_prefixes, encode, kept_ids=kept_ids)
        paths = [
            *(["verified BPE ignore_merges fast path"] if use_ignore_merges else []),
            *(["normalized in Python"] if normalize else []),
            *([f"long documents encoded up to the {kept_ids} ids the pack keeps"] if by_prefix else []),
        ]
        logger.info(
            "Raw-text tokenization: %s encodes each batch in one backend call%s",
            type(tokenizer).__name__,
            f" ({', '.join(paths)})" if paths else "",
        )
    else:
        encode = _encode_each
        logger.info(
            "Raw-text tokenization: %s does not run the stock fast _encode_plus, so each document takes its own "
            "tokenizer call (slower, same ids)",
            type(tokenizer).__name__,
        )
    eos_id = tokenizer.eos_token_id
    tail = [eos_id] if append_eos and eos_id is not None else []
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - len(tail) if truncate else None

    def to_row(ids: list[int]) -> list[int]:
        if kept_ids is None:
            return ids[:cap] + tail
        # What the pack keeps of ids + tail.
        return ids + tail if len(ids) < kept_ids else ids[:kept_ids]

    def process_batch(batch: pa.Table) -> pa.Table:
        texts = [text for text in batch.column(text_field).to_pylist() if isinstance(text, str) and text]
        rows = [kept for ids in encode(tokenizer, texts) if (kept := to_row(ids))]
        input_ids = pa.array(rows, type=pa.list_(pa.int32()))
        attention_mask = pa.ListArray.from_arrays(input_ids.offsets, pa.array(np.ones(len(input_ids.values), np.int8)))
        return pa.table({"input_ids": input_ids, "attention_mask": attention_mask})

    return process_batch
