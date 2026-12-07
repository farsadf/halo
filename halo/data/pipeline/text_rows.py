"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
    warn_if_reply_misses_generation_prompt,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.token_alignment import ALIGNED_ROW_COLUMNS, tokenize_aligned_training_conversation
from halo.env import env_flag
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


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
    encoded, _ = tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return encoded


def tokenize_aligned_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    teacher_tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
) -> dict[str, list[int] | np.ndarray]:
    """:func:`tokenize_training_row` plus the teacher's tokens of the same text and the groups aligning the two
    (:func:`~halo.data.token_alignment.tokenize_aligned_training_conversation`), as int32 arrays: ``datasets`` stores
    ``input_ids`` as int32 by its name alone and would store these as int64."""
    tokenized = tokenize_aligned_training_conversation(
        tokenizer,
        teacher_tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )
    return tokenized | {name: np.asarray(tokenized[name], dtype=np.int32) for name in ALIGNED_ROW_COLUMNS}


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
    teacher_tokenizer: PreTrainedTokenizer | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed. A
    ``teacher_tokenizer`` adds the teacher's tokens of each training row and their alignment
    (:func:`tokenize_aligned_training_row`), the row dropped when either side is over ``max_length``."""
    if not add_generation_prompt:
        warn_if_reply_misses_generation_prompt(tokenizer)
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    if teacher_tokenizer is not None:
        none_example.update({name: np.zeros(1, dtype=np.int32) for name in ALIGNED_ROW_COLUMNS})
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
    if teacher_tokenizer is None:
        tokenize_row = functools.partial(
            tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs
        )
    else:
        tokenize_row = functools.partial(
            tokenize_aligned_training_row,
            tokenizer=tokenizer,
            teacher_tokenizer=teacher_tokenizer,
            eos_token_ids=eos_token_ids,
            **knobs,
        )

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if max(len(tokenized["input_ids"]), len(tokenized.get("teacher_input_ids", ()))) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


# One tokenizer call per batch instead of per row is much faster on a fast (Rust) tokenizer and produces
# identical ids: same call, same add_special_tokens/truncation flags, batched encoding is deterministic.
# 0 restores the per-row map.
BATCHED_TEXT_TOKENIZE = env_flag("HALO_BATCHED_TEXT_TOKENIZE", True)


def build_batched_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    drop_rejected: bool = False,
    emit_mask: bool = True,
    fast_backend_encode: bool = False,
) -> Callable[[dict[str, list[Any]]], Any]:  # returns a pa.Table of list<int32>/list<int8> columns
    """Batched twin of :func:`build_text_row_processor`: encodes all non-empty texts of the batch in one
    ``tokenizer(...)`` call, then applies the same EOS append, truncation and rejection rules per row.
    With ``drop_rejected`` the map emits only the rows the rejection filter would keep (identical row
    sequence, so the packed artifact is unchanged); with ``emit_mask=False`` the ``attention_mask``
    column is omitted — safe only when packing discards it (``pack_sequences``)."""
    eos_id = tokenizer.eos_token_id

    def process_batch(batch: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        texts = batch[text_field]
        keep = [isinstance(text, str) and bool(text) for text in texts]
        enc: list[list[int]] = []
        if any(keep):
            kept_texts = [text for text, ok in zip(texts, keep) if ok]
            backend = getattr(tokenizer, "backend_tokenizer", None)
            if fast_backend_encode and backend is not None and hasattr(backend, "encode_batch_fast"):
                # encode_batch_fast only skips offset tracking ("offsets will be all zeros"); we read
                # .ids only, so ids are identical. Mirror the transformers wrapper's backend state
                # (tokenization_utils_tokenizers.py): no truncation/padding, and encode_special_tokens
                # from split_special_tokens.
                backend.no_truncation()
                backend.no_padding()
                if backend.encode_special_tokens != tokenizer.split_special_tokens:
                    backend.encode_special_tokens = tokenizer.split_special_tokens
                enc = [e.ids for e in backend.encode_batch_fast(kept_texts, add_special_tokens=False)]
            else:
                enc = tokenizer(
                    kept_texts,
                    add_special_tokens=False,
                    truncation=False,
                    # The mask is never read from this call (emit_mask builds it itself), so do not
                    # materialize ~100M discarded mask ints per corpus.
                    return_attention_mask=False,
                )["input_ids"]
        add_eos = append_eos and eos_id is not None
        cap = (max_length - 1 if add_eos else max_length) if truncate else None
        out_ids: list[list[int]] = []
        reject_rows: list[int] = []
        next_enc = 0
        for text, ok in zip(texts, keep):
            if not ok:
                if not drop_rejected:
                    out_ids.append([0])
                    reject_rows.append(len(out_ids) - 1)
                continue
            ids = enc[next_enc]  # owned by this call: mutate in place instead of copying
            next_enc += 1
            if cap is not None and len(ids) > cap:
                del ids[cap:]
            if add_eos:
                ids.append(eos_id)
            if drop_rejected and not ids:
                continue
            out_ids.append(ids)
        # Return Arrow columns directly: the datasets writer then takes write_table and skips its
        # OptimizedTypedSequence conversion of nested python lists (~0.8 s per shard). Store the same
        # widths the per-row path stores (list<int32> ids, list<int8> mask), so the artifact is
        # byte-identical, not just digest-identical. pa.array raises on int32 overflow rather than
        # wrapping. The mask is built in Arrow from the ids' offsets over a ones buffer, zeroed on
        # rejection rows — same values as [1]*len / [0].
        ids_arr = pa.array(out_ids, type=pa.list_(pa.int32()))
        columns: dict[str, pa.Array] = {"input_ids": ids_arr}
        if emit_mask:
            offsets = ids_arr.offsets.to_numpy()
            mask_flat = np.ones(int(offsets[-1]), dtype=np.int8)
            for r in reject_rows:
                mask_flat[offsets[r] : offsets[r + 1]] = 0
            columns["attention_mask"] = pa.ListArray.from_arrays(ids_arr.offsets, pa.array(mask_flat, type=pa.int8()))
        return pa.table(columns)

    return process_batch
