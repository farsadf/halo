"""Parity of the batched text map with the per-row map, and of the Arrow rejection scan with the row filter."""

import pyarrow as pa
import pytest

from halo.data.pipeline.rejected_rows import is_valid_example, valid_example_mask
from halo.data.pipeline.text_rows import build_batched_text_row_processor, build_text_row_processor


class FakeTokenizer:
    """Deterministic stand-in: ids are the word lengths, eos 0, like a Rust tokenizer's batch path."""

    eos_token_id = 0
    split_special_tokens = False

    class _Backend:
        encode_special_tokens = False

        def no_truncation(self):
            pass

        def no_padding(self):
            pass

        def encode_batch_fast(self, texts, add_special_tokens=False):
            class E:
                def __init__(self, ids):
                    self.ids = ids

            return [E([len(w) for w in t.split()]) for t in texts]

        def encode_batch(self, texts, add_special_tokens=False):
            return self.encode_batch_fast(texts, add_special_tokens)

    backend_tokenizer = _Backend()

    def __call__(self, texts, add_special_tokens=False, truncation=False, return_attention_mask=True):
        ids = [e.ids for e in self.backend_tokenizer.encode_batch(texts, add_special_tokens)]
        return {"input_ids": ids, "attention_mask": [[1] * len(i) for i in ids]}


TEXTS = ["hello world foo", "", "a bb ccc", "one two three four", None, "x"]


@pytest.mark.parametrize("truncate", [True, False])
def test_batched_matches_per_row(truncate: bool):
    tok = FakeTokenizer()
    row_fn = build_text_row_processor(tok, max_length=4, truncate=truncate)
    batch_fn = build_batched_text_row_processor(
        tok, max_length=4, truncate=truncate, drop_rejected=False, emit_mask=True, fast_backend_encode=True
    )
    rows = [row_fn({"text": t}) for t in TEXTS]
    batch = batch_fn({"text": list(TEXTS)})
    assert isinstance(batch, pa.Table)
    assert batch.column_names == ["input_ids", "attention_mask"]
    assert batch["input_ids"].to_pylist() == [r["input_ids"] for r in rows]
    assert batch["attention_mask"].to_pylist() == [r["attention_mask"] for r in rows]
    # Same stored widths as the per-row path: list<int32> ids, list<int8> mask.
    assert pa.types.is_list(batch.schema.field("input_ids").type) and batch.schema.field("input_ids").type.value_type == pa.int32()
    assert batch.schema.field("attention_mask").type.value_type == pa.int8()


def test_arrow_filter_matches_row_filter():
    tok = FakeTokenizer()
    batch_fn = build_batched_text_row_processor(tok, max_length=4, truncate=False, drop_rejected=False, emit_mask=True)
    table = batch_fn({"text": list(TEXTS)})
    mask = valid_example_mask(table, "input_ids")
    row_verdicts = [is_valid_example(r, "input_ids") for r in table.to_pylist()]
    assert mask.tolist() == row_verdicts
