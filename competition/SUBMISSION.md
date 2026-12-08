# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @farsadf
- Branch of the public fork that holds the final code: work

## What changed and why

The text-mode offline bake called the HF tokenizer once per row through the transformers wrapper, gave each of the 16
map workers a contiguous shard (the pinned sample's shards hold 0.93–1.15× the mean text, so the longest shard set
the map's wall time), re-scanned every tokenized row in a second worker-pool filter, and stored the ids as int64.
Now the bake: encodes each 8192-row batch in one `backend.encode_batch_fast` call (hf backend only; ids identical,
offsets are the only thing skipped) returning Arrow columns at base's stored widths (list<int32> ids, list<int8>
mask built from the ids' offsets); deals rows to the workers round-robin (`deal_rows`, stride 1024) and reads the
output back in input order through an indices mapping; judges the rejection rows in one Arrow pass in-process
(`valid_example_mask`); and the pack map runs one task per worker. Map workers also reuse the parent's callable
via a fork-inherited registry instead of re-parsing the tokenizer, and the tokenizer content hash is memoized.
The packed artifact matches base in values and storage widths (byte-identical layout); the kit's `batch_digests`/`content_sha256` pass on every repeat.

The batched text map is gated behind `HALO_BATCHED_TEXT_TOKENIZE` (default on; the base commit never reads it). The other changes are ungated and apply on every path: the single-process rejection scan, the Arrow-native rejection filter in `coordinated_map_and_filter`, the pack task grouping, the fork callable registry and the memoized tokenizer hash. Unpacked text artifacts also take the batched path.

## Result

Reference row `mistral-small-4-data-processing-cpu16`, CPU only, 16 map workers pinned on CPUs 0–15, whole pinned
FineWeb-Edu 100k-row sample per launch, 3 interleaved repeats per side plus one discarded warm-up per side, base
`e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9`, head `4e5649bfc53d9689fd2c9e6d78b94da25f1319ad`. Measured on Modal CPU
containers (H100-class host, 16 vCPU, no GPU).

- whole sample: 3,032.1 → 4,045.0 rows/s = **1.334 (+33.4%)**, the only point, outside noise (noise margin 0.087;
  per-repeat total_s base 33.33/32.24/32.98, head 25.24/23.82/24.72). Checks passed on every repeat: inputs, batch_digests, cold_launches,
  whole_launch. The packed artifact matches base in values and storage widths (byte-identical layout). Full record:
  competition/result.json.

## How to reproduce

```bash
HALO_BATCHED_TEXT_TOKENIZE=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

No GPUs (CPU row, 16 cores); ~8 minutes from an empty scratch root and HF cache including downloads. Full A/B: `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base e29d6fc1fda512c1cdfdeb8ee79fccf36c4992d9`; report: `python scripts/benchmarks/reference/compare.py report <root>/results/mistral-small-4-data-processing-cpu16`.

## What it builds on

TRL's `_pack_bfd` is reused as-is. The `deal_rows` row-dealing machinery (`_read_through`/`_dealing_order`/`_dealt_map_work` in `halo/data/pipeline/coordinated_map.py`) and the Arrow-native rejection scan (`valid_example_mask` in `halo/data/pipeline/rejected_rows.py`, `coordinated_filter_valid_rows`) are adapted from the public fork `irajmoradi/halo` (branch `work`); credited in `builds_on` in the manifest. Everything else is our own.

## Limits

The changes are not all text-mode-only: the single-process rejection scan, the Arrow-native rejection filter, pack task grouping, the fork callable registry and the memoized hash are ungated and also affect chat/VLM and unpacked-text paths (same output, verified by the same digest checks on the judged row; not separately measured on those paths).

Text mode only (`mode: text`); chat/VLM paths and unpacked text artifacts (`pack_sequences: false`, which publishes attention_mask) keep the old per-row map and filter. The fused rejection path preserves the exact kept-row sequence, verified by the kit's batch_digests and by a local per-row vs batched parity test. Not measured: tokenization-row clock, other tokenizers, multi-node.

## Acknowledgment

- Rules read and accepted by: @farsadf, 2026-12-07
