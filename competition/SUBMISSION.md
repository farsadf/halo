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

The text-mode offline bake called the HF tokenizer once per row, then ran a second full pass over the corpus to scan for rejection rows, and wrote a 91M-element int64 attention_mask that packing discards. Now the tokenize map encodes each batch in a single tokenizer call (identical ids), emits only the rows the rejection filter kept (same row sequence), omits attention_mask when packing, uses 4096-row map / 8192-row write batches, and the pack map runs one task per worker instead of one per 1000-row batch. The published packed artifact is byte-identical (the kit's batch_digests pass); the whole bake gets faster.

## Result

Reference row `mistral-small-4-data-processing-cpu16`, CPU only, 16 map workers pinned on CPUs 0–15, whole pinned FineWeb-Edu 100k-row sample per launch, 3 interleaved repeats per side plus one discarded warm-up per side, base `70cd62be9e925056afac9b8fa005bb72573079f8`. Measured on Modal CPU containers (H100-class host).

- whole sample: 2,787.0 → 3,717.3 rows/s = **1.334 (+33.4%)**, the only point, outside noise. Checks passed on every repeat: inputs, batch_digests, cold_launches, whole_launch.

## How to reproduce

```bash
HALO_BATCHED_TEXT_TOKENIZE=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

No GPUs (CPU row, 16 cores); ~8 minutes from an empty scratch root and HF cache including downloads. Full A/B: `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 70cd62be9e925056afac9b8fa005bb72573079f8`; report: `python scripts/benchmarks/reference/compare.py report <root>/results/mistral-small-4-data-processing-cpu16`.

## What it builds on

Nothing — TRL's `_pack_bfd` is reused as-is; all changes are in Halo's own pipeline code.

## Limits

Text mode only (`mode: text`); chat/VLM paths and unpacked text artifacts (`pack_sequences: false`, which publishes attention_mask) keep the old per-row map and filter. The fused rejection path preserves the exact kept-row sequence, verified by the kit's batch_digests and by a local per-row vs batched parity test. Not measured: tokenization-row clock, other tokenizers, multi-node.

## Acknowledgment

- Rules read and accepted by: @farsadf, 2026-12-07
