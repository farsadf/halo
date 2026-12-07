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

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
