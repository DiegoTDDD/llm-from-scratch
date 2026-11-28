# Spec 003: The README benchmark comes from the committed run

## Problem
The benchmark workflow rewrote results/benchmark.md (torch 2.15.0: 5.71x at 224 tokens), but the
README still showed the first run by hand (4.97x), so the two disagreed.

## Requirements
- R1 scripts/readme_benchmark.py renders a marker block from results/benchmark.json: run id,
  PyTorch version, the KV table, the sliding window and fused attention, any disagreement shown.
- R2 benchmark.py records the run id and context; benchmark.yml runs the script and commits README.md.
- R3 A test fails if the committed README does not match the committed results.

## Acceptance
- 47 tests pass; the next benchmark run commits README.md with its own numbers.
