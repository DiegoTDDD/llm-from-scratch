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

## Update after the third run
Run 46095702893 gave 9.19x at 224 tokens (4.97x and 5.71x before) and 1.31x for fused cached
generation: the runner's CPU sets the ratios. Also two overlapping runs (push and dispatch)
conflicted when committing.

- R4 benchmark.py appends one line per run to results/benchmark_history.jsonl (run, torch, CPU,
  speed-ups, identical tokens); the README shows the range over all runs, with no fixed claim.
- R5 The commit step rebuilds on the newest main, so overlapping runs both land.
