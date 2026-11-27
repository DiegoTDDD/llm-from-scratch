# Spec 001: generation past the context, and fused attention measured

## Problem
Generation stopped at the 256-token context (README limits), and the README named unfused
O(T^2) attention as the first thing to replace without measuring what replacing it buys.

## Requirements
- R1. `generate` runs past the context with a sliding window. With learned absolute positions
  the cache cannot drop old entries, so the window restarts from the last `keep` tokens
  (default half the context) when full. Cached and uncached decoding share the window rule and
  give identical tokens past the limit; nothing changes below the limit.
- R2. `GPTConfig.attention = "sdpa"` uses `F.scaled_dot_product_attention` with the same mask;
  logits match the written-out attention (tests, with and without the cache); the written-out
  version stays the default (ADR 0001).
- R3. The benchmark measures fused vs written-out (training step, cached generation, max logit
  difference) and the sliding window (1,024 tokens, cached vs uncached), and fails if any pair
  disagrees.
- R4. A `benchmark` workflow reruns it on the released checkpoint when the model, decoding or
  benchmark changes, and commits the results.
