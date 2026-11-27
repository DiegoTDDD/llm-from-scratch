# ADR 0005: a sliding window past the context, and fused attention measured before adopting it

**Status:** Accepted

## Context
Generation stopped at the 256-token context, and the README named the unfused O(T²) attention
as the first thing to replace, without measuring what replacing it would buy.

## Decision
- **Sliding window.** With learned absolute positions, the cache cannot drop its oldest keys:
  every cached key was computed at a position that would shift. When the window is full,
  generation restarts from the last `keep` tokens (default 128), re-encoded at positions 0 to
  127, and grows again. The window rule (`sampling.window_start`) is shared by cached and
  uncached decoding, so both give the same tokens past the limit; tests check it at three
  times the context, and the benchmark at 1,024 tokens.
- **Fused attention as an option.** `GPTConfig.attention = "sdpa"` uses PyTorch's
  `scaled_dot_product_attention` with the same mask. Tests check it gives the same logits as
  the written-out attention with and without the cache; the benchmark measures both on the
  trained checkpoint in CI (`benchmark.yml`).

## Consequences
- Measured on the CI runner (2 threads): fused attention gives the same greedy tokens (largest
  logit difference 1.8e-05) but 0.99x for a training step and 1.05x for cached generation. At 4
  heads of 64 dimensions over 256 tokens there is little to fuse on a CPU, so the written-out
  attention, which can be inspected and tested step by step (ADR 0001), stays the default.
- Restarting the window costs one re-encode of 128 tokens every 128 new tokens: 759 tok/s over
  1,024 tokens against 808 tok/s within the context.
- The model never sees more than 256 tokens of its own text, so long generations drift; that is
  what the context length means, not something the window can fix.
