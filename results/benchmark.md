Greedy decoding on CPU (2 threads), trained checkpoint, 16-token prompt, best of 3 runs.

| New tokens | With KV cache (tok/s) | Without (tok/s) | Speed-up | Same tokens |
|---|---|---|---|---|
| 32 | 742.2 | 264.1 | 2.81x | yes |
| 64 | 684.8 | 214.0 | 3.2x | yes |
| 128 | 705.0 | 155.4 | 4.54x | yes |
| 224 | 627.0 | 109.8 | 5.71x | yes |

Written-out attention against PyTorch's fused `scaled_dot_product_attention` (same weights; largest logit difference 1.2e-05):

| | Written out | Fused | Speed-up |
|---|---|---|---|
| Training step, batch 16 x 256 tokens (ms) | 968.9 | 957.9 | 1.01x |
| Cached generation, 224 tokens (tok/s) | 669.6 | 636.7 | 0.95x |
| Same greedy tokens | | yes | |

Sliding window past the 256-token context: 1024 new tokens, 615.3 tok/s with the cache, 83.2 tok/s recomputing every window, same tokens: yes.
