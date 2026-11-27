Greedy decoding on CPU (2 threads), trained checkpoint, 16-token prompt, best of 3 runs.

| New tokens | With KV cache (tok/s) | Without (tok/s) | Speed-up | Same tokens |
|---|---|---|---|---|
| 32 | 842.0 | 391.0 | 2.15x | yes |
| 64 | 839.6 | 316.8 | 2.65x | yes |
| 128 | 827.7 | 235.4 | 3.52x | yes |
| 224 | 807.9 | 162.6 | 4.97x | yes |

Written-out attention against PyTorch's fused `scaled_dot_product_attention` (same weights; largest logit difference 1.8e-05):

| | Written out | Fused | Speed-up |
|---|---|---|---|
| Training step, batch 16 x 256 tokens (ms) | 742.9 | 748.0 | 0.99x |
| Cached generation, 224 tokens (tok/s) | 801.2 | 845.0 | 1.05x |
| Same greedy tokens | | yes | |

Sliding window past the 256-token context: 1024 new tokens, 758.6 tok/s with the cache, 118.4 tok/s recomputing every window, same tokens: yes.
