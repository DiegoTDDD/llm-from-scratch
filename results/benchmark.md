Greedy decoding on CPU (2 threads), trained checkpoint, 16-token prompt, best of 3 runs.

| New tokens | With KV cache (tok/s) | Without (tok/s) | Speed-up | Same tokens |
|---|---|---|---|---|
| 32 | 1419.6 | 419.2 | 3.39x | yes |
| 64 | 1493.0 | 321.7 | 4.64x | yes |
| 128 | 1464.8 | 222.3 | 6.59x | yes |
| 224 | 1346.2 | 146.4 | 9.19x | yes |

Written-out attention against PyTorch's fused `scaled_dot_product_attention` (same weights; largest logit difference 1.2e-05):

| | Written out | Fused | Speed-up |
|---|---|---|---|
| Training step, batch 16 x 256 tokens (ms) | 817.8 | 833.4 | 0.98x |
| Cached generation, 224 tokens (tok/s) | 1271.2 | 1664.9 | 1.31x |
| Same greedy tokens | | yes | |

Sliding window past the 256-token context: 1024 new tokens, 1228.6 tok/s with the cache, 109.3 tok/s recomputing every window, same tokens: yes.
