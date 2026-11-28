Greedy decoding on CPU (2 threads), trained checkpoint, 16-token prompt, best of 3 runs.

| New tokens | With KV cache (tok/s) | Without (tok/s) | Speed-up | Same tokens |
|---|---|---|---|---|
| 32 | 782.1 | 296.9 | 2.63x | yes |
| 64 | 819.0 | 235.6 | 3.48x | yes |
| 128 | 799.6 | 162.5 | 4.92x | yes |
| 224 | 775.7 | 110.3 | 7.03x | yes |

Written-out attention against PyTorch's fused `scaled_dot_product_attention` (same weights; largest logit difference 1.2e-05):

| | Written out | Fused | Speed-up |
|---|---|---|---|
| Training step, batch 16 x 256 tokens (ms) | 955.8 | 962.7 | 0.99x |
| Cached generation, 224 tokens (tok/s) | 781.7 | 702.2 | 0.90x |
| Same greedy tokens | | yes | |

Sliding window past the 256-token context: 1024 new tokens, 707.3 tok/s with the cache, 80.8 tok/s recomputing every window, same tokens: yes.
