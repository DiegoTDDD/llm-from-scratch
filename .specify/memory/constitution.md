# Constitution: llm-from-scratch

1. **Every mechanism is visible and tested**: attention, the mask, the cache, sampling.
2. **A faster path must give the same answer**: the KV cache, fused attention and the sliding
   window are each checked against the plain computation.
3. **Numbers come from CI runs** on the trained checkpoint, not from a laptop.
4. **Free**: a CPU runner; the checkpoint lives in a release, not in Git.
5. **Every change is tested** (pytest, ruff) before it is pushed.
