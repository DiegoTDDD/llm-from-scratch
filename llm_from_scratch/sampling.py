"""Decoding: greedy, temperature, top-k and top-p (nucleus), with or without the KV cache.

Generation can run past the context length with a sliding window. The model has learned
absolute positions, so the cache cannot simply drop its oldest entries: every cached key was
computed at a position that would shift. Instead, when the window is full it restarts from the
last `keep` tokens (re-encoded at positions 0..keep-1) and grows again. The window rule lives in
one place, so decoding with and without the cache sees exactly the same tokens and produces the
same output, which tests/test_model.py checks past the limit.
"""

from __future__ import annotations

import torch
from torch import Tensor

from llm_from_scratch.model import GPT


def filter_logits(logits: Tensor, temperature: float = 1.0, top_k: int | None = None,
                  top_p: float | None = None) -> Tensor:
    """Divide by the temperature, then keep the top-k tokens and/or the smallest set of tokens
    whose probability reaches top_p. Removed tokens get -inf. Works on (..., vocab) tensors."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0 (use greedy=True for argmax decoding)")
    logits = logits / temperature
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        # Drop a token when the tokens ranked above it already reach top_p.
        drop_sorted = (probs.cumsum(dim=-1) - probs) >= top_p
        drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
        logits = logits.masked_fill(drop, float("-inf"))
    return logits


def window_start(length: int, start: int, limit: int, keep: int) -> int:
    """Where the attention window begins once the sequence has `length` tokens: unchanged while
    it fits, and moved to keep only the last `keep` tokens when it would overflow."""
    return length - keep if length - start > limit else start


@torch.no_grad()
def generate(model: GPT, idx: Tensor, max_new_tokens: int, greedy: bool = False,
             temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None,
             use_cache: bool = True, generator: torch.Generator | None = None,
             keep: int | None = None) -> Tensor:
    """Append `max_new_tokens` tokens to `idx`, shaped (batch, time).

    Past the context length the window slides: it restarts from the last `keep` tokens
    (default: half the context) whenever it is full."""
    model.eval()
    limit = model.cfg.context_length
    keep = limit // 2 if keep is None else keep
    if not 0 < keep < limit:
        raise ValueError(f"keep must be between 1 and {limit - 1}")
    start = window_start(idx.shape[1], 0, limit, keep)
    cache = None
    step_input = idx[:, start:]
    for _ in range(max_new_tokens):
        if use_cache:
            logits, _, cache = model(step_input, cache=cache)  # only the new token(s)
        else:
            logits, _, _ = model(idx[:, start:])  # the whole window, every step
        last = logits[:, -1, :]
        if greedy:
            next_token = last.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(filter_logits(last, temperature, top_k, top_p), dim=-1)
            next_token = torch.multinomial(probs, 1, generator=generator)
        idx = torch.cat([idx, next_token], dim=1)
        moved = window_start(idx.shape[1], start, limit, keep)
        if moved != start:  # window full: re-encode the last `keep` tokens from position 0
            start, cache, step_input = moved, None, idx[:, moved:]
        else:
            step_input = next_token
    return idx
