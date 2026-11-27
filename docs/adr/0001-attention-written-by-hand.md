# ADR 0001: Write attention by hand instead of calling `scaled_dot_product_attention`

**Status:** accepted

## Context
PyTorch ships `F.scaled_dot_product_attention`, which is faster and fuses the mask and
softmax. The point of this project is to show the mechanism, and to test it.

## Decision
`CausalSelfAttention` computes `q @ kᵀ / √d`, applies an explicit upper-triangular mask from a
registered buffer, takes the softmax and multiplies by `v`. It keeps the last attention matrix
so tests can inspect it.

## Consequences
- Tests can check the mask directly: every weight above the diagonal is exactly 0 and every
  row sums to 1 (`test_attention_weights_are_zero_above_the_diagonal`), and changing future
  tokens never changes earlier logits.
- It uses O(T²) memory per head. Measured against the fused kernel on the CI runner (ADR 0005):
  the same tokens and no speed difference at this size (0.99x for a training step, 1.05x for
  cached generation). A larger model, a longer context or a GPU would switch to SDPA, which is
  already an option, and keep these tests as the spec.
