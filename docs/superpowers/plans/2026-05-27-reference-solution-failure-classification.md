# Reference Solution Failure Classification

Date: 2026-05-27

Source command:

```bash
python3 -m unittest tests.test_reference_solutions
```

Observed scope:

- 95 problem `solutionFile` entries were exercised.
- 81 slugs failed.
- 151 committed test cases failed.
- No data, solution, or judge fixes were applied during classification.

## Categories

| Primary category | Count | Slugs |
| --- | ---: | --- |
| nondeterministic input | 40 | vit-patch, vit-block, tensor-parallel, speculative-decoding, softmax, sliding-window, sigmoid, rotary-2d, rmsnorm, reward-model, retrieval-scoring, relu, ppo-loss, perplexity, patch-merging, moe-load-balance, moe, mamba-ssm, lora, linear-attention, layernorm, label-smoothing, kl-divergence, image-text-matching, grpo-loss, gqa, glu, gelu, focal-loss, flash-attention, distillation-loss, depthwise-conv, cross-entropy, conv2d, contrastive-loss, clip-loss, batchnorm, attention, adaln-zero, embedding |
| expected/signature mismatch | 35 | topk-sampling, swiglu, ring-attention, qlora, prefix-tuning, paged-attention, ntk-rope, noise-schedule, multi-token-prediction, mlp, mla, mixed-precision, mha, mcts-search, max-pool2d, linear-regression, leaky-relu, int8-quantization, group-norm, gradient-clipping, gradient-accumulation, fsdp-step, flow-matching, encoder-decoder-attention, dropout, diff-attention, ddim-step, cross-modal-attention, cross-attention, causal-attention, bpe, beam-search, alibi, adamw, activation-checkpointing |
| judge capability gap | 6 | gpt2-block, kv-cache, ema-update, droppath, linear, adam |
| reference implementation bug | 0 | none classified before data/judge fixes |

## Evidence Notes

- Random-input failures use `torch.randn`, `torch.rand`, or stochastic constructors without an explicit seed while expecting fixed numeric outputs. Example: `vit-patch` case 1 passes `torch.randn(2, 3, 32, 32)` and compares against a fixed vector.
- Signature mismatches are concrete runner errors or inputs that contradict the stated public contract. Examples: `ring-attention` is missing `num_devices`; `noise-schedule` uses pseudo-code input; `leaky-relu` case 2 expects slope `0.2` but does not pass `negative_slope`.
- Judge capability gaps are structural/property checks the current literal comparison cannot express. Examples: `gpt2-block` expects `通过结构校验`; `kv-cache` expects `d_model=64,num_heads=4`; `ema-update` expects `tensor(...)`; `droppath` expects all values equal `1.0`; `linear` and `adam` expect object metadata.
- No slug is classified as a reference implementation bug yet because the observed failures are explained first by random inputs, malformed cases, or comparison capability gaps.

## PLAN-03 Residuals

After deterministic data fixes, `python3 -m unittest tests.test_reference_solutions` exercises all 95 problems and leaves 8 residual slugs / 16 cases:

- `mha`, `cross-attention`: class forward methods require multiple runtime tensors, but the current runner only passes one non-scalar argument to class instances.
- `linear-regression`, `bpe`: committed examples require calling methods on constructed helper classes, which the current runner cannot express.
- `linear`, `adam`, `kv-cache`, `gpt2-block`: committed expectations assert object metadata or structural properties rather than literal numeric outputs.

These residuals are no longer data randomness or pseudo-input issues; they are judge/runner capability gaps for PLAN-05.
