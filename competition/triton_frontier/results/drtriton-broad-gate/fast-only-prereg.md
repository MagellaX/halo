# Fast-only broad SFT ablation (frozen before launch)

The prior broad SFT used 284 H200-verified DRT teachers, but only 37 were both
correct and more than 1.05x faster than the compiled baseline. On the frozen
composition panel it produced 0/36 correct outputs; on the external panel it
produced 4/78 correct outputs and none faster. Most failures were semantic even
when the generated source passed the harness. A plausible contributor is that
247 correct but slow teachers dominated the training data. This ablation tests
whether restricting the teachers to the 37 fast examples improves transfer.
It cannot establish that data mix caused the earlier failure, since the number
of updates and the sampled rows also change.

## Fixed training and evaluation

- Start from the same merged warm Qwen3-4B checkpoint as the prior broad SFT.
- Reuse the existing 339-case H200 full-verifier preflight and the same frozen
  within-family and composition exclusions. Admit only complete, bounded
  teachers that pass every strict test and exceed 1.05x compiled speedup.
- Expect 37 broad fast rows: 15 single-operator and 22 multioperator. Repeat
  each multioperator row twice and each single-operator row once. Add the same
  40 previously verified fast frontier rehearsal rows once: 99 weighted rows.
- Use the same Halo SFT recipe, LoRA settings, learning rate, and seed; train
  four epochs. The exact row IDs, selection hashes, and checkpoint are written
  to the job manifest. No panel item can enter training.
- Score three previously frozen panels without changing task order, seeds,
  sampling, source extractor, test cases, baseline, or speed threshold:
  within-family (13 tasks x 3 draws), composition (12 x 3), and external
  KernelBench Verified / DRT (26 x 3). Count strict correctness and correct
  plus >1.05x compiled speedup; report coverage, task-level success, and
  verifier errors. Compare with both warm and all-teacher SFT.

## Decision

This route merits a larger RL experiment only if at least two distinct
composition tasks and two distinct external tasks produce correct-and-faster
outputs. The cheap estimator must separately demonstrate a meaningful
end-to-end verifier cost gap under a policy that handles its failures safely.
Otherwise preserve the narrow audited-RL result and describe broad transfer as
unresolved. Do not adjust these gates after seeing this ablation's outputs.
