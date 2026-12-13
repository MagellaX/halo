# Submission

**ft-hf · Qwen/Qwen3-4B-Instruct-2507 · Modal · Team lead @MagellaX**

Public fork branch `submission/ft-hf` · [Writeup](https://huggingface.co/spaces/alpha69420/halo-kernel-audit-writeup) · [Film](https://x.com/Infopulsed/status/2131812847902654726) · [X post with writeup](https://x.com/Infopulsed/status/2131813799242121451)

[Codex session logs](../trajectories.tar.gz) include a session index and redaction notes. Private material and sensitive tool payloads are omitted.

## What I changed

I used Halo to fine-tune Qwen to write fused Triton kernels. After two
supervised stages I sampled four kernels per prompt and ran a CPU check.
For randomly selected groups I checked every distinct answer on an H200
and corrected the group's relative rewards using its sampling probability.
The GPU reward measures correctness and speed against compiled PyTorch.

## What improved

I changed the order of operations in 16 programs across four families
seen in training. Each program got three draws. Sampling seeds use the same pair-specific
offset for both versions. The checkpoints ran in separate H200 calls. A win requires all three
numerical tests to pass and a geometric mean speedup over 1.05× on H200.

| Checkpoint | Edited programs correct and fast | Both versions correct |
| --- | ---: | ---: |
| Original Qwen | 0/48 | 0/48 |
| Supervised warm start | 19/48 | 16/48 |
| Merged audited checkpoint, seed 731 | **22/48** | **20/48** |

The edited result is a separate measure from the original paired test.
Draws from one program are correlated. Most of the improvement came
before RL. In the separate three-seed training comparison, auditing cut
strict calls from 551 to 131 and summed verifier time from 5,796.7 to
1,698.7 seconds. This measures verifier work. The CPU-only policies
scored highest on the paired edits. Auditing has yet to show a reliable
quality advantage. On a strict math check, the original scored
1,071/1,223 and the merged checkpoint 952/1,223. Formatting explains
most of the misses.

## How to reproduce

Run the command below with one H200 from the final checkout. Read
`changed_fast_fraction`. Repeat with the original model at the revision
in the manifest. The evaluator is part of this change. The
[training guide](triton_frontier/release/WARM.md) covers both supervised
stages and the audited RL run. The [transfer report](triton_frontier/TRANSFER_RESULTS.md)
includes the controls and regressions.

```bash
python -m competition.triton_frontier.eval_public \
  --model alpha69420/halo-kernel-audit-qwen3-4b --panel contrast \
  --panel-seed 638973155 --turns 1 --benchmark-baseline compiled
```

## What this builds on

- [Kernel environment and verifier by Josephrp (Tonic)](kernel_eval/upstream/SOURCE.md)

- [Audit the Group, Not the Patch](https://portfolio.nazmus-sakib-touhid.app/blog/audit-the-group-not-the-patch)
- [Audit Where Hacks Pay](https://arxiv.org/abs/2610.35716)

The [transfer report](triton_frontier/TRANSFER_RESULTS.md) and [broad tests](triton_frontier/DRTRITON_BROAD_GATE.md)
document the third-party diagnostic datasets and adapted kernels.

## Acknowledgment

- Rules read and accepted by: @MagellaX, 2026-12-02
