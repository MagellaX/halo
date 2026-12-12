# Rebuild the warm model for kernel RL

Start with the public Qwen/Qwen3-4B-Instruct-2507 revision
`cdbee75f17c01a7cc42f958dc650907174af0554` and the
[released rows](../results/release-data-compiled2). The two stages use
Halo 1.3.0, seed 731, BF16, rank-32 LoRA, batch size one and a constant
5e-5 learning-rate schedule. Both configs also set `warmup_steps` to 10.
The constant scheduler does not specify a warmup ramp.

| Stage | Training set | Checkpoint merged into the base |
| --- | --- | --- |
| [Curriculum](../../triton_curriculum/run.py) | 62 teacher programs at three shapes each | Step 558 after three epochs |
| [Frontier](../run_sft.py) | 40 teacher programs at three shapes each | Step 20 on the 120-row dataset |

The [rebuild script](rebuild_warm.py) runs the original data and config
builders, checks each training message against the release in order, and
uses the first local merge as the second base. Each merge saves its
tokenizer, model index, shards and a separate `rebuild.json` with the
new hashes. It skips the original teacher benchmarking and holdout
evaluations. Retraining can produce different weights and scores.

## Prepare the environment

From the checkout root, this check only reads the two SFT files and their
manifest. It requires no model download or GPU.

```bash
python -m competition.triton_frontier.release.rebuild_warm --check-only
```

For SFT alone, use the Hopper 1.3.0 training image with one free H200.
For both SFT and online RL, the following builds the
[paired image](../Dockerfile.modal-paired) with separate trainer and
SGLang Python environments. Use a Linux GPU host with Docker,
[whitehalo 1.3.0](../../../human-docs/whitehalo.md), two free H200s and
a large scratch volume. Set `HALO_SCRATCH` to that volume on the host.
The scratch directory holds the public model cache, both merges, LoRA
checkpoints and logs. The RL launcher needs a writable checkout. It creates
`/workspace/frontier_rl_s731_audit_60_t1` and refuses to overwrite that directory.

```bash
df -h "$HALO_SCRATCH"
free -h
nvidia-smi
docker build -f competition/triton_frontier/Dockerfile.modal-paired \
  -t halo:kernel-paired-1.3.0 competition/triton_frontier
whitehalo shell --image halo:kernel-paired-1.3.0 --scratch "$HALO_SCRATCH" \
  --env-file none --no-network-host --env HALO_TRITON_COMMIT="$(git rev-parse HEAD)"
```

## Run both SFT stages

In the container, choose a new output directory. The script checks for
at least 30 GB free on the output volume and 55 GB free on the visible
GPU. Leave extra space for the subsequent RL checkpoints.

```bash
cd /workspace
export RELEASE="$PWD/competition/triton_frontier/results/release-data-compiled2"
export OUT="$HALO_DATA_ROOT/kernel-warm-731"
CUDA_VISIBLE_DEVICES=0 python -m competition.triton_frontier.release.rebuild_warm \
  --frozen-release "$RELEASE" --output "$OUT"
export WARM="$OUT/frontier/merged"
python -m competition.triton_frontier.verify_checkpoint "$WARM"
```

## Continue on Modal

For the seed-731 audited run in the submission, use a host with the Modal
CLI configured and access to two H200s. Run from the checkout root after
leaving the SFT container. Use a fresh Modal environment so the volume
name and output directory are available. The upload copies the rebuilt
warm model, including its tokenizer, into your own volume. The path below
matches the launcher's fixed directory name. Keep the remote path free of
a trailing slash so the model files sit directly inside that directory.

```bash
WARM="$HALO_SCRATCH/kernel-warm-731/frontier/merged"
MODEL=merged-frontier-frontier-sft-step20-1d0d93bf3712-step20-f317e83a21df
python -m competition.triton_frontier.verify_checkpoint "$WARM"
python -m modal volume create halo-frontier-cloud --version 2
python -m modal volume put halo-frontier-cloud "$WARM" "/$MODEL"
python -m modal volume ls halo-frontier-cloud "/$MODEL"
python -m modal run -m competition.triton_frontier.modal_paired_rl \
  --seed 731 --objective compiled2 --steps 60 --turns 1 --arms audit
```

The [launcher](../modal_paired_rl.py) mounts the release manifest and
`selected_rl_prompts.jsonl` from this checkout. In a fresh volume it
passes `--frozen-release` to the trainer, which checks the hash and all
31 prompts. If the original rollout summary, records and compiled screen
are present together, the launcher uses those files instead.

The adapter is saved to
`frontier-rl-modal-compiled2-audit-s731-60/adapter/checkpoint-60` on the
volume. To merge it with the staged warm model and verify that the merged
model loads and generates one token, run these two additional H200 jobs.

```bash
python -m modal run -m competition.triton_frontier.modal_package_rl \
  --arm audit --seed 731 --objective compiled2 --steps 60 --turns 1
python -m modal run -m competition.triton_frontier.modal_package_rl \
  --arm audit --seed 731 --objective compiled2 --steps 60 --turns 1 --verify-only
```

## Continue in the local paired container

For a local RL run, stay in the paired container and start SGLang on GPU 0
with GPU 1 for the trainer. The launcher waits for server health and checks the frozen
31-prompt selection. The [original RL manifest](../results/frontier-rl-modal-compiled2-audit-s731-60/run_manifest.json)
records one turn, four rollouts per group and 60 updates. The final
adapter is written under `$OUT/rl-audit/adapter/checkpoint-60`.

```bash
(
  set -eu
  export NCCL_CUMEM_ENABLE=1 NCCL_NET=Socket NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=lo
  export HALO_ROLLOUT_SERVER_URL=http://127.0.0.1:30000
  CUDA_VISIBLE_DEVICES=0 /opt/sglang/bin/python -m sglang.launch_server \
    --model-path "$WARM" --host 127.0.0.1 --port 30000 --tp-size 1 \
    --mem-fraction-static 0.7 --tool-call-parser auto --moe-runner-backend triton \
    > "$OUT/sglang.log" 2>&1 &
  server=$!
  trap 'kill "$server" 2>/dev/null || true' EXIT
  CUDA_VISIBLE_DEVICES=1 /usr/bin/python -m competition.triton_frontier.run_rl_cloud \
    --model "$WARM" --frozen-release "$RELEASE" --output "$OUT/rl-audit" \
    --arm audit --seed 731 --steps 60 --turns 1 --save-every 10
)
```
