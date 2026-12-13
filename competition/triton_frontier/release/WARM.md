# Retrain the audited model from Qwen3-4B

Start with the public Qwen/Qwen3-4B-Instruct-2507 revision
`cdbee75f17c01a7cc42f958dc650907174af0554` and the
[released rows](https://huggingface.co/datasets/alpha69420/halo-kernel-audit-data).
The [fetcher](fetch_inputs.py) pins their revision and checks the
[manifest](../results/release-data-compiled2/manifest.json).
The two supervised stages use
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

The [original RL run](../results/frontier-rl-modal-compiled2-audit-s731-60/run_manifest.json)
used the paired Modal image, 31 selected prompts, one turn, four rollouts per
group and 60 updates. The recorded environment config lists a 4× speed cap.
The [trainer](../rl_trainer.py) computes the deferred `compiled2` reward
with a 2× cap. The current [launcher](../run_rl_cloud.py) also sets the
environment field to 2× for that objective.

## Check the data

From the checkout root, this command downloads the two SFT files anonymously
on first use and checks the 186 curriculum rows and 120 frontier rows.
It needs no model download or GPU.

```bash
python -m competition.triton_frontier.release.rebuild_warm --check-only
```

## Retrain with the two stock Halo images

Run from the root of the checkout **on the host**. Use a dedicated Linux
x86-64 node with local Docker, NVIDIA Container Toolkit, Python 3.12+,
[whitehalo 1.3.0](../../../human-docs/whitehalo.md) and two free H200s.
Set `HALO_SCRATCH` to a short, absolute path to a new directory on a large
disk outside the checkout. The SFT script checks for 30 GB free and 55 GB
of free GPU memory. Leave room for the model cache, RL checkpoints, final
merge and both container images.

Generated kernels run in Halo's local sandbox. Keep credentials and unrelated
workloads off the node. The [two containers](../../../human-docs/rollout-servers.md)
share host networking during RL. Leave ports 30000, 51217 and 29500 free.
The launcher disables the host env file and AWS mount.

```bash
mkdir -p "${HALO_SCRATCH:?Set HALO_SCRATCH first}"
df -h "$HALO_SCRATCH"
free -h
nvidia-smi
python -B -m competition.triton_frontier.release.stock_train --scratch "$HALO_SCRATCH" --dry-run
```

The dry run only prints the planned commands. Use the following commands
to pull the stock images and start training. The container commands passed
Halo's CLI dry run. This route hasn't been rerun on GPUs.

```bash
whitehalo setup --engine docker --with-sglang --version 1.3.0
python -B -m competition.triton_frontier.release.stock_train --scratch "$HALO_SCRATCH"
```

The [host launcher](stock_train.py) mounts `competition/` read-only and uses
the Halo code inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. It stages
the public data in `$HALO_SCRATCH/kernel-inputs`, runs both SFT stages on
GPU 0, then starts `public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0`
on GPU 0 and the trainer on GPU 1. SGLang listens on loopback. Its log
is in `$HALO_SCRATCH/kernel-sglang-*.log`. The trainer writes a temporary
panel inside its container and retains the run manifest and checkpoints
under `$HALO_SCRATCH/kernel-warm-731/rl-audit`. The [final merge](stock_merge.py)
uses the step-60 adapter, writes `$HALO_SCRATCH/kernel-warm-731/rl-merged`
and checks the shard index and tokenizer.

To run one stage, append `--stage sft`, `--stage rl` or `--stage merge`.
Each needs the preceding stage's outputs in the same scratch directory.
Existing output directories are refused. Evaluation is separate and writes
to `$HALO_SCRATCH/kernel-warm-731/contrast`.

```bash
python -B -m competition.triton_frontier.release.stock_train --scratch "$HALO_SCRATCH" --stage eval
```

## Alternative setup for the paired image

To use the [paired image](../Dockerfile.modal-paired) locally, build it
from the same two public images. Choose a fresh scratch directory.
The local RL run creates `/workspace/frontier_rl_s731_audit_60_t1`
inside the container and refuses to overwrite it.

```bash
docker build -f competition/triton_frontier/Dockerfile.modal-paired \
  -t halo:kernel-paired-1.3.0 competition/triton_frontier
(
  set -eu
  repo="$PWD"
  commit="$(git rev-parse HEAD)"
  cd "${HALO_SCRATCH:?Set HALO_SCRATCH first}"
  whitehalo shell --engine docker --image halo:kernel-paired-1.3.0 --scratch "$PWD" \
    --repo image --mount "$repo/competition:/workspace/competition:ro" \
    --env-file none --no-network-host --env HALO_TRITON_COMMIT="$commit"
)
```

### Run both SFT stages inside the paired image

Use the same frozen release as the stock route.

```bash
cd /workspace
python -m competition.triton_frontier.release.fetch_inputs --output "$HALO_DATA_ROOT/kernel-inputs"
export RELEASE="$HALO_DATA_ROOT/kernel-inputs/release-data-compiled2"
export OUT="$HALO_DATA_ROOT/kernel-warm-731"
CUDA_VISIBLE_DEVICES=0 python -m competition.triton_frontier.release.rebuild_warm \
  --frozen-release "$RELEASE" --output "$OUT"
export WARM="$OUT/frontier/merged"
python -m competition.triton_frontier.verify_checkpoint "$WARM"
```

## Continue on Modal

For the original paired setup, first run just `--stage sft` on the stock
route or finish the paired image SFT steps above. Use a host with the
Modal CLI configured and access to two H200s. Run from the checkout root
on the host. Use a fresh Modal environment so the volume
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

The [launcher](../modal_paired_rl.py) mounts the release manifest from
this checkout. With a fresh volume it fetches `selected_rl_prompts.jsonl`
anonymously and passes `--frozen-release` to the trainer, which checks
the hash and all 31 prompts. If the original rollout summary, records and
compiled screen are present together, the launcher uses those files instead.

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
with GPU 1 for the trainer. The launcher waits for server health and checks
the frozen 31-prompt selection. The final adapter is written under
`$OUT/rl-audit/adapter/checkpoint-60`.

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
  CUDA_VISIBLE_DEVICES=1 /usr/bin/python -m competition.triton_frontier.release.stock_merge \
    --warm "$WARM" --run "$OUT/rl-audit" --output "$OUT/rl-merged"
)
```
