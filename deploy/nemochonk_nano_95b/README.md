# NemoChonk-Nano-95B-A7B TP1 pair on node06

Independent Compose project for the two single-GPU NemoChonk-Nano variants on
RTX PRO 6000 Blackwell (SM120) GPUs 6 and 7 (NUMA node 1):

| Service | GPU | Port | Served model ID | Checkpoint |
|---|---|---|---|---|
| `nemochonk-nano-95b-preview` | 6 | 8072 | `nemochonk-nano-95b-preview` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `001e8a39c5a0559a4da5683056bcc5547f0a2a18` |
| `nemochonk-nano-95b-uncensored` | 7 | 8073 | `nemochonk-nano-95b-uncensored` | `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` rev `28870e67e910b65a31057fac5b6d11a291d1cdb6` |

The other node06 GPUs are: `nemochonk-flash-422b` TP4 on GPUs 0-3
(`deploy/nemochonk_flash_422b`) and one `glm53sm120-b` TP2 pair on GPUs 4-5.
`glm53sm120-c`, `qwen4-sg-e0`/`e1`, and `cyber-frost-35b-a`/`b` are stopped
(not removed) for rollback.

## Checkpoints and the controlled variant comparison

Both checkpoints are 4-shard, ~58.9 GiB MXFP4-routed-expert checkpoints
mounted read-only under `/prod/models`:

- stock: `/prod/models/mistralai/NemoChonk-Nano-95B-A7B-Preview-001e8a39`
- uncensored: `/prod/models/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored-28870e67`

Per the uncensored release notes, only 72 tensors differ (dense residual
writers of blocks 8-35); MXFP4 routed experts, vision tower, MTP drafter, and
router are byte-identical. The pair therefore isolates refusal/safety behavior
and any resulting serving performance difference. The uncensored repository's
`apply_edit.py` / `abliteration_edit.safetensors` are reproduction artifacts
and are not mounted.

## Runtime and serving contract

Both services use the same locally built SM120 vLLM image, pinned by immutable
local image ID:

`sha256:3f48d3d2509eef2fe2161c527f12770eb77270846172f862501e46c2746928c7`

Build recipe and combined SM12x patch live in
`deploy/nemochonk_flash_422b/{Dockerfile.sm120,vllm-sm120.patch}`. Summary:
`vllm/vllm-openai:nightly` digest
`sha256:375135fb0a923b3172e5a87f4d403cb5c15c3620a004426ab57b5807a4b6ccb0`
plus Mistral5-NemoChonk-Preview PR #7 (`961a335`) + PR #22, precompiled wheel
commit `5443de9e975463966b139b7d0432f074b3f0cfc2`, vLLM
`0.35.0rc1.dev1031+g5443de9e9`, `mistral_common 2.0.0rc1`, and version-matched
`flashinfer-cubin` / `flashinfer-jit-cache-sm120f` `0.7.6.post1` installed via
`flashinfer download-kernels --sm sm120f`.

Each service runs:

- `vllm serve /models/model --tokenizer-mode mistral --config-format mistral
  --load-format mistral`
- TP1, `--max-model-len=1048576`, `--max-num-batched-tokens=2048`,
  `--max-num-seqs=32`, `--enable-prefix-caching`, `--enable-chunked-prefill`,
  `--enable-prompt-tokens-details` (required for response usage/cache-hit
  accounting);
  `--gpu-memory-utilization` is deliberately unset because vLLM's extensible
  KV cache defaults to 1.0 and sizes itself from measured post-warmup memory.
  Even at 1.0, the default 8192-token / 256-sequence warmup peaked at ~16 GiB
  activations and ~9 GiB CUDA graphs on a 95 GiB GPU, leaving 0 KV blocks
  after the extensible cache's full peak-plus-margin reserve; the batch/seq
  caps shrink both so the cache can hold the 1M-token KV requirement.
- MTP speculative decoding `{"method": "mtp", "num_speculative_tokens": 3}`
- `--reasoning-parser mistral --tool-call-parser mistral
  --enable-auto-tool-choice`
- Dedicated writable caches:
  `/prod/engine-cache-vllm-nemochonk-nano-preview` and
  `/prod/engine-cache-vllm-nemochonk-nano-uncensored`.
- `ipc: host`, `restart: unless-stopped`, `stop_grace_period: 120s`,
  NUMA-local cpuset `12-23,36-47`, and only GPU 6 or GPU 7. No Docker socket.

The official Nano recipe uses `--load-format mistral` (Flash TP4 uses
`runai_streamer` with distributed loading). Both variants auto-select
`mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts`, take the Hopper Humming
W4A16 routed-expert path on SM120, and default to `fp8_ds_mla` KV cache.

## Start, inspect, and operate

Precreate the cache directories, then start one variant at a time so model
loading does not compete for host RAM/page cache unnecessarily:

```bash
ssh node06 'install -d -m 0755 \
  /prod/engine-cache-vllm-nemochonk-nano-preview \
  /prod/engine-cache-vllm-nemochonk-nano-uncensored'
cd /home/luke/inference/nemochonk_nano_95b
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -f docker-compose.yaml up -d --no-deps nemochonk-nano-95b-preview
# wait for readiness, then:
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -f docker-compose.yaml up -d --no-deps nemochonk-nano-95b-uncensored
curl -fsS http://127.0.0.1:8072/v1/models
curl -fsS http://127.0.0.1:8073/v1/models
```

`glm53sm120-b` remains the serving GLM pair; do not stop it during Nano
startup. Recreating one Nano service uses the same file and `--no-deps`; the
other service and the LB are untouched. The common deployment lock
`/run/lock/ramjet-node06-deployment.lock` is mandatory for mutate/verify
intervals.

## Validate

```bash
python3 deploy/nemochonk_nano_95b/validate-compose.py
```

The validator fails closed on both image IDs, model repository/revision and
read-only checkpoint mounts, GPU/port/cpuset assignments, distinct writable
caches, MTP/parser/TP1/1M flags, and the Docker-socket ban.

## Rollback

Stop the two Nano containers (or just one variant for a single-variant
rollback), then start the previously stopped stacks and recreate the prior LB
topology as described in `deploy/nemochonk_flash_422b/README.md`. Containers
stopped on purpose remain stopped across reboots with `restart:
unless-stopped`.
