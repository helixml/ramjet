# NemoChonk-Nano-95B-A7B 2× TP1 pool on node06

Independent Compose project for two single-GPU `nemochonk-nano-95b-preview`
replicas on RTX PRO 6000 Blackwell (SM120) GPUs 6 and 7 (NUMA node 1):

| Service | GPU | Port | Served model ID | Checkpoint |
|---|---|---|---|---|
| `nemochonk-nano-95b-preview` | 6 | 8072 | `nemochonk-nano-95b-preview` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `001e8a39c5a0559a4da5683056bcc5547f0a2a18` |
| `nemochonk-nano-95b-preview-b` | 7 | 8073 | `nemochonk-nano-95b-preview` | `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `001e8a39c5a0559a4da5683056bcc5547f0a2a18` |

The other node06 GPUs are: `nemochonk-flash-422b` TP4 on GPUs 0-3
(`deploy/nemochonk_flash_422b`) and one `glm53sm120-b` TP2 pair on GPUs 4-5.
`glm53sm120-c`, `qwen4-sg-e0`/`e1`, `cyber-frost-35b-a`/`b`, and
`nemochonk-nano-95b-uncensored` are stopped (not removed) for rollback.

## Checkpoint

Both replicas mount the same 4-shard, ~58.9 GiB MXFP4-routed-expert checkpoint
read-only under `/prod/models`:

- `/prod/models/mistralai/NemoChonk-Nano-95B-A7B-Preview-001e8a39`

## Runtime and serving contract (2026-12-30 SM120 optimization)

Both services run the locally built SM120-tuned vLLM image
(`ramjet/nemochonk-vllm:sm120-07d5c5cc`), pinned by immutable local image ID:

`sha256:92768bf60113b97f73eafba1ae995be7bf6a43e6e7d8a25f5d822051571ff109`

Build recipe lives in `deploy/nemochonk_nano_95b/Dockerfile.sm120`. It layers
the pure-Python/Triton SM120 optimization stack from
`shisa-ai/Mistral5-NemoChonk-Preview@07d5c5cc1216c6513425024a1da11646819e3a2d`
plus `humming-kernels==0.1.21.post1` (`--no-deps`, keeping `nvidia-cublas==13.8.2.12`
and `nvidia-nccl-cu13==2.32.3` intact) on top of the previous local image
(`sha256:3f48d3d2...`, precompiled wheel `5443de9e975463966b139b7d0432f074b3f0cfc2`).

Key optimizations qualified on isolated GPU 7 on 2026-12-30 (`EXPERIMENTS.md`):

- **Humming MXFP8/NVFP4/MXFP4 linears** (`--linear-backend=humming`) and **SM120 Humming W4A8 MXFP4 MoE** (`HummingIndexedExperts [w=float4e2m1, a=float8e4m3]`).
- **Fused Triton GDP Householder decode** (32/40 layers) and **fused SM120 paged MQA+top-k prefill indexer** (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536`).
- **Online NVFP4/MXFP4 targets** (`--quantization-config` targeting `lm_head`, dense MLP `w1/w2`, `shared_experts.w2` in `nvfp4_weight_only`, and GDN `wqkv_gate` in `mxfp4`; omit `--quantization-config` for 100% original checkpoint precision at ~215 tok/s c1).
- **MTP speculative decoding**: `num_speculative_tokens=3` with NVFP4 draft `lm_head`, `mistral5-mtp-draft-vocab-alpha128k.txt` (131K draft vocab), and dynamic depth `[[1,4,3],[5,64,2]]`.
- **Compact CUDA graph capture grids** (`decode=[1,2,4,8,16,32,64]`, `prefill=[1,2,4,8,16,32,64,128,256,512]`) + `--max-num-batched-tokens=8192`, `--max-num-seqs=64`, `--max-model-len=1048576` (**5,186,681 KV tokens**, 4.95× 1M concurrency, 56.6 GiB model VRAM).
- **Mistral plain-text grammar crash fix** (PR `#37`, eliminating the HTTP 500 `grammar rejected tokens` error) and sparse-MQA draft metadata/warmup fixes (PR `#38`/`#39`).
- Dedicated writable caches:
  `/prod/engine-cache-vllm-nemochonk-nano-preview-v2` and
  `/prod/engine-cache-vllm-nemochonk-nano-preview-b-v2` (previous v1 caches remain untouched for rollback).

Measured single-GPU speedup vs prior `sha256:3f48d3d2...` baseline (`EXPERIMENTS.md`):
- **c1 decode**: `103.2 → 290.2 tok/s` (**2.81×**, step `19.97 → 7.62 ms`, TTFT `355 → 60 ms`)
- **c4 / c8 / c16 aggregate**: `250 → 682` (**2.73×**) / `383 → 1,087` (**2.84×**) / `526 → 1,675 tok/s` (**3.18×**)
- **c32 shared-prefix**: **3,324 tok/s** aggregate (`127 tok/s` per stream, `297 ms` TTFT p50, `0` preemptions)
- **Cold prefill**: `4.6k → 14.9k tok/s` (~3K), `10.0k → 18.9k tok/s` (~29.5K), `9.5k → 18.5k tok/s` (~114K), exact 247K needle recall in `14.0s` (`17.6k tok/s`).

## Start, inspect, and operate

Precreate the v2 cache directories, then roll one replica at a time while its peer serves:

```bash
ssh node06 'install -d -m 0755 \
  /prod/engine-cache-vllm-nemochonk-nano-preview-v2 \
  /prod/engine-cache-vllm-nemochonk-nano-preview-b-v2'
cd /home/luke/inference/nemochonk_nano_95b
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -f docker-compose.yaml up -d --no-deps nemochonk-nano-95b-preview
# wait for readiness, then:
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -f docker-compose.yaml up -d --no-deps nemochonk-nano-95b-preview-b
curl -fsS http://127.0.0.1:8072/v1/models
curl -fsS http://127.0.0.1:8073/v1/models
```

## Validate

```bash
python3 deploy/nemochonk_nano_95b/validate-compose.py
```

## Rollback

Restore `docker-compose.yaml.bak-pre-2x-preview-20261230` (or pin `sha256:3f48d3d2...` with the preserved `/prod/engine-cache-vllm-nemochonk-nano-preview{,-b}` caches) and recreate one replica at a time under `/run/lock/ramjet-node06-deployment.lock`.
