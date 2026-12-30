# NemoChonk-Flash-422B-A24B-Derisked TP4 on node06

Independent Compose project for the 4-GPU
`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` replica on RTX PRO
6000 Blackwell (SM120) GPUs 0-3 (NUMA node 0), serving on `127.0.0.1:8071` as
`nemochonk-flash-422b-derisked`. The previous
`mistralai/NemoChonk-Flash-422B-A24B-Preview` checkpoint and its HW-FLASH-01
results are retained for comparison and rollback.

See [docs/nemochonk_sm120_recipe.md](../../docs/nemochonk_sm120_recipe.md) for
the end-to-end SM120 build, tuning, and Ramjet recipe covering both Nano-95B
and Flash-422B.

## node06 topology (2026-12-30)

| Project | Service | GPUs | Port | Served model ID |
|---|---|---|---|---|
| `glm53_flash_sm120` | `glm53sm120-b` | 4-5 | 8062 | `glm-5.3-flash` (alias `glm-5.3-flash-uncensored`) |
| `nemochonk_flash_422b` | `nemochonk-flash-422b` | 0-3 | 8071 | `nemochonk-flash-422b-derisked` |
| `nemochonk_nano_95b` | `nemochonk-nano-95b-preview` | 6 | 8072 | `nemochonk-nano-95b-preview` |
| `nemochonk_nano_95b` | `nemochonk-nano-95b-preview-b` | 7 | 8073 | `nemochonk-nano-95b-preview` |

`glm53sm120-c`, `qwen4-sg-e0`/`e1`, `cyber-frost-35b-a`/`b`, and
`nemochonk-nano-95b-uncensored` are stopped (not removed) as rollback paths.
The Ramjet LB project `qwen38_glm53_kev` owns the active upstream list.

## Checkpoint and runtime

- Model: `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`, revision
  `8ab2dd9468352d043f3291d3dead4c53643c9bbc`, mounted read-only at
  `/prod/models/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked-8ab2dd94:ro`.
  The served checkpoint is 258,306,140,800 bytes across 13 consolidated shards,
  `params.json`, `tekken.json`, and the index.
- Engine: locally built `ramjet/nemochonk-vllm:sm120-07d5c5cc`, pinned by local
  image ID
  `sha256:92768bf60113b97f73eafba1ae995be7bf6a43e6e7d8a25f5d822051571ff109`
  with `pull_policy: never` (shared with `deploy/nemochonk_nano_95b`).
- Runtime source: `shisa-ai/Mistral5-NemoChonk-Preview` commit
  `07d5c5cc1216c6513425024a1da11646819e3a2d` (pure Python/Triton overlay) +
  `humming-kernels==0.1.21.post1` (`--no-deps`), layered onto
  `ramjet/nemochonk-vllm:sm120-961a335-pr22-fi` (`Dockerfile.sm120` in this
  directory builds the base; `deploy/nemochonk_nano_95b/Dockerfile.sm120`
  applies the SM120 v2 overlay while preserving `nvidia-cublas==13.8.2.12`,
  `nvidia-nccl-cu13==2.32.3`, and the precompiled wheel at commit `5443de9e`).
- Measured 2026-12-30 on node06 GPUs 0–3 (`EXPERIMENTS.md`):
  - **Decode**: `206.0 tok/s` c1 (`11.92 ms/step`, **1.51×**, TTFT `67.3 ms`),
    `534.6` / `866.2` / `1,216.5 tok/s` at c4 / c8 / c16 (**1.92–2.51×**, c16
    TTFT `3,896 → 237 ms` = **16.4×**), `1,579.2 tok/s` shared-prefix c32.
  - **Prefill & recall**: `7.6k` / `8.7k` / `8.6k tok/s` cold prefill (~3K /
    30K / 123K, **2.08–2.59×**); **3/3** 255K multi-depth needle recall in
    `30.5 s` (`8,352 tok/s`), warm turn-2 TTFT `318.7 ms` (**99.82%** cached).
  - **VRAM & KV**: `59.96 GiB/GPU` model weights, `2.30 GiB` CUDA graphs,
    `3,109,727` GPU KV tokens (`2.97×` concurrency at 1M context).

## Serving contract & TP4 SM120 specifics

- **Direct PCIe Gen5 P2P (`NCCL_P2P_LEVEL=SYS`, `NCCL_CUMEM_ENABLE=1`)**:
  GPUs 0–3 meet at the PCIe host bridge (`nvidia-smi topo`: `NODE`), above
  NCCL's default P2P level. Without these two variables NCCL stages all ~104
  TP4 all-reduces per pass through host `/dev/shm`. Enabling direct P2P
  nearly doubled cold prefill (`4,608 → 8,605 tok/s`) and lifted c8/c16
  aggregate decode by +22–31% with bit-identical output.
- **Loader (`--load-format=mistral`)**: lazy mmap shard walk keeps both GPU
  and host RAM flat. Do **not** use `runai_streamer` (`distributed=true`
  buffers out-of-order MoE tensors on GPU and OOMs 96 GB cards at 72% load;
  `distributed=false` allocates ~18 GiB/rank of CPU streamer buffers and OOMs
  a 125 GiB host) or `--safetensors-load-strategy=eager` (`4 × 38 GB` host RAM).
- **Online quantization (`--quantization-config`)**: quantizes `lm_head`,
  dense `.mlp.w[12]`, and `shared_experts.w2` to `nvfp4_weight_only` and GDN
  `self_attn.wqkv_gate` to `mxfp4`. Cuts model VRAM from `63.70` to
  `59.96 GiB/GPU` (−15 GiB total, expanding KV to `3.11M` tokens). Omit
  `--quantization-config` for 100% original BF16 dense precision (~154 tok/s
  c1, ~995 tok/s c16).
- **MTP speculative decoding (`--speculative-config`)**:
  `{"method":"mtp","num_speculative_tokens":3,"num_speculative_tokens_per_batch_size":[[1,4,3],[5,64,2]]}`.
  Omit `draft_vocab_file` (TP1-only) and `draft_lm_head_quantization` (has a
  TP>1 padding bug in `_draft_lm_head_copy`); the drafter directly shares the
  NVFP4-quantized TP4 `target_lm_head` with zero extra VRAM.
- **Context & graphs**: `--max-model-len=1048576`,
  `--max-num-batched-tokens=8192`, `--max-num-seqs=64`, compact CUDA graph
  grids (`decode=[1..64]`, `prefill=[1..512]`),
  `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536`,
  `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`, `--gpu-memory-utilization` unset so
  vLLM's extensible KV cache claims remaining memory automatically.
- **Cache**: `/prod/engine-cache-vllm-nemochonk-flash-422b-derisked-v2` (the
  prior v1 cache remains separate for rollback).

## Validate

```bash
python3 deploy/nemochonk_flash_422b/validate-compose.py
```

## Rollback

Restore `/home/luke/inference/nemochonk_flash_422b/docker-compose.yaml.bak-pre-sm120v2-20261230`
(image `sha256:3f48d3d2...`, preserved v1 cache) and the prior
`deploy/qwen38_glm53_kev/docker-compose.yaml` under
`/run/lock/ramjet-node06-deployment.lock`.
