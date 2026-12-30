# NemoChonk SM120 Serving Recipe (RTX PRO 6000 Blackwell)

Reproducible build, vLLM launch flags, hardware gotchas, and Ramjet router
configuration for serving **Mistral 5 NemoChonk-Nano-95B-A7B** (`TP=1`) and
**NemoChonk-Flash-422B-A24B** (`TP=4`) on NVIDIA RTX PRO 6000 Blackwell
(`SM120`, 96 GB GDDR7, PCIe Gen5) at full **1M (`1,048,576`) context**.

All measurements below were collected on `node06` (8× RTX PRO 6000 Blackwell,
350 W/GPU cap, 125 GiB host RAM, dual-socket NUMA) using
`bench/nemochonk_bench.py` under `bench/node06_gpu_guard.py` with fresh
cryptographic salts and native `/metrics` token reconciliation. Full raw
experiment records live in [`EXPERIMENTS.md`](../EXPERIMENTS.md).

## 1. Build the SM120 v2 runtime image

Both Nano-95B and Flash-422B share one immutable image built in two layers:

1. **Base SM120 wheel image** (`deploy/nemochonk_flash_422b/Dockerfile.sm120`):
   installs Mistral's precompiled vLLM wheel (`5443de9e`) on top of
   `vllm/vllm-openai:nightly` (CUDA 13.2, PyTorch 2.14), restores
   `nvidia-cublas==13.8.2.12` and `nvidia-nccl-cu13==2.32.3`, and fetches
   matched `flashinfer` SM120 cubins/JIT cache.
2. **SM120 v2 Python/Triton overlay** (`deploy/nemochonk_nano_95b/Dockerfile.sm120`):
   overlays `shisa-ai/Mistral5-NemoChonk-Preview@07d5c5cc1216c6513425024a1da11646819e3a2d`
   (pure Python/Triton, zero C++/CUDA rebuilds) and installs
   `humming-kernels==0.1.21.post1` with **`--no-deps`** so CUDA 13 cuBLAS and
   NCCL are not downgraded.

```bash
# Stage A: base precompiled SM120 image (~4 min)
docker build -f deploy/nemochonk_flash_422b/Dockerfile.sm120 \
  -t ramjet/nemochonk-vllm:sm120-961a335-pr22-fi \
  deploy/nemochonk_flash_422b

# Stage B: SM120 v2 Humming / Triton-GDP / fused-indexer overlay (~15 s)
docker build -f deploy/nemochonk_nano_95b/Dockerfile.sm120 \
  -t ramjet/nemochonk-vllm:sm120-07d5c5cc \
  deploy/nemochonk_nano_95b
```

What Stage B unlocks on SM120:
- Humming MXFP8/NVFP4/MXFP4 linear kernels and SM120 Humming **W4A8** routed MoE (`--linear-backend=humming`).
- Fused Triton GDP Householder decode (`BV=8` / `BV=32` auto-tiling for SM120).
- Fused SM120 paged MQA + top-k sparse-indexer prefill kernel (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536`).
- SM120 CuTe-DSL BF16 MoE gate, GDN decay/beta, and skinny-GEMM plans.
- MTP residual-ordering fix, NVFP4 draft `lm_head`, 131K draft vocab (`TP=1`), and dynamic MTP depth.
- Mistral plain-text grammar crash fix (PR #37, eliminating HTTP 500 `grammar rejected tokens` errors).

## 2. NemoChonk-Nano-95B-A7B (`TP=1`, 1× RTX PRO 6000)

Canonical Compose stack (2× TP1 replicas on GPUs 6–7):
[`deploy/nemochonk_nano_95b/docker-compose.yaml`](../deploy/nemochonk_nano_95b/docker-compose.yaml)

```bash
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536 \
vllm serve /models/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name=nemochonk-nano-95b-preview \
  --tensor-parallel-size=1 \
  --tokenizer-mode=mistral --config-format=mistral --load-format=mistral \
  --linear-backend=humming \
  --quantization-config '{"targets":{"re:.*lm_head$":"nvfp4_weight_only","re:.*self_attn\\.wqkv_gate$":"mxfp4","re:.*\\.mlp\\.w[12]$":"nvfp4_weight_only","re:.*shared_experts\\.w2$":"nvfp4_weight_only"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_lm_head_quantization":"nvfp4","draft_vocab_file":"/opt/mistral5-vllm/mistral5-mtp-draft-vocab-alpha128k.txt","num_speculative_tokens_per_batch_size":[[1,4,3],[5,64,2]]}' \
  --compilation-config '{"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64],"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256,512]}' \
  --reasoning-parser=mistral --tool-call-parser=mistral --enable-auto-tool-choice \
  --max-model-len=1048576 --max-num-batched-tokens=8192 --max-num-seqs=64 \
  --enable-prefix-caching --enable-chunked-prefill --enable-prompt-tokens-details
```

> **100% original precision option:** omit `--quantization-config` to keep all
> checkpoint weights untouched. On Nano-95B that still delivers **215 tok/s** c1
> and **1,430 tok/s** c16 (**2.08–2.72×** over stock SM120) with `4.93M` KV tokens.
> Adding the four online NVFP4/MXFP4 targets raises c1 to **290 tok/s** while
> dropping model VRAM by `3.15 GiB` (`59.74 → 56.59 GiB`, expanding KV to `5.19M`
> tokens) and holding 10/10 objective parity (GSM8K `1263/1319` vs `1266/1319`).

### Nano-95B measured progression (single RTX PRO 6000, 1M context)

| Metric | Stock SM120 (`3f48d3d2`) | SM120 v2 Lossless (`5888/32`) | SM120 v2 + NVFP4/MXFP4 (`8192/64`) | Total Gain |
|---|---:|---:|---:|---:|
| Model VRAM / 1M KV pool | 59.74 GiB / 5.23M | 60.36 GiB / 4.93M | **56.59 GiB / 5.19M (4.95× 1M)** | −3.15 GiB |
| **c1 decode** (512 out) | 103.2 tok/s (`20.0 ms`) | 214.7 (`10.2 ms`) | **290.2 tok/s (`7.62 ms/step`)** | **2.81×** |
| **c1 TTFT p50** | 354.6 ms | 61.0 ms | **60.1 ms** | **5.9× faster** |
| **c4 / c8 / c16 agg** (256 out) | 250 / 383 / 526 tok/s | 538 / 915 / 1,430 | **682 / 1,087 / 1,675 tok/s** | **2.73–3.18×** |
| **c16 TTFT p50** | 3,711 ms | 357.5 ms | **258.4 ms** | **14.4× faster** |
| **Shared-prefix c32** (1 GPU) | — | — | **3,324 tok/s (`127/u`, 95.6% hit)** | 0 preemptions |
| **Cold prefill** (~3K / 30K / 120K) | 4.6k / 10.0k / 9.5k | 13.1k / 16.6k / 16.3k | **14.9k / 18.9k / 18.5k tok/s** | **1.90–3.20×** |
| **247K needle recall** | — | — | **Exact (14.0 s, 17.6k tok/s)** | 10/10 quality |

## 3. NemoChonk-Flash-422B-A24B (`TP=4`, 4× RTX PRO 6000)

Canonical Compose stack (GPUs 0–3, NUMA node 0):
[`deploy/nemochonk_flash_422b/docker-compose.yaml`](../deploy/nemochonk_flash_422b/docker-compose.yaml)

```bash
VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0 \
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536 \
NCCL_P2P_LEVEL=SYS \
NCCL_CUMEM_ENABLE=1 \
vllm serve /models/NemoChonk-Flash-422B-A24B-Derisked \
  --served-model-name=nemochonk-flash-422b-derisked \
  --tensor-parallel-size=4 \
  --tokenizer-mode=mistral --config-format=mistral --load-format=mistral \
  --linear-backend=humming \
  --quantization-config '{"targets":{"re:.*lm_head$":"nvfp4_weight_only","re:.*self_attn\\.wqkv_gate$":"mxfp4","re:.*\\.mlp\\.w[12]$":"nvfp4_weight_only","re:.*shared_experts\\.w2$":"nvfp4_weight_only"}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"num_speculative_tokens_per_batch_size":[[1,4,3],[5,64,2]]}' \
  --compilation-config '{"decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64],"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256,512]}' \
  --reasoning-parser=mistral --tool-call-parser=mistral --enable-auto-tool-choice \
  --max-model-len=1048576 --max-num-batched-tokens=8192 --max-num-seqs=64 \
  --enable-prefix-caching --enable-chunked-prefill --enable-prompt-tokens-details
```

### Four TP4-specific gotchas on PCIe SM120 servers

1. **`NCCL_P2P_LEVEL=SYS` + `NCCL_CUMEM_ENABLE=1` (biggest TP4 win):** on
   PCIe Gen5 servers without NVLink/PCIe switches (`nvidia-smi topo -m` shows
   `NODE`), NCCL's default P2P threshold falls back to host `/dev/shm` across
   all ~104 TP4 all-reduces per pass. Forcing direct PCIe Gen5 P2P nearly
   **doubled** cold prefill (`4,608 → 8,605 tok/s`) and lifted c8/c16 decode
   by +22–31% with bit-identical outputs.
2. **Use `--load-format=mistral` (lazy mmap), not `runai_streamer` or `eager`:**
   SM120 Humming W4A8 MoE uses layerwise packing. `runai_streamer` with
   `distributed: true` streams out-of-order GPU tensors across all 13 shards
   and OOMs 96 GB cards at 72% load; `distributed: false` buffers ~18 GiB/rank
   in host RAM (OOMing a 125 GiB host); `--safetensors-load-strategy=eager`
   reads full 19 GB shards per rank (`4 × 38 GB`). Lazy `--load-format=mistral`
   uses flat GPU and host memory.
3. **Omit `draft_vocab_file` and `draft_lm_head_quantization` on `TP > 1`:**
   `draft_vocab_file` requires `lm_head.tp_size == 1`, and
   `draft_lm_head_quantization="nvfp4"` has an upstream padding bug on `TP > 1`
   (`online/lm_head.py:429` pads a 65,536-row TP4 shard to 262,144 rows).
   Omitting both lets MTP directly share the NVFP4-quantized target `lm_head`
   with zero extra VRAM.
4. **Keep `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`:** even though vLLM prints
   an "unknown env var" warning (it is not registered in `envs.py`),
   `all_reduce_wide_residual.py` actively reads it to disable the MNNVL-only
   fused path on PCIe SM120.

### Flash-422B measured progression (4× RTX PRO 6000 TP4, 1M context)

| Metric | Stage 0: Stock (`3f48d3d2`) | Stage 1: Lossless SM120 v2 | Stage 2: + Online NVFP4/MXFP4 | Stage 3: + `NCCL_P2P_LEVEL=SYS` | Total Gain |
|---|---:|---:|---:|---:|---:|
| Model VRAM / 1M KV pool | 63.70 GiB / 2.87M | 63.70 GiB / 2.71M | 59.96 GiB / 3.13M | **59.96 GiB / 3.11M (2.97× 1M)** | −3.74 GiB/GPU |
| **c1 decode** (512 out) | 136.8 tok/s (`20.5 ms`) | 153.9 (`16.7 ms`) | 198.1 (`13.0 ms`) | **206.0 tok/s (`11.92 ms/step`)** | **1.51×** |
| **c1 TTFT p50** | 357.1 ms | 75.1 ms | 73.5 ms | **67.3 ms** | **5.3× faster** |
| **c4 / c8 / c16 agg** (256 out) | 279 / 377 / 484 | 424 / 675 / 995 | 485 / 663 / 1,000 | **535 / 866 / 1,216 tok/s** | **1.92–2.51×** |
| **c16 TTFT p50** | 3,896 ms | 396.9 ms | 382.2 ms | **237.1 ms** | **16.4× faster** |
| **Shared-prefix c32** | — | — | — | **1,579 tok/s (`66/u`, 77.6% hit)** | 0 preemptions |
| **Cold prefill** (~3K / 30K / 123K) | 2.9k / 4.2k / 4.1k | 4.0k / 4.5k / 4.4k | 4.4k / 4.6k / 4.6k | **7.6k / 8.7k / 8.6k tok/s** | **2.07–2.59×** |
| **255K 3-depth needle recall** | — | — | — | **3/3 exact (`30.5 s` cold, `319 ms` warm)** | 99.82% cached |

## 4. Roofline check (why these numbers sit near the hardware floor)

Each RTX PRO 6000 Blackwell has `1,792 GB/s` spec GDDR7 bandwidth (~`1,600 GB/s`
practical). Reading exact tensor sizes from the safetensors headers:

- **Nano-95B (`TP=1`)**: Stage 3B reads `~3.35 GB` dense + `3.64 GB` routed
  experts (4-token MTP union `1 - (1 - 10/512)^4 = 7.59%` of `47.92 GB`) +
  `~1.15 GB` draft (`K=3`, NVFP4 131K head) ≈ `8.14 GB/step`. At `1,600 GB/s`
  that yields a `5.09 ms/step` pure bandwidth floor; achieved `7.62 ms/step`
  (`290 tok/s`, **82% memory-controller util**) reaches **~67%** of the ideal
  single-GPU memory roofline.
- **Flash-422B (`TP=4`)**: Stage 3 reads `~4.05 GB/GPU` dense (down from
  `7.38 GB/GPU` BF16!) + `4.22 GB/GPU` routed experts (union of `55.6 GB/GPU`)
  + `~0.95 GB/GPU` draft ≈ `9.22 GB/GPU/step`. That gives a `5.76 ms/step`
  bandwidth floor plus `~3.2 ms/step` for ~110 PCIe Gen5 P2P all-reduces
  (`~29 µs` each) ≈ `9.0 ms/step` practical TP4 floor; achieved `11.92 ms/step`
  (`206 tok/s`) reaches **~75%** of the practical PCIe TP4 floor.

## 5. Ramjet router wiring (heterogeneous 8-GPU node)

When running 2× TP1 Nano-95B + 1× TP4 Flash-422B (+ 1× TP2 GLM-5.3-Flash)
behind Ramjet (`deploy/qwen38_glm53_kev/docker-compose.yaml`):

```yaml
RJ_UPSTREAM: http://glm53sm120-b:8000,http://nemochonk-flash-422b:8000,http://nemochonk-nano-95b-preview:8000,http://nemochonk-nano-95b-preview-b:8000
RJ_UPSTREAM_MODELS: glm-5.3-flash,nemochonk-flash-422b-derisked,nemochonk-nano-95b-preview,nemochonk-nano-95b-preview
RJ_AFFINITY: prefix
RJ_ROUTE_POLICY: sticky_until_saturated
RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS: "12000,8600,18500,18500"
RJ_ROUTE_KV_CAPACITY_TOKENS: "500000,3109727,5186681,5186681"
RJ_ROUTE_LONG_SESSION_TOKENS: "48000"
RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS: "500000,3109727,5186681,5186681"
RJ_TOKENIZER_MODE: "off"
RJ_MACHINEVIEW_UPSTREAM_GPUS: "4,5;0,1,2,3;6;7"
```

Every NemoChonk engine passes `--enable-prompt-tokens-details` so Ramjet's
dashboard and OpenAI clients observe live L1 prefix-cache hits.
