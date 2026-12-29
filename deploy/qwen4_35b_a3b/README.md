# Qwen4-35B-A3B on node06 (2× TP1 SGLang NVFP4 + DFlash2)

> **Current state (2026-12-29):** `qwen4-sg-e0` and `qwen4-sg-e1` are
> **stopped, not removed**, as the NemoChonk rollout uses GPUs 0-7 on node06.
> Ramjet no longer lists Qwen4 upstreams. The project below is retained for
> rollback; start replicas from this Compose file only during a rollback.

Canonical single-file engine stack: [`docker-compose.yaml`](./docker-compose.yaml).
`qwen4-sg-e2`/`e3` were stopped on 2026-12-04 so GPUs 2-3 could host two
Zero-Cool-Mini TP1 replicas (`deploy/zero_cool_mini`), later replaced the same
day by two Cyber-Frost-35B TP1 replicas (`deploy/cyber_frost_35b`); re-adding
`e2`/`e3` from git history restores the 4× TP1 topology below.

## Qualified Configuration (2026-12-04, 4× TP1 topology as qualified)

- **Runtime image:** `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` (`lmsysorg/sglang:qwen4`)
- **Target checkpoint:** `RadixArk/Qwen4-35B-A3B-NVFP4` at immutable revision `7d83fac3c8f038eebf69d6373e332853fb5001a7` (`/prod/models/RadixArk/Qwen4-35B-A3B-NVFP4-7d83fac3c8f0`)
- **Draft checkpoint:** `RadixArk/Qwen4-35B-A3B-Dflash2` at immutable revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (`/prod/models/RadixArk/Qwen4-35B-A3B-Dflash2-cb9d9b218715`)
- **Per-replica footprint (TP=1, RTX PRO 6000 Blackwell 96 GB):**
  - VRAM: `93.8–94.3 GiB / 97.9 GiB` (`3.5–4.1 GiB` free headroom at `--mem-fraction-static=0.85`)
  - KV pool: `772,480` BF16 tokens/GPU (`3.09M` aggregate across 4× TP1)
  - Mamba state cache: `204` slots (`max_running_requests=40`) with `--mamba-ssm-dtype=bfloat16` and `--hybrid-cache-checkpoints-level=2`
  - Anonymous host RAM: `~7.1 GiB`/replica (`~28.4 GiB` across 4× TP1) with GPU-resident PLE (`--no-ple-offload-embedding`)
- **Measured single-GPU throughput (Cell B, engine-reconciled):**
  - Decode (`codebench.py`, 512 tok, `temp=0`): `265 tok/s` (`c=1`), `933 agg` (`299/stream` at `c=4`), `1,282 agg` (`c=8`), `2,244 agg` (`c=16`), `2,878 agg` (`92.9/stream` at `c=32`)
  - Prefill (`reasoning_effort=off`): `63.3K` cold in `2.69s` (`23,528 tok/s`), warm cache hit in `0.108s` (`99.92%` cached)
- **Measured 2× TP1 scaling behind Ramjet:**
  - `4,520 agg tok/s` at `c=32` (`148.7/stream`, 2.01× linear scaling vs 1× TP1 `c=16`), `5,193 agg tok/s` at `c=64` (`85.8/stream`)
  - Under a `972K`-token working set (32 apps × 30.4K tokens, exceeding one GPU's 772K KV pool), Ramjet `RJ_AFFINITY=prefix` lifts reuse-wave cache hit rate from `63.45%` → `99.85%`, cuts TTFT p50 `9.4×` (`1,310 ms` → `139 ms`), and boosts total throughput `1.87×` (`78.5K` → `147.1K tok/s`).

## Important Caveats

1. **Always keep `--speculative-draft-kv-cache-dtype=bf16` with DFlash2 on Blackwell:** Without it, `sglang serve` auto-selects `fp4_e4m3_block16` KV cache on SM120 and OOMs (`4.35 GiB` nibble dequant) during DFlash2 draft CUDA graph capture.
2. **Use a Ramjet build that includes `src/model/qwen4.rs` and the `reasoning_effort="off"` shim/prepare fix:** Older Ramjet releases silently stripped `reasoning_effort="off"`, falling back to Qwen4's default `"high"` thinking mode.
3. **Keep `RJ_TOKENIZER_MODE=off` and `RJ_AFFINITY=prefix`:** Qwen4's `Qwen4Tokenizer` encodes protocol delimiters with `allow_special=True` and user/tool text with `allow_special=False`; byte-level prefix routing preserves `99.8%+` cache locality with zero tokenizer divergence.
4. **Seed FlashInfer autotune cache across replicas:** Copy the first replica's `/prod/engine-cache-sglang-qwen4-e0` directory to `e1` (and `e2`/`e3` when restored) before first launch to reduce startup time from ~11 min to ~4 min.

## Historical Ramjet Load-Balancer Integration (pre-2026-12-29 rollback reference)

The excerpt below is the retired 6-upstream topology, kept only as a rollback reference; the active LB is documented in [`../qwen38_glm53_kev/README.md`](../qwen38_glm53_kev/README.md).

```yaml
RJ_UPSTREAM: http://glm53sm120-b:8000,http://glm53sm120-c:8000,http://qwen4-sg-e0:8000,http://qwen4-sg-e1:8000,http://cyber-frost-35b-a:8000,http://cyber-frost-35b-b:8000
RJ_UPSTREAM_MODELS: glm-5.3-flash,glm-5.3-flash,qwen4-35b-a3b,qwen4-35b-a3b,cyber-frost-35b,cyber-frost-35b
RJ_UPSTREAM_APIS: openai,openai,openai,openai,openai,openai
RJ_AFFINITY: prefix
RJ_ROUTE_ALPHA: "4"
RJ_ROUTE_AFFINITY_BASIS: relative
RJ_ROUTE_PHASE_AWARE_LOAD: "true"
RJ_ROUTE_LONG_SESSION_TOKENS: "100000"
RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS: "500000,500000,772480,772480,779328,779328"
RJ_TOKENIZER_MODE: "off"
RJ_EXACT_ROUTE_MODE: "off"
RJ_KV_EVENT_MODE: "off"
RJ_MACHINEVIEW_UPSTREAM_GPUS: "4,5;6,7;0;1;2;3"
```

## Rollout Under Deployment Lock

```bash
flock /run/lock/ramjet-node06-deployment.lock \
  docker compose -f deploy/qwen4_35b_a3b/docker-compose.yaml up -d
```
