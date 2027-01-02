# DeepSeek-V4.1-Flash-1214 on node06 (4× RTX PRO 6000 Blackwell, NVMe Engram)

Independent Compose project (`dsv41_flash_node06`) running
`deepseek-ai/DeepSeek-V4.1-Flash-1214` on GPUs 0–3 (NUMA node 0) using the
custom Rust/CUDA SM120 runtime from
`helixml/deepseek-v4.1-flash-1214-rust-blackwell` (PR #1, commit `5a6453f5`).

## Architecture

- **4-GPU SM120 P2P mesh** (`ep_size=4`, `DP=4` attention + `EP=4` MoE, CUDA
  Green Contexts `172` compute SMs + `16` comm SMs, native `DSpark-5` 3-layer
  MTP drafter).
- **17,591,808 GDDR7 KV token capacity** + `128 GiB` persistent L3 NVMe
  `kvpark` prefix cache (`/prod/ablation/kvpark-ds`, `SAGE_KVPARK_ODIRECT=0`).
- **NVMe-backed + 32 GiB unified host-RAM Engram tier**:
  - `189.13 GiB` host Engram tables packed into a 4 KiB-interleaved NVMe pack
    (`/prod/engram-nvme/engram_v1.pack`, ZFS `recordsize=4K`,
    `primarycache=metadata`).
  - Bounded `32 GiB` unified cross-layer `MADV_NOHUGEPAGE` RAM cache (`122.7M`
    rows), 64-thread coalesced `pread`, deadlock-free 3-phase singleflight,
    speculative prefill/DSpark prefetch, last-512-token prompt-tail protection,
    and streaming `engram_hot.warm` hot-set snapshots (`~1.8s` boot restore).

## Measured 4-GPU Throughput on node06 (256 output tokens, 0 errors)

| Configuration | C=1 Cold (req #1) | C=1 Warm | C=16 Warm | C=64 Warm |
|---|---:|---:|---:|---:|
| `mmap` baseline | 8.6 tok/s | 13.4 tok/s | 123.9 tok/s | 283.7 tok/s |
| **NVMe v4.1 (`5a6453f5`)** | **107.0 tok/s** (12.4×) | **170.3 tok/s** (12.7×) | **722.5 tok/s** (5.8×) | **1,071.1 tok/s** (3.78×) |

## Operate & Rollback

```bash
# Start / recreate DeepSeek-V4.1-Flash-1214 (GPUs 0-3)
cd /home/luke/inference/dsv41_flash_node06
docker compose -f docker-compose.yaml up -d

# Validate locally
python3 deploy/dsv41_flash_node06/validate-compose.py
```

Rollback to `nemochonk-flash-422b` (stopped on GPUs 0–3): stop
`dsv41-flash-nvme`, `docker start nemochonk-flash-422b`, and restore the prior
`qwen38_glm53_kev` LB Compose render.
