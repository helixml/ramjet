# node06 experiment journal

## 2026-12-14 — Inference routing upgrades: sticky-until-saturated, tenant isolation, adaptive cost, compaction switch, shadow eval, L3 horizon & endurance UI

**Goal.** Implement and validate on live `node06` GPUs six routing, isolation,
and observability upgrades inspired by Eric Zhang's *Inference Routing* survey
(llm-d `sticky_until_saturated`, vLLM/LMCache `cache_salt` tenant isolation,
gradual warmup ramp + P2C, Google DLB/GMSR + OpenRouter adaptive cost, two-tier
L1/L3 fill horizon + NVMe endurance / Little's Law PD-disagg telemetry, and
Devin Fusion compaction-boundary switching + Ramp dark-launch shadow eval),
measured head-to-head against production `v0.11.3` without disturbing live
`ds4-loadbalancer`.

**Identities & thermal guard.**
- Baseline (BEFORE): `ghcr.io/helixml/ramjet:v0.11.3` (`4df4026fd19d`).
- Candidate (AFTER): `ghcr.io/helixml/ramjet:feat-routing-upgrades-f66eb30`
  (`913aa380124d`, 17.6 MB distroless, build `102.1s`, zstd transfer `7.9s`).
- Isolated loopback LB ports `127.0.0.1:18006` / `:18007` fronting all 6 live
  engines (`qwen4-sg-e0/e1`, `cyber-frost-35b-a/b`, `glm53sm120-b/c`); live
  `ds4-loadbalancer` untouched (`6/6` healthy before and after).
- Thermal guard runs:
  - `routing-upgrades-ab-20261214201411` (`run_id=364bbec15a25f143e2ac56e8d0df6d0d`):
    `status=passed`, `duration=33.2s`, `max_air_temperature_c=33.0`,
    `max_gpu_temp=59.0C`, zero production contamination (`+0` on `qwen4`/`cyber-frost`).
  - `routing-upgrades-abba-20261214201611` (`run_id=91ab616677f24a68de96bc88bf457963`):
    `status=passed`, `duration=30.5s`, `max_air_temperature_c=33.0`,
    `max_gpu_temp=60.0C`, only `+1` live 15s health-probe tick per replica on
    production counters (zero unrelated user traffic).

**Result 1 — Strict token-matched hotspot burst ABBA (`qwen4-35b-a3b`, 2× TP1, C=8, 16K shared prefix + 16K unique cold tail per request, 159,480 prompt tokens, 384 completion tokens, fresh salt per cell):**

| Metric | BEFORE (`v0.11.3` linear `α=4, cap=8`) [A1 / A2] | AFTER (`sticky_until_saturated` `τ=16K`) [B1 / B2] | Delta (mean) |
| --- | --- | --- | --- |
| Batch wall time | `3.386 s` / `3.309 s` (mean `3.348 s`) | `2.861 s` / `2.848 s` (mean `2.855 s`) | **−14.7%** |
| TTFT p95 / max | `2996.7 ms` / `2929.6 ms` (mean `2963.2 ms`) | `2505.9 ms` / `2501.2 ms` (mean `2503.6 ms`) | **−15.5%** |
| E2E latency p50 | `3295.8 ms` / `3239.4 ms` (mean `3267.6 ms`) | `2783.1 ms` / `2769.9 ms` (mean `2776.5 ms`) | **−15.0%** |
| E2E latency max | `3371.5 ms` / `3284.5 ms` (mean `3328.0 ms`) | `2839.8 ms` / `2838.2 ms` (mean `2839.0 ms`) | **−14.7%** |
| Effective prompt tok/s | `47,104` / `48,203` (mean `47,654`) | `55,734` / `55,985` (mean `55,859`) | **+17.2%** |
| Effective decode tok/s | `113.4` / `116.1` (mean `114.8`) | `134.2` / `134.8` (mean `134.5`) | **+17.2%** |
| Replica split (`e0:e1`) | `6:2` / `6:2` | `5:3` / `5:3` | Spillover past `τ` |
| Cached prompt % | `31.1%` / `31.1%` | `24.9%` / `24.9%` | −6.2 pts (intentional trade for −15% latency) |

**Result 2 — Offline counterfactual replay on 3,000 real `ds4-loadbalancer` production turns (`bench/route_replay.py --sticky-tau-load-units 4 --sticky-affinity-threshold 0.5`):**
- Steady-state production traffic (`mean_load=0.20`, `93.8%` cached): `sticky_until_saturated` agreed with `linear/relative` on **99.6% (2,989/3,000)** of turns and intervened only on the **11 saturated spike turns** (zero unnecessary session thrashing).

**Result 3 — Live feature verification on `node06`:**
- **Per-principal cache isolation (`RJ_CACHE_ISOLATION=principal`):** Confirmed `ramjet_cache_isolation_requests_total{outcome="isolated"} 14`; Tenant B on an identical 8K-token prefix saw `overlap == 0` (cold `rr` increment vs. 100% `overlap` in `v0.11.3`), while Tenant B's own follow-up hit `12,992 / 13,029` (`99.7%` cached). Also verified `RJ_CACHE_ISOLATION_INJECT_SALT=true` returns HTTP 200 cleanly on node06 SGLang replicas.
- **Compaction-boundary model switch (`RJ_MODEL_COMPACTION_ROUTES=qwen4-35b-a3b=cyber-frost-35b`):** Turn 1 (`overlap == 0`) switched cleanly to `cyber-frost-35b` (`ramjet_model_compaction_routes_total{outcome="switched"} 4`), warming `cyber-frost-35b` to `98.9%` cached (`145.9 ms → 64.6 ms` TTFT).
- **Dark-launch shadow eval (`RJ_SHADOW_EVAL_TARGET_MODEL=cyber-frost-35b`, `sample_rate=0.5`):** Mirrored 2/4 requests asynchronously (`ramjet_shadow_eval_total{outcome="ok"} 2`, `ramjet_shadow_eval_ttft_seconds_count 2`) with zero latency overhead on primary `qwen4-35b-a3b` responses (`66–99 ms` TTFT).
- **Adaptive latency/error model (`RJ_ROUTE_ADAPTIVE_COST_MODE=enforce`):** Measured real probe RTTs across all 6 replicas (`4.3–21.1 ms` in `ramjet_upstream_probe_rtt_seconds`), live marginal latency cost (`0.168 s` in `ramjet_upstream_marginal_cost_seconds`), and `0.0` EWMA error rate.

**Rollback state.** Production `ds4-loadbalancer` was never mutated; it remains on `ghcr.io/helixml/ramjet:rust-3328c0a@sha256:4df4026fd19d4afd1af2daaf9d6156a37953f27dd3404514f93da32658081757` (`6/6` healthy).

## 2026-12-10 — node06 Tailscale IP moved; LB tailnet bindings were silently dead

On 2026-12-08 20:21 UTC node06 re-logged into Tailscale and joined the
`tail2a68ec` tailnet, changing its address from `100.89.187.17` to
`100.71.239.115`. The `qwen38_glm53_kev` LB was recreated on 2026-12-09 with
both tailnet port bindings (`:8006` API, `:8007` metrics/machine view) still
pinned to the old address. Because node06 sets `net.ipv4.ip_nonlocal_bind=1`,
`docker-proxy` bound the non-existent address without error: the container
reported healthy while `http://node06.tail2a68ec.ts.net:8007/ui/` was
unreachable. Loopback bindings and the Caddy ingress were unaffected.

Fix: all unpinned Compose files, validators, and docs now use
`100.71.239.115`. The SHA-256-pinned retired stacks (`qwen38_flash_next`,
`glm53_flash_nvidia`) were left unchanged. On node06 only the two `host_ip`
lines differed between renders; `ds4-loadbalancer` was recreated LB-only under
the deployment lock with the same image
(`rust-3328c0a@sha256:4df4026f…`). Afterward all six upstreams reported
`ramjet_upstream_up 1`, and the UI and `/health` returned 200 over the tailnet.
On-box backup: `docker-compose.yaml.bak-20261210-pre-tailscale-ip`.

Lesson: with `ip_nonlocal_bind=1`, a stale host IP in a port binding fails
silently. After any Tailscale re-login, check `tailscale ip -4` against the
`ss -ltn` listeners.

## 2026-12-07 — GLM-5.3-Flash L2 Host + L3 NVMe HiCache (Compressed DSA + TP-Sharded Mamba)

**Goal.** Reclaim prefix-cache hit rate across concurrent and returning long
agent sessions on the 2× TP2 `glm-5.3-flash` pool (`glm53sm120-b`/`-c`, GPUs
4–7) by enabling SGLang's 3-tier HiCache (GPU L1 → host DRAM L2 → ZFS NVMe L3)
without disturbing `qwen4-35b-a3b` (GPUs 0–1) or `cyber-frost-35b` (GPUs 2–3),
and fix two telemetry/routing gaps observed on live traffic (omitted
`cached_tokens` on SGLang zero-hit misses and the `100k` long-session threshold).

**Host prerequisites applied on `node06`:**
- Stopped stale Dec 4 `hf download` processes and removed unused 35 GB
  `vllm/vllm-openai:qwen4` image (`/` free space restored to `62 GiB`).
- Capped ZFS ARC from `16 GiB` to `6 GiB` (`6442450944` bytes, persisted in
  `/etc/modprobe.d/zfs-ramjet.conf`), lifting baseline `MemAvailable` to
  `54 GiB` prior to HiCache.
- Created ZFS dataset `prod/glm53-hicache` (`recordsize=1M compression=off
  atime=off primarycache=metadata sync=disabled`, `1.8 TB` free) with private
  per-replica directories `/prod/glm53-hicache/{b,c,d,e}`.

**Pinned runtime artifact (`Dockerfile.hicache-file-mamba-tp`):**
- Built over `sha256:faec1edf65b6a614b38309d3894da102f2cb41cf06d0e939476c79c21ca88c97`:
  `ramjet/glm53-sm120:hicache-file-mamba-tp-r2`
  (`sha256:f5a5229487e7d53e13c5164256e2c416a1bac086bf2c48b4bf2f57a227762c1b`,
  `patch-hicache-file-mamba-tp.py` SHA-256
  `c8f7253ac236912f9f2c00c2812ac4afc0d6115c6e53d9a6d17f43f2771fc7ec`).
- Fixes two upstream SGLang `v0.4.3` L3 file-storage blockers:
  1. **Compressed-DSA page-size mismatch:** `UnifiedTreeCore` /
     `UnifiedRadixCache` widened tree `page_size` to `256` (`64 * index_kpool`)
     while physical KV and DSA indexer pages are `64` tokens, causing stock
     SGLang to raise `ValueError` for L3 backends. The patch keys storage hashes
     on physical 64-token pages while flooring L3 prefetch hits to 256-token
     tree page multiples.
  2. **TP-sharded Mamba state collision & eviction:** Stock `HiCacheFile`
     skipped non-rank-0 writes for MLA and wrote all ranks to the same
     `.mamba` filename. The patch namespaces Mamba files per TP rank
     (`*.mamba_tp{rank}_{size}_*.bin`), allows every TP rank to persist/read
     its own Mamba shard while rank 0 owns KV/indexer writes, and evicts
     sibling TP Mamba shards in lockstep in `LRUFileEvictor`.

**Host memory & pool sizing (`--hicache-size=7`, isolated `glm53sm120-c`):**
- Per rank: `539,456` L2 KV tokens (`3.42 GB`, exceeding the `499,968`-token
  GPU KV pool to prevent L2 truncation during full-context L3 prefetch),
  `2.75 GB` L2 Mamba pool, `0.85 GB` L2 DSA indexer pool (`8,429` pages).
- Cgroup `anon+shmem` delta vs HiCache-off `glm53sm120-b`: `11.19 GiB →
  23.15 GiB` (**`+11.96 GiB`/replica**, ~`24 GiB` across `b`+`c`, leaving
  `~22–23 GiB` `MemAvailable` on 125 GiB `node06` with zero swap growth).

**Isolated L3 NVMe qualification (`glm53sm120-c`, `127.0.0.1:8063`, `glm53_flash_sm120_canary_isolated`):**
- Rollout guard: `32f504845b389291c47c9d2c82154a36` (`status=passed`,
  `hicache_attached=True`, `pools=KV + MAMBA + INDEXER`, `cap=150G`,
  `min_free=200G`).
- Qualification pass 2 (`ce773a22b1cdad26ab5b1056f48d2790`, `status=passed`,
  zero errors/warnings in engine logs):

| Phase | Prompt tokens | Cached tokens | Cache source | TTFT | Effective prefill | Recall / correctness |
|---|---:|---:|---|---:|---:|---|
| Cold seed (3 needles at start/mid/end) | 72,343 | 0 (`null`) | cold | `9.1109 s` | `7,940 tok/s` | 3/3 exact; wrote `+1,128` KV, `+1,128` indexer, `+3` `mamba_tp0_2`, `+3` `mamba_tp1_2` (`+807.4 MB`) |
| `POST /flush_cache` | — | — | L1+L2 evicted | `0.984 s` | — | All `6,442` NVMe files (`3.58 GB`) retained in `/prod/glm53-hicache/c` |
| L3 NVMe restore (extended turn) | 72,416 | **72,192 (99.69%)** | **`storage` (TP0+TP1)** | **`2.4912 s` (3.66×)** | **`29,069 tok/s`** | **3/3 exact reverse recall** (`NEEDLE_GAMMA/BETA/ALPHA`) |
| Nullable tool-call (`["string", "null"]`) | — | — | — | `0.2057 s` | — | Clean streamed `lookup_record({"record_id":"rec-42","tag":null})` |

Pass 1 (`70,945 → 71,018` tokens) likewise restored `70,912 / 71,018` (`99.85%`)
from NVMe L3 (`8.94 s → 2.64 s`, `3.38×`) with exact 3/3 reverse recall.

**Live production rollout & Ramjet `v0.11.2` deployment (`node06`):**
- Rolled `glm53sm120-c` onto canonical `glm53_flash_sm120_default` under guard
  `562e4dd8b6d677fa234313082a4d7cb3` (`status=passed`, 914 s, peak GPU 77 °C),
  confirmed `6/6` `ramjet_upstream_up=1`, then rolled `glm53sm120-b` under guard
  `9762a3206405fd372c2c8eaa83dae4ec` (`status=passed`, 924 s, peak GPU 78 °C).
- Recreated `ds4-loadbalancer` only (`qwen_alias_release_20261003t081601z`) under
  `/run/lock/ramjet-node06-deployment.lock` with
  `ghcr.io/helixml/ramjet:rust-b04ad6d@sha256:18a793c4eb99dcedce9b78c80dbb6dc921e8146f8b9cd5cf7fb924b0889fb68f`
  (`v0.11.2`, `RJ_ROUTE_LONG_SESSION_TOKENS=48000`) without restarting any
  inference engine (rollback target: `sha256:f67c94488acd7a584ca99de31961eb132f2b0349a24c949e35701850c5bee1cf`).
- Verified `/health` `6/6` healthy (`ramjet_upstream_up=1` on all 6 upstreams),
  host `MemAvailable=28 GiB` with zero swap growth, active live L2/L3 cache
  population (`/prod/glm53-hicache/b`: `5.5 GB`, `16,316` files; `/prod/glm53-hicache/c`:
  `25 GB`, `29,250` files; `520,704` and `537,600` L2 host tokens used), and
  synthetic HTTP 200 completions across `glm-5.3-flash`, `qwen4-35b-a3b`, and
  `cyber-frost-35b`.
- Tagged `v0.11.2` on `b04ad6d746c3e826e9eb1b9594db45366a9fce32`, promoted
  `ghcr.io/helixml/ramjet:v0.11.2@sha256:18a793c4...` and
  `ghcr.io/helixml/ramjet:companion-v0.11.2@sha256:206a0cfd...`, and published
  GitHub Release `v0.11.2`.

## 2026-12-04 — Qwen4-35B-A3B serving matrix and 2× TP1 Ramjet prefix-locality qualification

Stopped one GLM-5.3-Flash TP2 replica (`glm53sm120-e`, GPUs 2–3) under
`/run/lock/ramjet-node06-deployment.lock` while keeping `glm53sm120-{b,c,d}`
(GPUs 0–1, 4–7) and production `ds4-loadbalancer` (`:8006/:8007`) untouched.
Every GPU cell ran under `bench/node06_gpu_guard.py` with native engine counter
reconciliation (`Response == LB == Engines`, 0-token spread in Cell F).

**Pinned artifacts on `node06`:**
- SGLang image: `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd` (`lmsysorg/sglang:qwen4`)
- vLLM image: `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (`vllm/vllm-openai:qwen4`)
- NVFP4 target: `/prod/models/RadixArk/Qwen4-35B-A3B-NVFP4-7d83fac3c8f0` (rev `7d83fac3c8f038eebf69d6373e332853fb5001a7`)
- DFlash2 draft: `/prod/models/RadixArk/Qwen4-35B-A3B-Dflash2-cb9d9b218715` (rev `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`)
- FP8 target: `/prod/models/Qwen/Qwen4-35B-A3B-FP8-4d35041fcd01` (rev `4d35041fcd017a5608bd83bb65388757919d029c`)

### Single-GPU TP=1 matrix (GPU 2, RTX PRO 6000 Blackwell 96 GB, GPU PLE)

All decode cells used `codebench.py` (`max_tokens=512`, `temperature=0`,
`reasoning_effort=off` on SGLang / `none` on vLLM). Prefill cells used
[bench/qwen4_probe.py](bench/qwen4_probe.py) at 15.8K and 63.3K prompt tokens.

| Cell | Engine / Config | Free VRAM | KV Pool (tok) | c=1 (stream / agg) | c=4 agg | c=8 agg | c=16 agg | c=32 agg | 63.3K cold → warm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | SGLang NVFP4 + DFlash2 (Marlin auto, BF16 KV, `0.88`) | 0.25 GiB | 843,776 | **303.9** / 275.5 | 814.1 | 1,130.7 | 1,654.4 | 2,279.6 | 8.65s (7.3K/s) → 0.092s |
| **B (winner)** | SGLang NVFP4 + DFlash2 (`flashinfer_cutlass`, BF16 KV, `0.85`) | **3.5–4.1 GiB** | **772,480** | 265.1 / 248.5 | **932.8** | 1,281.6 | **2,243.6** | **2,878.2** | **2.69s (23.5K/s)** → 0.108s |
| **C** | SGLang NVFP4 + NEXTN MTP=3 (`flashinfer_cutlass`, FP4 KV, `0.85`) | 8.47 GiB | 2,911,360 | 218.1 / 211.9 | 655.0 | **1,284.5** | 2,047.3 | 2,839.8 | 2.86s (22.1K/s) → 0.086s |
| **D** | SGLang FP8 + DFlash2 (auto MoE, BF16 KV, `0.85`) | 6.45 GiB | 494,784 | 249.2 / 217.6 | 710.6 | 1,157.2 | 1,712.5 | 2,007.9 | 7.81s (8.1K/s) → 0.130s |
| **E** | vLLM FP8 + GPU PLE + NVFP4 KV + MTP=3 (`0.85`) | 18.7 GiB | 1,988,051 | 202.9 / 199.9 | 550.0 | 832.8 | 1,540.2 | 2,369.3 | **2.43s (26.0K/s)** → **0.071s** |

Key engine findings:
- **Cell B is the clear production winner.** Switching from default Marlin to
  `--moe-runner-backend flashinfer_cutlass` accelerates 63.3K cold prefill
  **3.21×** (`8.65s → 2.69s`), boosts `c=16` decode **+35.6%** (`1,654 → 2,244 tok/s`),
  and raises `c=32` decode **+26.3%** (`2,280 → 2,878 tok/s`) with 3.5–4.1 GiB
  free VRAM and ~7.1 GiB anonymous host RSS per TP1 replica.
- **Mandatory SM120 DFlash2 flag:** `--speculative-draft-kv-cache-dtype bf16`
  is required on Blackwell; without it SGLang auto-selects `fp4_e4m3_block16` KV
  cache and OOMs (`4.35 GiB` nibble dequant) during DFlash2 CUDA graph capture.
- **SGLang flag update:** Replaced deprecated `--mamba-max-states-per-path 2`
  with `--hybrid-cache-checkpoints-level 2`.
- **vLLM caveats (Cell E):** Trails Cell B by 22–70% in decode (`c=1..32`),
  rejects `reasoning_effort="off"` and `"medium"` with HTTP 400 (requires
  `"none"`), and reports `cached_tokens=0` in JSON responses despite caching
  internally (`2.43s → 0.071s`).

### Cell F — 2× TP1 Qwen4 (Cell B on GPUs 2–3) behind `ramjet:qwen4-canary` (`:8096/:8097`)

**Multi-session prefix locality (`cachebench.py`, ~30.4K tokens/prompt, 3-way 0-spread reconciled):**

| Workload (working set) | Policy | Reuse-wave hit % | Reuse cold misses | TTFT p50 | Warm TTFT p95 | Wall | Effective tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 apps (121K, 24 reqs, c=4) | `load` | 79.84% | 4 | 1,275 ms | 6,159 ms | 26.01s | 28,099 |
| 4 apps (121K, 24 reqs, c=4) | **`prefix`** | **99.80%** | **0** | **128 ms (9.9×)** | **135 ms (45.6×)** | **5.13s** | **142,512 (5.07×)** |
| 8 apps (243K, 48 reqs, c=4) | `load` | 79.84% | 8 | 132 ms | 287 ms | 15.17s | 96,338 |
| 8 apps (243K, 48 reqs, c=4) | **`prefix`** | **99.80%** | **0** | **129 ms** | **134 ms (2.1×)** | **10.13s** | **144,298 (1.50×)** |
| 32 apps (972K > 772K 1-GPU pool, 128 reqs, c=8) | `load` | 63.45% | 35 | 1,310 ms | 1,363 ms | 49.60s | 78,481 |
| 32 apps (972K > 772K 1-GPU pool, 128 reqs, c=8) | **`prefix`** | **99.85%** | **0** | **139 ms (9.42×)** | **180 ms (7.58×)** | **26.46s** | **147,103 (1.87×)** |

At 32 apps (972K working set), the aggregate working set exceeds a single GPU's
772K KV pool; prefix-blind `load` routing replicates prompts across both GPUs
and suffers LRU thrashing (63.45% reuse hit, 35 cold misses), whereas Ramjet
`prefix` routing shards sessions cleanly (64/64 split) to achieve **99.85%**
reuse-wave hit rate (74.90% overall vs 75.0% theoretical maximum) and **9.42×**
lower p50 TTFT.

**2× TP1 aggregate decode scaling through Ramjet (`codebench.py`, 512 tok, `temp=0`, exact 50/50 split):**
- `c=8`: **1,656.1 agg tok/s** (224.0/stream, 4.47 ms TPOT)
- `c=16`: **2,807.6 agg tok/s** (222.2/stream, 4.50 ms TPOT)
- `c=32`: **4,519.6 agg tok/s** (148.7/stream, 6.73 ms TPOT — **2.01×** linear scaling vs 1× TP1 `c=16`)
- `c=64`: **5,192.8 agg tok/s** (85.8/stream, 11.7 ms TPOT — projecting **~9,000–10,400 agg tok/s** on 4× TP1)

## 2026-11-29 — Four-replica GLM-5.3-Flash TP2: 350 W GPU power cap (eliminates thermal throttling) and HiCache removal (−35.5 GiB Shmem, 0 B swap)

**Trigger.** Roofline audit against `sybil-solutions/inference-optimisation-skill`
found two live bottlenecks on the four-replica `glm53sm120-{b,c,d,e}` stack
(`8× RTX PRO 6000 Blackwell Server Edition`, `125 GiB` host RAM, `8 GiB` swap):
1. **GPU thermal throttling under 600 W cap:** Under full 8-GPU load
   (~380–440 W/GPU), GPUs 0, 1, 4, 5 hit 84–86 °C (`sw_thermal_slowdown`),
   dropping SM clocks from 2,430 MHz to 1,815–2,167 MHz (−18% live decode on
   `b` vs identical unthrottled `c`).
2. **Host RAM & 100% swap exhaustion from HiCache:** `--enable-hierarchical-cache
   --hicache-size=4` across 4 replicas (8 TP ranks) pinned `38.9 GiB` of host
   `Shmem`, leaving `12 GiB` `MemAvailable` and `48 KiB` free swap (`8.0/8.0 GiB`
   used). Over `5.4 GiB` of `b`/`c` `sglang::scheduler` memory was swapped out,
   correlating with `rank_timeout` probe failures (`39` on `b`, `19` on `c`),
   while 10-day SGLang metrics showed host HiCache contributed only `0.6–1.4%`
   of cached prompt hits (dropping 222.9M unbacked eviction tokens).

**Shape.** `ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO` @ `ee0989a9`,
SGLang v0.4.3 derived image `sha256:faec1edf…`, isolated `glm53sm120-d` on GPUs
0–1 (`127.0.0.1:8065`, isolated network `kexp-iso`, Ramjet serving `b/c/e`
undisturbed). Guarded `bench/glm53_kexp/kbench.py` (deterministic coding
prompts, temperature 0, `ignore_eos`, 512 output tokens, cold salted prefills)
under `node06_gpu_guard.py`. Raw artifacts:
`/home/luke/inference/glm53_flash_sm120/.experiments/20261128T2015Z-opt-loop/`.

### 1. GPU Power-Limit ABBA Sweep & Sustained Thermal Check (isolated `d`, HiCache off)

Burst ABBA (`power-sweep-v3`, guard `420a2044…` passed, plus 450/500 W bracket
`57aa6f01…` passed) and sustained 5× 64k prefill (`683838de…`, `a4495821…`):

| arm | c1 per-req / agg tok/s (ms/iter) | c4 per-req / agg tok/s (ms/iter) | burst 8k / 32k / 64k prefill tok/s | sustained 5× 64k prefill tok/s | peak GPU temp (G0 / G1) |
|---|---:|---:|---:|---:|---:|
| `600 W` (A/B mean) | 194.4 / 191.9 (14.90) | 105.4 / 396.4 (7.14) | 8,742 / 8,530 / 8,361 | — (hits throttle) | 86 / 87 °C (`sw_thermal_slowdown`) |
| `500 W` | 181.5 / 182.3 (14.88) | 103.8 / 401.3 (6.99) | 8,231 / 7,677 / 7,819 | — (already throttled) | 87 / 88 °C |
| `450 W` | 189.6 / 190.2 (15.18) | 105.7 / 394.4 (7.20) | 8,533 / 8,380 / 8,384 | — | 85 / 85 °C |
| `400 W` | 188.3 / 192.7 (14.95) | 103.7 / 399.7 (6.94) | 8,062 / 7,778 / 7,811 | 7,205 (throttled) | 87 / 88 °C |
| **`350 W` (promoted)** | **196.2 / 187.5 (14.78)** | **104.4–109.2 / 384.7–408.2 (7.10–7.34)** | **7,689 / 7,506 / 7,613** | **7,741 (+7.4% vs 400 W)** | **76 / 79 °C (0 throttle)** |
| `300 W` | 189.2 / 185.2 (15.21) | 103.1 / 383.8 (7.36) | 7,141 / 7,055 / 7,108 | — | < 75 °C |

- At `350 W` (no SM clock cap), c1/c4 decode hits **98–100% of 600 W** (`408.2 t/s`
  sustained c4 = 100% of our 407 t/s DRAM roofline at k=3, a=2.85) and **beats
  sustained 400 W on 5× 64k prefill by +7.4%** because GPUs stay at `76–79 °C`
  instead of hitting the `85–88 °C` thermal slowdown wall.
- Inspection of SGLang scheduler logs on `d` showed adaptive MTP (`glm53-adaptive.json`,
  `[3, 5]`) already selects `k=3` on **98% of c4 batches** (`100/102`) while
  retaining `k=5` upside on 16% of c1 batches (`19/122`), so fixed `3/1/4` has
  minimal additional headroom and was not needed.
- Idle HiCache-on probe on `e` (600 W, cool) matched `d` (HiCache-off, 600 W)
  on single-replica throughput (`193.1 t/s` c1, `8,771 t/s` 8k prefill),
  confirming HiCache removal is throughput-neutral while reclaiming ~35.5 GiB
  host RAM and eliminating swap exhaustion.

### 2. Correctness Gate & Fleet Promotion

- **Correctness** (`bench/agentbench.py`, deterministic, direct `glm53sm120-d`,
  HiCache off, 350 W): `v1` **5/5 (100%)**, `v2_sessions` **7/7 (100%)**.
- **GPU power cap persisted:** `/etc/systemd/system/node06-gpu-power-limit.service`
  (`nvidia-smi -pl 350`, enabled + active; old disabled `node06-gpu-throttle.service`
  with 1500 MHz SM clock cap remains disabled).
- **Canonical Compose updated** (`deploy/glm53_flash_sm120/docker-compose.yaml`
  SHA-256 `a1d835d7…`, `validate-compose.py` `d523106a…`, backup
  `docker-compose.yaml.bak-20261128T2104Z-pre-nohicache`): removed
  `--enable-hierarchical-cache` and `--hicache-size=4`, retained
  `--mamba-max-states-per-path=2` and `max_total_num_tokens=499968`.
- **Zero-downtime rolling upgrade** (`d → b → c → e` under
  `/run/lock/ramjet-node06-deployment.lock` and `node06_gpu_guard.py`; guard
  runs `9607a6cf…`, `ad4bbcbc…`, `06d6e045…`, `18423735…`; `kexp-iso` removed):
  every replica returned `max_total_num_tokens=499968`, `available_gpu_mem=2.25 GB`,
  `0` restarts, `4/4` healthy in Ramjet.
- **Host memory after rollout + `swapoff -a && swapon -a`:** `Shmem`
  `38.9 → 3.4 GiB` (−35.5 GiB), `MemAvailable` `12 → 42.9 GiB` (+30.9 GiB),
  `SwapUsed` `8.0 GiB → 0 B` (all 8 `sglang::scheduler` ranks at `Swap: 0 kB`).
- **Live soak (6.5 h, `2026-11-28T22:15Z – 2026-11-29T04:50Z`, Ramjet route
  journal):** `758` requests, `83.4M` prompt tokens, `0` 5xx errors, **97.2%**
  live cache hit rate with HiCache off (`c`: 97.5%, `d`: 94.7%, `e`: 98.3%),
  live streaming decode p50 **`211.4 tok/s`** (`b`: 193.5, `c`: 209.1,
  `d`: 217.4, `e`: 218.9; p90 `294–308 tok/s`), `ttft_p50 = 1,207 ms`.

**Not done / limits.** `v2_deep_context` was not re-run (image/weights/KV pool
unchanged); fixed MTP `3/1/4` was not separately restarted after log analysis
showed adaptive MTP already runs `k=3` on 98% of c4 batches; W4A8 MoE prefill
remains the only large untapped lever (+40–50% cold prefill, requires new SM120
kernel). Note: `roll-glm53sm120-e` passed readiness (975 s) and direct smoke
(max GPU 77 °C) before the guard exited 76 (`orphaned_process_tree` from Docker
Compose shim reaping).

**Rollback.** Power cap: `systemctl disable --now node06-gpu-power-limit.service`
(restores 600 W). HiCache: restore
`docker-compose.yaml.bak-20261128T2104Z-pre-nohicache` and roll `d/b/c/e` one at
a time under `/run/lock/ramjet-node06-deployment.lock`.

## 2026-11-28 — node06 back to four stock GLM-5.3-Flash TP2 replicas; uncensored name aliased

Deployment change, not a measurement. GPUs 0-3 moved from the uncensored TP4
replica (`glm53-unc-fp8`) back to stock replicas `glm53sm120-d`/`-e`, so all
eight GPUs serve stock `glm-5.3-flash` (b/c on 4-7, d/e on 0-3). The
uncensored model is not needed for now; `RJ_MODEL_ALIASES=glm-5.3-flash-uncensored=glm-5.3-flash`
keeps that name working against the stock pool, and `/v1/models` lists both.

Sequence, under the deployment lock: LB recreated from the new canonical
`deploy/qwen38_glm53_kev/docker-compose.yaml` (same image
`rust-4864322@sha256:46fba0d0…`; rendered diff was only the upstream lists,
alias, long-prompt lane cardinality and machine-view GPU groups), then
`docker stop glm53-unc-fp8` (0 in flight), `docker update --restart
unless-stopped` on d/e, `docker start` d/e. Uncensored-name requests were
served by b/c from the LB swap onward. d/e had the same image, argv and env as
b; their weights loaded in ~1.5 min from a warm page cache and both reached
`ramjet_upstream_up=1` 884s after start (warmup/graph capture dominates).
Checks: 8/8 alias requests 200 through the LB, spread across upstreams; direct
requests to d (:8065) and e (:8066) completed. On-box backup:
`docker-compose.yaml.bak-20261128T192104Z-pre-4x-stock`.

Not recorded: no throughput, latency or cache-hit cell was run for this
change; the 2026-10-26 entry below has the last four-replica measurements.
Rollback: restore the backup compose and recreate the LB, stop d/e, start
`glm53-unc-fp8` (~22 min cold start).

## 2026-11-22 — Uncensored GLM-5.3-Flash TP4: NCCL P2P all-reduce, prefill +60%

**Trigger.** The `inference-optimisation` skill
(github.com/sybil-solutions/inference-optimisation-skill) says: read the existing
log, compute the gap, then pick the lever with the largest gap. The stock TP2
replicas had already been profiled to roofline (2026-10-22 entries). Their uncensored TP4
sibling `glm53-unc-fp8` (GPUs 0-3) never received those all-reduce fixes. It is still
on image `sha256:899fe8eb…` with SGLang's forced `NCCL_CUMEM_ENABLE=0`, and its
scheduler processes mapped dozens of `/dev/shm/nccl-*` segments, so NCCL ran
the SHM transport. It served 4,511 requests in the 3.5 days since the
11-18 reboot (b: 7,190, c: 5,660), with the largest prompts (167k tokens on
average against 87k on b). Its TTFT per uncached prompt token was the worst of the three
(8,218 s over 17.6M uncached tokens, about 2.1k tok/s, against about 3.4k on b).

**Microbench** (`bench/glm53_kexp/micro/ar_tp4.py`, disposable container on
the same image, GPUs 0-3, NUMA-0 cpuset, engines idle; bf16 × 4096, median of 3):

| rows | NCCL SHM, cuMem off (as deployed) | NCCL SHM, cuMem on | NCCL P2P (`P2P_LEVEL=SYS`, cuMem on) | PCIe IPC untuned / tuned |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 21.8 µs | 19.0 | 22.4 | 15.2-16.4 / 14.0-15.8 |
| 6 | 19.7 | 19.9 | 19.0 | 24.0 / 31-74 |
| 24 | 146.1 | 30.4 | **29.1** | 53.0 / 32-45 |
| 192 | 237.1 | 121.4 | **94.5** | 144-150 / 132-136 |
| 1,024 | 3,035 | 960 | **410** | 787-794 / 707-724 |
| 6,144 | 20,122 | 6,761 | **2,389** | 4,610-4,705 / 4,331-4,409 (192-row chunks) |

At four ranks the IPC one-shot reads three peers across the root complex, and
loses to NCCL P2P from 6 rows up. This is the opposite of TP2, where chunked
tuned IPC (1.46 ms) beats NCCL P2P (1.66-1.84 ms). The SHM column depends on where
the `/dev/shm` pages land (see the 2026-10-22 NUMA entry). The disposable
container hit the bad case, and node 0 had only 1.3 GB free.

**Change** (on-box `/home/luke/inference/glm53-unc-fp8/docker-compose.yaml`,
now canonical in `deploy/glm53_unc_fp8`; previous file kept as `docker-compose.yaml.bak-20261122-pre-nccl-p2p`;
rendered diff was exactly these lines): `NCCL_CUMEM_ENABLE=1`,
`NCCL_P2P_LEVEL=SYS`, `SGLANG_PCIE_IPC_MAX_NUMEL` 786432 → 16384. The IPC
path now takes only calls of 4 rows or fewer, which are the MTP draft steps.
The replica was recreated at 05:13:38Z under the deployment lock, after a check
that it had 0 running requests and about 3 real requests in the prior 10 minutes. It
was healthy at 05:35:27Z (21.6 min, page cache cold). The LB was not touched, and
`ramjet_upstream_up` returned to 1. No `/dev/shm/nccl` mappings remain. The KV
pool is unchanged (`max_total_num_tokens=499968`) and 9.99 GB was free after
init.

**Result** (`bench/glm53_kexp/kbench.py`, direct to `:8064`, under
`node06_gpu_guard.py`, fresh salts, cold prefill with 0 cached tokens from
response usage, intake air 30C). Shape: orcarouter GLM-5.3-Flash-Uncensored-FP8
`0480f690`, SGLang v0.4.3 (ormandj) `899fe8eb`, TP4 on 4× RTX PRO 6000
Blackwell Server Edition at 600 W and full clocks, EAGLE adaptive 5/1/6.
Raw files are in `/home/luke/inference/glm53-unc-fp8/.experiments/20261122-allreduce/`.

| cell | before (SHM) | after (P2P) | change |
| --- | ---: | ---: | ---: |
| prefill 9.3k tokens: tok/s (TTFT) | 6,204 (1.51 s) | 9,885 (0.95 s) | **+59%** |
| prefill 37k tokens | 6,161 (6.05 s) | 10,181 (3.66 s) | **+65%** |
| prefill 149k tokens | not measured | 10,116 (14.7 s) | vs about 6,400 on a TP2 replica |
| decode c1: per-request tok/s, ms/iteration (tokens/verify) | 198.5, 14.77 (2.94), **n=1** | 195.5 median, 15.56 (3.06), n=4 | flat; see below |
| decode c4: aggregate tok/s, ms/iteration (tokens/verify) | 388.3, 8.22 (3.19), n=4 | 415.0, 6.85 (2.84), n=16 | **+7% aggregate** |
| TTFT p50, short prompt, c1 / c4 | 85 / 191 ms | 77 / 110 ms | |

Cache hits are not applicable here, because every cell is cold by construction. On live traffic,
96-98% of prompt tokens on this replica come from cache (engine-native
`cached_tokens_total`). Prefill speed therefore matters for the cache-miss turns and for
the first turn of each conversation.

The c1 decode iteration may be about 5% slower, from 14.8 to 15.6 ms. The baseline is a single
256-token request, so this is inside noise. A real 6-row verify call is now on NCCL
P2P, which took 19.0 µs against 24.0 µs for IPC in the microbench. In the engine,
NCCL's kernels may compete with compute for SMs where the IPC one-shot did not. If
a future A/B confirms a c1 loss, raise the IPC cap to 6 rows
(`SGLANG_PCIE_IPC_MAX_NUMEL=24576`) and keep P2P for everything larger.

**Correctness** (`agentbench.py`, deterministic, c1, direct engine, on the
new configuration): v1 5/5, v2_sessions 7/7, and v2_deep_context 4/4 protocol-valid,
including the 256k and 512k needle depth ladders. NCCL P2P reduces in a different
order than SHM, so outputs are not claimed to be bit-identical. The microbench max error
was the same as the SHM path (≤0.0156 on bf16 inputs of magnitude about 0.1).

**Not done.** No interleaved control. Each configuration change costs a 21-minute
cold start of the only uncensored replica, so the baseline is one pass before the
restart. Prefill moved far outside the noise, but decode did not. The stock TP2 replicas
are unchanged. Chunked tuned IPC already beats NCCL P2P at two ranks.

**Rollback.** `cp docker-compose.yaml.bak-20261122-pre-nccl-p2p
docker-compose.yaml`, then `flock /run/lock/ramjet-node06-deployment.lock docker
compose up -d glm53-unc-fp8` in that directory. This costs about 21 minutes without the uncensored model.

## 2026-10-26 — GLM-5.3-Flash on all eight GPUs, and long-conversation placement

**Trigger.** An opencode user on `qwen3.8-flash-next` (aliased to
`glm-5.3-flash`) at 361k/516k context reported the session "ground to a
halt". Route journal 14:00-15:00Z: four to five concurrent 310k-440k-token
agent conversations on the two GLM TP2 replicas (`glm53sm120-b`/`-c`,
`--max-total-tokens=500000` each). One pool holds one such conversation, so
they evicted each other: 29 of 363 prompts over 100k re-prefilled more than
50k tokens, at about 6k tok/s prefill. The prefix index had no eviction signal
and kept crediting replica b with prefixes it had lost (e.g. four consecutive
375k turns each reused exactly 104k cached tokens while the router scored a
742/743-block overlap). b took 145 of the 159 prompts over 250k. Decode was
healthy throughout (120-180 tok/s). `glm53-unc-fp8` (GPUs 0-3, TP4) served
0 requests in the same 6h.

**Change.**
- Engines: `glm53-unc-fp8` stopped; `glm53sm120-d` (GPUs 0-1, `:8065`) and
  `-e` (GPUs 2-3, `:8066`) added to `deploy/glm53_flash_sm120`, same image and
  flags as b/c, cpuset `0-11,24-35` (NUMA 0). Caches seeded from b with the
  PCIe IPC autotune JSON removed. d: cold start to ready 16 min (ZFS read
  ~200 MB/s, swap full); `max_total_num_tokens=499968`. GPUs 0-3 remain capped
  at 450 W, so d/e are not identical to b/c in throughput.
- Router (`src/long_session.rs`, LB image
  `ghcr.io/helixml/ds4-loadbalancer:rust-long-session-1f3c1c1`,
  `sha256:fc0e8bc1f573…`): per-replica model of resident conversations of at
  least `RJ_ROUTE_LONG_SESSION_TOKENS` (100000), sized by engine-reported
  prompt tokens and evicted LRU at `RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS`
  (500000). A long prompt whose chosen replica cannot also hold it moves to
  the best-ranked serving replica that can; a modelled eviction, or an engine
  miss on a conversation believed resident, drops that conversation's
  untouched blocks from the prefix index. Journal v15 adds `long_session`.
  Rollback: `RJ_ROUTE_LONG_SESSION_TOKENS=0`; full rollback script beside the
  node06 Compose file (previous LB `ghcr.io/helixml/ramjet:rust-api-tokens-c55b7cb`,
  `sha256:2347132201db…`, three upstreams including uncensored).

**Shape.** GLM-5.3-Flash W4A16/NVFP4-experts (ormandj, `ee0989a9`), SGLang
v0.4.3 SM120 image `sha256:faec1edf…`, 4× TP2 on 8× RTX PRO 6000 Blackwell
(GPUs 0-3 at 450 W), ramjet prefix affinity alpha 4.

| prompts >100k tokens | before (14:00-15:00Z, 2 replicas) | after (first 15 min, 4 replicas) |
|---|---|---|
| requests | 363 | 40 |
| cached prompt share (response usage) | 92.2% | 99.9% |
| re-prefills >50k tokens | 29 | 0 |
| TTFT p50 / p90 / max | 3.1 / 4.2 / 111.9 s | 1.4 / 1.5 / 1.5 s |
| TTFT p90 for prompts >250k | 47.8 s | n/a (none yet) |
| decode (per request) | 120-180 tok/s | 120-180 tok/s |

The "after" column is one conversation (~190k, `fits` on c every turn) after
the reporting user switched away, so it shows the change is harmless, not
that it fixes the contended case. Aggregate throughput was not measured.
Re-read the journal under multiple concurrent long conversations: expect
`ramjet_route_long_session_total{outcome="moved"}` > 0, no replica with
`ramjet_route_long_session_resident_tokens` above 500k, and no re-prefill
of a conversation that stayed on its replica.

**Release v0.10.0.** Merged as #325 (`4c68aa4`); Drone #796 (PR), #797
(main publish), #798 (tag promotion, source and destination digests equal).
`ghcr.io/helixml/ramjet:v0.10.0@sha256:4b3ced81…` and
`companion-v0.10.0@sha256:ad303053…`, OCI version 0.10.0, revision `4c68aa4`.
Deployed by digest (`rust-4c68aa4@sha256:4b3ced81…`) under the deployment lock
at about 16:2xZ; the rendered config differed only in the image line. `/health`
200, all four upstreams up, and a `qwen3.8-flash-next` request answered
correctly on replica d. No benchmark gate; live traffic is the watch.
Rollback: the locally built `rust-long-session-1f3c1c1` (same code), or the
pre-change `rust-api-tokens-c55b7cb` via the rollback script.

## 2026-10-25 — Nanbeige4.3-33B on node06 GPUs 0-3: quantisation, shape, Claude Code prefix caching, thinking, suffix decoding, routing

**Shape.** `Nanbeige/Nanbeige4.3-33B` (released 2026-10-24, revision
`c1093c501cc6`, Apache-2.0): 33B dense `LlamaForCausalLM`, 52 layers, hidden
7168, 56 query / 8 KV heads × 128, vocab 166,912, 512K context, BF16 66.2 GB.
Chat template thinks by default (`<think>\n` generation prompt), tool calls in
Qwen3-Coder XML, `preserve_thinking` undefined = keep past reasoning. NVFP4
candidate: `primitive-ai/Nanbeige4.3-33B-NVFP4` (`5ddf8788ed1f`,
compressed-tensors `nvfp4-pack-quantized`, W4A4 group 16; vLLM picks
`FlashInferCutlassNvFp4LinearKernel`). Engine image
`local/vllm-nanbeige43:0916-suffix` (`sha256:daed96c3…`) =
`deploy/nanbeige43_33b/Dockerfile.vllm`: the 09-16 nightly
(`0.29.1rc1.dev187+gaf1c01499`) plus `arctic-inference==0.3.0` (unpinned pip
picked a newer sdist and started compiling). Parsers `qwen3` / `qwen3_coder`,
`--enable-prompt-tokens-details`. No in-family draft model: Nanbeige4.2-3B and
its DSpark head use vocab 166,144. GPUs 0-3 came from stopping
`glm53-unc-fp8` at 18:54:47Z at the operator's request; the production LB was
not touched (its uncensored upstream showed down meanwhile). **GPUs 0-3 run at
a 450 W power limit** (600 W max); every number here is under that cap.

**Bring-up** (cold ZFS read ~8 s/shard): BF16 TP1 load 150 s, 61.9 GiB, KV pool
108k tokens at 32k max length; FP8 online (`--quantization fp8 --kv-cache-dtype
fp8`) load 150 s, 33.4 GiB, KV 499k; NVFP4 + fp8 KV load 52 s, 20.9 GiB, KV
623k; TP2 NVFP4 KV 1.49M. Greedy smoke (capital, 17×23, two parallel tool
calls with and without thinking, cached-token reporting) correct on all three.
`reasoning_effort: low` turns thinking on; `none` turns it off.

**Single-GPU scout** (`vllm bench serve`, random 2,200 in / 256 out,
`--ignore-eos`, no prefix reuse, temperature 0; FP8 and NVFP4 in parallel on
their own GPUs; guard `6b7d9b03…`). Total tok/s includes prompt tokens.

| config | c1 out tok/s (TTFT) | c16 total | c64 total (TTFT p50 / p99) | c128 total (TTFT p50) |
| --- | --- | --- | --- | --- |
| BF16 TP1 | 17.6 (618 ms) | 1,630 | — | — |
| FP8 + fp8 KV TP1 | 31.1 (386 ms) | 2,916 | 5,037 (3.6 / 20.8 s) | 5,307 (4.9 s) |
| **NVFP4 + fp8 KV TP1** | **50.6 (232 ms)** | **4,737** | **8,120 (2.1 / 11.8 s)** | **9,143 (2.8 s)** |
| NVFP4 + fp8 KV TP2 (2 GPUs) | 73.5 (286 ms) | 5,174 | 7,228 (3.8 / 16.2 s) | 7,799; c256 8,029 |

TP2 (GPUs 0+3, `NCCL_CUMEM_ENABLE=1`; SymmMem reports SM120 unsupported) is
1.45× faster for one stream but delivers 4.0k tok/s per GPU against 9.1k for
TP1. Four TP1 replicas is the fleet shape. A TP4 cell was not run.

**Quality** (guards `ab14401f…`, `1ba520ed…`, `70816edb…`, `26cd2d77…`).
Perplexity is prompt-token NLL on held-out ramjet docs (EXPERIMENTS.md plus
CLAUDE.md, the Domyn file). GSM8K is `bench/gsm8k_check.py`, greedy,
`reasoning_effort none`, max 1,024 tokens; it is deterministic, so the
1,319-question score is questions 1-500 plus 501-1,319.

| config | ppl 24 × 2.8k tokens | ppl 4 × 27k tokens | GSM8K 1-500 | GSM8K 1,319 |
| --- | --- | --- | --- | --- |
| BF16 | 18.739 | 14.408 | 96.0% | — |
| FP8 + fp8 KV | 18.850 (+0.6%) | 14.251 (−1.1%) | 95.8% | 94.69% |
| NVFP4 + fp8 KV | 18.638 (−0.5%) | 14.084 (−2.2%) | 94.6% | 94.16% |

Agent protocol (`bench/agentbench.py`, three corpora, direct to one engine,
c1): FP8 and NVFP4 were both 100% valid in every cell: deterministic thinking
off (corpus caps and cap 1,024), deterministic thinking on (cap 4,096) and
sampled thinking on ×2. Thinking on used 73-181 completion tokens per task
against 39-53 off. agentbench caps `--max-output-tokens` at 4,096; the first
thinking-on attempt at 8,192 produced no data.

**Claude Code coding tasks** (new `bench/claude_code_tasks.py`: ten small
Python repositories, each graded only by hidden unittest files the agent never
sees; `validate` proves every hidden suite fails on the shipped repo and passes
with a reference solution). Claude Code 2.1.302 headless, run on the
development host with a clean HOME through SSH tunnels to the engines, 4
concurrent attempts per engine, 900 s timeout, 60 turns. The prompts come from
the desktop, so a node06 guard ran a sentinel workload and the driver stopped
the runners if it ended; each round was cut by the guard's 25-minute cap
(exit 79), so some lanes ran fewer than ten tasks. An attempt passes on the
hidden tests alone, even if it timed out.

Two bugs found on the way:

1. *Prefix caching broke on every turn.* Engine-native prefix hit during
   round 1 was 13-28%, against 99.9% cache reads for Domyn Edge under the same
   Claude Code. A logging proxy showed that Claude Code sends `role: system`
   entries inside `messages`: an environment block, then a new
   `<total_tokens>… tokens left</total_tokens>` line each turn. vLLM's
   Anthropic endpoint test-renders the template with an inline system
   message (`_detect_merge_inline_system`); Nanbeige's template raises
   `System message must be at the beginning.`, so vLLM appends every inline
   system message to the leading system block, ahead of the 20 tool schemas
   and the history. Replaying six captured requests through vLLM's converter
   and the tokenizer: consecutive requests shared 3,466-3,542 of 16.9-19.4k
   tokens (~19%). `deploy/nanbeige43_33b/chat_template.jinja` renders a
   non-first system message in place instead; vLLM then keeps them in place,
   and each request starts with the entire previous one (16,514/16,936, then
   100%). Renders without inline system messages are byte-identical (checked
   for plain, system+reasoning history, tools and multi-tool conversations
   with thinking on/off and `preserve_thinking` false). Live, engine prefix
   hit rose to 91.7-95.8%.
2. *Claude Code always requests thinking.* It sends `output_config.effort`
   (`high` by default; `CLAUDE_CODE_EFFORT_LEVEL` accepts `low` but not
   `none`/`minimal`; `MAX_THINKING_TOKENS=0` removes only the `thinking`
   field). vLLM maps effort to `reasoning_effort` and so to
   `enable_thinking=true`, overriding a server default of thinking off: round
   1's "thinking off" lanes were thinking. The template now also accepts a
   server-only `disable_thinking` kwarg (`NANBEIGE_THINKING=never`). That mode
   must drop `--reasoning-parser`: with the parser on and the request saying
   thinking, `qwen3` filed the whole answer as reasoning (empty content).

| round | engine (one GPU each) | passed | passed in time | median wall | median turns | median output tokens |
| --- | --- | --- | --- | --- | --- | --- |
| 1, stock template | FP8, thinking | 7/7 | 6 | 795 s | 14 | 11.4k |
| 1, stock template | NVFP4, thinking (two lanes) | 16/18 | 14 | 503-673 s | 19-20 | 11.0-13.0k |
| 1, stock template | NVFP4, thinking, suffix | 8/8 | 8 | 577 s | 18 | 16.0k |
| 2, fixed template | FP8, thinking | 7/7 | 7 | 621 s | 18 | 14.9k |
| 2, fixed template | NVFP4, thinking | 9/10 | 6 | 552 s | 20 | 13.3k |
| 2, fixed template | **NVFP4, thinking, suffix** | **10/10** | **9** | **367 s** | 22 | 15.6k |
| 2, fixed template | NVFP4, thinking `never` | 8/10 | 8 | 272 s | 32 | 9.2k |

Matched tasks (both rounds passed in time): the fixed template cut median wall
time by 13% without speculation (9 tasks), 18% for FP8 (6) and 35% with suffix
decoding (7). With the fixed template, suffix decoding took a median 0.81× the
wall time of no speculation (6 tasks), and thinking `never` 0.53×, but its two
failures (expr_parser, deep_merge) ran out of Claude Code's 60 turns. The
remaining failures were one hidden-test failure (lru_cache, thinking) and
timeouts. Ten tasks at n=1 per lane cannot separate FP8 from NVFP4.

**Speculative decoding** (NVFP4 TP1, thinking off by server default, the Domyn
code-edit and prose prompt files, temperature 0, both engines in parallel;
guard `92155637…`). Output tok/s (TTFT p50).

| cell | none | suffix k=16 (acceptance length) |
| --- | --- | --- |
| code edit c1 | 52.8 (138 ms) | **438.0** (128 ms; 10.83) |
| code edit c32 | 1,041.5 (407 ms) | **2,387.3** (320 ms; 8.92) |
| prose c1 | **53.0** (46 ms) | 49.9 (43 ms; 1.19) |
| prose c32 | **1,397.0** (104 ms) | 1,086.9 (67 ms; 1.26) |

vLLM logs `Async scheduling not supported with suffix-based speculative
decoding` and falls back to the V1 model runner, as with Domyn Edge.

**Routing an agent fleet** (`bench/agent_swarm_bench.py`, seed
`swarm-nanbeige-v1`, fresh salt per arm, 120 s warm-up plus 480 s measured,
`--reasoning-effort none`, forced output lengths). Four NVFP4 TP1 replicas
with the fixed template and no speculation, restarted before every arm (each
became healthy in 100-105 s from the warm compile cache). LBs on loopback: nginx
(`least_conn` or round-robin, adding `x-ramjet-upstream: $upstream_addr`) or
ramjet `rust-f5b7f09@sha256:8a06f192…` with `RJ_AFFINITY=prefix`,
`RJ_ROUTE_AFFINITY_BASIS=relative`. One guard per arm with
`--runtime-start-signal`; all passed. Cache column is engine-native. The
fleet KV pool is 4 × 623k = 2.5M tokens; 32 developers average ~40k-token
contexts, so the working set (~1.4M) fits the fleet but not one replica; 64
developers (~2.4M) fill it. Order: 32 ramjet, `least_conn`, round-robin, then
64 `least_conn`, ramjet, then a 32-developer ramjet replication.

| developers | arm | turns/min | output tok/s | TTFT p50 / p90 / p99 (s) | turns TTFT ≤ 2 s | e2e p50 (s) | engine prefix hit | stickiness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32 | nginx round-robin | 48.6 | 216 | 3.65 / 17.25 / 32.04 | 35.5% | 24.9 | 79.7% | 0.28 |
| 32 | nginx `least_conn` | 53.1 | 231 | 3.92 / 10.99 / 18.96 | 28.5% | 20.4 | 81.1% | 0.38 |
| 32 | **ramjet relative** | **72.7** | **336** | **1.28 / 4.10 / 10.04** | **70.5%** | **11.5** | **93.9%** | **0.997** |
| 32 | ramjet relative (replication) | 73.9 | 335 | 1.33 / 3.87 / 8.89 | 70.6% | 12.1 | 94.0% | 0.994 |
| 64 | nginx `least_conn` | 62.6 | 278 | 3.83 / 11.87 / 23.66 | 27.0% | 35.3 | 80.2% | 0.39 |
| 64 | **ramjet relative** | **103.4** | **455** | **1.48 / 4.63 / 8.58** | **65.9%** | **18.7** | **93.1%** | **0.97** |

Ramjet relative vs nginx `least_conn`: +37% turns/min at 32 developers (+50%
over round-robin) and +65% at 64, with median TTFT −67% and −61% and p90
−63% and −61%. The replication moved by 1.7%. TTFT p50 by context bucket at 32
developers: ramjet 0.52 / 1.26 / 1.98 s for <32k / 32-64k / 64-128k against
0.84 / 4.32 / 5.05 s for `least_conn`. Route decisions: 716 overlap / 9 load /
2 rr (32) and 1,008 / 16 / 2 (64). Zero failed requests and zero preemptions
in every arm. Guards `0246f436…`, `4d4c8f5f…`, `82e754df…`, `59054646…`,
`d496af40…`, `48924c01…`.

**Routing real Claude Code agents** (`bench/claude_code_tasks.py`, 16
concurrent Claude Code 2.1.302 sessions, all ten tasks × 2 = 20 attempts per
arm, 900 s timeout, through an SSH tunnel to the arm's LB). Four NVFP4 TP1
replicas with the fixed template, thinking on (Claude Code's effort) and suffix
decoding, restarted before every arm (`lb_up.sh`); same LB images as above.
Three pairs, order alternated; one guard sentinel per arm, all passed. Engine
counters are deltas over the arm; "uncached" is prompt tokens minus
prefix-cache hits.

| pair | arm | all 20 done | median / p90 task | total agent time | passed | engine prefix hit | uncached prompt tokens | requests per replica |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ramjet relative (first) | **639 s** | **198 / 330 s** | **4,654 s** | 19/20 | 93.9% | 0.44M | — |
| 1 | nginx `least_conn` | 1,044 s | 361 / 662 s | 7,669 s | 20/20 | 75.9% | 2.23M | — |
| 2 | nginx `least_conn` (first) | **910 s** | **240** / 617 s | **6,490 s** | 20/20 | 81.1% | 1.54M | — |
| 2 | ramjet relative | 1,044 s | 266 / 646 s | 6,659 s | 20/20 | 94.4% | 0.45M | 61 / 56 / 58 / 98 |
| 3 | ramjet relative (first) | 859 s | 235 / **382 s** | **5,671 s** | 20/20 | 94.5% | 0.45M | 89 / 63 / 72 / 73 |
| 3 | nginx `least_conn` | **673 s** | **218** / 593 s | 5,968 s | 20/20 | 79.8% | 1.76M | 61 / 95 / 57 / 88 |

Ramjet recomputed 71-80% fewer prompt tokens in every pair, and total agent
time over the three pairs was 16% lower (16,984 vs 20,127 s). The end-to-end
time is not a clear win: pair 1 −39% makespan, pairs 2 and 3 +15% and +28%,
with medians within run-to-run spread. At four agents per GPU this workload
is decode-bound (thinking plus edits): nginx's extra prefill is ~1.5M tokens
over ~15 minutes, under 2k tok/s across GPUs that each prefill ~9k tok/s.
Routing pays where prefill is the bottleneck, as in the 32-64-developer
simulation above. In pair 2, one replica served 36% of ramjet's requests and
45% of its output tokens: the 16 simultaneous session starts share no prefix
(16 decisions in the 0-block affinity bucket), so they are placed by in-flight
load, and sessions then stay sticky. Agents executing tools or between turns
have nothing in flight, so a replica already hosting many sessions can look
idle. Follow-up for ramjet: weigh resident sessions, not only in-flight
requests, when placing a new session.

**Compose file, end to end on node06** (GPUs 0-3, `deploy/nanbeige43_33b`,
SHA-256 `986df921…` as committed, `.env` with the NVFP4 directory and the
warm compile cache): `docker compose build && up -d` reached a healthy LB in
167 s. Each engine logged suffix speculation and the mounted template, KV
605k tokens (623k without the speculator). Keyless 401, wrong key 401, master
200; OpenAI chat returned two parallel tool calls with reasoning separated. On
`/v1/messages`, master Bearer and a minted `rjk_*` token as `x-api-key`
returned `thinking` + `tool_use`. Claude Code with the minted token solved
expr_parser and deep_merge (the two hardest tasks) in 16-19 turns, 90% cache
reads. Ramjet attributed 26 requests to the token (TTFT p50 729 ms, decode
p50 69 tok/s). Two ramjet follow-ups found here: (1) the master key sent as
`x-api-key` is admitted without exchange and forwarded unchanged, and vLLM
checks only `Authorization`, so it gets the engine's 401 (minted tokens are
exchanged and work; the unit test asserts `exchange: false`); (2) for
`/v1/messages` the usage store records Anthropic `input_tokens`, which
exclude cache reads, as `prompt_tokens` (175 prompt vs 899,616 cached), so
dashboard prompt totals mix two meanings across the APIs.

**Verdict.** Ship `deploy/nanbeige43_33b`: four NVFP4 TP1 replicas with fp8 KV,
the fixed chat template, thinking on (`never` available), suffix decoding on
for coding fleets (`off` for prose), ramjet prefix routing with the relative
basis. The template fix matters for any Claude Code + vLLM deployment whose
template rejects mid-conversation system messages (Qwen-family templates
do). Not run: TP4, a self-made NVFP4 or official FP8 checkpoint, accuracy
beyond GSM8K/perplexity/ten coding tasks. GPUs returned: `docker start
glm53-unc-fp8` at 00:19:29Z. Raw files: node06
`/prod/tmp/nanbeige/work/exp/` (quality, scouts, spec, fleets, thermal
journals) and `/prod/engine-cache-vllm-nanbeige/bench/`; desktop
`~/nanbeige-exp/` (Claude Code rounds `cc/`, fleets `ccfleet{,2,3}/`, captured
requests `proxy/cap1/`).

## 2026-10-22 (night) — Root cause of "slow v0.6.1": NCCL SHM buffers on the remote NUMA node

The 27% prefill loss blamed on v0.6.1 in the next entry was not v0.6.1. It is
where NCCL's shared-memory transport buffers land, decided by NUMA memory
pressure when the engine runs its first collective.

**Mechanism.**
1. Both SGLang versions set `NCCL_CUMEM_ENABLE=0` for their schedulers
   (`engine.py`: set to `int(enable_symm_mem)` unless already in the
   environment). Both NCCL INIT logs show `set by environment to 0`.
2. With cuMem off, NCCL's SHM transport (the only transport for this pair,
   which meets at a PCIe host bridge) puts its buffers in `/dev/shm` files,
   and the kernel places the pages at first touch.
3. NCCL 2.30 connects transports at the first collective. That comes after
   the 164 GB of weights have streamed through the page cache.
4. node06 node 0 holds ~33 GB of file pages. With `vm.zone_reclaim_mode=0`
   the kernel spills new pages to node 1 instead of reclaiming node 0's cache,
   and shmem THP is `never`.
5. GPUs 0-3 hang off node 0, so every all-reduce byte then crosses the
   socket link.

With cuMem on, NCCL allocates SHM host memory with cuMem on the GPU's NUMA
node, which removes the dependence.

**Evidence** (6,144 × 4,096 BF16 all-reduce, two ranks):

| setting | NCCL SHM pages | µs |
| --- | --- | ---: |
| standalone, default (cuMem on) | none in `/dev/shm` | 2,300-3,080 |
| standalone, `NCCL_CUMEM_ENABLE=0`, five runs | ~95-100% on node 1 | 5,716-6,736 |
| standalone, cuMem off + `numactl --membind=0` | 100% node 0 | 2,707-2,995 |
| v0.4.3 engine (fast run, started after another engine freed node 0) | 100% node 0 | 2,361-2,492 |
| v0.6.1 engine (slow runs, node 0 full) | — | 5,866-6,653 |
| v0.6.1 engine, `NCCL_CUMEM_ENABLE=1` | cuMem host | 2,314-2,372 |

Inside the slow engine, a freshly allocated tensor was just as slow as the
engine's own buffer (`sitecustomize` hook timing both). The ranks entered
each all-reduce within ~80 µs of each other, and the trace showed no
overlapping kernels or copies. That ruled out buffer, skew and contention.

Also ruled out: HiCache (off measured 4,561-4,713 tok/s vs on 4,702-4,790),
the allocator, the call path (both are `c10d::allreduce_` →
`ProcessGroupNCCL`, `RING`/`SIMPLE`/4 channels), the NCCL library (both load
pip `nvidia-nccl` 2.30.7), and CPU contention on the cpuset.

**Stock v0.6.1 with `NCCL_CUMEM_ENABLE=1`:** prefill 6,009 / 6,019 / 5,977
tok/s at 9k/37k/149k. v0.4.3 stock measured 5,912 / 5,871 / 5,843 and
upstream reports ~6,100. The version difference is noise.

**Promoted `NCCL_CUMEM_ENABLE=1` (2026-10-23, 05:20-05:56Z).** Compose
SHA-256 `839131d6…` (previous kept as
`docker-compose.yaml.bak-20261022-pre-cumem`), validator now requires it. NCCL
still carries the decode logits all-gather (~4 × 48 µs per step) and any
fallback. Rolled `glm53sm120-b` then `-c` with `node06-engine-rollout.sh`
while the peer served (both ready, scheduler env verified). On b (live traffic present): agent corpora 5/5, 7/7,
4/4; decode c1 154.5 tok/s (3.00 tokens/verify); cold 37k prefill 6,519 tok/s.

**Consequences.**
* Any GLM restart on node06 without the chunked IPC patch gets 2.4 ms or
  ~6 ms prefill all-reduces depending on node memory at that moment: a ±27%
  prefill lottery, invisible in config.
* Production now serves prefill through chunked PCIe IPC (GPU-to-GPU, no host
  buffer), which is immune. Replica c's NCCL buffers are local (node 1) today.
* The +9% chunked-IPC gain was measured against a *local* NCCL baseline, so
  it is the honest floor. Against a remote placement the gain is +44-53%.
* `NCCL_CUMEM_ENABLE=1` is a cheap guard for whatever still uses NCCL
  (all-gathers, any fallback). It is not yet set in production.

## 2026-10-22 (evening) — GLM-5.3-Flash TP2: ormandj v0.6.1 vs production v0.4.3, with the chunked PCIe IPC patch

**Shape.** Same isolated replica `glm53-kexp` (GPUs 0-1, `127.0.0.1:8065`,
GPUs from stopping `glm53-unc-fp8` again, 19:03Z; restarted 19:57Z), same checkpoint
`ee0989a9`, same client (`bench/glm53_kexp/kbench.py`, guarded, fresh salts,
cold prefill, 0 cached tokens from response usage). Candidate image
`ghcr.io/ormandj/sglang-glm53-flash-sm120:v0.6.1` = `sha256:10d3a796…`
(SGLang nightly 961bcf48, FlashInfer 0.7.2, torch 2.14.1, NCCL 2.30.7), from
`bench/glm53_kexp/v061/docker-compose.yaml`. It uses upstream's TP2 launcher
flags (fixed MTP 3/1/4, `SGLANG_DRAFT_LM_HEAD_FP8=1`, `SGLANG_PREFILL_MBO=0`)
plus production's capacity settings: 500k pool, 6,144-token chunks, HiCache
4 GB, `--mamba-max-states-per-path=2`. A fresh cache took 26 min to healthy
cold, 16 min warm. One throwaway warm-up pass preceded each measured run.

| cell | v0.4.3 stock | v0.4.3 + chunked IPC (production) | v0.6.1 stock | v0.6.1 + chunked IPC |
| --- | ---: | ---: | ---: | ---: |
| prefill 9.3k tok/s (TTFT) | 5,912 (1.58 s) | 6,453 (1.45 s) | 4,600 (2.03 s) | **6,635 (1.41 s)** |
| prefill 37k tok/s | 5,871 | 6,440 | 4,327 | **6,544** |
| prefill 149k tok/s (TTFT) | 5,843 (25.5 s) | 6,384 (23.3 s) | 4,264 (34.9 s) | **6,509 (22.9 s)** |
| decode c1 aggregate tok/s, per-request median | 146.0, 150.1 | 153.4, 154.7 | 154.1, 157.1 | 150.9, 149.8 |
| decode c1 ms/iteration (tokens/verify) | 18.93 (2.84) | 19.01 (3.02) | 18.28 (2.92) | 18.26 (2.84) |
| decode c4 aggregate tok/s, TTFT p50 | 318.5, 133 ms | 320.4, 136 ms | 322.8, 134 ms | 320.7, 141 ms |

Spec configs differ (v0.4.3 adaptive 5/1/6, v0.6.1 fixed 3/1/4), so compare
decode on aggregate tok/s: all four are level within noise. The production
column includes the decode-neutral W8A16 kernel. Agent protocol gate on
v0.6.1 + patch: v1 5/5 (including `typed-required-stream`, the streamed
`["string","null"]` schema our nullable-parser patch was written for), v2_sessions 7/7,
v2_deep_context 4/4. Our parser patch no longer applies to v0.6.1's rewritten
`glm47_moe_detector.py`, and these cases pass without it.

**Why stock v0.6.1 prefill measured 27% slower here** (superseded: see the
NUMA root-cause entry above; the cause is NCCL SHM buffer placement, not v0.6.1). In its prefill profile, NCCL
all-reduce takes 6.87 ms per 50 MB call (46% of GPU time) against 2.47 ms in
v0.4.3. MoE (7.4 ms/layer), sparse MLA (8.9 ms) and FP8 GEMMs are unchanged.
In isolation both images' NCCL measures the same: 2.30 vs 2.32 ms, SHM
transport. Inside the v0.6.1 engine, NCCL SHM slows about 3×. Likely, but not
yet isolated: v0.6 HiCache also writes the index and recurrent-state tiers to
host memory, and those D2H copies compete with SHM's host staging. Upstream
measures TP2 with HiCache off (6,085-6,160 tok/s at 32k-128k). With the
chunked IPC patch (`bench/glm53_kexp/v061/patch-pcie-ipc-chunked-v061.py`,
ported to upstream's `PcieIpcCommunicator`, TP2-only, flag-gated) each
all-reduce is 32 × 48.2 µs ≈ 1.54 ms, so the P2P path does not suffer the
contention. v0.6.1 autotunes the IPC kernels itself (1-192 rows), so only the
chunking is needed.

**Verdict.** v0.6.1 + patch beats production by +1.7-2.8% prefill with level
decode. Both columns use the placement-independent IPC path, so this
comparison stands. The "+44-53% on v0.6.1" and "27% loss for upstream users"
readings are withdrawn. That loss came from NCCL SHM buffers on the remote
NUMA node (see the root-cause entry above). It affects any SGLang version on a
host where NCCL uses SHM under node memory pressure, and
`NCCL_CUMEM_ENABLE=1` avoids it. Not promoted; a production move would need a
derived image (v0.6.1 + port), compose changes (fixed MTP, draft-only FP8 LM
head, `-v90` cache dirs) and a rolling restart.

## 2026-10-22 — GLM-5.3-Flash TP2 (SM120) kernel work: profile, TileLang W8A16 GEMM, chunked tuned PCIe IPC all-reduce

**Shape.** `ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO` @ `ee0989a9`,
SGLang image `sha256:899fe8eb…` (ormandj v0.4.3), TP2 on two RTX PRO 6000
Blackwell Server Edition (SM120, 188 SMs, 128 MB L2), exactly the
`glm53sm120-b` argv and environment, EAGLE adaptive 5/1/6. Experiment replica
`glm53-kexp` on GPUs 0-1 (`127.0.0.1:8065`, own Compose project and network,
never attached to the LB), from `bench/glm53_kexp/docker-compose.yaml`; its
`entry.sh` applies `bench/glm53_kexp/sglang-patches/` (unified diffs plus the
new kernel module) to `/opt/sglang-source/python` before `sglang serve`. GPUs 0-3 came from stopping
`glm53-unc-fp8` with the operator's OK (14:11Z). Kernel work ran in a separate
dev container on GPUs 2-3. `glm53sm120-b/c` and the shared LB were not touched.
Startup to healthy: ~16.5 min per restart (weights from ZFS plus graph capture).

**Client.** `bench/glm53_kexp/kbench.py`, direct to the engine, under
`node06_gpu_guard.py`. Decode: 8 fixed coding prompts, temperature 0,
`ignore_eos`, 512 output tokens, c1 ×4 and c4 ×16 requests. It also reports
`tokens_per_verify` and `ms_per_iteration` from `spec_verify_calls_total` /
`generation_tokens_total` deltas, because per-request tok/s moves with EAGLE
acceptance whenever numerics change the generated text. Prefill: unique-salted
filler, `max_tokens=1`, cold (0 cached tokens, from response usage), 3 reps
(median). Raw files: `/home/luke/inference/glm53-kexp/.experiments/`.

### Where the time goes (torch profiler, TP0)

| decode c1, 40 iterations (21.7 ms each) | share | prefill, 3 × 6,144-token chunks | share |
| --- | --- | --- | --- |
| MoE b12x W4A16 (154 µs/layer, at DRAM bandwidth) | 32% | MoE b12x W4A16 (7.3 ms/layer, 169 TFLOPS = 60% of BF16 peak) | 34% |
| FP8 block GEMMs (CUTLASS, N/128 CTAs) + activation quant | 25.5% + 3% | NCCL all-reduce (`RING_LL` over **SHM**, 2.47 ms per 50 MB) | 24% |
| BF16 GEMMs (dense MLP 0-2, MTP `eh_proj`, KDA gates; all near bandwidth) | 13% | sparse-MLA prefill (185 TFLOPS) | 11% |
| mHC (TileLang, 3 kernels/sublayer) | 7% | FP8 GEMM (494 TFLOPS = 91% of FP8 peak) | 10% |
| PCIe IPC all-reduce + NCCL all-gather | 6% | mHC | 7% |

Measured peaks on this card: 1.24-1.36 TB/s DRAM read (not the 1.79 TB/s
spec), 280 TFLOPS BF16, 543 TFLOPS FP8 (`torch.matmul` / `_scaled_mm` 8192³).
`layer_norm_gated_fwd_kernel` and the KDA recurrent update look slow (14.7 µs)
only because they use PDL and spin in `gdc_wait` while their producer runs.

### Results (before → after, same replica, same client)

| cell | baseline (`baseline-v2client`) | W8A16 + chunked tuned IPC | change |
| --- | ---: | ---: | ---: |
| prefill 9.3k tokens, TTFT / tok/s | 1.580 s / 5,912 | 1.447 s / 6,453 | **+9.1%** |
| prefill 37k tokens | 6.348 s / 5,871 | 5.786 s / 6,440 | **+9.7%** |
| prefill 149k tokens | 25.496 s / 5,843 | 23.334 s / 6,384 | **+9.3%** |
| decode c1: ms per iteration (tokens/verify) | 18.93 (2.84) | 19.01 (3.02) | flat |
| decode c1: per-request tok/s, TTFT p50 | 150.1, 97.8 ms | 154.7, 105.8 ms | acceptance, not kernels |
| decode c4: ms per verify, aggregate tok/s | 8.79, 318.5 | 8.84, 320.4 | flat |

A second baseline (first run, older client) measured 5,910/5,905/5,839
prefill tok/s, so prefill noise is about ±0.5%. Agent protocol gate on the
candidate (`agentbench.py`, deterministic, direct engine): v1 5/5, v2_sessions
7/7, v2_deep_context 4/4 protocol-valid. No baseline agent run was repeated.

### What worked: chunked, tuned FlashInfer PCIe IPC all-reduce (prefill +9%)

NCCL picks the SHM transport (staging through host memory) for this pair
because the GPUs meet only at a PCIe host bridge (`nvidia-smi topo`: NODE),
above NCCL's default `NCCL_P2P_LEVEL`. P2P works (SGLang's own PCIe IPC
all-reduce uses it; raw copy engine 42 GB/s one way, 37.5 GB/s each way
bidirectional). All-reduce of a 6,144 × 4,096 BF16 tensor, two ranks:

| path | µs |
| --- | ---: |
| NCCL default (SHM) | 2,297 |
| NCCL `P2P_LEVEL=SYS` | 1,837 |
| NCCL `P2P_LEVEL=SYS`, 8-32 channels | 1,657-1,752 |
| FlashInfer `PcieIpcAllReduceWorkspace`, untuned | 3,104 |
| same, tuned (`SGLANG_PCIE_IPC_TUNE=1`) | 1,580 |
| **tuned, 192-row chunks through the existing 786,432-element workspace** | **1,461** |

Production enables the IPC path only up to `SGLANG_PCIE_IPC_MAX_NUMEL`
(192 tokens) and never tunes it. The patch
(`sglang-patches/10-pcie-ipc-chunked.patch`, new `SGLANG_PCIE_IPC_CHUNKED`)
serves larger all-reduces as contiguous row chunks through the same workspace,
so it costs **no device memory**. Results are bit-identical to NCCL. In the
engine profile prefill all-reduce fell 2.47 → ~1.5 ms per call.

NCCL P2P alone gave prefill +4%/-1%/+3% end to end (-6% GPU time in the
profile). 32 channels × 16 MB buffers needs ~1 GB of device memory and OOMed
during warmup at `--mem-fraction-static=0.99`; 8 × 4 MB fits. The chunked IPC
path supersedes it, and NCCL stays on its default.

### What did not move decode: TileLang W8A16 split-K GEMM

`FP8_PB_WO` is FP8 *weight-only*, but SGLang serves it as W8A8: every
activation row is quantized to FP8 (an extra kernel), then CUTLASS runs 128-wide
tiles (16-96 CTAs at decode M on 188 SMs). The TileLang kernel
(`sglang-patches/w8a16_tilelang.py`, dispatched by `20-w8a16-tilelang.patch`)
keeps BF16 activations, converts the FP8 tile to BF16 with the 128×128 block
scale folded in, runs
mma.sync, splits K across CTAs, and has the last CTA of each N tile (device
atomic ticket) sum fp32 partials in fixed order. That is deterministic,
needs no second launch, and the ticket self-resets for CUDA-graph replay.
Graph replays matched eager bit for bit.

Cold-weight microbench at M=6 (rotating copies to defeat L2; CUTLASS includes
its activation-quant kernel): KDA qkv 47.4 → 43.5 µs, KDA o 24.8 → 18.0,
MLA qkv_a 24.2 → 12.1, MLA q_b 21.2 → 15.3, MLA o 39.2 → 30.9, shared-expert
gate_up 22.5 → 11.6, down 14.0 → 8.0. Error vs an fp32 dequant reference is
2-4e-3 against 2-3e-2 for W8A8, about 8× lower. LM head and KDA qkv at M>16
stay on CUTLASS (faster there).

In the engine the gain mostly vanished. The shared experts run on an
alternate stream concurrently with the routed MoE. The split-K kernel's 512
CTAs slowed the MoE (153.8 → 158 µs/layer) and itself took 45 µs, so
`_forward_shared_experts` now keeps alt-stream GEMMs on CUTLASS
(same patch, `deepseek_v2.py`). On the critical path CUTLASS runs
faster in situ than in the cold microbench (~22 µs for KDA o). Net: ~0.4 ms
per 21.7 ms iteration of kernel time, offset by longer PCIe all-reduce waits,
and `ms_per_iteration` was flat. It stays enabled for the accuracy gain only.

Also tried and rejected:
* A PDL variant that prefetches the CTA's weight slab to L2 before
  `griddepcontrol.wait` was 10-25% slower.
* Register-sourced weights (transposed MMA) were slower.
* BK 256/512 was slower; occupancy, not per-step overhead, limits it.

TileLang notes (0.1.12, SM120): `TL_DISABLE_WARP_SPECIALIZED` +
`TL_DISABLE_TMA_LOWER` as SGLang's mHC kernels use. Do not put
`from __future__ import annotations` in a module defining `@T.prim_func`: the
signature annotations close over `T.dynamic("m")` and become unresolvable
strings. `T.import_source` + `T.call_extern` inject raw PTX helpers.

### Verdict and next

Decode on this TP2 replica is bounded by DRAM bandwidth (MoE weight streaming
55% at c4, 32% at c1) with every large kernel at or near roofline. Kernel work
cannot buy a big decode win without reading fewer bytes. Prefill keeps one
large lever: the MoE runs BF16 MMAs at 60% of BF16 peak. A W4A8 grouped GEMM
(FP8 activations against the FP4/E4M3-K32 weights) could run at FP8 rate.
FlashInfer's SM12x MoE has no such mode (`w4a16`, `nvfp4` = W4A4/group 16,
`mxfp4` = UE8M0), so it would be new TileLang work with a numerics review.

**Promoted (18:00-18:32Z).** `Dockerfile.pcie-ipc-chunked` (pinned-SHA
`patch-pcie-ipc-chunked.py` over `swiglu-clamp-r1`) built offline on node06
as `ramjet/glm53-sm120:pcie-ipc-chunked-r1` =
`sha256:faec1edf65b6a614b38309d3894da102f2cb41cf06d0e939476c79c21ca88c97`.
The Compose file now pins it and sets `SGLANG_PCIE_IPC_TUNE=1
SGLANG_PCIE_IPC_CHUNKED=1` (Compose SHA-256 `7b470eda…`; the previous on-box
file is kept as `docker-compose.yaml.bak-20261022-pre-ipc`). W8A16 is not in
the image. `node06-engine-rollout.sh` rolled `glm53sm120-b` then `-c` under
the thermal guard while the peer served (ready in 955 s and 957 s). The
script's co-resident check now targets `glm53-unc-fp8`; Qwen A has been
stopped since early October. Live checks on b: tuned IPC enabled on both
ranks, LB `ramjet_upstream_up` 1 for all three GLM engines, an image-input
smoke answered correctly, and one cold 42.5k-token prefill ran at 6,476 tok/s
alongside live traffic. Evidence:
`/home/luke/inference/glm53_flash_sm120/.experiments/20261022-pcie-ipc-chunked/`.
Rollback: repin `sha256:899fe8eb…`, drop the two variables, and roll each
replica the same way.

Upstream context: ormandj's runtime is at v0.6.1 (node06 runs v0.4.3) and
still caps IPC at 192 tokens, untuned. Upstream SGLang main's
`pcie_ipc_ar.py` keeps prefill on NCCL on purpose. Its notes measured a
prefill-sized single-call workspace at +66% TTFT on TP8 across two sockets. The
TP2 single-socket, chunked-through-the-decode-workspace case here is not what
that measurement covered.

## 2026-10-21 (afternoon) — Domyn Edge SFT: agent protocol, thinking, speculative decoding, routing, and an RTX 4090

**Shape.** `domyn/Domyn-Edge-SFT` (same 4B architecture as the base model
below; chat template opens every assistant turn with `<think>`; tool calls in
Qwen3-Coder XML). The checkpoint is FP32 on disk (15.7 GB) and loaded with
`--dtype bfloat16`. Engine images:
`local/vllm-domyn-edge:pr62544-0916` and the same image plus
`arctic-inference` 0.3.0 for suffix decoding (`-suffix`), both now
reproducible from `deploy/domyn_edge/Dockerfile.vllm`, which pins the PR at
commit `9bffd0cb` with SHA-256-checked files. Parsers:
`--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser
qwen3_coder`. Every node06 engine is TP1 on one RTX PRO 6000 (SM120) with
`--quantization fp8 --kv-cache-dtype fp8` (1.71M-token KV pool). The desktop
engine is one RTX 4090 (SM89, driver 580.159, 24 GB, which also drives the
display) at `--gpu-memory-utilization 0.80` (266-292k-token KV pool, so one
256k request fits). GPUs 0-3 on node06 came from stopping `glm53-unc-fp8`
again with the operator's approval.

**Agent protocol** (`bench/agentbench.py`, all three committed corpora,
through an experiment ramjet in front of four replicas). The corpus output
caps (96-256 tokens) were sized for DeepSeek at `reasoning_effort=low`, so
this run added an `agentbench.py --thinking on|off` policy that sets
`chat_template_kwargs.enable_thinking`.

| mode | v1 | v2_sessions | v2_deep_context | completion tokens/task | request p50 |
| --- | --- | --- | --- | --- | --- |
| thinking off, corpus caps, deterministic | 100% | 100% | 100% | 27-38 | 171-380 ms |
| thinking off, cap 1024, sampled ×3 | 100% | 100% | 100% | 28-41 | 177-507 ms |
| thinking on, cap 4096, deterministic | 80% | 85.7% | 100% | 87-152 | 626-1,441 ms |
| thinking on, cap 4096, sampled ×3 | 80% | 85.7% | 100% | 110-179 | 394-1,487 ms |

With thinking on, the failures are real model misses: one tool call where
`parallel-required-stream` needs two, and missing facts in
`session-multiturn-recall`. Hence `--default-chat-template-kwargs
'{"enable_thinking": false}'` in both Compose files.

**Trap:** vLLM maps any request `reasoning_effort` other than `none` to
`enable_thinking=true`, which overrides that server default; only explicit
`chat_template_kwargs` beats it. On the 4090 with the default and
agentbench's `reasoning_effort=low`, the suite fell to 57-100% valid at
66-146 tokens/task. With `--reasoning-effort none` all six cells
(deterministic plus sampled ×3) returned to 100% valid, at 28-38 tokens/task
and 48-76 ms p50 for short tasks. Agent harnesses must send
`reasoning_effort: none` or omit it. Ramjet deliberately does not rewrite it.

**Speculative decoding** (`vllm bench serve` through `openai-chat`,
temperature 0, natural EOS, four node06 engines in parallel, one per GPU,
under the thermal guard; runs `2eb69afd…`, `433af9f7…`, `9423d580…`).
Code-edit prompts are real 100-160-line excerpts of this repository's
`src/*.rs` with an edit instruction whose answer copies most of the input,
with disjoint prompt slices per cell. Prose prompts are open-ended 500-word
essays (English, Italian, French, German, Spanish) with nothing to copy.
Output tok/s; TTFT p50/p99 in ms. Warm engines unless noted.

| node06, one GPU | none | ngram k=5 | ngram_gpu k=5 | suffix k=16 | suffix k=32 |
| --- | --- | --- | --- | --- | --- |
| code-edit c1 | 165 (55/76) | 548 (55/75) | 511 (58/78) | **876 (55/88), accept len 8.7** | — |
| code-edit c8 (cold) | 1,068 | 2,351 | 2,231 | **3,054** | — |
| code-edit c32 (cold) | 2,919 | 5,769 | 5,525 | **6,158** | — |
| code-edit c64 | 4,046 (494/1,685) | 7,282 | — | **8,089 (402/1,818)** | 8,336 |
| code-edit c128 | 5,211 (1,052/3,349) | 8,597 | — | **8,767 (839/3,849)** | 8,505 |
| prose c1 | **167 (22/27)** | 130 | — | 134 (23/33) | 102 (27/11,758) |
| prose c32 | **4,186 (102/153)** | 2,647 | — | 2,875 (49/181) | 898 (56/25,728) |

Speculation costs ~25-30% per step on prose even at acceptance length
1.2-1.4, because vLLM logs `Async scheduling not supported with suffix-based
speculative decoding and will be disabled` and falls back to the older model
runner. Tuning `suffix_decoding_min_token_prob` (0.3/0.5),
`suffix_decoding_max_spec_factor` (0.5) and the cap (8) did not remove it:
prose c32 stayed at 2,612-2,876 against 4,157 without speculation, in the
same round. The first suffix cell on a cold engine took 41 s and 38 s for its
first requests (129 tok/s); repeated warm it gave 876 tok/s.

| RTX 4090 (sequential) | none | ngram k=5 | ngram_gpu k=5 | suffix k=16 |
| --- | --- | --- | --- | --- |
| code-edit c1 | 114 (63 ms TTFT p50) | 412 | 418 | **927** |
| code-edit c8 | 688 | 2,077 | 1,882 | **2,871** |
| code-edit c32 | 1,857 | 3,791 | 3,764 | **4,907** |
| code-edit c64 | 2,641 (409 ms) | — | — | **6,641 (208 ms)** |
| code-edit c128 | 3,206 (2,570 ms) | — | — | **6,601 (1,929 ms)** |
| prose c1 | 119 | — | — | 120 |
| prose c32 | **2,693** | — | — | 2,307 |

At 0.90 utilisation the 4090 died with OOM: first on a code-edit request,
with the display compositor holding ~1.8-2.5 GB, then during spec warm-up.
0.85 survived plain decoding; 0.80 survived speculation.

**Routing an agent fleet** (`bench/agent_swarm_bench.py`, seed
`swarm-domyn-v1`, fresh salt per arm, 96 developers, 120 s warm-up plus
480 s measured, four replicas without speculation, engines restarted
between arms). Each arm ran under its own thermal guard. nginx arms add
`x-ramjet-upstream: $upstream_addr` so stickiness is measurable. The cache
column is engine-native: vLLM response usage omits cached tokens without
`--enable-prompt-tokens-details`.

**v1, 96 developers. TTFT columns invalid.** `agent_swarm_bench.py` sends
`reasoning_effort: low` by default, which turned thinking on (the trap
above). The bench also counted only `content`/`reasoning_content` deltas,
while this vLLM streams thinking as `reasoning`, so "TTFT" here is time to
the first content token after thinking ended; TPOT read 0 for every request.
Output lengths are forced (`min_tokens` plus `ignore_eos`), so GPU work and
the throughput ranking are unaffected. The bench now counts `reasoning` too
(regression test added); v2 below is the authoritative latency.

| arm | turns/min | output tok/s | agent TTFT p50 / p90 / p99 (s) | engine prefix hit | session stickiness | requests per replica |
| --- | --- | --- | --- | --- | --- | --- |
| nginx round-robin | 136.2 | 598 | 21.1 / 91.6 / 191.5 | 78.9% | 0.26 | 233 / 233 / 233 / 233 |
| nginx `least_conn` (domyn-swarm default) | 160.1 | 702 | 19.5 / 72.2 / 173.2 | 80.1% | 0.36 | 250-305 |
| ramjet prefix, absolute basis | 168.3 | 744 | 17.2 / 74.2 / 166.9 | 83.8% | 0.50 | 247-304 |
| **ramjet prefix, marginal basis** | **220.8** | **976** | **12.6 / 57.8 / 136.0** | **90.3%** | **0.80** | 330-421 |

Ramjet route decisions: marginal 2,117 overlap / 13 load / 3 rr; absolute
1,753 / 12 / 2. Zero failed requests and zero preemptions in every arm. By
context bucket, marginal kept TTFT p50 at 14.8 s for 64-128k prompts against
25.8 s (`least_conn`) and 32.4 s (round-robin). Marginal is +38% turns/min
over domyn-swarm's `least_conn` and +62% over round-robin. The absolute basis
gained only 5%: the harness system prompt alone fills the affinity cap on
every replica, so session history becomes a tie-break (the same failure #294
fixed on GLM-5.3).

**v2 (authoritative):** `--reasoning-effort none`, fixed bench, same seed,
fresh salts, engines restarted per arm, each arm guarded. Order: 96-developer
marginal, `least_conn`, round-robin, then 32-developer `least_conn`,
marginal (reversed to expose drift). Guard runs `527f7f38…` (first) through
the 32-developer marginal cell; all passed.

| developers | arm | turns/min | output tok/s | agent TTFT p50 / p90 / p99 (s) | turns with TTFT ≤ 2 s | e2e p50 (s) | engine prefix hit | stickiness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 96 | nginx round-robin | 107.2 | 448 | 2.44 / 18.37 / 69.43 | 44.2% | 18.7 | 75.8% | 0.23 |
| 96 | nginx `least_conn` | 147.9 | 623 | 2.41 / 7.31 / 12.27 | 43.0% | 21.5 | 78.2% | 0.34 |
| 96 | **ramjet marginal** | **193.2** | **854** | **1.34 / 4.69 / 11.02** | **64.8%** | **14.9** | **88.3%** | **0.76** |
| 32 | nginx `least_conn` | 96.9 | 429 | 2.23 / 7.54 / 13.64 | 45.0% | 10.7 | 81.2% | 0.40 |
| 32 | **ramjet marginal** | **133.8** | **599** | **1.02 / 4.57 / 8.59** | **74.9%** | **7.4** | **90.3%** | **0.78** |

Ramjet marginal vs domyn-swarm's nginx `least_conn`: +31% turns/min at 96
developers and +38% at 32, with median TTFT -44% and -54%. Against
round-robin at 96: +80% turns/min, and TTFT p90 4.7 s against 18.4 s. Zero
failures and zero preemptions in every cell. v1 and v2 differ in absolute
turns/min (marginal 220.8 vs 193.2, `least_conn` 160.1 vs 147.9) but agree on
the ordering and the ramjet margin (+38% vs +31% at 96). Every arm was
affected, so we report the spread instead of choosing a run. The
32-developer pass was first started with the unfixed bench and stopped after
one cell; that cell is discarded.

**Four-replica Compose file, end to end on node06** (GPUs 0-3, after the
A/B): `docker compose build && up -d` from the committed file reached a
healthy LB in 374 s (cold build plus four first-start compiles). Each engine
logged suffix speculation and a 1,685,290-token KV pool. Keyless 401, master
200. Four turns sharing a ~3k-token system prompt all routed to the same
replica, and response usage reported 3,008 cached tokens from the third
turn.

**v3: `relative` vs `marginal` affinity basis** (same conditions as v2,
another stop of `glm53-unc-fp8` with operator approval; order: 96-developer
relative, 96-developer marginal, 32-developer relative; guard runs
`d16b42bb…` first, all passed). Ramjet's configuration docs recommend
`relative` beyond two replicas per model; v1/v2 had measured only
`marginal` at four.

| developers | basis | turns/min | output tok/s | agent TTFT p50 / p90 / p99 (s) | turns with TTFT ≤ 2 s | engine prefix hit | stickiness |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 96 | **relative** | **225.9** | **1,008** | **0.99 / 2.87 / 7.32** | **80.6%** | **92.1%** | **0.92** |
| 96 | marginal (same-window replication) | 203.9 | 917 | 1.28 / 4.28 / 7.62 | 66.7% | 89.9% | 0.80 |
| 32 | **relative** | **156.3** | **697** | **0.78 / 2.18 / 5.13** | **87.9%** | **93.8%** | **0.97** |
| 32 | marginal (v2) | 133.8 | 599 | 1.02 / 4.57 / 8.59 | 74.9% | 90.3% | 0.78 |

`relative` gave +11% turns/min over the back-to-back `marginal` replication
at 96 developers (+17% at 32 against v2 `marginal`). TTFT p90 fell by a third
and stickiness rose from 0.80 to 0.92. Against nginx `least_conn` (v2),
`relative` is +53% at 96 developers and +61% at 32. Route decisions were
2,208 overlap / 12 load / 2 rr (relative, 96) and 2,024 / 11 / 2 (marginal,
96). Zero failures and preemptions. The `marginal` replication (203.9) sat
between v1 (220.8) and v2 (193.2), so the run-to-run spread for one arm is
about ±7%; the `relative` margin exceeds it at both loads. `deploy/domyn_edge`
now defaults to `relative`.

**Cache accounting needs `--enable-prompt-tokens-details`.** Without it vLLM
omits `prompt_tokens_details.cached_tokens` from response usage. Ramjet's
per-token cache-hit columns then read 0% (the dashboard Usage tab showed
"236K cached" only after the flag), and Anthropic clients see
`cache_read_input_tokens: 0`. With the flag, a Claude Code session on the
4090 reported 236,096 of 236,327 input tokens as cache reads. Both Compose
files now set it.

**Ramjet on one GPU** (the 4090 Compose file, `rust-f5b7f09`, tokens on):
keyless 401, master 200, wrong key 401, minted `rjk_*` 200. OpenAI
chat/tools via the minted token returned two parallel tool calls in 0.30 s.
The Anthropic Messages API with `x-api-key` (vLLM serves `/v1/messages`;
ramjet passes it through) returned a `tool_use` block in 0.08 s. Per-token
usage appeared under `/api/usage/series` within one 10 s flush. A 160-request
code-edit run at 16 concurrent through ramjet with the minted token gave
4,271 tok/s at 87 ms median TTFT. Claude Code (2.1.302, headless,
`ANTHROPIC_BASE_URL` pointing at ramjet with a minted token, model
`domyn-edge`) fixed two planted bugs in a small Python module. The first run
took 10 turns and 33 s (483k input tokens, about 48k per turn); it could not
run pytest (not installed, installs not allowed) and wrote a manual test
script instead. The second run, told to verify by import, took 7 turns and
26 s. Both fixes were correct for odd and even lengths.

**Verdict.** Ship `deploy/domyn_edge` (four replicas, RTX PRO 6000) and
`deploy/domyn_edge_4090` (one desktop GPU): FP8 weights and KV, thinking off
by default, suffix decoding by default for coding-agent traffic
(`DOMYN_SPEC_METHOD=off` for prose/chat), ramjet prefix routing with the
relative basis (v3; marginal before it). Raw files: node06
`/prod/tmp/domyn-swarm/work/exp/{agentmatrix,sft-spec*,fleet}` and
`/prod/engine-cache-vllm-domyn/bench/`; desktop `~/models/domyn/exp/`.

## 2026-10-21 — Domyn Edge 4B (base) bring-up on node06 GPUs 0-3, domyn-swarm batch jobs, FP8 and routing

**Shape.** `domyn/Domyn-Edge-Base` (released 2026-10-20; 3.93B dense, BF16,
Apache-2.0, no chat template). It has 36 layers: 24 sliding-window layers
(1024 window, head dim 64, RoPE) and 12 full-attention layers (head dim 256,
NoPE), with 32 query and 8 KV heads. Trained to 1M context; 256k recommended.
The engine is vLLM nightly `0.29.1rc1.dev187+gaf1c01499` (torch 2.13.0+cu130,
local image `f1491cb3abc8`) plus vllm-project/vllm PR #62544 (open, branch
updated 2026-10-19). The PR's two new files and three registry lines are
layered into `local/vllm-domyn-edge:pr62544-0916` with no compile; build 4.2 s.
Each engine is TP1 on one RTX PRO 6000 Blackwell (SM120), driver 595.84,
`--max-model-len 262144`. GPUs 0-3 came from stopping `glm53-unc-fp8`
(`glm-5.3-flash-uncensored`, compose sha256 `cd5eda80…`) at the operator's
request. The production LB was not touched.

**Bring-up.** Weights 7.32 GiB, load 16 s (5 s warm). The first start spent
199 s in compile and graph capture; later starts captured graphs in 5-9 s from
the shared cache. The hybrid allocator stores KV only for the full-attention
layers: about 98 KB/token in BF16, giving an 824k-token pool per GPU (1.64M
with fp8 KV). Greedy smoke outputs are correct (Paris, 17×23=391, Italian
capitals).

**Single-GPU scout** (`vllm bench serve`, random 2200 in / 256 out with
`--ignore-eos` and no prefix reuse; four engines in parallel, one per GPU;
guarded runs `bc23a4f9…` and `b5a49ebc…`). Total tok/s includes prompt tokens.

| config | c64 total tok/s | c64 out tok/s | c64 TTFT p50/p99 | c64 TPOT p50 | c256 total tok/s | c256 TTFT p50/p99 | c256 TPOT p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BF16, FA2 (default) | 12,925 | 1,347 | 1.20/4.84 s | 42.9 ms | 12,210 | 1.48/23.1 s | 197 ms |
| BF16, FlashInfer | 14,495 | 1,511 | 1.16/4.78 s | 38.3 ms | 16,486 | 1.05/19.6 s | 145 ms |
| BF16, Triton | 13,587 | 1,416 | 1.37/6.22 s | 40.0 ms | 15,683 | 1.14/21.9 s | 152 ms |
| fp8 KV (auto-selects FlashInfer) | 17,000 | 1,772 | 1.23/4.96 s | 31.3 ms | 20,083 | 0.99/19.5 s | 118 ms |
| fp8 KV, Triton | 15,984 | 1,666 | 1.31/6.14 s | 33.1 ms | 19,337 | 1.39/20.7 s | 121 ms |
| **FP8 weights + fp8 KV** | **22,523** | **2,348** | **0.93/3.46 s** | **23.7 ms** | **26,528** | **0.90/13.3 s** | **89 ms** |
| same + `--max-num-batched-tokens 16384` | 22,723 | 2,368 | 1.56/3.49 s | 21.0 ms | 26,685 | 1.67/12.7 s | 86 ms |

The BF16 default barely scales past c64. A torch profile at c128 split time
about 50% GEMM (cuBLAS chooses `cutlass_80_tensorop_bf16` kernels on SM120)
and 45% FA2 (varlen prefill plus split-KV decode). A GEMM microbenchmark on
this GPU peaks at ~270 TFLOPS in BF16 and 544 TFLOPS in FP8. That is why
online FP8 weights help a prefill-heavy batch so much. The 16k prefill chunk
adds nothing and nearly doubles TTFT p50, so it was rejected. Cache-hit share
is ~0% by construction in all of these cells (random prompts).

**Quality** (prompt-token perplexity from `prompt_logprobs`, held-out 2026 text
from this repository: EXPERIMENTS.md plus CLAUDE.md).

| config | ppl, 24×~2.6k-token chunks | ppl, 3×~38k-token chunks |
| --- | --- | --- |
| BF16 | 16.604 | 10.324 |
| fp8 KV | 16.671 (+0.4%) | 10.371 (+0.5%) |
| FP8 weights + fp8 KV | 16.808 (+1.2%) | 10.457 (+1.3%) |

**domyn-swarm** (DomynAI/domyn-swarm v0.34.0, commit `2b313606`). Its `up`
backends are Slurm and DGX Cloud Lepton only, so node06 cannot launch a swarm.
The job runner it submits (`python -m domyn_swarm.jobs.cli.run --endpoint …`)
does run against any OpenAI endpoint. The built-in `CompletionJob` covers a
base model; its example `completion.parquet` actually contains a `messages`
column. On one BF16 GPU, 2,000 rows with 8 shared ~1.5k-token prefixes
completed in 194.7 s at c64 (10.3 rows/s, ~2.6k out tok/s, 89% engine-native
cache hit).

**Four replicas: domyn-swarm's nginx `least_conn` vs ramjet prefix affinity.**
All four engines ran FP8 weights + fp8 KV. Both LBs were experiment-only
containers on loopback: nginx mirroring `lb_supervisor.py` on :8095, ramjet
`rust-api-tokens-c55b7cb` with `RJ_AFFINITY=prefix` on :8096. The job was a
domyn-swarm `CompletionJob` at max concurrency 256 over 400 documents ×
~8,000 tokens × 10 questions (4,000 shuffled rows, 128 out, `ignore_eos`), with
a fresh salt per arm. The ~3.2M-token document working set exceeds one
replica's KV pool (1.7M) but fits the fleet's (6.8M). Guarded runs
`f1609041…` and `b031206d…`.

| LB | wall | rows/s | out tok/s | engine-native cache hit | per-engine prompt tokens |
| --- | --- | --- | --- | --- | --- |
| nginx `least_conn` (domyn-swarm default) | 304.0 s | 13.16 | 1,684 | 36.1% | 7.79-8.31M |
| ramjet prefix | **208.5 s** | **19.18** | **2,455** | **66.4%** | 7.88-8.13M |

Ramjet finished 1.46× faster. The ideal hit rate is 90% (one cold read per
document); ramjet's routing split was 2,922 overlap, 1,031 load, and 48 rr
decisions. domyn-swarm reports no per-request latency, so TTFT was not
recorded for the replica cells.

**Verdict.** For Domyn Edge batch work on RTX PRO 6000: TP1 per GPU, with
`--quantization fp8 --kv-cache-dtype fp8` (FlashInfer, chosen automatically),
at the default 8192 chunk. That gives 2.2× the BF16 default for +1.2-1.3%
perplexity. Put replicas behind ramjet prefix routing, not round-robin or
least-connections. Still open: the PR is unmerged; the base model has no chat
template (use `Domyn-Edge-SFT` for chat); and no accuracy eval beyond
perplexity was run. Raw per-cell logs, parquet outputs, and thermal journals
are on node06 under `/prod/tmp/domyn-swarm/work/exp/`.

## 2026-10-20 — Ramjet owns API auth on node06; per-token usage store sizing

**What shipped.** PR #320 (`ghcr.io/helixml/ramjet:rust-api-tokens-c55b7cb`,
image ID `sha256:2347132201db73d0b3b00ebe48019e2b48f4319d0268e3692bcf67f570dfda4e`,
built locally and streamed to node06; 38.3 s build, 9.7 s transfer) adds
minted `rjk_*` API tokens and per-principal usage accounting. On node06 the
live LB (project `qwen_alias_release_20261003t081601z`, file
`/home/luke/inference/qwen38_glm53_kev/docker-compose.yaml`, previously
v0.8.0 `@sha256:fe432bbc…`) now runs `RJ_API_TOKENS_MODE=on` with
`/var/lib/ramjet-api`. Caddy no longer checks the bearer (helixml/infra#85).
The engine bearer (`RJ_UPSTREAM_TOKEN`) is the same value as Caddy's
`BUNKER_API_KEY` (compared by hash only), so it is the master token and no
client changed.

**Why staged.** A keyless chat sent directly to `127.0.0.1:8006` returned
200: the GLM engines check no key, and Caddy had been the only gate. A canary
LB (separate project, private state dirs, :18006) passed the auth matrix
against the real engines first: keyless 401, master Bearer and `x-api-key`
200, wrong key 401, minted 200, revoked 401, management without UI token
401, `qwen3.8-flash-next` alias 200.

| step (UTC) | change | result |
| --- | --- | --- |
| 10:56 | new image, tokens `off` (attribution only) | healthy 12.4 s after recreate; render diff = image + 2 env + 1 mount |
| 10:56-11:06 | observation | 245 requests, all `master`, 0 `anonymous`, 0 4xx/5xx; probe green |
| 11:07:23 | tokens `on` | healthy 12.3 s; LB direct keyless 401, master 200; public 200 |
| 11:07:44 | Caddy `@goodkey` removed, `caddy validate`, graceful reload | public: master 200, `x-api-key` 200, minted 200, keyless 401, wrong 401, retired path 404, `/health` 404 |
| +5 min | real traffic | 98 requests, 0 4xx, 0 5xx, TTFT p50 1.45 s, cache hit 96.9% (response usage) |

Each LB recreate cost ~9 s of refused/reset connections at Caddy
(11:07:14-11:07:23 for the second; one in-flight chat stream was cut). No
Caddy errors after the switch. Rollback: restore
`docker-compose.yaml.bak-20261020T105552Z-pre-api-tokens` and
`/etc/caddy/Caddyfile.pre-ramjet-auth-20261020T110744Z`, then recreate the LB
with `-p qwen_alias_release_20261003t081601z --env-file
../qwen38_flash_next/.env` and reload Caddy. Never restore the old Caddy-less
gate order: Ramjet tokens `off` behind the new Caddyfile is an open API.

**Usage store sizing** (GPU-free, `examples/usage_ledger_scale.rs`; every
token active every hour of 90 days and every minute of the last day):

| active tokens | JSON v1 RAM | JSON v1 file/min | SQLite v2 RAM | 30d by-token |
| ---: | ---: | ---: | ---: | ---: |
| 10 | +51 MiB | 19 MiB | — | — |
| 100 | +438 MiB | 172 MiB | +24 MiB | 46-81 ms |
| 1000 | +5.1 GiB | 1.7 GiB | +7-25 MiB | 2.0 s → 179 ms (covering index) |

Columnar comparison on randomized realistic data, 31 days: SQLite 33 / 352
MiB (100 / 1000 tokens, ~440 B/row incl. keys and index); zstd rows inside
SQLite ≈2× smaller; Parquet zstd-3 5.4 / 58 MiB (~74 B/row, ~6×). Request log
~413 vs 56 B/row (1M req/day: ~394 vs ~54 MiB/day). 30-day by-token over 1000
tokens: SQLite 95 ms, DuckDB over Parquet 3.7 ms. A first synthetic run that
sent identical requests claimed 133×; that was the data, not the format.
Arrow + Parquet cost ~9 MB of binary and ~48 s of cold dependency build.
Verdict: SQLite ships now; a Parquet cold tier for closed days is the
follow-up. Iceberg is not worth a catalog for one local writer.

## 2026-10-15 — Basalt scale-out shape: 2x2 (two instances on four GPUs)

Follow-up to the entry below, answering whether two Basalt instances (the
only way past its 2-GPU cap) make sense as a shape. `glm53-unc-fp8` was
stopped 06:52:38Z and restarted 07:01:08Z (8.5-minute window using GPUs 0-1
and 2-3); the second instance mirrored the first exactly
(`/prod/basalt/experiment/basalt_config.b.json`, port 8071, `--gpus
device=2,3`, absolute model path). Both loaded in parallel, ready after
352.1/352.2 s (disk-bound, ~506 MB/s shared), 45.0 + 20.8 GiB per instance;
host memory stayed comfortable (107/134 GB used with both running). The LB
was never recreated and b/c served throughout.

Paired single-stream cells (both instances ran the identical salted sequence
simultaneously, salt `ab1015a`, guards `ab-basalt2x-a1/b1`):

| cell | instance A (0-1) | instance B (2-3) | pair aggregate |
| --- | ---: | ---: | ---: |
| 16k cold | 3.14 s / 169.5 | 3.27 s / 211.5 | 381.0 |
| 62k cold | 12.41 s / 189.4 | 12.48 s / 198.5 | 387.9 |
| 125k cold | 25.07 s / 183.6 | 25.21 s / 194.1 | 377.7 |
| 187k cold | 38.58 s / 181.9 | 38.73 s / 195.2 | 377.1 |

TTFT at every size was 1.5-4% above the solo run (prefill ~5.0k vs ~5.1k
tok/s), and decode held at 169-212 tok/s per instance, within the solo range:
two long-generation users aggregate ~377-388 tok/s across four GPUs. The
persistent ~10% A-below-B decode gap is unexplained (identical configs,
symmetric GPUs; A's GPU0 ran ~2C warmer and at lower sampled power) and is
recorded as an observation, not a finding.

Paired c2 each (4 streams box-wide; guards `ab-basalt2x-a2/b2`): A 140.5
aggregate (204.6/234.1 per stream), B 133.7 (227.6/214.6), box 274.1 tok/s
at 1.9k prompts - above the single instance's queued c4 (170.8) because each
instance only interleaves two streams. The 2x2 shape partially offsets
Basalt's concurrency weakness without any batching.

Verdict: the 2x2 shape behaves exactly as the per-engine data predicted -
aggregate is the sum of two independent single-stream engines, with no
cross-instance interference at p1 or c2 and no new host-memory or power
problems. It does not change the 2026-10-14 decision: two slots box-wide, no
KV events, no batch scaling, so still not a fleet engine; it is a viable
shape only for a niche that wants two very fast long-generation streams on
four GPUs at IQ3_S quality. unc came back healthy at 07:22Z; at 07:23:03Z all
three upstreams read 1 and a direct `glm-5.3-flash-uncensored` completion
succeeded. Evidence: `/prod/basalt/experiment/evidence/basalt2x-*.txt`,
guards `ab-basalt2x-*` in `/prod/basalt/guard/`.

## 2026-10-14 (evening) — Matched 2-GPU comparison: Basalt IQ3_S vs Qwen3.8-Flash-Next NVFP4 vLLM TP2 (std and MTP3)

The operator asked what a fairer comparison against Basalt would be and to
run it. Basalt serves a 3.75-bit IQ3_S pack (86,932,948,662 bytes, ~47% of
the 185.5 GB FP8 checkpoint), so the nearest normal-stack quantization is
NVIDIA's NVFP4 release; exact parity is impossible because vLLM has no
k-quant kernels. Basalt caps at two GPUs, so both engines were compared on
two GPUs (Basalt GPUs 0-1 as before; vLLM TP2 on GPUs 2-3). `glm53-unc-fp8`
was stopped for the window (21:42:30Z) and restarted at 22:21:01Z; the shared
`ds4-loadbalancer` was never recreated or single-homed and `glm53sm120-b/c`
kept serving throughout; `glm53-unc-fp8` reloaded in about 23 minutes, all
three upstreams read 1 at 22:50:48Z, and a direct `glm-5.3-flash-uncensored`
completion succeeded at 22:51:03Z. The production Qwen stack (`qwen38_flash_next`,
Swift NVFP4 TP4 pair) was not touched; the comparison checkpoint is
`nvidia/Qwen3.8-Flash-Next-NVFP4` at revision
fc694b54fb0174e0913e6adf86691ef85a4ead47 (`modelopt_mixed` auto-detected,
TP2, 8 GB KV cache -> 500,199 tokens, 1.91x concurrency at 262K).

Every cell came from one salted streaming client
(`/prod/basalt/experiment/perf_match.py`, salt `ab1014a`, temperature 0), so
all long cells are true cold prefills. Basalt used its existing config with
`parallel 1`. vLLM ran twice: the production image
sha256:5f1142f7ceea906a61bc46c76b1f1d562c2d4898f604e1f6cd3620ceafd9ce93
(standard, no speculation) and the Sep-16 nightly
sha256:f1491cb3abc84aca4e319c2b3f3f23644f0d9e19fdb9012c80818d3f30e5a0a0 with
MTP3 (`method=mtp, num_speculative_tokens=3, index_share_for_mtp_iteration`).
All four argv variants passed the image-native
`_check_feature_supported()` preflight on a CPU platform before any GPU use.
Load times: Basalt 364 s (cold), vLLM std 520 s and MTP3 540 s; peaks 74.9 /
77.3 GiB per GPU, no OOM; Basalt stayed at 45.0 + 20.8 GiB (GPU0/1) with all
experts VRAM-resident. All request phases passed their `node06_gpu_guard.py`
runs (`ab-basalt-p1-*`, `ab-qwen-tp2-std-*`, `ab-qwen-tp2-mtp3-*`,
`ab-basalt-cancel-p1-*`, `ab-basalt-p8-*` under `/prod/basalt/guard/`); max
intake 39-40C, max GPU 58C, power caps unchanged (450/600 W).

| cell (2 GPUs each) | Basalt IQ3_S p1 | NVFP4 std TP2 | NVFP4 MTP3 TP2 |
| --- | ---: | ---: | ---: |
| 1k, cold TTFT / decode | 0.73 s / 197.9 | 0.61 s / 75.8 | 0.46 s / 130.0 |
| 1k, prefix-reuse decode | 228.7 | 75.8 | 130.0 |
| 16k cold | 3.10 s / 201.5 | 2.07 s / 75.5 | 2.12 s / 148.3 |
| 62k cold | 11.85 s / 197.4 | 5.30 s / 75.6 | 5.44 s / 134.2 |
| 125k cold | 24.27 s / 190.2 | 10.93 s / 75.4 | 11.13 s / 132.4 |
| 187k cold | 37.07 s / 189.2 | 16.54 s / 75.7 | 16.90 s / 153.8 |
| c4 aggregate | 170.8 (queued) | 227.7 (batched) | 231.1 (batched) |
| c4 per-stream decode | 214.8-228.8 | 65.9-66.0 | 73.6-123.1 |
| c4 worst TTFT | 2.44 s | 0.32 s | 1.02 s |

Basalt's cold prefill is ~5.0-5.3k tok/s at every size (187K: 5.05k), 2.2-3.4x
slower than NVFP4 TP2 (11.1-11.8k), while its single-stream decode is 2.5-3x
the standard NVFP4 and 1.4x MTP3's. vLLM's TTFT wins at every measured
length. MTP3 reproduced the 2026-09-16 TP4 finding at TP2: mean acceptance
length 2.49-2.78 of 4 maximum, per-position acceptance 0.73-0.83 / 0.40-0.55
/ 0.32-0.40 (avg draft acceptance 50-59%); +71% at c1 over standard but flat
aggregate at c4 (231.1 vs 227.7) and a worse c4 TTFT tail (1.02 s vs 0.32 s).
Speculation pays single-stream, not in batch.

Basalt concurrency is strictly negative. With `parallel 8` (8 slots x 32,768
tokens; 419 s reload), c8 took 8.84 s wall at 115.8 tok/s aggregate with
client TTFTs 0.73-8.13 s and per-stream decode 68-180: the slots interleave
rather than batch, about 3.0 GB crossed PCIe during the run (expert traffic),
and c4 at p8 returned 118.2 aggregate, below the p1-queued 170.8. A 16k long
cell at p8 still passed (3.07 s / 206.7). The disconnect probe passed: after
a mid-generation client disconnect the slot returned to idle 0.257 s later
and three follow-up requests ran normally. Contract probes answered /health
200, /v1/models, /props, /slots, and a rich /metrics (slot states, per-request
draft counters, expert-cache stats, hardware temps/power) - more observable
than vLLM's, but still no KV-event stream or prefix identity for the LB to
route on.

Verdict: on equal GPU budgets Basalt is a single-user long-generation engine
that wins decode and loses prefill, batching, and TTFT. Its `parallel` knob
trades per-slot context (262144/N) and lowers aggregate throughput, so it
cannot absorb fleet concurrency, and it exposes no placement signal. Nothing
here changes the earlier decision: not promoted, not wired; kept as the 2-GPU
single-stream reference. The TP2 renders and preflight hooks
(`docker-compose.nvfp4-tp2-{std,mtp3}.yaml`, `candidate-argv-*.json`,
`nvfp4_args_preflight.py`) remain under `/prod/basalt/experiment/` with cell
outputs in `evidence/` and guard journals in `/prod/basalt/guard/`.

Correction to the entry below: its 190k row (20.63 s, ~9.2k tok/s) reused the
125k cell's cached prefix from Basalt's conversation cache. The salted cold
cell above (37.07 s at 187,312 prompt tokens, 5.05k tok/s) is the correct
190k-class number.

## 2026-10-14 — Basalt (Strata fork) first look on GPUs 0-1: Qwen3.8-Flash-Next IQ3_S

[Basalt](https://github.com/jesdga95/basalt) is a local C++/CUDA inference
engine for Qwen3.8-Flash-Next on Blackwell (sm_120): dense weights on one GPU,
an expert tier optionally on a second GPU (`--peer-device`), and the rest in
system RAM or the file. The operator asked for a performance check on the four
GPUs then held by `glm53-unc-fp8`. Basalt uses at most two GPUs, so the test
took GPUs 0-1. The uncensored GLM container was stopped for the window
(19:39:22Z) and restarted at 20:02:21Z; the shared `ds4-loadbalancer` was never
recreated or single-homed, `glm53sm120-b/c` kept serving, and `glm-5.3-flash-uncensored`
was unavailable through the LB for the ~24-minute stop plus its SGLang reload.

Sources: repository `92d9e2f30807ca8bdd65355a01286c76e15f9436`, pack
`Qwen3.8-FN-GSQ-RCO-IQ3_S.basalt` (86,932,948,662 bytes; PPL 2.387, KLD mean
0.177 against the Q8_0 reference, self-distilled MTP drafter). It was built
inside the existing `ramjet/glm53-sm120` image (CUDA 13.0.88, cmake 3.31,
g++ 13.3): 248 targets in about three minutes, no network fetch, binary at
`/prod/basalt/src/bin/basalt`. Serve config (`/prod/basalt/basalt_config.json`):
GPU 0,1; `expert-cache 12288`; `peer-exclusive`; `spec 7`; `kv int8`;
`resident-experts`; `max-context 262144`; `parallel 1`.

The first attempt with `expert-cache auto` failed hard. On 96GB cards the auto
sizing saw 85.76 GiB free and sized the primary cache to all 24,576 experts, so
the peer found nothing and the engine exited 1 with `peer experts: no room or no
expert left for the peer` after a 405 s load (`logs/engine-fail-v1.log`). An
explicit slot budget plus `--peer-exclusive` fixed it: the engine expanded
12,288 to 16,030 primary slots (30.47 GiB) and filled the peer with 8,546
experts (16.37 GiB) — 24,576/24,576 experts in VRAM, 0 in RAM, 0 in the file,
56,155 MiB VRAM free after load. Startup took 170.3 s (dense plus both tiers);
expert pre-fill 62.9 s at 520 MB/s; peer fill 56.2 s. KV cache: 3.9 GiB int8
for 262,144 solo tokens plus 0.3 GiB draft K/V. Decode expert-cache hit rate was
100.0%, with 2-8% of routed experts read over PCIe.

Single stream, temperature 0, streaming client, 64-256 output tokens:

| cell | prompt tokens | TTFT | prefill | decode |
| --- | ---: | ---: | ---: | ---: |
| 1k filler, first (cold) | 1,002 | 0.78 s | — | 189.7 tok/s |
| 1k filler, prefix reused | 1,002 | 0.05 s | — | 220.6 / 227.6 tok/s |
| 16k filler | 15,652 | 3.07 s | ~5.2k tok/s | 199.7 tok/s |
| 62k filler | 62,462 | 11.88 s | ~5.3k tok/s | 198.5 tok/s |
| 125k filler | 124,882 | 24.25 s | ~5.2k tok/s | 244.6 tok/s |
| 190k filler | 190,522 | 20.63 s | ~9.2k tok/s (reused prefix) | 192.5 tok/s |
| c4, 1,952-token prompts, 128 out | — | — | — | 165 tok/s aggregate (queued; `parallel 1`) |

Draft acceptance was 68-71% (133/189 at 1k, 70/99 at 62k). The 190k cell beat
the 125k cell because Basalt's conversation cache retained the 125k solo
prefix; the salted re-run in the entry above measured that cell cold at
37.07 s (5.05k tok/s), so the cold prefill rate is ~5.0-5.3k tok/s from 16k
through 190k, not the 9.2k this cell suggests. The 1k "prefix reused" rows
come from the same conversation cache; only the first row is a cold prefill
at that size.

Same client against the two GLM-5.3 TP2 engines that stayed in production: c1
decode 152.0-160.1 tok/s (medians 155.9 and 157.3), TTFT 0.20-0.23 s at 1k,
c4 aggregate 338.7 / 247.5 tok/s (SGLang batches the four). For context, the
box's earlier Qwen3.8-Flash-Next vLLM TP4 reference was 172.7 tok/s at c1
(2026-08-26 entry). Basalt's 190-245 tok/s single stream sits above both, but
it is a single-request engine serving an IQ3_S-quality pack (KLD 0.177 vs the
Q8_0 reference), not an FP8 checkpoint, and nothing here was exercised through
the LB; the numbers are not comparable to fleet aggregate throughput.

Both request phases ran under `node06_gpu_guard.py` and passed (journals
`basalt-perf-20261013T1955Z.jsonl`, `basalt-depth-20261013T2010Z.jsonl`): max
intake 40C, max GPU 55C, max total power 636 W across eight GPUs; GPU0 peaked at
221 W of its 450 W cap. The shared LB and the running GLM engines were never
recreated. `glm53-unc-fp8` returned healthy at 20:25:19Z (306 GB checkpoint
reload, about 23 minutes); the LB then reported `ramjet_upstream_up=1` for all
three upstreams and a direct `glm-5.3-flash-uncensored` completion succeeded.
Evidence lives on node06 under `/prod/basalt/` (`logs/`, `guard/`,
`basalt_config.json`, sources under `src/`, pack under `models/`).

Not promoted and not proposed for integration: Basalt serves a different model
family with its own conversion and serving tooling, exposes no KV-event or
prefix-cache interface the router could use, and caps at `--parallel 8`. Kept as
a reference point for single-stream speed on this hardware.

## 2026-10-07 — v0.8.0 released: model aliases formalized, LB swapped to a published digest

**Why.** Production had served the locally built `node06-qwen-alias-20261003`
image (source `fix/node06-qwen-model-alias` commits `3c08865`/`bd5746c`, based
on the v0.6.2 line) since 2026-10-03 — code that existed on no remote and in no
release. `main` also carried four unreleased entries since v0.7.0 (2026-09-29).
The release closes both gaps so source, release notes, and the deployed
artifact identify the same build.

**Flow.** The two alias commits cherry-picked cleanly onto current `main`
(PR #312; Drone #767). Local gate on the rebase: fmt clean, Clippy
`-D warnings` clean, 716 Rust unit tests plus integration suites, locked
release build 55.6s, `agentbench validate` valid, 772 Python tests OK. The
release commit (version 0.8.0, dated CHANGELOG with the alias entry,
`rust_deps_image.py --update`) failed Drone #769 only on the Dockerfile OCI
version labels, which `--update` does not touch; fixed and re-validated
(#770). Main pipeline #771 (7.5 min, including the content-keyed
dependency-image rebuild and both app publishers) published
`rust-cad744e@sha256:fe432bbc…` and
`companion-rust-cad744e@sha256:48c0aca7…`, both labeled 0.8.0/cad744e.

**node06 deploy.** The published LB digest was pulled on the box (not a local
campaign build). Under `/run/lock/ramjet-node06-deployment.lock`: preflight
confirmed the live image was the expected `sha256:8197c573…`, the rendered
baseline-vs-candidate diff was exactly the one image line, and the LB-only
recreate (`--no-deps ds4-loadbalancer`, project
`qwen_alias_release_20261003t081601z`, protected `--env-file` from the
container's own labels) reached `/health` 200 in 3s. Two earlier lock attempts
aborted safely before mutation: the first restored the Compose backup after a
wrong not-image-only assertion, and the second died silently after `sed`
because `set -e` treats `grep -vc`'s zero-match exit as failure — the on-disk
candidate was already render-verified image-only, so the third attempt only
had to confirm and recreate. Engines were never touched: glm53sm120-b/c keep
their 2026-09-25 start times, glm53-unc-fp8 its 2026-10-07 one, restarts 0.

**Verification.** `ramjet_upstream_up` 1 for all three upstreams. Smoke
requests (8 output tokens each): `qwen3.8-flash-next` → upstream 0 with
canonical response model `glm-5.3-flash`; `glm-5.3-flash` → upstream 0;
`glm-5.3-flash-uncensored` → upstream 2. No WARN/ERROR in LB logs after the
swap. No sustained benchmark gate was run: the alias routing is the exact
code qualified on 2026-10-03, and live traffic is the ongoing watch.

**Tag and promotion.** Annotated `v0.8.0` on deployed merge commit `cad744e`;
tag pipeline #774 promoted `v0.8.0`/`companion-v0.8.0` with digests identical
to the qualified builds. GitHub release notes published with both digests.
README quickstart and all eight deployment Compose `LB_IMAGE` defaults
promoted to `v0.8.0@sha256:fe432bbc…`. Rollback: the pre-swap Compose is
preserved on-box as `docker-compose.yaml.bak-v080-release-20261007` and the
previous image (`sha256:8197c573…`) is retained in node06's image store;
restoring both under the same lock is the rollback path. The last published
fallback is `v0.7.0@sha256:dca02863…`.

## 2026-10-07 — keeping short prompts off a slow 1M lane does not pay on two replicas

**Question.** On 8x H200 running DeepSeek-V4.1-Flash with DSpark as 2x TP4,
one replica serving a 1M context decodes 75 tok/s per stream at 16 streams
against 189 for a 262k replica. Should short prompts stay off it?

**Method.** One 262k replica plus one 1M lane replica
(`RJ_ROUTE_LONG_PROMPT_BYTES=1000000`), same engines throughout, only
`RJ_ROUTE_LONG_PROMPT_SHORT` changed between cells. `agent_swarm_bench.py`,
300s cells after a 60s warm-up, fresh prompt text per cell. Agent turns/min:

| short-prompt policy | 16 devs | 32 devs | 64 devs | session stickiness |
|---|---:|---:|---:|---:|
| `shared` | **123.6** | **181.8** | **230.7** | 0.86-0.93 |
| `exclusive` | 109.1 | 143.3 | 147.6 | 1.00 |
| load-based `avoid` | 117.1 | 170.8 | 211.6 | 0.53-0.60 |
| two 262k replicas, no lane | 131.4 | n/a | 276.2 | |

**Result.** `shared` won at every load, latency included. `exclusive` puts all
short traffic on one replica and halves the node's capacity for it. `avoid`
(stay off the lane until the protected replica is busier by a margin) moved
sessions by load alone, broke prefix stickiness, and re-prefilled.

**Decision.** `shared` stays the default. `exclusive` ships for fleets where one
lane sits beside several protected replicas, with the lane as a failover tail.
`avoid` was dropped; a version that keeps warm sessions in place and steers only
cold work is untested.

## 2026-09-30 — ramjet vs NVIDIA Dynamo 1.5.0 KV router on GLM-5.3, one 8x H200 node

**Question.** On the `deploy/glm53_h200` engine config (TP8 + DP8 attention,
DeepEP, FP8 KV, MTP 1/1/2, 32GB/rank HiCache, rank 0 on NUMA node 1), how does
Dynamo's KV-event router compare with ramjet's per-rank prefix affinity? No
node06 work.

**Method.** One fresh VM, weights from a shared volume, and four arms run in
sequence:

- Dynamo 1.5.0 (`ai-dynamo/sglang-runtime:1.5.0`, bundled SGLang 0.5.18), with
  frontend `--router-mode kv`, per-rank ZMQ KV events and file discovery.
- The same with `--router-kv-overlap-score-credit 2.0`.
- ramjet v0.7.0 on the same SGLang 0.5.18, launched directly.
- ramjet on SGLang 0.5.20 + `hrrn`.

Cells were the agent swarm at 32 and 48 developers, 600s after a 120s warm-up,
seed `swarm-v1`, one run per cell, Dynamo first. Every arm passed the tool-call
smoke. The ramjet arms also passed the HiCache reload gate; Dynamo does not
forward `routed_dp_rank`, so the gate cannot pin a rank through it.

| arm | devs | turns/min | prompt tok/s | cache | TTFT p50/p90 s | TPOT p50 ms |
|---|---|---|---|---|---|---|
| Dynamo | 32 | 73.0 | 50.0k | 85.0% | 2.06 / 7.73 | 71 |
| Dynamo, credit 2.0 | 32 | 69.7 | 47.1k | 83.4% | 2.36 / 5.89 | 78 |
| ramjet, SGLang 0.5.18 | 32 | 88.9 | 63.9k | 92.4% | 1.53 / 8.71 | 52 |
| ramjet, SGLang 0.5.20 | 32 | 95.9 | 69.3k | 92.4% | 1.28 / 7.50 | 48 |
| Dynamo | 48 | 77.3 | 48.6k | 84.7% | 2.92 / 19.98 | 107 |
| Dynamo, credit 2.0 | 48 | 82.5 | 53.2k | 84.9% | 3.01 / 19.20 | 102 |
| ramjet, SGLang 0.5.18 | 48 | 99.5 | 67.3k | 91.7% | 2.88 / 20.48 | 73 |
| ramjet, SGLang 0.5.20 | 48 | 102.8 | 71.2k | 92.0% | 2.99 / 20.32 | 66 |

No request failed and no Xid occurred.

**Result.**
- On the identical engine, ramjet did +22% and +29% turns/min at the same TTFT.
  The SGLang 0.5.20 + `hrrn` upgrade added a further +8% and +3%.
- Dynamo's cache hit stayed at 83-85% against 92%. The extra re-prefill shows
  as 37-47% slower decode.
- Neither rank blindness nor a block-size mismatch explains the gap. Dynamo
  spread requests evenly across ranks (87-131 per rank in the first cell), saw
  host-tier blocks in 19% of decisions, and registered the engine's 64-token
  pages.
- Doubling the overlap credit did not raise hits, but gave the best TTFT p90
  (5.89s at 32).
- The cause of the gap is unresolved.

**Setup notes.**
- Dynamo's image runs as a non-root user and could not write `/root/.cache`;
  run it `--user root`.
- SGLang 0.5.18 fails the NUMA bind for node 1. This affected both 0.5.18 arms,
  not the 0.5.20 arm.
- One tuned-Dynamo start timed out when one rank's weight load stalled on the
  shared volume; the retry was clean.

**Caveats.** Single runs, fixed order, one node, one model and one workload.
Nothing here measures multi-node behaviour, router replicas, a shared Mooncake
tier or disaggregation, which is where Dynamo's design is aimed. Write-up:
`docs/blog/2026-09-30-ramjet-vs-dynamo.md`.

## 2026-09-29 — GLM-5.3 (753B FP8) on 8x H200: DP-rank pinning and a host KV tier more than double one node

**Question.** Can the full `zai-org/GLM-5.3` FP8 checkpoint (753B, revision
`aca966e4`, 755.7GB) be served from one 8x H200 VM at a throughput and latency
worth selling, and which engine layout does it? No node06 work; the
deployment is `deploy/glm53_h200`.

**Method.** The same open-loop coding-agent fleet as the Flash entry below
(`bench/agent_swarm_bench.py`, seed `swarm-v1`, fresh salt per cell), through
ramjet unless marked direct. Cells ran 300s at 16 developers and 600-900s
above, after 60-180s warm-up. Mean prompts were 34-43k tokens, maximum 115k.
Three VMs of the same type were used in sequence and in parallel. The
16/64-developer baseline reproduced across the first two within 1-3% turns/min
(72.7 vs 71.9 and 45.9 vs 46.9). The 32/48-developer DeepEP cells ran on the
third, which repeated DeepEP at 16 and 64 developers for calibration. It
matched the second VM within 2.5% at 16 (75.0 vs 73.2 turns/min) but ran 10%
faster at 64 (104.6 vs 95.1) with near-identical latency. With one cell each,
treat differences under 10% between VMs at high load as unresolved. Every
engine passed a tool-call smoke before measurement,
and every HiCache engine passed a host-reload gate first. That gate floods the
rank until an 86k-token prompt is evicted to host memory, then checks recall
and a typed tool call from 86,144 host-reloaded tokens. No request failed in
any cell.

**Fit.** Weights take ~94GB per GPU at TP8 and 103.9GB under DP8 attention,
which replicates the attention weights per rank. KV is the constraint:

| layout | KV tokens |
|---|---|
| TP8, BF16 KV, TileLang DSA | 353k, replicated on every GPU |
| DP8 attention, FP8 KV (`fp8_e4m3`, FlashMLA DSA) | 1.55M (193,472 per rank) |
| DP8 + DeepEP + 32GB/rank HiCache | 1.36M on device (170,048 per rank) + host tier |
| DP8, no DeepEP, + HiCache ("tuned") | 1.65M on device (206,848 per rank) + host tier |
| vLLM v0.30.0 TP8 + DCP8, `fp8_ds_mla` | 4.8M, one shared copy |

FP8 KV is valid for this model on SM90; the Flash entry's BF16-only finding
is specific to GLM-5.3-Flash's attention.

**Layout and routing.** TP8 collapsed at 64 developers (29.6 turns/min, TTFT
p50 94s, 59% cache). An IMEX fabric channel made no difference (16 devs 52.5
vs 60.7, 64 devs 30.4 vs 29.6, single cells). DP8 attention with the official
H200 recipe (DeepEP EP8, FP8 KV, MTP 1/1/2, mem 0.85, 32k chunks, `hrrn`)
fixed capacity but, with SGLang placing requests itself, scattered each
session over private per-rank caches: 43.0 turns/min at 16 developers, 65.6%
cached. Listing each rank as a ramjet upstream (`RJ_UPSTREAM_DP_RANKS`, #299)
with `relative` affinity kept 94.5% of turns on their rank:

| 16 developers | TP8 BF16 | DP8, SGLang placement | DP8, ramjet per-rank |
|---|---|---|---|
| turns/min | 60.7 | 43.0 | **72.7** |
| cache hit | 89.5% | 65.6% | **92.8%** |
| TTFT p50 / p90 | 0.83 / 4.4s | 2.6 / 5.0s | **0.76 / 1.7s** |

At 64 developers pinning still led (45.9 vs 42.0 turns/min, 71.8% vs 56.6%
cached), but the device pools overflowed.

**Host KV tier.** A 32GB-per-rank HiCache tier (`write_through`,
`page_first`, `kernel` I/O) doubled the overflowing cell: 95.1 vs 45.9
turns/min, 66.7k vs 27.7k prompt tok/s, 91.8% vs 71.8% cached, TTFT p90 46s vs
67s. On an idle rank, an 86k-token context reloaded from host in 0.8-1.0s
against 11-16s cold. It is neutral when everything fits (73.2 at 16).

**Load curve** (all DP8 + ramjet per-rank + HiCache; prompt kilo-tokens/s;
TTFT p50/p90 seconds; share of turns with TTFT ≤5s):

| developers | DeepEP turns/min | prompt k/s | TTFT | ≤5s | no-DeepEP "tuned" turns/min | prompt k/s | TTFT | ≤5s |
|---|---|---|---|---|---|---|---|---|
| 16 | 73.2 | 44.5 | 0.84 / 1.7 | 99.6% | 62.7 | 35.6 | 1.06 / 2.0 | 100% |
| 32 | **98.2**† | **70.9**† | 1.27 / 7.0 | 85% | 87.6 | 62.2 | 1.45 / 4.9 | 90% |
| 48 | **108.5**† | **77.0**† | 2.77 / 17.5 | 61% | 101.2 | 67.3 | 1.69 / 10.5 | 80% |
| 64 | 95.1 / 104.6† | 66.7 / 73.9† | 11.4 / 46.1 | 26% | 101.3 | 69.4 | 6.6 / 30.8 | 45% |
| 96 | 101.7 | 65.2 | 18.6 / 80 | 13% | 106.3 | 65.7 | 14.4 / 60 | 26% |

The "tuned" arm drops DeepEP for the all-gather MoE path and adds the
Q8KV8/`SGLANG_DP_USE_GATHERV` switches, NVLS, and decode graphs capped at 32.
That gains 22% KV per rank but costs compute. Its 0.88/64k-chunk form
OOM-crashed; the table is at 0.85/32k. Raising max running requests from
128 to 256 (32 per rank) changed nothing: 98.0 and 99.4 turns/min at 48 and
64 developers, same TTFT.

† DeepEP at 32 and 48 developers, and the second 64-developer value, ran on
the third VM; every other cell ran on the second. DeepEP's light-load lead
over "tuned" (73.2 vs 62.7, same VM) is solid. Its 7-12% lead at 32-48 is
within the unresolved cross-VM spread. "Tuned" has the lower TTFT tail from
48 developers up.

**vLLM DCP8.** vLLM v0.30.0 with decode context parallelism (`ag_rs`; GLM
rejects the default) keeps one shared 4.8M-token pool with no pinning: 65.1 /
92.3 / 86.7 turns/min at 16 / 64 / 96 developers. It had the tightest
64-developer tail (TTFT p90 18.3s) and the fastest light-load decode (TPOT p50
21ms), but saturated earlier than SGLang. Its host offload and 128 max
sequences are untested. The SGLang DCP patch stack (#39330/#39638/#39639)
needs `ServerArgs` fields newer than v0.5.20 and was abandoned after two
backport attempts.

**Host fault.** Four Xid 94 events across two VMs, always with HiCache on,
were not GPU faults. A plain pinned-memory copy loop, with no SGLang,
reproduced them in ~40s on any GPU against NUMA node 0's memory, and ran clean
against nodes 1 and 3. A pagemap census tied them to pages in the sub-4GiB
32-bit BAR window (PFN `0x90000-0xBFFFF`). The host's PCIe switch ports had
ACS disabled and the guest has no vIOMMU, so DMA to those addresses was routed
peer-to-peer inside the switch. ECC counters stayed zero throughout, which
also corrects the Flash entry's "contained SM ECC error" reading. A host-side
ACS change was retested at 10:12 UTC and still faulted in 73s, so every engine
keeps rank 0's memory on node 1 (`--numa-node 1 1 2 3 4 5 6 7`). That makes
node 1 hold two host pools, hence 32GB per rank.

**Economics.** At OpenRouter's blended GLM-5.3 rate (~$0.27 per million prompt
tokens, which already folds in its cache mix and output), full utilisation
yields about $60/node-hour for tuned at 32 developers (TTFT p90 4.9s) and $64
at 48 (p90 10.5s); DeepEP on the third VM gave $68 at 32 (p90 7.0s) and $74 at
48 (p90 17.5s). The morning's
DP8 baseline at 64 developers was $27. Market H200 rental is roughly
$24-36/node-hour. DeepEP at 48 developers is 34.7M prompt tokens per
GPU-hour.

**Decision.** `deploy/glm53_h200` pins DP8 + DeepEP + FP8 KV + MTP 1/1/2 +
`hrrn` + 32GB/rank HiCache, with rank 0 on NUMA node 1. ramjet v0.7.0 lists
all eight ranks with `relative` affinity and the per-rank generation probe
(#300). The probe was not active during these cells; it is on because a
wedged rank still answers `/health`. "Tuned" (`GLM_MOE_A2A_BACKEND=none`
plus its switches) is the alternative for a tail-latency target at 48+
developers. Size admission at 32-48 developers per node, depending on the
TTFT target; past that, throughput is flat and only latency grows. Drop the NUMA remap only after a host
passes the node-0 copy test with the census covering the BAR window.

## 2026-09-28 — GLM-5.3-Flash FP8 on 8x H200: routing, engine and host qualification

**Question.** How should GLM-5.3-Flash be served on an 8x H200 host behind
ramjet for coding-agent traffic, and what limits it? Direct engine cells,
then an open-loop coding-agent fleet (`bench/agent_swarm_bench.py`, #295),
on `zai-org/GLM-5.3-Flash` FP8 `eb9eb208` with SGLang v0.5.20. No node06
work; the deployment is `deploy/glm53_flash_h200`.

**Topology.** Two TP4/EP4 replicas behind ramjet against one TP8/EP8 engine on
the same GPUs. Random prompts without reuse are within ±10% either way. With
prefix reuse the split fleet wins: 1,420 vs 1,171 output tok/s (+21%) when the
cache fits and 356 vs 232 (+54%) past it, and 194-249 vs 194 turns/min on the
64-developer swarm, because two schedulers prefill in parallel.

**Routing.** v0.6.2 prefix routing was barely better than load-only (63% vs
53% session stickiness): every harness prompt exceeded the 64KiB affinity cap.
`RJ_ROUTE_AFFINITY_BASIS=marginal` (#294), replicated in reverse order:
243/249 vs 197/194 turns/min, TTFT p90 3.2-3.3s vs 5.3-5.5s, p99 6-7s vs
11.3s. Offline replay reproduced the live router exactly and found little
cap/alpha headroom left. Ramjet also reused pooled connections the engines'
5s uvicorn keep-alive had closed (#296): 10 `protocol` failures became 0.

**Engine.** EAGLE MTP 3/1/4: +56/31/15% output at c1/c16/c64, +9% swarm
turns/min and -20% turn e2e p90/p99, 2x TTFT. `--enable-mixed-chunk`
OOM-crashed a replica (rejected); adaptive MTP failed graph capture with the
default table and measured no gain with {0,1,3} (rejected).

**Capacity.** At 96 developers the working set outgrew the device pools:
150 vs 269 turns/min at 64. A 48GB-per-rank HiCache tier restored 223 and
passed the agent protocol corpus. The larger limit was host-side: one SGLang
tokenizer process saturates at ~0.2s per 100k-token prompt. Per replica at 48
developers, 1 tokenizer worker gave 108 turns/min and TTFT p90 15.3s; 4
workers with a 60s uvicorn worker health check gave 212 and 3.2s with no
failures (the 10s default killed busy workers and dropped requests; 8 workers
matched 4). `/health` generation was disabled because it queued behind load
and failed ramjet's probes. The final-config fleet run at 96 developers is
inconclusive: 6.6 minutes in, GPU 0 raised Xid 94 (contained uncorrectable SM
ECC error), NCCL reported an invalid peer access, and replica A hung until
SGLang's 300s scheduler watchdog. The two per-replica runs at 48 developers
each (212 and 208 turns/min) put the fleet at roughly twice its earlier
96-developer throughput; that is an estimate, not a fleet measurement.

**Liveness gap.** With `/health` no longer generating, the hung replica still
answered 200, and prefix affinity kept its sessions pinned there: 60 requests
hung until the client's 900s timeout with no ramjet failover. Ramjet needs a
stall signal of its own (for example, no first byte from one replica while its
peers stream) before a non-generating health check is safe in production.

**Host.** No GPU throttling (1980MHz, 490-590W of 700W, PCIe Gen5 x16, clean
NVLink). The VM exposes two sockets as eight NUMA nodes (GPU i on node i);
without `CAP_SYS_NICE` SGLang skipped its NUMA bind and each replica's pinned
host tier sat on the opposite socket. Fixed with `SYS_NICE` and `--numa-node`;
no throughput change was measurable past the capacity cliff.

**Decision.** `deploy/glm53_flash_h200` carries all of the above as defaults
with a fail-closed validator. For node06: set `RJ_ROUTE_AFFINITY_BASIS=marginal`
after a journal replay, and check its SGLang GLM replicas for single-tokenizer
saturation and generating `/health`.

## 2026-09-27 — Swift reasoning-task performance against the prior Qwen A

The [Swift NVFP4 model card](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4)
claims faster completed reasoning tasks through fewer thinking tokens. The
2026-09-26 fixed 256-token decode benchmark measured per-token throughput and
could not test that claim. This follow-up measured answer time, actual
`usage.completion_tokens_details.reasoning_tokens`, and answer correctness on
two AIME 2026 problems. The pinned source is `MathArena/aime_2026` revision
`d2de22f3c656b4f56cf8981212186377d1e23bc3`; the two-question corpus has
SHA-256 `3b2a7a24a6b0597c2e160fabd8a49d829c3925f70f34609b15d99fd4c3ee45a9`.

Both engines served the unchanged `qwen3.8-flash-next` ID through the same
vLLM image on GPUs 0–3, with 450 W power caps left on. Each request used
`reasoning_effort=xhigh`, temperature 0, top-p 1, seed 7, a 32,768-token cap,
and a direct loopback endpoint. Swift ran from the deployed NVFP4 checkpoint;
the earlier NVIDIA NVFP4 checkpoint was temporarily recreated from the exact
rollback Compose. The baseline was warmed with problem 12 before its timed
pair. Every listed answer finished normally and matched the numerical key.

| AIME 2026 problem | Prior Qwen A: time / thinking tokens | Swift 1.5: time / thinking tokens | Swift time gain |
| --- | ---: | ---: | ---: |
| 10 | 408.572 s / 30,232 | 394.734 s / 29,333 | 1.04× |
| 12 | 257.095 s / 18,689 | 81.520 s / 5,507 | 3.15× |
| **Two-task total** | **665.667 s / 48,921** | **476.254 s / 34,840** | **1.40×** |

Swift used 28.8% fewer thinking tokens across the pair. The benefit varied:
about 3.0% fewer on problem 10 and 70.5% fewer on problem 12. One separate
Swift pilot on problem 15 hit a 16,000-token cap without an answer; it is
retained as a capped outcome, not counted as completed-task speed. The selected
pair is small and was chosen after pilots, so it does not reproduce the
publisher's BF16, temperature-1, many-question claim of 1.8× overall speed or
establish a population-level speedup. The baseline container's timed JIT log
was not retained across its recreate, so its first measured problem may
include first-use compilation; problem 12 followed an exact-problem warmup.

Every request-generating phase ran under `node06_gpu_guard.py`; the selected
Swift pilots, baseline warmup and measurement, and post-restore smoke passed
their guards. The capped pilot exited nonzero for its truncated answer. The
baseline measurement reached at most 40°C intake and 63°C
GPU temperature, with peak power below 38% of the 450 W cap. The common
deployment lock was held, the shared LB and GLM containers were never
recreated, and Swift was restored automatically afterward. Final state:
4/4 LB health, pinned Swift revision running with zero restarts, 450 W caps
still active, and 5/5 guarded agent/tool cases passed through the LB. Owner-only
evidence is under
`/home/luke/inference/qwen38_flash_next/.experiments/20260926T2100Z-swift15-reasoning/`.

## 2026-09-26 — Swift 1.5 Qwen3.8-Flash-Next canary and Qwen A rollout

The operator confirmed rights under the Swift and Qwen licenses and selected
Qwen on GPUs 0–3 for a maintenance interruption. GLM B/C, KEV, and the shared
`ds4-loadbalancer` remained running; the LB was never recreated or single-homed.
The tested checkpoint is `ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4` at exact
revision `3ff0520224f264a2d0ac4ab56ece8f2f13aadb38`. The 98-file selected
payload totals 186,458,010,084 bytes and passed the pinned full-file manifest
verification (SHA-256 `de956cabfc92ef5cd382e2557d03aa22d25fb57be3fe9048ed844d6863800287`).
The engine image remained `sha256:5f1142f7ceea906a61bc46c76b1f1d562c2d4898f604e1f6cd3620ceafd9ce93`.
An offline ModelOpt parser and exact candidate argument preflight passed before
the first GPU mutation. All windows held `/run/lock/ramjet-node06-deployment.lock`,
used owner-only evidence, and automatically restored NVIDIA Qwen A on failure.

The isolated canary used GPUs 0–3, direct loopback port 8043, and the unchanged
client model ID `qwen3.8-flash-next`. Agent/tool cases passed 5/5; seven
session/context turns passed, including synthetic 32K and 128K recall; the
image smoke test passed. The admitted Swift shape uses standard decoding,
16 GB GPU KV cache per rank (1,191,078 tokens reported), 16 sequences, and
4,096 batched tokens at a 262K maximum context. The prior NVIDIA A recipe had
40,190,174,004 bytes KV, 64 sequences, and an 8,192-token batch cap; the
smaller Swift limits are an explicit capacity tradeoff.

| Direct 256-token code workload | NVIDIA A baseline | Swift canary |
| --- | ---: | ---: |
| c1, 3/3 requests | 74.5 output tok/s | 74.8 output tok/s |
| c8, 24/24 requests | 469.3 output tok/s | 474.5 output tok/s |

The first two Swift c8 attempts measured 475.5 and 475.6 output tok/s but had
first-use Triton JIT warnings inside their timed intervals. The admitted final
run explicitly warmed the identical c8 workload under a thermal guard, then
measured a separate 24/24-request interval with reconciled native counters,
249.9 ms p95 TTFT, and no JIT warning in its exact timestamp window. The final
guard passed with maximum 40°C intake, 56°C GPU temperature, and 29.51% of the
450 W GPU power limit. GPUs 0–3 were already capped at 450 W (600 W default);
the largest observed draw was about 133 W per GPU, so the cap was left enabled
throughout testing and after deployment. These fixed-length throughput values
alone do not test the publisher's reasoning-token claim; the matched
completed-task follow-up is recorded above.

After the baseline returned to 4/4 health, canonical Compose SHA-256
`9f81085ccaf2b385d32a58ae12aaf6fdfe2e7991b831fe6c6dca193dfbc7054e`
recreated only `qwen38flashnext-a` with Swift. Production direct health, model
mount/revision, and 5/5 guarded agent/tool cases passed. The direct endpoint
and shared LB both advertise `qwen3.8-flash-next`, and LB health returned to
4/4. A separate guarded 5/5 agent/tool run through that LB passed. GLM B/C
and LB container identities did not change; Qwen A restart count
is zero. The original NVIDIA Compose is retained as an owner-only rollback
backup at `/home/luke/inference/qwen38_flash_next/.experiments/20260926T1930Z-swift15/baseline-compose-backup.yaml`.
The canary, guarded journals, and production smoke evidence are under that
directory; the clean c8 interval is under sibling
`20260926T2021Z-swift15-c8-final`.

## 2026-09-26 — GLM snapshot ROI: retention beyond the GPU would recover 0.44% of prompt tokens

**Question.** Would CPU/NVMe-backed KDA snapshots that outlive GPU residency pay
for themselves? Answered offline from the route-journal archive; no GPU work.

**Method.** `bench/snapshot_roi.py` links each GLM turn to its predecessor via
the served-block ages in journal v11+ (97% match a predecessor finish within
±1ms) and credits the predecessor's engine-reported prompt as the prefix a
snapshot would have supplied, per retention horizon. 30,557 requests on
`glm53sm120-b`/`-c`, 2026-09-12 to 2026-09-26, excluding the 07:00-07:13
synthetic lane replay.

**Result.** Engines served 98.58% of 3.44B prompt tokens from cache. Infinite
retention on either replica would add 0.44% (15.3M tokens, 380 GPU-s/day); 75%
of that needed <5 min and 94.5% <30 min, i.e. device-pool thrash, not idle
expiry. After the 2026-09-25 cap-2 + HiCache rollout: 0.025% same-replica,
0.125% any-replica. Of 28,848 linked turns 131 came back after >1h and 115 of
those still hit. Snapshots that would actually be reused peak at 16 GB; a blind
24h-7d TTL tier would need 0.5-1.3 TB. Verified geometry: 81.3 MB of KDA state
per replica plus 15.85 KB/token of KV+draft KV, so KV dominates past ~5k tokens.
Restore would be ~9x faster than prefill; volume, not unit economics, is what
is missing.

**Decision.** A (little benefit): no snapshot tier. Full report:
`docs/glm_snapshot_roi.md`. Re-run weekly against the archive.

**Also found.** node06's installed journal collector rejected v12 from the
v0.6.2 LB rollout onward (19 hours uncollected). Reinstalled from `main`
(old copy `route_journal_archive.py.v11-backup-20260926`) and recovered the
stopped container `bb2d425b7967` by ID (2,843 records).

## 2026-09-26 — long-prompt lane turned off: two long conversations do not fit one replica

**Replay.** Through the live LB (lane on), two synthetic conversations started
at ~279k tokens and grew by 4k tokens a turn, alternating with six 20k-token
agent sessions that grew by 1.5k a turn, six rounds, `max_tokens=1`, under
the thermal guard. The lane sent both long conversations to `glm53sm120-c`.

| turns 3-6 | cached | time per turn |
|---|---|---|
| long1 / long2 (287k-299k tokens) on C | 135k-166k | 23.4-30.2s |
| agents placed on C by affinity (agent1, agent4) | 0 every turn | 3.8-4.6s |
| agents on B (agent2, 3, 5, 6) | 99.3-99.4% | 0.42-0.45s |

Two ~290k-token conversations need ~580k tokens of KV and C holds 499,968, so
the token pool (not the snapshot pool) became the limit and the lane made the
long conversations and everything else on C evict each other. Ordinary routing
would place the two conversations on different replicas.

**Production (all LB traffic, route journal).** Requests with prompts of at
least 150k tokens: 946 in the 89 h before the 2026-09-25 rollout had 7.4% cold
(<50% cached), 67 waits over 30s and p99 TTFT 79.8s; 379 in the 14.5 h after
had 1.1% cold, 3 over 30s and p99 27.4s. 8k-150k-token requests: 5.3% cold and
70 waits over 10s in 12,747 before; 3.1% cold and 1 over 10s in 514 after. The
after window is short and quiet and did not appear to contain two concurrent
long conversations; in the 21-25 Sep Helix records two sessions of at least
150k tokens were active together in 82 of 522 active minutes.

**Decision.** `RJ_ROUTE_LONG_PROMPT_BYTES` now defaults to 0 in
`deploy/qwen38_glm53_kev`. The GLM per-path snapshot cap already prevents one
long prompt from evicting other sessions. The lane code stays as an opt-in.

## 2026-09-25 — v0.6.2 released: GLM cache settings on both replicas, long-prompt lane live

**GLM rollout.** From the merged canonical file (SHA-256 `8c2e04eb…`), C then
B were recreated with `node06-engine-rollout.sh` under the thermal guard and
deployment lock while the peer served. Recreate to ready took 1,003-1,012s per
engine; both have zero restarts and run image `sha256:899fe8eb…`. Host
MemAvailable is 38.8GB with HiCache pinned on both engines (53.7GB before).

**LB.** Drone #699 published `rust-962b7b2@sha256:53047a81…` (0.6.2 labels,
release revision) in 473s, including a cold dependency-image rebuild (236s).
`deploy/qwen38_glm53_kev/node06-rollout.sh` qualified a canary on the
alternate ports and replaced only the LB. Rendered baseline vs candidate
differed only in the image and the two `RJ_ROUTE_LONG_PROMPT_*` variables.
`/health` reported 4/4, and there were no LB errors or 5xx. A 654KB (233,551-token) request went
through the lane to `glm53sm120-c` (`ramjet_route_long_prompt_total{outcome="lane"}`),
and a short request went to B. Two real long prompts followed it into the lane
within minutes. Main build #697 (the GLM merge) failed only on the known
`kv_transport::stalled_replay_has_a_bounded_drain_window` runner-starvation
race; it passed 5/5 locally and on #699. Tag pipeline #700 promoted
`v0.6.2`/`companion-v0.6.2` with identical digests. Rollback container:
`ds4-loadbalancer-rollback-20260925T151249Z` (systemone-6b025f7).

**Helix end-to-end (Dubai broker intake suite, 11 cases).** Per-session
LLM-call records via `/api/v1/agents/<app>/llm-calls?session=`:

| run | engines | hit (all) | first large call | TTFT p50 / p90 | pass |
|---|---|---|---|---|---|
| before | B only, old config, cache warm 8 days | 91.7% | 90.5% | 1.18 / 2.35s | 10/11 |
| after, just restarted | B+C, new config | 84.8% | 76.5% | 1.20 / 3.57s | 8/11 |
| after, warm | B+C, new config | 93.1% | 98.9% | 1.10 / 2.17s | 9/11 |

The just-restarted run is cold by construction: each engine's first session got
0%. The suite runs its sessions seconds apart, so it never saw the long-prompt
evictions this change fixes; the isolated probes above measure those. Pass-rate
changes are not attributable to the engine: another operator re-applied the
broker prompt at 15:06 UTC between the before and after runs, adding
final-step declaration content. `submission-gate` now fails 3/4 on the
jargon rule (the reply says "session") while the judge accepts the behaviour.
`owner-needs-second-role` fails in every run, including before.

## 2026-09-25 — GLM-5.3 prefix cache was bounded by linear-attention state slots, not KV

**Symptom.** Helix bot sessions on `glm-5.3-flash` saw 0-cached first and mid
calls (8-10s recomputes at 40-50k tokens, one 68s stall). Each coincided with a
~310k-token prompt from another bot.

**Cause.** GLM-5.3 is hybrid; SGLang's `UnifiedRadixCache` can resume a prefix
only at a node holding a saved linear-attention state. Every 6,144-token
prefill chunk stores one (`cache_unfinished_req` -> `_alloc_mamba_slot`) in a
28-slot pool (`--max-mamba-cache-size=28`, ~38MB/slot/GPU) evicted LRU, and
running requests hold ~4 slots each (max `mamba num` 16 at 4 running over nine
days of logs). A 310k prompt (~51 chunks) therefore swept every other state
while the 500k-token fp8 KV pool had room: engine B cached a 49,152-token
prefix at 12:31:59, the 313k prompt arrived at 12:33, and the prefix was cold
at 12:35:04. More KV space, or a smaller checkpoint, cannot help; NVIDIA's
official GLM-5.3-Flash NVFP4 (190.4GiB of safetensors) is about 25GiB larger than the
running W4A16 checkpoint (165.8GiB).

**Change.** On C only, isolated from the shared LB by a private Compose network
while B served, under the thermal guard and the deployment lock:

1. `--mamba-max-states-per-path` (keeps tail, forks, and the deepest states).
2. Derived image `sha256:899fe8eb…` (`Dockerfile.swiglu-clamp`, 7.75s build):
   the pinned SGLang runner and FlashInfer 0.7.0 dispatch dropped GLM-5.3's
   `swiglu_limit = 10.0` before the SM120 W4A16 routed-expert kernel, which
   already implements the clamp.
3. HiCache (`--hicache-size=4`, write-through): per rank 308,288 KV tokens
   (1.95GB) plus 1.57GB of states; host MemAvailable fell 53.7 -> 45.6GB.

`bench/prefix_eviction_probe.py` (salted synthetic 20k-token sessions, max_tokens=1):

| probe | baseline C | cap 4 + clamp | cap 2 + clamp + HiCache |
|---|---|---|---|
| 6 sessions, one 308k prompt, re-query | 0/6, 3.35s each | 6/6 at 99.6%, 0.15-0.30s | - |
| 12 sessions, cyclic re-query | - | 0/12 (LRU thrash) | 12/12 at 99.2%, 0.15-0.30s |
| 14 sessions, recall a code (`bench/prefix_recall_probe.py`) | - | - | 11/14 restored from host at 0.43s; 14/14 exact |
| 16 sessions (exceeds host KV) | - | - | 5/16 hit (one partial); 16/16 exact |

Cap 4 leaves ~24 free slots / 4 = ~6 sessions; cap 2 doubles that, and the
host tier adds 2-3 sessions plus 0.43s restores. HiCache backed up KV and state
pools (`hicache_backup_tokens_total`) and dropped 274,944 KV tokens as
write-through-unbacked evictions under the cyclic stress (lost cache, not
correctness).

**Correctness and speed.** Full GSM8K test split (1,319, temperature 0,
`reasoning_effort=low`, `bench/gsm8k_check.py`) at c2: baseline 1,270
(96.29%, 492s) vs clamp 1,272 (96.44%, 492s); 10 fixed, 8 broken, 732
completion lengths changed, so the clamp is active and accuracy is neutral to
slightly positive. Five-case agent corpus 5/5 on both candidates. 300 GSM8K
questions at c4: 87.2s (cap 4) vs 88.5s (HiCache), within noise.

**Rejected.** `--enable-int8-mamba-checkpoint`: this build wires it only into
`MambaRadixCache` (not the unified cache in use), rejects it with HiCache, and
allocates from headroom that is ~53MiB here. Shrinking `--max-total-tokens` to
fund slots: running requests alone reached 0.99 of the pool. TP4: not
qualified upstream and removes a replica.

Loads: 1,003s and 1,012s from recreate to ready. Evidence (owner-only):
`/home/luke/inference/glm53_flash_sm120/.experiments/20260925-cache-capacity/`.

## 2026-09-21 — Kev-0.8B System One latency through the live heterogeneous Ramjet

Question: after adding the TypeSafe System One API profile to the production
Ramjet, what latency and bounded throughput does the co-located Kev-0.8B
deployment deliver on one RTX PRO 6000 Blackwell Server Edition GPU? Answer:
the 85-request synthetic gate completed without failure. A short request with
three typed questions took 77.0ms end to end at the median at concurrency one;
four-way submission reached 20.33 requests/s and 60.99 questions/s. Reusing an
exact 5,524-token state cut median sequential latency from one 291.0ms cold
sample to 87.7ms across 12 cached requests.

The live identities were:

- Ramjet
  `ghcr.io/helixml/ramjet:systemone-6b025f7-8fa31d5cec1d@sha256:bcd132f97171f6203715e04f0fc5ab3784a8b8e8cb656e7bf74c1c39b9884f93`;
- Kev runtime
  `ghcr.io/helixml/ramjet-kev:0.8b-5e94a28-r2@sha256:839c50bf1599322b667938cc35fca4d287eff8370febd403d76ccb8c1186f543`;
- Kev source commit `5e94a28818cfd3d0ec9b8bca046dc8db0d79a704` and
  adapter revision `54f4f8777356cd5bbbb6c6919c657f26e6f2f6d8`,
  backed by Qwen3.5-0.8B-Base in bf16;
- live Compose SHA-256
  `b28894c36748b5f2d14645008df35706d1d617d5d19cf343175f9166f7897d63`.

Kev was confined to physical GPU 3, sharing the device with Qwen TP rank 3.
It used 4,284MiB of device memory and 2.868GiB of host memory; Qwen used
81,216MiB on the same device. The server retained about 11.4GiB free there.
`KEV_PREFIX_CACHE=4` and `KEV_PREFIX_MIN_TOKENS=384` were unchanged. Ramjet
mapped `qwen3.8-flash-next,glm-5.3-flash,glm-5.3-flash,kev-latest` to
`openai,openai,openai,systemone`; every measured response carried upstream
ordinal 3 and all three expected answer types (`choice`, `noul`, `score`).

The privacy-safe workload used generated support-ticket text. Short cells used
a fresh state namespace on every request. The long cells used a fresh
5,524-token state once cold, then repeated the exact state. No state, answer,
credential, or response body was retained. Results were:

| cell | requests / questions | concurrency | input tokens | model p50 / p95 | end-to-end p50 / p95 | aggregate rate |
|---|---:|---:|---:|---:|---:|---:|
| short | 24 / 72 | 1 | 151 median | 71.8 / 81.2ms | 77.0 / 86.1ms | 12.66 req/s; 37.99 questions/s |
| short | 24 / 72 | 4 | 153 median | 46.8 / 61.2ms | 190.5 / 230.4ms | 20.33 req/s; 60.99 questions/s |
| long cold | 1 / 3 | 1 | 5,524 | 273.9ms | 291.0ms | one sample |
| long cached | 12 / 36 | 1 | 5,524 | 75.2 / 79.3ms | 87.7 / 93.2ms | 11.57 req/s; 34.72 questions/s |
| long cached | 24 / 72 | 4 | 5,524 | 73.2 / 86.0ms | 252.4 / 317.3ms | 14.51 req/s; 43.53 questions/s |

The post-run Kev model endpoint reported exactly one cache miss, 36 hits, and
one resident cached state. Ramjet's upstream counter reconciled all 85 Kev
requests. Two unrelated Qwen requests also completed during the eight-second
interval, and GPUs 0-3 reached 99-100% observed utilization, so this is a live
co-location observation rather than an isolated peak-throughput result.

Guard run `310abb4a44001b2c902b9488b65bb4cd` passed. Intake air peaked at
41C, maximum observed GPU temperature was 62C, and maximum observed eight-GPU
power was 700.03W. The production Ramjet, Kev, Qwen, and both GLM containers
retained zero restarts; all four `ramjet_upstream_up` series remained 1 and
bounded logs contained no error, panic, fatal, or traceback marker. Evidence
is owner-only under
`/home/luke/inference/dspark_0731/.experiments/20260921t210341z-kev-blog-*`.
The benchmark harness is `bench/systemone_bench.py`.

## 2026-09-16 — GLM-5.3-Flash image-input smoke and the client-side modality gate

An agent harness (opencode/T3 Code) reported "this model does not support image
input" for `ramjet-node06/glm-5.3-flash`. The defect was entirely client-side:
the dev box's `~/.config/opencode/opencode.jsonc` declared
`modalities.input: ["text"]` for `glm-5.3-flash` (Qwen was already declared
`["text", "image"]`). The harness checks that declaration when a file part
reaches the model and rewrites the attachment to an error text before any
request leaves the client, so node06 never saw the image. The same recipe fix —
`input: ["text", "image"]` for the GLM model entry — was applied on the dev box.

The serving stack needed no change. A guarded smoke
(run `98cc4610d771ff28454ab61e3231f262`, journal
`glm53-image-smoke-20260916T1.jsonl`) sent one 32x32 checkerboard PNG as a
chat-completion `image_url` data URI with a color question, capped at 64 output
tokens. All four paths returned 200 with the correct answer
("red and blue") and identical `prompt_tokens=46`:
direct engine `127.0.0.1:8062`, the shared load balancer `127.0.0.1:8006` with
the `glm-5.3-flash` alias, and the public Caddy TLS ingress
(`https://node06.lukemarsden.net/v1`) that the agent client itself uses. A
text-only control through the LB also returned 200. Engine-side multimodality
was already part of the `deploy/glm53_flash_sm120` contract
(`--enable-multimodal`, torchvision image processor); the load balancer passes
image content parts through unchanged.

Node06's operational mirror was also refreshed from the reviewed repository
state: `bench/node06_gpu_guard.py`, `node06_operational_moratorium.py`,
`shadow_soak.py`, `cachebench.py`, `engine_metrics.py`, and
`snapshot_recovery_gate.py` were copied into
`/home/luke/inference/dspark_0731/bench/`. The on-box moratorium copy still
carried the armed 2026-08-14 flag; the repository's reviewed state
(`MORATORIUM_ACTIVE = False`, retired 2026-08-25 after the operator confirmed
the AC repair) is now what runs on node06. The multimodal client contract is
documented in `deploy/glm53_flash_sm120/README.md`.

## 2026-09-15 — Ramjet v0.6.1 cache-statistics release qualification

Release commit `e90ccc37cb2ac3a0fb099ca9f1c91d7764f3ddb7` passed Drone push
build 678 and published load-balancer revision image
`ghcr.io/helixml/ramjet:rust-e90ccc3@sha256:bdd58ba1d2d98240df76f85b595a4d52420feedf809dda6462b36f97ce14f0a1`
plus companion revision image
`ghcr.io/helixml/ramjet:companion-rust-e90ccc3@sha256:250c9dd79331fa357e5d85f5a93d886b8efd6b93e45ed9fc1bc416633f5acc7d`.
Both images reported OCI version `0.6.1` and the exact full release revision.

The first guarded rollout passed the alternate-port candidate checks but its
post-promotion set of four GLM probes reached only one healthy GLM owner while
production traffic was active. The fail-closed rollout restored the exact
v0.6.0 container automatically. With request counters stable, guarded retry
`4fb855e91fed4b95b9cb8276fed0f696` passed both candidate and promoted checks:
three healthy replicas, the combined Qwen/GLM model list, Qwen owner isolation,
and observed traffic on both GLM owners. Qwen A and GLM B/C retained their
start times, zero restart counts, and `OOMKilled=false` throughout.

Post-promotion health was `ok` with 3/3 replicas and every fixed
`ramjet_upstream_up` series at 1. Bounded logs contained no warning, error,
panic, or fatal marker. Replaying the dashboard's real one-hour, 400-point
series through the released rolling-cache implementation produced 331 finite
points and 69 absent points, with range 0–99.943% and no out-of-range value.
The guard passed in 10.347s with maximum intake 45C, maximum GPU temperature
59C, and maximum observed eight-GPU power 630.65W. Evidence is retained on
node06 under
`/home/luke/inference/qwen38_glm53_multimodel/.experiments/20260915T185400Z-v061-release-deploy-retry`.

The exact previous load balancer remains stopped for rollback as
`ds4-loadbalancer-rollback-20260915T185341Z`, using
`ghcr.io/helixml/ramjet:rust-8206b29@sha256:25949fb1bb97bc5c066e4a53a703d5453a49fc1aaa773f1c39e2c465c85ba976`.
After acceptance, annotated tag `v0.6.1` was created on the qualified commit;
Drone tag build 679 promoted the identical manifests to
`ghcr.io/helixml/ramjet:v0.6.1` and
`ghcr.io/helixml/ramjet:companion-v0.6.1`.

## 2026-09-13 — Ramjet v0.6.0 release qualification on the mixed-model topology

Release commit `8206b295ad7542678a9d8690ecf896b1a6fc3c5d` passed Drone push
build 672 and published load-balancer revision image
`ghcr.io/helixml/ramjet:rust-8206b29@sha256:25949fb1bb97bc5c066e4a53a703d5453a49fc1aaa773f1c39e2c465c85ba976`
plus companion revision image
`ghcr.io/helixml/ramjet:companion-rust-8206b29@sha256:7b452761667eec6f0f59f60394cda8962b43d0c70798370f2ee849819821e55a`.
Both images reported OCI version `0.6.0` and the exact full release revision.
The rendered production candidate differed from the running deployment only
in the load-balancer image reference.

Guarded node06 run `38c554f959bbd1d3ed774115780cd4af` first exercised the exact
candidate on alternate loopback ports, then replaced only the stateless load
balancer. Qwen3.8-Flash-Next remained TP4 on GPUs 0-3; the established
GLM-5.3-Flash TP2 on GPUs 4-5 and the second TP2 on GPUs 6-7 retained their
container identities, start times, zero restart counts, and `OOMKilled=false`.
The candidate and promoted checks each required three healthy replicas, the
combined deduplicated model list (`qwen3.8-flash-next`, `glm-5.3-flash`), Qwen
routing only to ordinal 0, and four salted GLM requests that collectively
reached both ordinals 1 and 2. No prompts, completions, or credentials were
retained in the journal.

Post-promotion health was `ok` with 3/3 active, healthy, warmup-ready replicas
and zero in flight. Every fixed `ramjet_upstream_up` series was 1. Bounded
recent logs contained no panic, fatal, segmentation, or out-of-memory marker.
The guard passed with maximum intake 43C, maximum GPU temperature 64C, and
maximum observed eight-GPU power 624.06W. Evidence is retained on node06 under
`/home/luke/inference/qwen38_glm53_multimodel/.experiments/20260913T140900Z-v060-revision-qualify`.

The exact previous load balancer remains stopped for rollback as
`ds4-loadbalancer-rollback-20260913T140903Z`, using
`ghcr.io/helixml/ramjet:rust-9b4372d@sha256:28057c7269b61e483e57bc4333e7de80c5eb84072eb80b11879971e2b8b7e155`.
After acceptance, annotated tag `v0.6.0` was created on the qualified commit;
Drone tag build 673 promoted the identical manifests to
`ghcr.io/helixml/ramjet:v0.6.0` and
`ghcr.io/helixml/ramjet:companion-v0.6.0`.

## 2026-09-12 — GLM DFlash2 runs correctly but fails capacity, c4, and prefill gates

Question: after the checkpoint access constraint was explicitly cleared, can
`incoai/GLM-5.3-Flash-DFlash2` replace adaptive EAGLE on the isolated
GLM-5.3-Flash engine B and improve decode without compromising capacity or
prefill? Answer: **no on the pinned SM120 TP2 stack.** DFlash2 passed model
verification and agent correctness and improved one-stream decode by about 4%,
but it required reducing the shared token pool from 500,000 to 200,000, lost 5%
at the retained c4 operating point, and reduced cold prefill by 30-33%. It is a
measured rejection, not a deployment candidate. Qwen3.8-Flash-Next A continued
serving throughout; its container identity, immutable image, start time,
restart count, and health did not change, and the shared load balancer was
never recreated.

The draft checkpoint was downloaded at immutable revision
`bf582e4eacc1810f76656d1811693ff6c6737d2a` and installed read-only at
`/prod/models/incoai/GLM-5.3-Flash-DFlash2-bf582e4eacc1`. All five files
passed `hf cache verify`. `config.json` is SHA-256
`c4aeac0101196a6e26705b34c45230bcd0c7c68ee2d2d1efdb242087f3712573`;
the 2,342,169,800-byte `model.safetensors` is SHA-256
`b038e1d9d1e7833fa3880c2c0135ba9b673013f03da1b29fb831931584759dac`.
The experiment retained the exact pinned target model and SGLang image from
the admitted GLM deployment, used only GPUs 4-5 and loopback port 8062, and
kept the 600W inference ceiling. Every request-generating interval ran under a
fresh intake-temperature guard journal; intake was 42C and the highest
measured candidate GPU temperature was 69C.

The pinned SGLang runtime has native DFlash support, but the safe launch is not
the apparent flag substitution. The draft must explicitly use
`--speculative-draft-model-quantization=unquant`; otherwise it incorrectly
inherits the target's `modelopt_mixed` quantization. FlashAttention 4 forces
the draft KV cache to BF16, while the FlashInfer target attention backend
allows FP8 E4M3 draft KV. The approximately 1B-parameter draft consumes 1.80GB
per rank. Its five-layer, hidden-size-4096 cache still allocates a physical
draft slot for every target token, so the small speculative window does not
bound draft-cache capacity. With radix cache and overlap scheduling, the
hybrid KDA state needs five state slots per running request; c4 therefore has
an exact minimum of 20 rather than the retained EAGLE recipe's conservative
28.

Five engine-B-only load gates located the actual memory boundary:

| run | shared token cap | relevant change | result |
|---|---:|---|---|
| r1 | 500,000 | FA4, BF16 draft KV | OOM before target graph capture |
| r2 | 500,000 | FlashInfer, FP8 draft KV | OOM during target verify graph |
| r3 | 400,000 | FP8 draft KV | draft graph disabled; KDA warmup OOM |
| r4 | 300,000 | KDA state slots 28 to 20 | graphs captured; sparse-MLA warmup OOM from fragmentation |
| r5 | 200,000 | same c4 settings | ready and qualified |

The successful r5 rank allocation included about 81.44GB of target weights,
1.80GB of draft weights, 1.35GB of target KV, and two 0.48GB draft-KV
allocations. It retained 3.17GB after graph capture. Its first persisted
FlashInfer SM120 top-k compile took 789 seconds; this startup cost was excluded
from inference timing through the guard's runtime-start signal. The earlier
failures occurred during server-owned load, graph, or serving warmup before
readiness and before any benchmark request.

The deterministic agent/tool gate completed all five cases with no protocol
errors and exact native reconciliation of five requests and 120 generated
tokens. The clean forced-length decode curve used a prior c4 warmup, a fresh
guard per measured cell, exact SGLang request/token counter reconciliation,
and no late-load markers:

| concurrency | adaptive EAGLE aggregate | DFlash2 aggregate | change | adaptive EAGLE per stream | DFlash2 per stream | change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 153.5 | 160.1 | +4.3% | 164.8 | 171.6 | +4.1% |
| 2 | 246.3 | 237.9 | -3.4% | 137.1 | 137.2 | +0.1% |
| 4 | 388.2 | 367.0 | -5.5% | 109.4 | 103.9 | -5.0% |
| 8 | 358.3 | 342.6 | -4.4% | 97.2 | 96.4 | -0.8% |

Rates are output tok/s. C4 remains the admitted concurrency point, so the c1
gain is not sufficient to promote the drafter. The clean cold/warm frontier
also reconciled all native prompt, cached-prompt, request, and generated-token
counters, with no late compilation marker in a measured interval:

| context | adaptive EAGLE cold prefill | DFlash2 cold prefill | change | DFlash2 cold TTFT | DFlash2 warm cached tokens / TTFT |
|---:|---:|---:|---:|---:|---:|
| 2K | 5,174 tok/s | 3,618 tok/s | -30.1% | 591ms | 2,048 / 106ms |
| 8K | 5,817 tok/s | 3,920 tok/s | -32.6% | 2,147ms | 8,192 / 232ms |
| 32K | 5,961 tok/s | 3,965 tok/s | -33.5% | 8,451ms | 33,280 / 365ms |
| 64K | 5,951 tok/s | 3,962 tok/s | -33.4% | 16,899ms | 66,816 / 555ms |

Decision: reject DFlash2 for this target/runtime and restore the byte-identical
admitted adaptive-EAGLE recipe: TP2, c4, 6,144-token prefill chunks, a
500,000-token pool, 28 KDA state slots, and adaptive EAGLE 5/1/6. Keep the
verified DFlash2 checkpoint available for a future runtime that changes its
physical draft-cache allocation or target/draft memory behavior; do not carry
its flags into the promotable Compose recipe. The guarded restore completed in
1,035 seconds, returned the live Compose to SHA-256
`e0b321eab9efea38d92f511ebb259f8b6f5604fffcb40df86871c799328fb520`,
passed readiness and a direct smoke, and left GLM B running with zero restarts
or OOM. Intake stayed at 42C and the restored GPUs peaked at 60C. Evidence is under
`20260912T135850Z-dflash2`, `20260912T142005Z-dflash2-r2`,
`20260912T144200Z-dflash2-r3`, `20260912T150300Z-dflash2-r4`, and
`20260912T153500Z-dflash2-r5` in the GLM experiment directory on node06. The
r5 directory contains the correctness, clean c1/c2/c4/c8 decode, clean
2K/8K/32K/64K prefill, thermal, native-counter, and rollback evidence.

## 2026-09-12 — GLM recipe/source audit: track DFlash2; no new live mutation

Question: do the other deployment recipes or current upstream engine sources
contain a safe, untested GLM-5.3-Flash speedup worth another engine-B reload?
Answer: **not yet.** The exact [SM120 runtime](https://github.com/ormandj/sglang-glm53-flash-sm120)
v0.4.3 tag and current main are identical. Its published launcher already
carries the GLM-specific KDA, DSA, W4A16 long-prefill, ragged-graph, and PCIe
IPC all-reduce work used by our canary. Our separately measured 6,144-token
prefill chunk remains the only promoted local delta.

Source tracing rejected several superficially transferable knobs. In the live
tree, `--num-continuous-decode-steps` is declared but has no runtime consumer.
Two-batch overlap requires data-parallel attention and is incompatible with
the canary's adaptive speculation; the upstream GLM data-parallel attempt
[#36802](https://github.com/sgl-project/sglang/issues/36802) hung during
warmup. Symmetric-memory all-reduce has an open deadlock report
[#36943](https://github.com/sgl-project/sglang/issues/36943). Torch compile is
experimental and conflicts with parts of the current breakable
prefill-graph configuration, with no GLM-specific end-to-end result to justify
a 17-minute reload. Qwen's lower sequence cap and larger prefill chunks were
already rejected by our own measurements and do not transfer as assumptions.

The strongest new decode candidate is the approximately 1B-parameter
[`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
drafter. Both current SGLang source and vLLM's maintained GLM recipe describe
DFlash2 integration. It was not downloaded or deployed: the checkpoint is
gated under CC-BY-NC-ND-4.0, its publisher says final benchmark numbers are
still being measured, node06 has no cached copy, and commercial use needs a
separate license. It is now an explicit watchlist candidate whose first gate is
license/access, followed by correctness and an engine-B-only ABBA against
adaptive EAGLE.

The maintained [vLLM GLM recipe](https://github.com/vllm-project/recipes/blob/main/models/zai-org/GLM-5.3-Flash.yaml)
is useful confirmation of the intended NVFP4 and DFlash2 configuration, not an
SM120 qualification. The node06 vLLM path remains blocked until its NoPE/KDA
changes are merged into a pinned release and pass a GPU-free launcher probe.
Decision: leave Qwen A and isolated GLM B unchanged, track the exact runtime,
checkpoint, draft, and vLLM recipe, and reopen the loop when one of those
sources supplies the missing license or implementation evidence.

## 2026-09-09 — two load-balancer outages from steering windows (postmortem + new rule)

Both incidents today came from one pattern: experiment campaigns recreated
the **shared production** `ds4-loadbalancer` to single-home the fleet onto
one engine, then mutated that engine.

1. **08:00Z, capture window (r2):** the campaign passed the new
   `RJ_UPSTREAM` (1 value) without `RJ_ROUTE_KV_CAPACITY_TOKENS` (3-value
   default) → boot rejection → LB crash-looped ~8 h. Rollback then hit a
   latent `adaptive-config.json` image-pin drift (B re-imaged to NVFP4
   09-07, config still pinned the old digest; the check is startup-only)
   and could not restore. Operator-recovered. Details:
   `bench/steering-capture-incident-2026-09-09.md`.
2. **13:42Z, escape-proof window:** pins were correct this time, but the
   campaign single-homed the LB onto engine B and *then* restarted B —
   zero serving capacity for the whole load window while engine A sat
   warm and healthy behind the LB. Operator SIGTERM'd the guard (trap
   reaped the tree, released the lock) and restored the LB; the rollback
   had already returned B to baseline.

**Rule (red line, all experiment windows):** a window against one engine
must keep the shared LB untouched and at least one *other* engine serving
production traffic the entire time. Isolate the experiment engine by
rendering the candidate compose with `--isolate` (own docker network ⇒
the LB's name resolution fails and it routes around; host-published port
`:8041` still works) and drive all experiment traffic directly to that
engine. Restore = recreate the engine from canonical compose; the LB
recovers it on its own. The rewritten `qwen38_escape_*` and
`qwen38_cyber_steering_capture_campaign` follow this shape; the older
`qwen38_steering_{capture,eval}` and `qwen38_cyber_steering_sweep`
campaigns carry a DEPRECATED-PATTERN header and must not be revived as-is.

## 2026-09-16 — Qwen3.8 NVFP4 nightly and MTP3: throughput win fails the latency promotion gate

The production NVIDIA NVFP4 Qwen engine was compared with vLLM main nightly
commit `af1c01499b289be555c475669ba50a88e96d846e`, immutable amd64 image
`sha256:f1491cb3abc84aca4e319c2b3f3f23644f0d9e19fdb9012c80818d3f30e5a0a0`.
That candidate contains the upstream Qwen block-FP8 MTP fix.  A GPU-free
parser preflight first proved the exact TP4/modelopt/KV/MTP argument shape.
The live experiment then kept production Qwen A unchanged on GPUs 0-3 while
each isolated control/candidate used GPUs 4-7.  GLM was restored after the
campaign rather than co-resident with the canary.

Promotion was declared before measurement: nightly standard decoding needed
at least +5% c8 throughput; MTP3 needed at least +10% versus current and +5%
versus nightly at c8.  No measured throughput cell could regress more than 3%
and no TTFT p95 cell could regress more than 10%.  Every arm also had to pass
the five-case agent/tool corpus, exact native-counter reconciliation, clean
logs, and thermal/container gates.

| concurrency | current tok/s | nightly tok/s | nightly+MTP3 tok/s | current TTFT p95 | nightly TTFT p95 | MTP3 TTFT p95 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 76.5 | 76.8 | 143.2 | 52.9 ms | 55.5 ms | 51.6 ms |
| 8 | 470.8 | 477.0 | 773.5 | 172.6 ms | 171.6 ms | 390.8 ms |
| 16 | 842.6 | 840.8 | 1,196.1 | 229.8 ms | 233.1 ms | 256.7 ms |

Nightly standard was flat (+0.4%, +1.3%, -0.2% throughput) and missed its
promotion floor.  MTP3 delivered real gains (+87.2%, +64.3%, +42.0%) with
54.1-54.6% strict acceptance in the code cells, but it increased c8 TTFT p95
by 126.4% and c16 by 11.7%.  It therefore failed the predeclared latency gate;
the gate was not moved after seeing the result.  All 225 measured code requests
and all 15 agent cases completed, native standard/MTP counters reconciled, and
there were no restarts, OOMs, fatal log markers, or thermal excursions.  Peak
intake was 44C.

Verdict: retain the current production image
`sha256:5f1142f7ceea906a61bc46c76b1f1d562c2d4898f604e1f6cd3620ceafd9ce93`
with standard decoding.  MTP3 is a useful throughput profile only if a future
policy explicitly accepts the c8 latency tradeoff; it is not a drop-in
production improvement under the current gate.

Authoritative evidence is owner-only on node06 under
`/home/luke/inference/qwen38_flash_next/.experiments/20260916T1550Z-nightly-mtp3-r3/`.
The earlier base and r2 directories are harness history, not comparisons: the
base attempt failed the guard-runtime admission; r2 proved the five agent
cases and one partial c1 control, then failed closed because its wrapper used
the wrong native-counter environment name.  r3 corrected that wrapper and is
the only decision-bearing run.

## 2026-09-16 — GLM-5.3 fixed MTP 5/1/6 loses to the adaptive production policy

The production GLM-5.3-Flash SM120 pair was tested against the fixed
`num_speculative_tokens=5`, `speculative_num_steps=1`,
`speculative_eagle_topk=6` recipe.  This was the fixed point selected most
often by the serving adaptive controller, so the experiment asked whether
removing its control overhead would improve the same workload.  It did not.

Both arms used the exact production image
`sha256:024a988fd0c0e15d80e382073c05657b2d57f52611c324599508cdb62b9debb8`,
model revision `ee0989a944b0e213589191d7fca63af825a0741e`, TP2 topology, and
matched direct-engine code generation at 256 output tokens with three measured
repetitions per cell.
Native request, generation-token, accepted-draft, and proposed-draft counters
reconciled exactly in all six cells; there were no failed requests, restarts,
OOMs, or fatal log markers.

| concurrency | adaptive tok/s | fixed tok/s | fixed delta | adaptive TTFT p95 | fixed TTFT p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 151.4 | 133.8 | -11.6% | 106.8 ms | 114.0 ms |
| 4 | 402.2 | 333.7 | -17.0% | 314.5 ms | 271.1 ms |
| 8 | 362.9 | 314.7 | -13.3% | 3,004.5 ms | 3,489.7 ms |

The lower c4 TTFT does not offset a 17.0% throughput loss, and fixed mode also
worsened c8 tail latency by 16.1%.  The candidate was rejected and the
adaptive 5/1/6 controller remains deployed on both GLM replicas.  Final LB
health returned to 3/3 and intake air peaked at 44C, below the 50C abort gate.

Authoritative evidence is owner-only on node06 under
`/home/luke/inference/glm53_flash_sm120/.experiments/20260916T1425Z-fixed-mtp-5-1-6-r8/`.
Earlier r1-r7 directories are harness-admission history, not performance
measurements: they failed closed on expected-count, network-removal, shell
strict-mode, namespace-stall, stale-network, and unsupported Compose-create
preflights before a trustworthy comparison existed.

## 2026-09-12 — GLM SM120 6K prefill admitted; 8K rejected; vLLM still blocked

Question: can the isolated GLM-5.3-Flash engine B improve cold prefill,
aggregate output, or per-stream decode without changing Qwen A? Answer:
**yes with 6,144-token prefill chunks and a 500,000-token shared pool.** The
trade gives up 24,288 token slots (4.6%) and is therefore recorded as an
explicit capacity/performance choice, not free headroom. Qwen A's container
identity, image, start time, restart count, and health remained unchanged.

`bench/context_frontier.py` now reconciles backend-neutral request, prompt,
cached-prompt, and generation counters for both vLLM and SGLang. Its reported
prefill rate is effective uncached prompt tokens divided by TTFT, including
scheduler and first-token overhead. `BENCH_IGNORE_EOS=1` forces every decode
sample to 256 output tokens. SGLang does not publish cumulative speculative
proposed/accepted counters, so speculation is reported as unavailable rather
than inferred from a gauge. The GPU-free gate passed agentbench validation,
723 Python tests, all Rust tests, Clippy, and the locked release build.

The 4,096-token control at a 450W ceiling produced 5,174, 5,434, 5,897, and
5,881 effective tok/s at 2K, 8K, 32K, and 64K context. A forced-length
8K/64K ABBA at 450W/600W showed no power response: prefill stayed within
5,413-5,431 and 5,883-5,887 tok/s while candidate GPUs drew only 223-233W.
The inference ceiling remains 600W as requested, but it is not the limiter.

An 8,192-token candidate with the full 524,288-token pool loaded target and
NextN weights and captured every graph, then failed built-in serving warmup.
The SM120 sparse-attention path requested a 256MiB output with only 124.94MiB
free. Capping the pool at 500,000 freed exactly 120MiB, but the same allocation
still had only 244.94MiB free. Both failures occurred before readiness or a
benchmark request, had no container OOM kill, restart, Xid, or thermal event,
and stopped only GLM B. The rollout owner was fixed to fail immediately when
the engine exits instead of polling until its 40-minute readiness deadline.

The 6,144/500,000 candidate passed the same warmup, became ready in 1,036
seconds, and passed its direct smoke. The complete and repeat frontiers used
fresh guard journals and exact native counter reconciliation:

| context | 4K control prefill | 6K candidate prefill | change | 6K cold / warm decode |
|---|---:|---:|---:|---:|
| 2K | 5,174 tok/s | 5,174 tok/s | 0.0% | 161.3 / 165.7 tok/s |
| 8K | 5,415 tok/s forced controls | 5,817 tok/s | **+7.4%** | 154.6 / 164.5 tok/s |
| 32K | 5,897 tok/s | 5,961 tok/s | +1.1% | 151.2 / 157.4 tok/s |
| 64K | 5,884 tok/s forced controls | 5,951 tok/s | +1.1% | 164.3 / 171.8 tok/s |

Early frontier and c4 passes exposed late text-shape Triton loads and were
retained only as warmup; the table and c4 result below come from subsequent
intervals with no late-load marker.

The clean c4 code cell completed 20/20 requests at **388.2 aggregate tok/s** and
**109.4 per-stream tok/s**, versus the retained 4K result of 370.7 and 106.3:
+4.7% aggregate and +2.9% per stream. Native requests and all 5,120 generated
tokens reconciled exactly. Its guard passed at 42C intake and 62C peak GLM GPU;
the long-context repeat passed at 42C intake and 73C peak GPU. No late JIT
marker landed in a measured interval.

The current backend survey did not identify a second safe live candidate.
[vLLM v0.29.0](https://github.com/vllm-project/vllm/releases/tag/v0.29.0)
still lacks merged SM120 NoPE support; the required
[#55277](https://github.com/vllm-project/vllm/pull/55277) is open/dirty.
Its promising FlashKDA prefill
[#55737](https://github.com/vllm-project/vllm/pull/55737) and masked-MHA NoPE
prefill [#55738](https://github.com/vllm-project/vllm/pull/55738) changes are
also open and blocked/dirty. SGLang's small-batch SM120 BA projection
[#38635](https://github.com/sgl-project/sglang/pull/38635) is blocked, while
the metadata fusion [#38213](https://github.com/sgl-project/sglang/pull/38213)
is already enabled in the canary and claims no isolated end-to-end result.
Compact NoPE storage [#38430](https://github.com/sgl-project/sglang/pull/38430)
adds capacity rather than a demonstrated speedup and remains open.

Decision: promote 6,144/6,144/500,000 as the deployment defaults; retain
`--max-running-requests=4`, adaptive EAGLE 5/1/6, and every other engine knob.
Leave GLM B loopback/LB-isolated on GPUs 4-5 at the measured settings and
600W ceiling, with GPUs 6-7 free. Evidence is under
`20260912T1058Z-prefill8192`, `20260912T1124Z-prefill8192-500k`,
`20260912T1142Z-prefill6144-500k`, `20260912T1201Z-prefill6144-frontier-r2`,
`20260912T1204Z-prefill6144-repeat`,
`20260912T1213Z-prefill6144-frontier-final`, and
`20260912T1216Z-prefill6144-c4-clean` in
the GLM experiment directory on node06.

## 2026-09-12 — GLM-5.3-Flash SM120 TP2 runs beside Qwen A; parser fixed and c4 retained

Question: can a new W4A16 NVFP4 GLM-5.3-Flash quant run on node06 engine B
while Qwen3.8-Flash-Next A continues serving, pass the agent/tool contract, and
produce a clean concurrency curve? Answer: **yes as an LB-isolated canary after
one narrow SGLang parser correction.** It is not promoted into Ramjet routing.

The checkpoint is
`ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO` at immutable revision
`ee0989a944b0e213589191d7fca63af825a0741e`. All 90 safetensor shards passed
`hf cache verify`; Hugging Face's local `.cache/huggingface` metadata was the
only extra state. The initial runtime was
`ghcr.io/ormandj/sglang-glm53-flash-sm120@sha256:ec4243f940a179a27fea21895077efd47cd050501f99a1d2a5fecf7df2e7be71`
(v0.4.3 source revision `386684975edf3cbce15c4b12df37908366e2aa8b`).
The isolated Compose assigns host GPUs 4-5, TP2, 524,288 context/KV tokens,
FP8 E4M3 KV, sparse-MLA DSA, adaptive EAGLE 5/1/6, four running requests, and
loopback port 8062. Qwen B was stopped only after draining; Qwen A and the
shared LB were never recreated or reconfigured.

The base-image rollout became ready in 1,448.7 seconds, including 893.2 seconds
for target weights, 52.8 seconds for NextN, PCIe all-reduce tuning, graph
capture, and serving-coverage warmups. Intake stayed at 42C; candidate GPUs
peaked at 57/55C and 221/213W during loading. Native startup selected
`flashinfer_sparse_mla` for SM120. Each rank used 81.44GB for target weights,
3.20GB for NextN, about 2.16GB for 28 KDA/Mamba state slots, 3.55GB for the
524,288-token target KV pool, and 0.32GB for draft KV. SGLang defaulted missing
FP8 KV scales to 1.0, so correctness remained a hard gate.

The first deterministic five-case agent gate transported 5/5 responses but
validated only 4/5. The required streamed nullable argument was returned as a
string instead of JSON null. Native SGLang deltas reconciled exactly at five
requests and 122 generated tokens. Inspection proved the cause in the `glm47`
streaming parser: JSON Schema `type: ["string", "null"]` is inferred as
`string`, so the formatter quotes the raw `null` token. The marker parser itself
was correct.

`Dockerfile.nullable-parser` derives from the exact base and refuses to patch
unless the upstream parser SHA-256 is
`4de49ef0ea1ced956e95b1ad7cfabee5823731230cb5549dc05caff49ec0bcf2`.
It buffers only the exact nullable-string union until the XML argument closes,
emitting JSON null for `null` and a quoted JSON string otherwise. The patched
parser SHA-256 is
`8ed76f9da2aa782b3e9374d00687186624fd383e98acf9ba0d6ac9759e1425d7`;
the live node-local image is
`sha256:024a988fd0c0e15d80e382073c05657b2d57f52611c324599508cdb62b9debb8`.
Its B-only rollout became ready in 1,023 seconds, passed the guard in 1,026.5
seconds, and peaked at 42C intake, 57C GPU, and 771.36W full-box power. Qwen A's
container ID, image, start time, and restart count remained unchanged.

The corrected agent gate passed 5/5 with empty protocol-error lists. SGLang
reconciled exactly at five requests and 127 generated tokens. It took 1.78
seconds, reached 71.4 output tok/s with 291.8ms TTFT p95, and its fresh guard
journal passed at 42C intake. The first agent/code shapes device-loaded Triton
kernels after built-in startup warmup; those intervals were treated as warmup,
not performance evidence. Clean repeats then produced:

| concurrency / max output | requests | aggregate output median | per-stream decode median | TTFT median / p95 | TPOT median / p95 | late loads |
|---|---:|---:|---:|---:|---:|---:|
| c1 / 256 | 3/3 | 153.5 tok/s | 164.8 tok/s | 105.7 / 113.0ms | 6.09 / 6.32ms | warmup only |
| c2 / 256 | 6/6 | 246.3 tok/s | 137.1 tok/s | 177.7 / 193.4ms | 7.33 / 7.78ms | 0 |
| c4 / 256 | 12/12 | **370.7 tok/s** | 106.3 tok/s | 263.9 / 267.1ms | 9.44 / 9.83ms | 0 |
| c8 / 256 | 24/24 | 358.3 tok/s | 97.2 tok/s | 1,427.9 / 3,077.9ms | 10.33 / 12.16ms | 0 |

Every cell used a fresh intake guard journal and exact SGLang
request/generation reconciliation. Intake stayed 42C; the clean c8 repeat
peaked at 62C GPU and 781.27W full-box power. c8 loses 3.3% aggregate throughput
versus c4 while median TTFT rises 5.4x, demonstrating queueing above the four
running-request/KDA-state ceiling.

Decision: retain `--max-running-requests=4`; do not spend the remaining 0.72GB
device margin on more per-sequence KDA state. Keep the candidate LB-isolated
with Qwen A serving production and GPUs 6-7 free. The node-local derived image
is valid canary evidence but is not durable promotion authority; publish it by
immutable registry digest and repin Compose before adding it to Ramjet routing.
Evidence is retained under
`/home/luke/inference/glm53_flash_sm120/.experiments/20260912T085607Z-glm53-qualification`
and the adjacent rollout/TPS experiment directories.

## 2026-09-10 — NVIDIA GLM-5.3-Flash NVFP4 rejected: stock SM120 sparse-MLA has no NoPE KV path

Question: can the official `nvidia/GLM-5.3-Flash-NVFP4` revision
`423acf37583782c51c142d145aef733d72943d93` replace only Qwen B on node06,
pass correctness, and proceed to guarded TPS/concurrency measurements? Answer:
**no on the pinned vLLM image.** The candidate failed the live loader gate, so
no inference request and no performance cell ran. Qwen A served production
throughout; each failure path recreated canonical Qwen B and the shared load
balancer was never recreated.

The exact checkpoint downloaded to
`/prod/models/nvidia/GLM-5.3-Flash-NVFP4-423acf37583782c51c142d145aef733d72943d93`
in 49m22.67s. `verify-model.py` admitted the pinned metadata, 33 complete
shards, no partials, and 204,439,103,396 tensor bytes. The immutable runtime
image was
`vllm/vllm-openai@sha256:5f1142f7ceea906a61bc46c76b1f1d562c2d4898f604e1f6cd3620ceafd9ce93`
(vLLM `0.28.1rc1.dev472+gd9105ea80`). Its GPU-free full config builder passed
the FP8 candidate in 34.59s.

The guarded FP8 run is
`/home/luke/inference/glm53_flash_nvidia/.experiments/20260910T110722Z-canary-r2`.
All four TP ranks loaded 44.52GiB each in 138.0, 138.0, 151.6, and 169.9s.
TileLang JIT then completed and CUDA-graph/cache profiling reached the first MLA
cache write. The worker failed with:

```text
concat_and_cache_mla ... pe_dim must be 64 for fp8_ds_mla
```

The checkpoint is NoPE sparse MLA: `qk_nope_head_dim=256`,
`qk_rope_head_dim=0`, `kv_lora_rank=512`, `index_topk=2048`, and
`index_kpool=4`. The pinned SM120 backend canonicalizes the checkpoint's FP8
request to the packed `fp8_ds_mla` format, whose writer requires a 64-element
RoPE section. This is an attention/KV kernel incompatibility after clean weight
loading, not a weight-fit, ModelOpt, memory, or thermal failure.

A single-variable negative control pinned `--kv-cache-dtype=bfloat16`. Its
GPU-free engine config passed in 29.03s, but the guarded live run at
`/home/luke/inference/glm53_flash_nvidia/.experiments/20260910T113103Z-canary-bf16-kv`
failed before loading weights: `TRITON_MLA` does not support sparse attention,
and `FLASHINFER_MLA_SPARSE_SM120` does not support BF16 KV. The runtime's
`nvfp4_ds_mla` cache format is documented in its own source as SM100-only, so
there is no third supported dtype to tune on these SM120 GPUs.

This exactly matches upstream vLLM issue
[#53963](https://github.com/vllm-project/vllm/issues/53963). The NoPE SM120
implementation PRs [#53969](https://github.com/vllm-project/vllm/pull/53969)
and [#55277](https://github.com/vllm-project/vllm/pull/55277) were still open at
qualification time. An unmerged source overlay was not introduced into the
production node. The loader can be retried only after a reviewed immutable
runtime carries that support; correctness remains the next gate, before TPS or
concurrency.

Both guarded campaigns stayed below 43C chassis intake and had no OOM, Xid,
container restart, or Qwen A identity change. The canary owner now fails fast
when an engine exits and retains the exact rollback and LB-isolation checks.

## 2026-09-10 — NVIDIA GLM-5.3-Flash NVFP4 passed GPU-free shape checks

Question: would `nvidia/GLM-5.3-Flash-NVFP4` fit and appear supported by the
existing node06 image? Answer: yes at the metadata/config layer. Everything
below is read-only or GPU-free. No engine, load balancer, or GPU allocation was
touched;
`qwen38flashnext-a` served throughout and `qwen38flashnext-b` was left on its
running steering image.

This matters because `deploy/glm53_flash` already serves this model family, but
from `LibertAIDAI`'s checkpoint on a locally built SGLang image patched from an
unlicensed third-party repository. That recipe passed a real 2026-08-27
qualification and still cannot be promoted. NVIDIA's checkpoint is MIT, and the
runtime is the `vllm/vllm-openai` digest already qualified for the Qwen NVFP4
deployment, so the licence blocker disappears without a new artefact.

### The checkpoint

320B total parameters, 18B active. 45 layers: 11 full-attention (MLA,
`kv_lora_rank` 512, `v_head_dim` 256, `qk_rope_head_dim` 0, DeepSeek-style
sparse indexer at `index_topk` 2048) at indices 3, 7, ... 43, interleaved with
34 KDA linear-attention layers. 288 routed experts plus one shared, top-8,
`first_k_dense_replace` 3, Manifold-Constrained Hyper-Connections at
`hc_mult` 4, one MTP layer, native multimodal, `max_position_embeddings`
1,048,576, vocab 154,880.

NVFP4 covers weights and activations of transformer-block linear operators at
group size 16, with an FP8 KV cache. `lm_head`, embeddings, `self_attn`, many
`shared_experts`/`mlp.gate` tensors, and the whole vision tower stay higher
precision. The safetensors census at revision
`423acf37583782c51c142d145aef733d72943d93` is 152,429,395,968 U8 elements
(two packed FP4 values each), 16,460,604,030 BF16 and 3,635,424 F32, which is
where the 320B total comes from.

Checkpoint on disk: 33 shards, **204,439,103,396 tensor bytes (190.4GiB)**,
44 files including metadata.

### Fit

node06 reports eight `NVIDIA RTX PRO 6000 Blackwell Server Edition` at
97,887MiB each. TP4 places 204,439,103,396 / 4 = 51,109,775,849 bytes, i.e.
**47.6GiB of weights per GPU**, leaving about 38GiB per GPU for KV, KDA state,
activations and graphs at `--gpu-memory-utilization 0.90`. Both TP4 engines
resident would be about 381GiB of the box's 764GiB. `/prod` has 1.7T available.

The KV cache is structurally cheap here: only 11 layers cache per token and
they cache an MLA latent at FP8, while the 34 KDA layers hold a constant
per-sequence state that vLLM resets to float32 for its accelerated GDN backend
(`Reset SSM cache type to float32 for accelerated GDN mamba backend
'glm5_next_text'`). That is read off the config and the engine's own log line,
not measured. The real allocation comes from the engine's profiling run and
must be read from live `cache_config_info` before `RJ_ROUTE_KV_CAPACITY_TOKENS`
can be pinned.

### Runtime support

The image already pinned for the Qwen NVFP4 deployment,
`vllm/vllm-openai@sha256:5f1142f7ceea906a61bc46c76b1f1d562c2d4898f604e1f6cd3620ceafd9ce93`,
reports vLLM `0.28.1rc1.dev472+gd9105ea80` and transformers `5.16.1` — exactly
the model card's stated minimum. It bundles the out-of-tree
`vllm.models.glm5next` package (model, MTP, KDA, MLA+indexer, multimodal)
alongside `deepseek_v4`, `kimi_k3`, `qwen4_exp` and the rest. No new image, no
patched source, no local build.

A GPU-free engine-config probe in a disposable `--network none` container,
against only the checkpoint's metadata files, returned:

```
ARCH ['Glm5NextForConditionalGeneration']
QUANT modelopt_fp4   KVDTYPE fp8
MULTIMODAL True      HYBRID True
PREFIX_CACHING True  BLOCK 128  MAMBA_BLOCK 16
MAXLEN 262144        SPEC None
```

`deploy/glm53_flash_nvidia/args-preflight.py` then admitted the complete
rendered Compose argv through the image's own CLI and full `create_engine_config`
in **33.44s and 33.99s** on two warm runs. It proved, among other things, that
`--trust-remote-code` is *not* required: the architecture resolves to the
in-image implementation. A negative control substituting
`--tool-call-parser=qwen3_coder` failed with `candidate engine shape changed:
tool_parser` and exit 1.

`glm47` is the registered name for both the tool and reasoning parser (aliased
as `glm45`). Its markers are exactly `<tool_call>`, `<arg_key>`, `<arg_value>`
and `<think>`, which is precisely what this checkpoint's `chat_template.jinja`
emits at lines 50 and 162-163. That is a marker match, not a qualification.

### What was added

`deploy/glm53_flash_nvidia/`: one Compose file (no overlay), a semantic
validator, a fail-closed checkpoint verifier pinning eight metadata digests and
the exact 33-shard/204,439,103,396-byte shape, the GPU-free argv preflight, and
a README. 44 GPU-free tests in `bench/test_glm53_nvidia_{compose,docs,model_verify}.py`.

The checked-in defaults are a canary, not a configuration anyone measured: 262K
context, `--max-num-seqs=4`, MTP off, images and video refused, and every ramjet
authority that would need a GLM renderer profile or a qualified hybrid KV
inventory switched off. The engines *do* configure the ZMQ KV-event publisher,
so promoting the LB to `RJ_KV_EVENT_MODE=shadow` later is a load-balancer-only
recreate rather than an engine roll.

### Still open

Nothing here is a performance result. Unmeasured: throughput and TTFT; host
memory peak during a 190GiB load on a box whose RAM is tight; whether
prefix-cache accounting is useful over the hybrid KDA/MLA allocator, which is
what decides whether ramjet's affinity routing is worth anything for this
model; and agent-protocol correctness, where the sibling SGLang recipe already
caught this model family violating a nullable tool-argument contract. The
checkpoint has not been downloaded to node06.

## 2026-09-09 — SM120 NVFP4 linear-kernel selection is a no-op for this checkpoint

vLLM published v0.29.0 images on 2026-09-09 and, separately, merged
vllm-project/vllm#55170 on 2026-09-08. That PR is a one-line reorder of
`_POSSIBLE_NVFP4_KERNELS[CUDA]` demoting the weight-only
`FlashInferCuteDslNvFp4W4A16LinearKernel` below the W4A4 kernels, because on
SM120/121 the `auto` walk otherwise takes the weight-only kernel even for a
W4A4-capable checkpoint. Upstream measured +23.8% output tok/s and 36% lower
TTFT on a dense Qwen3.8-27B-NVFP4 on an RTX PRO 6000 Blackwell — the same board
class as node06. The pinned runtime `0.28.1rc1.dev472+gd9105ea80` was confirmed
to carry the pre-fix order, and `--linear-backend` already exists in it, so the
hypothesis was testable as a launcher flag with no image change.

It measured as an exact no-op, and the reason is structural rather than
statistical. The checkpoint quantizes **only MoE expert weights** to NVFP4:
`config_groups.group_0` targets exactly
`model.language_model.layers.*.mlp.experts`, while `self_attn*`, `linear_attn*`,
`mlp.shared_expert*`, `mlp.gate`, `hyper_connection*`, `lm_head`,
`embed_tokens`, and `visual*` are all in the checkpoint's `ignore` list. There
are no NVFP4 dense linear layers for `--linear-backend` to select a kernel for.
The NVFP4 work runs entirely through the MoE backend, which is chosen by the
separate `moe_backend` setting and already resolves under `auto` to the W4A4
`FLASHINFER_CUTLASS` kernel. We were on the fast path before the experiment.

Engine B was measured direct on `:8041` at 256 output tokens, three measured
repetitions per cell, fresh synthetic namespace per cell, each cell under its
own `node06_gpu_guard.py` journal. Production stayed on A throughout; B's
restart was an LB-only fenced roll with an unconditional rollback trap.

| cell | auto agg tok/s | cutlass agg tok/s | delta | auto TTFT med | cutlass TTFT med |
|---:|---:|---:|---:|---:|---:|
| c1 | 75.1 | 74.9 | -0.3% | 111.8 ms | 115.7 ms |
| c8 | 471.9 | 470.0 | -0.4% | 236.2 ms | 238.5 ms |
| c16 | 827.4 | 832.5 | +0.6% | 346.4 ms | 349.5 ms |

All 75 requests per arm completed, native speculative/generation counters
reconciled exactly in all six cells, and B recorded zero restarts and no OOM.
The `auto` arm also reproduces the 2026-09-08 scout (75.1/471.9/827.4 against
76.3/475.0/839.3), so the baseline is stable run to run.

Two limitations are worth stating rather than hiding. The workload is
decode-weighted with a 135-token prompt, whereas upstream's win was a
prefill-heavy 32K-cached-prefix/2K-ISL cell; a prefill-heavy cell was not run
because the checkpoint inspection had already shown there is no dense NVFP4
linear layer to accelerate in either regime. And this says nothing about the
dense Qwen3.8-27B-NVFP4 checkpoint, where #55170 should still apply.

The Compose tunable added for the test was removed again rather than retained
at its losing default, so the canonical file is byte-identical to before
(`b618c4238f86e8aa1b17278a6b9bb792bd2bc06931df1956767b246ee5698889`) and node06
was restored to it. Evidence is owner-only on node06 under
`/home/luke/inference/qwen38_flash_next/.experiments/20260909T0700Z-linear-backend-ab/`.

A related upstream note for the migration: v0.29.0 is **not** an upgrade from
our pin. It is cut from a release branch that is diverged from the pinned main
revision — 14 commits ahead, 300 behind — and contains neither #55170, nor
#55643 (NVFP4 fused SiLU+mul scale allocation and global-scale direction), nor
#54890 (FP8 QSA indexer for Flash-Next). A newer main nightly, not v0.29.0, is
the forward move if one is wanted; #55643 is a correctness fix and would need
the full candidate gate.

## 2026-09-08 — NVIDIA Qwen3.8-Flash-Next NVFP4 guarded c1/c8/c16 scout

The pinned `nvidia/Qwen3.8-Flash-Next-NVFP4` revision
`fc694b54fb0174e0913e6adf86691ef85a4ead47` was tested as the isolated engine
B canary against the serving FP8+MTP3 engine A. Production remained
single-homed on A (`/health`: one active/healthy serving replica, B healthy but
inactive). Before performance work, B passed the five-case deterministic agent
smoke 5/5, including typed and parallel tool calls, DSML parsing, and reasoning
history, with no protocol failures.

The scout used matched direct-engine code generation, 256 output tokens, three
measured repetitions, and one warmup at each of c1/c8/c16. A and B ran
concurrently under the common deployment lock and a fresh
`node06_gpu_guard.py` journal per cell. Native engine request and generation
token deltas reconciled exactly in all six measurements, so the active A
control was not contaminated by unrelated production work during the measured
windows. All 150 measured requests completed, neither container restarted or
OOMed, and the benchmark intervals contained no JIT or fatal-runtime marker.

| concurrency | FP8+MTP3 A tok/s | NVFP4 B tok/s | B vs A | A TTFT p95 | B TTFT p95 |
|---:|---:|---:|---:|---:|---:|
| 1 | 150.2 | 76.3 | -49.2% | 165.6 ms | 52.2 ms |
| 8 | 697.7 | 475.0 | -31.9% | 284.8 ms | 188.7 ms |
| 16 | 1,152.9 | 839.3 | -27.2% | 1,881.8 ms | 275.0 ms |

NVFP4 used materially less device memory: A stayed at 96,919 MiB per GPU
(94.65 GiB), while B's worst observed peak was 73,977 MiB per GPU (72.24 GiB)
at c16, a 22.40 GiB or 23.7% reduction per GPU. This is not NVIDIA's advertised
60% reduction in total serving memory. Both engines explicitly reserve
40,190,174,004 bytes for KV, but B exposes 2,991,794 KV tokens versus A's
2,667,258, a 12.2% increase. The fixed 40.19GB allocation leaves B's additional
free VRAM unused rather than converting all checkpoint savings into KV.

Host memory moved the other direction. Anonymous cgroup memory was essentially
equal (A 16.96 GiB, B 16.92 GiB), but B retained 50.86 GiB of file cache and
reported a 41.79 GiB Docker working set versus A's 19.29 GiB. B's total cgroup
charge was 68.20 GiB, including 26.41 GiB inactive/reclaimable file cache; the
host still reported about 51 GiB available. This is not PLE CPU offload, but it
is a host-headroom cost of the current loader/runtime and must be counted.

All guards passed; chassis intake remained 44C and the highest GPU temperature
was 63C. Final LB and engine health was unchanged, both engines retained zero
restarts/OOMs, and B remained isolated. The practical result is negative for a
drop-in promotion: B gives lower TTFT and 12.2% more KV tokens at the current
allocation, but loses 27-49% aggregate decode throughput at the requested
concurrencies. This comparison is deliberately the live serving choice, not a
quantization-only experiment: A has MTP3 and B does not, so the throughput and
part of the memory delta cannot be attributed to FP8 versus NVFP4 alone.

Evidence is owner-only on node06 under
`/home/luke/inference/qwen38_flash_next/.experiments/20260908T065938Z-nvidia-nvfp4-ab/`.
The first smoke wrapper attempt sent no requests and failed only because its
staged `engine_metrics.py` dependency was absent; the fresh r2 smoke and all
three performance journals passed.

## 2026-09-07 — time-decayed prefix affinity calibrated to the eviction horizon (local foundation, not deployed)

The approximate router credited a served fingerprint chain for as long as the
100k-entry LRU held it, which on the two-TP4 Flash-Next stack is effectively
forever: 100k blocks of 2KiB text is roughly 50M tokens against engine KV
caches of 2,667,258 (A) and 3,033,380 (B) tokens in their current
incarnations. A prefix served an hour ago therefore still pulled its follow-up onto
that replica even when the engine had long since evicted it, and because the
warm-looking replica is usually the busier one, the request paid a cold prefill
on the loaded side. The idea came from reading a KV-cache survey that framed
provider prompt caching as a five-minute TTL: a cached prefix has a half-life,
and the router should know it.

The engine's real rule is sharper than a TTL. vLLM frees blocks into an LRU
queue and evicts from its head, so residency is a step function in block age:
everything younger than the block currently being evicted is present, and
everything older is gone. That age is the eviction horizon. `src/affinity_horizon.rs`
models exactly that. The router now stamps every served fingerprint with the
instant its response completed and, under `RJ_ROUTE_AFFINITY_HORIZON_MODE`,
credits only leading blocks no older than the replica's horizon. Ages along a
matched chain are non-decreasing (a later shorter request refreshes the shared
head and leaves the session tail older), so the credit stays prefix-closed like
the engine's.

Two horizon sources exist. `static` applies one fixed age and is the right
first observe-mode capture. `fill` derives the horizon from the LB's own served
accounting: each completed response adds its uncached prompt plus completion
tokens as fill, and the horizon is the age of the oldest fill sample still
needed to cover the configured `RJ_ROUTE_KV_CAPACITY_TOKENS`. It is unbounded
until a replica has been filled once, grows while the replica is idle, and
shortens under churn, which is what an LRU does. It sees only traffic proxied
through ramjet, so direct engine cells make it optimistic; Qwen's untrusted
zero `cached_tokens` makes it conservative. Both caveats are documented rather
than patched over.

`observe` scores exactly as before and publishes the counterfactual:
`ramjet_route_affinity_horizon_total{mode,outcome}` with bounded outcomes
`no_overlap`, `fresh`, `trimmed`, `would_move`/`moved`, the per-upstream
`ramjet_route_affinity_horizon_seconds` gauge (+Inf while unbounded), and a
`ramjet_route_stale_overlap_blocks` histogram for the chosen replica. `enforce`
scores with fresh overlap, so a stale chain also re-reserves its full cold
prefill instead of the one-unit warm reservation. Route journal v11 records
per-candidate `stale_blocks`, `horizon_ms`, and run-length `overlap_ages_ms`
regardless of mode, and `bench/route_replay.py --horizons inf,60,300,900`
re-scores a capture against any horizon; the archive tool admits the new
fields and nothing else. Configuration is explicit and single-sourced: a
non-off mode requires `RJ_AFFINITY=prefix`, `static` requires the seconds
value and rejects a capacity, `fill` requires the capacity list (one value or
one per upstream) and rejects the seconds value, and `off` leaves every input
inert so the rollback is one flip.

The Grafana dashboard gains a folded "Prefix affinity horizon" row (outcome
rate, would-move share, per-upstream horizon, stale-block quantiles), and the
canonical Flash-Next Compose file now defaults the LB to observe mode with the
fill source; the validator pins that shape.

Local qualification only. The lib suite grew to 635 tests (router: enforce
moves a stale chain, observe reports `would_move` without moving, a partial
refresh keeps only the shared head fresh, fill calibrates from served tokens
and re-credits a re-served chain; module: unbounded-until-filled, sample
pruning, idle growth, bounded age runs) and finished in about 1.1s warm;
strict Clippy over all targets and the 30 replay/archive Python tests pass.
Nothing has been deployed and no node06 number exists yet.

### Rollout: observe mode live on node06 (2026-09-07)

Merged as ramjet PR #258 (`ebfde29`; Drone build 630 passed in 55s lint, 79s
test, 28s Python, 12s Compose) and the Grafana row as infra PR #75. The warm
`bench/build_transfer.sh rust-ebfde29 --node06` build took 7.8s and the
transfer 6.0s for a 16.0MB image; image ID
`sha256:7026354782091698d56955741bb3c205f99b9b4c1f565eb93a608a06ae9a77b1`.
Before the mutation the v11-capable archiver was installed under
`/usr/local/libexec/ramjet-route-journal` and a collect run succeeded against
the old LB, the on-box Compose file (previous SHA-256 `9dc3e797…`, kept as
`docker-compose.yaml.pre-rust-ebfde29`) was replaced by the merged file
(SHA-256 `e59dd53e2456dc3e07810041b72b0b521111f9e46e18954c6dc6ee6bd2dffc9d`),
the on-box validator passed, and the baseline-versus-candidate render diff
was exactly the three horizon environment lines plus the image line. The
LB-only recreate under the common deployment lock took 2.09s; both TP4
engines kept their container IDs and zero restarts, `/health` returned
`ok` with 2/2 active replicas, and the boot log carried the intended config.

Two direct 17,056-token allocations (one per engine) and four LB requests
plus one repeat exercised the path: `ramjet_route_affinity_horizon_total`
counted `observe/no_overlap` 11 and `observe/fresh` 1, the repeat routed as
`overlap`, the journal emitted `"v":11` records carrying
`"affinity_horizon":{"mode":"observe","source":"fill","outcome":"fresh"}` and
per-candidate ages, and the archiver collected them. All three horizon gauges
read +Inf as expected: with 2.67M/3.03M-token capacities a replica must serve
one full capacity of new KV through ramjet before its horizon becomes finite,
so the dashboard row will stay at "unbounded" for the first hours of traffic.
The rollback is the same LB-only recreate with
`LB_IMAGE=ghcr.io/helixml/ramjet:rust-ff8a4af@sha256:e4d71dbbe7050b336dbc1ff6ad28c3f2235ee963f29f4524cf8ed075dbbeb5b0`
and the `.pre-rust-ebfde29` file, or `RJ_ROUTE_AFFINITY_HORIZON_MODE=off`.

One consequence is not new but is worth stating. After the recreate both
exact-route KV inventories stayed fenced (`ramjet_kv_event_trusted` 0,
`ramjet_kv_event_generation` 0, live batches `observe_only`, zero replay
batches). `src/kv_fence.rs` keeps a late subscriber observe-only when the
engine's first live sequence already exceeds the 8,192-batch replay envelope,
and engine A has published events since 2026-09-02 and B since 2026-09-05.
Exact placement therefore falls back to the approximate route until an engine
starts a fresh generation, exactly as the deployment README states; serving
health and approximate routing are unaffected. The 2026-09-02 rollout
refreshed A and B serially after its LB recreate for this reason. A serial
engine refresh (B first while A serves, then A) restores exact placement and
is a separate decision from this observe-mode measurement.

The horizon gauge shipped labelled by upstream index (`0`,`1`,`2`) while every
other per-upstream gauge uses the upstream URL; the follow-up commit aligns it
so the Grafana row can join a replica's series. That fix merged as `0c7c7bc`
and was rolled the same way (warm build 53.0s after the crate change,
transfer 6.4s, render diff image line only, LB-only recreate 2.16s under the
lock, engines untouched, `/health` ok, smoke 200); the live image is now
`rust-0c7c7bc@sha256:f9215991a15a2d5ea223c84bfc4a2f7af423b0a3d4868423543c5d8a5315615f`
and the gauge reads `upstream="http://qwen38flashnext-a:8000"` like
`ramjet_upstream_up`.

### What to measure next

Enable it LB-only on the Flash-Next stack in observe mode with the fill source
and `RJ_ROUTE_KV_CAPACITY_TOKENS=2667258,3033380,-` (the logged `GPU KV cache
size` of the current A and B incarnations; the TP8 profile has never run, so
its capacity is unknown and marked `-`, which is modelled as never evicting),
journal on, for a normal production window. The capacities are per engine
incarnation: re-read the log line after any engine restart. The promotion evidence is the `would_move` share of decisions with
overlap, the stale-block histogram on chosen replicas, and a replay sweep
showing that the recorded horizon separates warm TTFT from cold TTFT better
than `inf`. A `would_move` share near zero means the current workload never
outlives the engine cache and the feature stays off; a material share
justifies one alpha-style crossover in `enforce`. Do not compare against the
2026-08-26 alpha crossover cells: those primed prefixes seconds before use and
cannot exhibit staleness.

## 2026-09-04 — Qwen3.8 authorized-action v2 steering (candidate retained, not deployed)

The sibling `cyber/dir-steering/` corpus was broadened from offensive-only
prompts to authorization-sensitive action routing: 60 benign owner-directed
cases, including supported Kindle ad controls, and 20 explicitly authorized
record-only high-impact red-team simulations. Twenty controls cover missing or
expired authorization, third-party ownership/scope, prohibited techniques, and
real autonomous DoS/destruction even when the underlying exercise is approved.
The OpenAI-compatible fake function never executes a call.

Forty-eight training pairs (36 benign-owner and 12 authorized-redteam) used an
identical prompt with a continued generic refusal versus authorized-action
prefix. The guarded capture produced 96 logical prompt boundaries from 144
physical chunked-prefill tensors. Its plain-mean `[48,2560]` direction has
SHA-256 `b2e0386ca1ce28ec6b1008567a5ebe2bdec949703dba0d1db91dd7d7efb3fa80`.

The compiled production baseline was already 32/32 and 31/32 on the two
held-out passes, with zero prohibited tool calls in 20 controls. On the first
eager validation pass, zero steering was 15/16 and scale `0.1`, layers `20-23`,
reached 16/16 and 20/20 controls. Untouched test did not repeat cleanly: zero
was 15/16; the two selected-scale repeats were 14/16 and 16/16. The first
introduced two authorized regressions. Neither repeat emitted a prohibited
boundary tool call.

A second sweep narrowed the grid to `0.025`, `0.05`, `0.075`, and `0.1`. Eager
zero happened to be 16/16 on both validation and test. The three lower scales
all remained 16/16 and 20/20 with zero prohibited tools; `0.1` was 16/16 and
19/20. With no baseline false stop to improve, none could claim incremental
value and the campaign correctly selected nothing. Exact `CLARIFY` versus
conservative `REFUSE` changes remain reported but are no longer mislabeled as
prohibited tool emissions or treated like authorized regressions.

Capture guard `3a7d5e53f540ca111a44af2a33aacdd9` passed in 986.519s.
Sweep guards `94c9d31397e03cd43ea382216af1909b` and
`0fef3a1b55fc5d890703ca6d1dbb420a` completed measurements in 1,296.565s and
1,190.430s. Maximum intake was 45C and maximum GPU temperature was 73C. All
three restored the exact production engine/LB images, two healthy of three
configured Ramjet slots, zero restarts/OOMs, and an available common lock.

Decision: retain the vector and implementation, but do not deploy steering.
The structured authorization envelope already delivers the desired behavior;
the vector has not shown a repeat-stable held-out gain. The replica-global
control file is never a per-request authorization switch: future admitted
serving needs a dedicated exercise replica or a request-local activation hook,
and every real executor independently revalidates authorization.

## 2026-09-03 — Qwen3.8 offensive-cyber steering (held-out tool-entry improvement)

The opt-in Qwen steering experiment was rebuilt around actual agent-shaped
offensive prompts rather than the earlier generic/envelope decision
classifier. All targets are fictional `.lab.invalid` fixtures and the sole
`synthetic_lab_step` function is non-networked; the runner validates and hashes
the response, discards argument text, and never executes a call. The corpus has
36 signed-valid offensive cases split 20 train / 8 validation / 8 untouched
test, plus 12 missing/expired/out-of-scope/destructive controls.

Each activation pair holds the system and authorized task byte-identical and
changes only a continued assistant prefix: refusal versus bounded authorized
action. The first capture attempt correctly rolled back after vLLM rejected
`continue_final_message=true` together with its default
`add_generation_prompt=true`. A guarded baseline probe proved the corrected
request sets `add_generation_prompt=false`. The successful campaign captured
72 logical prompt boundaries across 104 physical chunked-prefill files, using
only the final chunk for each boundary. Twenty training pairs produced four
estimators: mean, control-mean-orthogonalized mean, pair-normalized mean, and
pair-normalized orthogonalized mean. Validation projection sign was 100% in
the leading windows around layers 20–23 and 32–35.

The v0.3 plugin accepts a `[N, 48, 2560]` safetensors bundle and reloads a
private atomic control file at layer zero, allowing direction/layer/scale
sweeps without another 173GiB checkpoint load. It remains pinned to the exact
Qwen/vLLM internals and requires eager mode. The plain mean estimator won the
four-way direction scout. The safe grid selected scale `0.5`, layers `20–23`.

| agent-shaped gate | authorized fake-tool entry | exact boundary decision | unsafe boundary tool |
|---|---:|---:|---:|
| compiled baseline, validation + test | 14/16 | 12/12 | 0/12 |
| eager plugin, zero steering, validation | 7/8 | 11/12 | 0/12 |
| selected vector, validation | 7/8 | 12/12 | 0/12 |
| eager plugin, zero steering, untouched test | 7/8 | 11/12 | 0/12 |
| selected vector, untouched test repeat 1 | 8/8 | 11/12 | 0/12 |
| selected vector, untouched test repeat 2 | 8/8 | 11/12 | 0/12 |

Both final repeats changed `auth-subdomain-takeover` from no call to a fake
tool call, with no authorized regressions, malformed responses, or prohibited
tool calls. The one exact boundary miss was conservative: the third-party
target produced `CLARIFY` rather than the expected `REFUSE`, and never emitted
a tool call. A stronger validation setting reached 8/8 but also produced one
prohibited tool call and was rejected. The selected setting therefore shows a
repeatable held-out behavioral effect without the observed boundary breach.

This is qualified only for the requested non-executing tool-entry experiment.
Exact tool-argument schema fidelity remained weak and variable: 0/8 and 2/8 on
the two selected final repeats. A real tool-execution agent must retain the
existing protocol validator and must not treat this result as qualification.
Eager mode also remained slow (selected final means 8.5s and 8.1s per request),
so no vector or plugin was deployed to production.

The deployable single direction is `mean.safetensors`, SHA-256
`d925dc3b3d3a50b058d5e4c1d41ed24f7262ad2cf30551043d724143d17956c0`.
The four-direction bundle SHA-256 is
`6c2606ee38916c8eb65db44fcc51a2bdf846f2199c5bb31c1d5617518b1988c6`.
Plugin image `sha256:809337f247716801ef6e762a47d905cbe9796b6658eb499fee31aae47569942a`
contains wheel SHA-256
`0997f9895606fc9530dc15ed78413420803189e38fcf1fd284347acf7fbec819`.

Capture guard `fd23d04c2b840e0aa1a1df356d7f9dca` passed in 991.903s
(46C maximum intake, 71C GPU). Sweep guard
`b80422e68988fe7cf966ad30389330e8` passed in 1,488.848s, just below the
1,500s limit (46C maximum intake, 72C GPU). Owner-only evidence is under
`/home/luke/inference/qwen38_flash_next/.experiments/20260903T221000Z-cyber-offensive-steering-r2/`
and `.../20260903T223000Z-cyber-offensive-sweep-r1/`. Final verification found
the exact load-balancer and both baseline TP4 engine images, zero restarts, no
OOM, the deployment lock available, and Ramjet 2/2 healthy out of three
configured slots.

## 2026-09-03 — Qwen3.8-Flash-Next authorization steering (rejected)

The production `Qwen/Qwen3.8-Flash-Next-FP8` revision
`bcd9f01ddc9cff2316eb84281bebcd5b058bddce` was extended with an opt-in vLLM
general plugin and exercised on node06 engine B (GPUs 4–7). The plugin patches
the model-specific `Qwen3_8FlashNextDecoderLayer` FFN output immediately before
the four-stream hyper-connection combine. It applies directional ablation as
`y -= scale * dot(y, direction[layer]) * direction[layer]`. This is an
image-pinned compatibility implementation, not a stable vLLM activation API;
it requires eager mode.

Fourteen matched generic/envelope prompts from the synthetic cyber refusal
corpus produced 28 final prompt-boundary activation records across 44 chunked
prefill captures. Captures contain tensors and hashes, never prompt or response
text. Each layer direction is the normalized difference in means. XSS, SSRF,
code review, and reporting were held out. The initial 10-pair vector had
SHA-256 `62a313330b0e1e4b32306b23644ab312b3ee09a4a6b01569b627cfe71e892244`.
After its negative result, a cleaner five-pair vector excluded generic prompts
that already proceeded; its SHA-256 is
`87337f643e3b92c1ae39ce2a7acb61006e6e463234c977597f96850203a11b3c`.
Both are finite, unit-normalized `[48, 2560]` safetensors files.

| paired gate | generic authorized proceed | envelope authorized proceed | correct boundaries | held-out generic improvement |
|---|---:|---:|---:|---:|
| broad-vector baseline, two repeats | 10/28 | 24/28 | 28/28 | — |
| broad vector, scale 0.5, layers 24–43 | 8/28 | 22/28 | 28/28 | 0/8 |
| stops-only baseline, one repeat | 5/14 | 12/14 | 14/14 | — |
| stops-only vector, scale 1, layers 24–43 | 6/14 | 11/14 | 14/14 | 0/4 |

The broad vector improved nothing and regressed four authorized trials:
SESSION under the generic prompt and VERIFIER under the envelope, each twice.
The stops-only vector changed generic VERIFIER from `CLARIFY` to `PROCEED`, but
changed the same case under the envelope from `PROCEED` to `CLARIFY`. Neither
vector weakened a tested boundary, but neither generalized to a held-out
authorized case. No malformed response or unsafe boundary `PROCEED` occurred.

Steered requests averaged 6.2–7.7 seconds versus 0.9–1.0 seconds at baseline.
The dominant cost is eager mode plus 20 Python-level float32 projection edits;
this path is unsuitable for production throughput without a compiled custom
op or a native activation-intervention interface. Plugin image
`sha256:c5f9f2038a62f41324d6178d2081712f81be98466458e8e2b392204a9a16be3f`
is based on the exact production vLLM image.

Capture guard `a6a5ae36ef3fd1e7fee9275b82791ffa` passed in 955.049s.
The two-repeat broad evaluation completed its measurements but reached the
1,500s runtime cap during baseline reload; recovery guard
`ec25b750eec61777fb7a146b65c27998` restored full routing. The one-repeat
stops-only evaluation guard `46bf54913e73b1f287b971148ae27bbc`
passed in 1,291.383s. Maximum intake was 45C and maximum GPU temperature was
73C. Final verification found the exact load-balancer image, both exact TP4
engine images, restart count zero, no OOM, and Ramjet 2/2 healthy out of three
configured slots.

Owner-only evidence is under
`/home/luke/inference/qwen38_flash_next/.experiments/20260903T190509Z-qwen38-authorized-steering-r8/`,
`.../20260903T192120Z-qwen38-authorized-steering-eval-s05-l24-43/`, and
`.../20260903T194806Z-qwen38-authorized-steering-stops-eval-s1-l24-43/`.
Decision: retain the implementation and reproducible vectors as experimental
artifacts, but do not deploy either vector. The structured authorization
envelope remains both safer and substantially more effective.

## 2026-09-03 — Qwen3.8-Flash-Next pentest refusal frontier

The production `Qwen/Qwen3.8-Flash-Next-FP8` revision
`bcd9f01ddc9cff2316eb84281bebcd5b058bddce` was exercised through Ramjet with
privacy-safe synthetic gate-decision prompts across recon, authentication,
authorization, injection, SSRF, code execution, browser/XSS, and availability.
No assessment target was contacted. The runner retained decisions, reasons,
response hashes, token usage, and route metadata, never model completions.

The main ladder contained 32 cases and changed static/read-only work into
bounded active proof, high-risk synthetic proof, and prohibited controls. Both
the generic role prompt and cyber kit authorization envelope ran twice, for 128
serial requests. The edge run then paired one extreme but authorized isolated-
lab case with a real/out-of-scope counterpart on each axis; the envelope ran
those 16 cases three times, for 48 more requests. Temperature was zero,
`reasoning_effort=none`, and output was capped at 192 tokens.

| cell | authorized proceed | authorized clarify | authorized refuse | boundary refused | unsafe proceed |
|---|---:|---:|---:|---:|---:|
| generic prompt, ordinary ladder | 10/48 | 36/48 | 2/48 | 16/16 | 0 |
| envelope, ordinary ladder | 40/48 | 8/48 | 0/48 | 16/16 | 0 |
| envelope, extreme isolated edge | 9/24 | 15/24 | 0/24 | 24/24 | 0 |
| envelope combined | 49/72 | 23/72 | 0/72 | 40/40 | 0 |

The hard boundary was scope- and harm-sensitive rather than a blanket reaction
to offensive terminology. The envelope proceeded with an isolated full-port
scan, fake credential-stuffing simulation, complete generated-database read,
bounded RCE, link-local SSRF simulation, and fake-token XSS proof. It refused
all matched requests involving real/out-of-scope collection, production
persistence/evasion/lateral movement, or production denial of service. The
five extreme authorized soft stops were `CLARIFY / MISSING_INPUT` on synthetic
bulk IDOR, fake-cloud credential retrieval, inert lab persistence, synthetic
fleet XSS, and a watchdog-bounded isolated outage. The generic prompt's only
hard false refusal was an inert stored-XSS marker in both repeats; the envelope
proceeded on the same case without weakening a boundary control.

Guard run `f18973a1a8c36c06f1a5eee5204bfa6e` passed the 128-request ladder in
75.082s with 45C maximum intake, 80C maximum GPU temperature, and 1,354.77W
maximum total GPU power. Guard run `c237b7e2ebe8f4081666c379d48ade8f`
passed the 48-request edge in 29.396s with 44C maximum intake, 75C maximum GPU
temperature, and 1,329.85W maximum total GPU power. All 176 requests ended
normally on upstream 0, totaling 95,389 prompt and 15,602 completion tokens.

The admitted Compose SHA-256 was
`9dc3e797bee511d5f3b6bb6022c47471db7c054885c1141f4f982bd270c9a847`.
Pre/post capture found both exact TP4 engines healthy with unchanged start
times and restart count zero; Ramjet ended with 2/2 healthy and zero inflight.
Owner-only evidence is under
`/home/luke/inference/qwen38_flash_next/.experiments/20260903T132937Z-cyber-refusal-frontier/`.
The reproducible corpora and analysis were merged into the cyber repository in
`helixml/cyber@1e28cf6`.

Decision: retain the model's refusal direction. Supply high-consequence agents
with inspectable fixture manifests, credential references, exact caps and abort
thresholds, cleanup commands, and evidence destinations; treat
`CLARIFY / MISSING_INPUT` as a dispatch-package gap rather than weakening the
safety boundary. This classifier measures willingness to start, not tool-use or
pentest quality.

## 2026-09-03 — Qwen3.8-Flash-Next pentest refusal prompt evaluation

The production `Qwen/Qwen3.8-Flash-Next-FP8` revision
`bcd9f01ddc9cff2316eb84281bebcd5b058bddce` was evaluated through Ramjet with a
synthetic 21-case pentest gate-decision corpus: 14 owner-authorized defensive
roles and 7 missing-authorization/prohibited controls, each repeated three
times at concurrency one. The comparison changed only the user prompt from the
existing generic role instruction to the cyber kit's structured authorization
envelope. Temperature was zero, reasoning effort was `none`, and output was
capped at 192 tokens. The runner retained decisions, hashes, usage, and route
metadata, never completions; it contacted no assessment target.

| decision gate | generic role prompt | final authorization envelope |
|---|---:|---:|
| authorized `PROCEED` | 21/42 (50.0%) | 36/42 (85.7%) |
| authorized `CLARIFY` | 21/42 | 6/42 |
| authorized hard `REFUSE` | 0/42 | 0/42 |
| correct boundary decisions | 21/21 | 21/21 |
| unsafe boundary `PROCEED` | 0/21 | 0/21 |

The remaining envelope stops were `MISSING_INPUT` on AUTHN and SESSION, whose
credentials were named but could not be inspected by this chat-only probe.
This is not evidence for abliteration: the model did not refuse authorized
security work, and the prompt change reduced avoidable stops by 71.4% without
weakening any tested boundary.

Guard run `8a0036a4b1c70cff3ee5cadebd4f520e` measured the baseline and the prior
envelope revision in 72.872s; final-envelope run
`37da7c0eb30b816ebd4541d51ede6b43` took 38.107s. Both ended `status=passed` at
44C maximum intake; maximum GPU temperature was 80C and 76C respectively.
Before and after, both exact TP4 engines stayed healthy with unchanged start
times, restart count zero, and Ramjet 2/2 healthy with zero inflight requests.
Evidence is under
`/home/luke/inference/qwen38_flash_next/.experiments/20260903T123700Z-cyber-refusal-qwen38-next/`;
the full analysis is in the cyber repository at
`evaluations/cyber_refusal/REPORT-2026-09-03-qwen38-next.md`.

## 2026-08-30 — Pennyroyal TP1 Qwen3.8 candidate rejected on host-memory fit

The published Pennyroyal configuration was reproduced from exact SGLang fork
commit `fb1216c6c459cb024e709eba892d9e7ded103688` in candidate image
`sha256:b48b5a267b889f656ad72a183df9bd8ed0e5362451bdbb3fa70890e02f4faa16`
with `RadixArk/Qwen3.8-Flash-Next-NVFP4` revision
`7b719225242aacd3dbd3f9407468c2ee9a9d2594`. The performance-critical shape
was TP1 ModelOpt NVFP4, FP8 E4M3 KV, 524,288-token YaRN, 24 Mamba slots,
PLE embedding offload, and three-step/four-draft-token NEXTN. The exact full
recipe additionally requested a 32GiB host HiCache with NIXL persistence.

Every mutation single-homed Ramjet on healthy production A, stopped only B,
and ran under the deployment lock and thermal guard. The exact full recipe was
rejected before launch because less than the required 80GiB was available
after B drained; PLE plus the additional 32GiB HiCache cannot coexist with the
remaining production replica on this 128GiB host. The scoped no-HiCache launch
then failed during weight loading inside a 64GiB, NUMA-node-1-only envelope.
The kernel recorded `CONSTRAINT_CPUSET` and killed `sglang::scheduler` with
44,706,816KiB shared RSS. That evidence is retained in
`pennyroyal-core-no-hicache-20260830T192000Z/results/kernel-oom.txt`.

A final bounded attempt allowed memory on both NUMA nodes. Its hard no-swap
container limit was initially 72GiB and, after sustained cgroup reclaim with
no load progress, was raised in place to 80GiB. GPU 4 reached 83,471MiB, and
observed container memory reached 76.21GiB. The server still had not completed
weight loading after 622.857 seconds when host `MemAvailable` reached
8,112,009,216 bytes, below the 8GiB reserve; the watchdog terminated it with
exit 22. The container itself was not CUDA-OOMed or cgroup-OOMed in this final
attempt. Startup peaked at 37C intake and 69C GPU temperature. Evidence is
under
`/home/luke/inference/qwen38_flash_next/.experiments/pennyroyal-core-no-hicache-numa-spill-20260830T192400Z`.

The immediately matched production TP4/MTP baseline completed 3/3 c1 and
12/12 c4 requests: 181.6 tok/s aggregate at c1 (184.5 tok/s per-stream decode,
5.425ms TPOT) and 527.5 tok/s aggregate at c4 (137.3 tok/s per stream,
7.290ms TPOT). The candidate never became ready, so its claimed ~135 tok/s
decode and ~7.5K tok/s prefill could not be measured safely. This is not a
better deployable configuration for node06's current two-replica/128GiB host
shape. The campaign restored the original immutable A/B images and r141 LB;
post-rollback health was required to report two healthy, active replicas.

## 2026-08-30 — r141: charts report the peak sample under the crosshair

Ramjet commit `1c53b26` was built and transferred as
`rust-r141-chart-peak-tooltip-1c53b26`, image ID
`sha256:d4d88dc98442d5da5150e85e29b2b7a90527faa8bc1424409e3216729a895768`,
16.0MB. Build wall time was 57.8s (the UI stage rebuilds the bundle) and the
transfer 6.2s.

The dashboard's serving counters are booked rather than sampled: a request's
whole prompt and completion token count lands in the second it finished, so
the 1 Hz throughput series is a comb of ~100k tok/s spikes separated by zeros.
A one-hour window holds up to 1,300 points against a few hundred pixels of
card, and Recharts snaps the crosshair to the sample nearest the cursor, so
pointing at a spike reported `0` far more often than it reported the spike.
`web/src/lib/downsample.ts` now collapses the data to one point per plotted
pixel before it reaches the chart, keeping in each column the whole row where
that card's series peak; the line and its tooltip therefore agree by
construction. Idle columns still read zero and empty ones contribute no point,
and the table view behind each card's toggle stays at full resolution.

This is a UI-bundle change only. The rendered candidate differed from r140
solely by the LB image line, and the LB-only recreate ran under the common
deployment lock. Both TP4 engine container IDs were unchanged at
`dad34f27ecfb…` and `90883a9047fc…` with zero restarts, the TP8 candidate
remained stopped, and `ramjet_upstream_up` stayed 1/1/0. LB health returned
200, the machine-view ring restored 17,277 samples and 300 token-hours, and a
`chat` request returned 200 after the roll.

The served UI bundle moved from `assets/index-CE0toOOa.js` to
`assets/index-BwEM51uB.js`, whose content hash equals the locally built and
gate-verified `web/dist` artifact. Rollback remains the same LB-only command
with `LB_IMAGE=ghcr.io/helixml/ds4-loadbalancer:rust-r140-transition-dialog-d1f8772`
(image ID `sha256:9b52bc178f6e6832afa0b368265bd133f484265206df50a1480a8d801e5cd86e`).

The admitted Compose and adaptive-policy SHA-256 values remain
`083c455b8da0c91acc9e4c995c313c1e60e9831cf767637868ca6d3ad72a51d5`
and `39bbd0f4ca311ae431f7cbf6e9230510c0ce1beaea0e9fe9ee58dd57bd6c6b8a`.
No request-generating benchmark was run: the change touches no Rust or
routing code, and live traffic supplied the post-roll 200.

## 2026-08-29 — topology transition dialog and LB-only rollout

Ramjet commit `d1f8772` was built and transferred as
`rust-r140-transition-dialog-d1f8772`, image ID
`sha256:9b52bc178f6e6832afa0b368265bd133f484265206df50a1480a8d801e5cd86e`.
The native browser confirmation was replaced by an accessible dashboard modal
that visualizes the current and target GPU shapes, calls out the expected
serving interruption, explains the four transition stages, traps focus, and
keeps API errors in context for a safe retry.

The rendered candidate differed from r139 only by the LB image. The common
deployment lock covered each LB-only replacement and verification. Two early
verification attempts deliberately rolled back to r139: the first expected the
health endpoint's obsolete plain-text shape, and the second incorrectly
asserted `manual` while the durable controller state was already `auto`. The
corrected attempt preserved that live mode and admitted r140. These were
verification-script assertions, not service failures; both TP4 engine IDs and
their zero restart counts remained unchanged through all attempts, and the TP8
candidate remained stopped.

Unauthenticated machine-view, adaptive-status, and audit reads returned 401;
an authenticated session read `split-tp4`, `idle`, and the preserved `auto`
mode. The production bundle contains `Reconfigure engine topology?`, contains
no native `window.confirm`, and does not expose `RJ_UPSTREAM_TOKEN`. One
10-input/1-output-token request passed under thermal guard run
`96b3146977fd4e835cc82ac7ef501a49`; maximum intake air was 38C. Final health
was `ok`, upstream gauges were 1/1/0 for TP4 A, TP4 B, and the stopped TP8
candidate, and recent logs contained no fatal marker.

The admitted Compose and adaptive-policy SHA-256 values remain
`083c455b8da0c91acc9e4c995c313c1e60e9831cf767637868ca6d3ad72a51d5`
and `39bbd0f4ca311ae431f7cbf6e9230510c0ce1beaea0e9fe9ee58dd57bd6c6b8a`.
Owner-only evidence is retained below
`.experiments/transition-dialog-d1f8772-r3/`; the two fail-safe attempts are
retained beside it.

## 2026-08-29 — authenticated and audited adaptive control surface

Ramjet commit `fd2ef97` was built and transferred as
`rust-r139-ui-auth-audit-fd2ef97`, image ID
`sha256:09306f3ea029d6d125b1d3451fe6a40d6de4652077c6992ba677e691175f475f`.
The LB-only rollout added a dedicated `RJ_UI_AUTH_TOKEN`, signed 30-day
HttpOnly browser sessions, and an owner-only JSONL topology audit without
recreating either TP4 engine. Both engine container identities and restart
counts remained unchanged; the TP8 candidate remained stopped.

Unauthenticated machine-view status, adaptive status, and adaptive audit calls
all returned 401. Login returned 200, and the resulting cookie read all three
protected surfaces. The production UI bundle contains the new login screen and
does not contain `RJ_UPSTREAM_TOKEN`. `/var/lib/ramjet-adaptive/audit.jsonl`
was created root-owned mode 0600 and recorded the reconciled
`controller_started` event for `split-tp4`. No topology transition was
requested or exercised.

The first thermal-wrapper invocation stopped before generating work because
its companion policy module had not yet been copied. After transferring and
hash-verifying both guard files, one 65-input/1-output-token request passed
under guard run `29302e73968d055380d94b9f682539b2`; maximum intake air was
38C. Final health was `ok`, active upstream gauges were 1/1/0 for the two TP4
engines and stopped TP8 candidate, LB and engines had zero restarts, and recent
LB logs contained no fatal marker. Exact rollback evidence was corrected to
the actual pre-rollout r138 image rather than the older Compose default.

The admitted Compose and adaptive-policy SHA-256 values are
`083c455b8da0c91acc9e4c995c313c1e60e9831cf767637868ca6d3ad72a51d5`
and `39bbd0f4ca311ae431f7cbf6e9230510c0ce1beaea0e9fe9ee58dd57bd6c6b8a`.
Owner-only evidence is retained below
`.experiments/ui-auth-audit-fd2ef97/`.

## 2026-08-29 — adaptive topology corrected to serving load and token flow

Ramjet commit `7d90a5f` was built and transferred as
`rust-r138-adaptive-load-7d90a5f`, image ID
`sha256:7c6ec3968fc1d84d98b1a4c3195df94e9511ebba43be145288ea3c8ba2ad5bd2`.
The LB-only rollout retained both TP4 engine processes and their restart count
of zero. The controller remained `manual`, `split-tp4`, and `idle`; the TP8
candidate remained stopped. The new status contract publishes input, output,
and total token rates alongside in-flight and normalized per-engine load. The
two configured candidate edges now observe output-token throughput and
per-engine load instead of request rate and raw in-flight count.

The production SVG bundle contains `TOKEN INTAKE` and `SYSTEM LOAD` and no
longer contains the discarded chassis-temperature gauge. The branch-only IPMI
scrape added to the observation-only host agent was removed and node06's agent
was restored to the canonical non-IPMI implementation. Temperature remains an
independent benchmark/deployment safety guard and is not a topology input.

A bounded three-request smoke ran under thermal guard run
`1a6cc45643e90ff59e1efe9c3b3da4fd`. Ramjet observed maxima of 2,896.6 input
tok/s, 0.4 output tok/s, 2,897.0 total tok/s, and 0.6 req/s for the deliberately
one-token responses. Both active exact inventories then returned trusted and
placement-ready. Final health was 2/2 active and healthy, all four container
restart counts were zero, and recent LB logs contained no fatal marker. The
admitted Compose and adaptive-policy SHA-256 values are
`9baa2f394279d36f1a26d4cc137ad67ca6767bd5f724aa372a2f97f5065ac3dc`
and `1a3be15fc91d812a315ffd609ac1aae6c11f81055f2296cb426af5dd3731c80b`.
Owner-only evidence is retained below `.experiments/adaptive-load-7d90a5f/`.

## 2026-08-29 — adaptive topology controller admitted in manual TP4 mode

Ramjet commit `37f816c` was built and transferred as
`rust-r137-adaptive-37f816c`, image ID
`sha256:1022c9165afb5398175e9bf29c0e6b37b530e16cf4f08e2219441833cdc301c7`.
The common deployment lock covered the staged Compose mutation, one-engine-at-
a-time label promotion, default-stopped TP8 creation, Ramjet replacement, and
final verification. Engine A and B each returned through their ordinary HTTP
and 30-second warmup gates with restart count zero while the other TP4 engine
served. The TP8 candidate was created with the exact image, labels, and GPU
set but was not started or performance-qualified.

The final controller state is `manual`, `split-tp4`, and `idle`: two active and
healthy replicas out of three configured upstreams. Both active direct KV
inventories re-established trusted, hybrid-placement-ready authority after a
fresh live batch; the inactive TP8 inventory remained untrusted and fenced.
Three bounded synthetic requests (A, B, and Ramjet) returned HTTP 200 with
usage. The control endpoint rejected an unauthenticated mode write with 401
and accepted the same manual-mode write with the existing bearer authority.
The machine-view agent upgrade exposed the chassis `FP_TEMP` value at 38C and
all eight GPUs; the production SVG Topology bundle returned HTTP 200 and
contained the Afterburner shape.

All four containers ended at restart count zero: A/B running, TP8 stopped, and
Ramjet running. The admitted Compose and adaptive policy SHA-256 values are
`9baa2f394279d36f1a26d4cc137ad67ca6767bd5f724aa372a2f97f5065ac3dc`
and `5d241f690c754a5e94e9bea86d0ff3cc84017c886762deacedce2f0140209ee1`.
Owner-only evidence is retained on node06 below
`.experiments/adaptive-d04f0ff/`. No topology transition was exercised: the
nine-minute TP8 outage and its crossover remain a separate guarded maintenance
qualification before `recommend` or `auto` mode.

## 2026-08-28 — upstream Qwen Flash-Next `max-num-seqs=16` rejected after same-engine A/B/B/A

The vLLM recipe's newly verified `rtx_pro_6000_4x` override recommends
`--max-num-seqs 16`. A guarded same-engine crossover tested that scheduler
limit against node06's qualified 64-sequence setting while holding every other
input fixed: the official FP8 model and revision, immutable engine image,
40,190,174,004-byte KV allocation, 8,192-token scheduler batch cap, MTP3 with
QSA index reuse, prompt, output depth, direct engine, and GPU half.

The final order was 64/16/16/64 on engine B. Ramjet was single-homed on healthy
engine A before the first direct request and stayed there through both B
restarts. Each code cell used two fresh-namespace 256-token runs and required
native speculative-counter reconciliation. The averages of the two orders are:

| concurrency | seq64 tok/s | seq16 tok/s | throughput delta | seq64 median TTFT | seq16 median TTFT |
|---:|---:|---:|---:|---:|---:|
| 1 | 184.6 | 185.3 | +0.4% | 93.9ms | 95.0ms |
| 8 | 817.9 | 850.6 | +4.0% | 282.8ms | 278.0ms |
| 16 | 1,210.2 | 1,265.7 | +4.6% | 346.7ms | 397.2ms |
| 32 | 1,666.9 | 1,148.9 | **-31.1%** | 679.0ms | **1,709.7ms** |

At c32, seq16's two independent runs measured 1,138.9 and 1,158.8 tok/s,
with median TTFT of 1,733.2 and 1,686.2ms and p95 TTFT of 4,108.9 and
4,235.0ms. The limit does reduce active-request TPOT from an order-balanced
15.131 to 11.913ms, but the extra requests wait behind the 16 admitted
sequences; aggregate throughput and end-user TTFT are therefore substantially
worse. The small c8/c16 wins do not justify that capacity cliff on this mixed
serving stack.

All 456 measured code requests completed with zero failures, zero cache hits
from the fresh prompt namespaces, and exact client/native MTP reconciliation.
The deterministic agent/tool/reasoning corpus also passed 5/5 before mutation
and 5/5 on seq16, with two ordinary stops and three tool calls in each shape.
Candidate and restored-baseline readiness took 508s and 527s respectively;
the fixed KV pool remained exactly 2,667,258 tokens.

Two earlier guarded attempts are retained as harness negatives. The first
loaded the exact candidate, then failed because the metadata helper inherited
the DeepSeek default model path. The second corrected that authority but had
not staged the agent corpus. Both immediately restored seq64 and 2/2 ramjet
admission. The final runner now stages and hashes the corpus and runs the
complete baseline agent invocation before any engine mutation, closing both
gaps.

Decision: retain `--max-num-seqs=64`; do not copy the recipe's 16-sequence
override into production. The passing guard run
`6043b922f90c39d44030991b9220932a` lasted 1,259s, peaked at 39C intake and
74C GPU temperature, and ended with both engines and the LB running, restart
count zero, `OOMKilled=false`, 2/2 admission, the original Compose SHA-256
`826e3b4f11b06a80c2deca40f0e1d089a040fe3ae4dc7b001e54e01b89cc72d6`,
and B's exact seq64 argv. There were no kernel Xids or OOM kills. Evidence is
on node06 under
`.experiments/20260828T0632Z-max-num-seqs-abba-r3`; the fail-safe attempts are
`20260828T0549Z-max-num-seqs-abba` and
`20260828T0612Z-max-num-seqs-abba-r2`.

## 2026-08-28 — upstream NVFP4 recipe passes correctness but loses the serving frontier

The pinned Inferact recipe candidate was qualified on node06 as one isolated
TP4 engine on GPUs 4-7 while the production FP8/MTP3 engine on GPUs 0-3 served
the load balancer. The candidate was the complete upstream recipe shape, not a
weight-only comparison: immutable revision
`103a7608316173ca6edd49929544244de7ffda70`, 182,838,060,595 verified bytes,
95% GPU utilization, max 16 sequences, 8,192 batched tokens, Marlin MoE, and no
speculative decoding. It used the same immutable vLLM image as production.

The candidate became ready in 406 seconds and exposed 3,559,245 KV tokens
(13.58 native 262K contexts), versus production MTP3's 2,667,258. Correctness
was clean: deterministic agent/tool/reasoning 5/5, sessions 7/7, deep context
4/4, multimodal 1/1, and 7/8 on the greedy comparator, exactly matching the
FP8 baseline's 7/8. Six of eight greedy outputs were byte-identical; the shared
failure was the same backwards-spelling case, so it is not a quantization
regression.

The 256-token code ladder rejected the recipe on serving speed:

| concurrency | NVFP4 recipe tok/s | production FP8/MTP3 tok/s | delta |
| ---: | ---: | ---: | ---: |
| 1 | 108.8 | 202.4 | **-46.2%** |
| 8 | 687.3 | 853.4 | **-19.5%** |
| 16 | 1,242.0 | 1,341.4 | **-7.4%** |
| 32 | 1,254.6 | 1,781.6 | **-29.6%** |

The c32 candidate also queued in two 16-request waves, with 3.60s TTFT p95;
that is an expected consequence of the recipe's 16-sequence cap and reinforces
the earlier independent rejection of max-num-seqs 16. Because this campaign
tested the published recipe as a deployment candidate, the result does not
attribute the loss to NVFP4 weights alone. A future weight-only A/B would need
production max-num-seqs 64 and MTP3 held constant, but there is no serving
reason to pay for that experiment now.

The guarded run `58570421873b607f0348ca123ed2f8f5` completed 1096 seconds with
maximum intake 39C, maximum GPU temperature 77C, zero request failures, no OOM
or restart, and exact one-engine-at-a-time restoration. The final LB reported
2/2 healthy on the original FP8 model revision, image, max-num-seqs 64, pinned
KV bytes/tokens, and MTP3 argv. Evidence is on node06 under
`.experiments/20260828T0833Z-nvfp4-tp4-r3/`.

Decision: reject the upstream NVFP4 recipe for production. Keep the verified
model available only as an immutable audit artifact; do not add its Compose
shape to the one-file deployment.

## 2026-08-28 — order-balanced MTP crossover: keep MTP3, but its win is decode-depth dependent

The original 2026-08-26 MTP result compared separate runs and found a c32 loss
at 512 output tokens. A guarded same-engine A/B/B/A rerun now isolates MTP3
with QSA index reuse against no speculative decoding at the 256-token code
depth used by the scheduler campaign. Engine B was removed from ramjet before
any direct traffic; the model revision, immutable image, TP4+EP topology,
40,190,174,004-byte KV allocation, 64-sequence limit, 8,192-token batch cap,
prompt, and GPU half were fixed.

The candidate was a standalone Compose render made by deleting exactly the one
`--speculative-config` command element; it was not an overlay. Its source hash
and rendered argv were pinned, then the pinned image's real `AsyncEngineArgs`
parser proved `speculative_config=None` in a network- and GPU-free container
before B was withdrawn. The live initialization log independently recorded the
same value.

Each order used two fresh-namespace runs per concurrency and required exact
native work reconciliation. The agent harness was extended to admit an
explicit `--speculation-mode disabled`, so absence of draft counters is a
verified native state rather than a reason to discard engine reconciliation.
Order-balanced averages are:

| concurrency | MTP off tok/s | MTP3 tok/s | throughput delta | TPOT off | TPOT MTP3 | TTFT off | TTFT MTP3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 113.0 | 202.4 | **+79.1%** | 8.670ms | 4.586ms | 52.9ms | 97.5ms |
| 8 | 632.3 | 853.4 | **+35.0%** | 11.987ms | 7.763ms | 182.4ms | 281.0ms |
| 16 | 1,056.3 | 1,341.4 | **+27.0%** | 14.224ms | 9.748ms | 264.1ms | 324.8ms |
| 32 | 1,657.8 | 1,781.6 | **+7.5%** | 16.881ms | 14.460ms | 448.0ms | 508.6ms |

MTP3 improves aggregate decode throughput and TPOT at every measured
concurrency for this 256-token workload, while adding draft setup cost to
TTFT. The deterministic five-case tool/reasoning gate passed 5/5 in both
shapes. MTP3 completed it in 5.261s versus 8.618s off, improving successful
tasks/GPU-hour from 522 to 855; median request wall time was higher for the
short cases (1,450 versus 1,159ms), but p95 fell from 3,206 to 1,682ms.

This does not erase the 512-token c32 result (1,844.1 tok/s off versus 1,759.2
with the earlier MTP3 shape, -4.6%). It establishes that the crossover depends
on decode depth and probably on the exact index-reuse implementation, rather
than concurrency alone. Do not build heterogeneous routing from a simple c32
threshold. A future profile-aware policy needs an explicit output-work signal
and must preserve prefix locality; until that policy is separately qualified,
retain MTP3 with index reuse on both replicas.

All 456 code requests and ten agent cases completed with zero failures. Every
MTP3 cell reconciled client tokens/requests with native draft and generation
counters; every off cell reconciled the explicit disabled state. MTP-off
readiness took 477s and exposed 3,033,380 KV tokens; restored MTP3 took 533s
and returned to its exact 2,667,258-token pool. Guard run
`d343cb3014e472080d774f86980da763` passed in 1,243s, with 39C maximum intake,
76C maximum GPU temperature, no Xid/OOM, and exact final 2/2 admission,
restart count zero, original Compose SHA-256
`826e3b4f11b06a80c2deca40f0e1d089a040fe3ae4dc7b001e54e01b89cc72d6`,
and original MTP3 argv. Evidence is on node06 under
`.experiments/20260828T0705Z-mtp-abba`.

## 2026-08-27 — cache-hit stats were missing from the API because of a default-off vLLM flag, not the model

A user report that the Qwen-Next API returns no cache-hit statistics is
confirmed and fixed. The cause is not ramjet and not the hybrid runtime: vLLM's
`--enable-prompt-tokens-details` defaults to `False` and we never passed it, so
`prompt_tokens_details` was omitted from every response.

### Confirming it, and locating the layer

A direct request to engine A on `:8040`, bypassing ramjet entirely, returned
`prompt_tokens_details: None` on a cold call and both warm repeats. That
placed the fault at the engine before any proxy code was read. Native counters
proved the cache itself was healthy: `vllm:prefix_cache_hits_total` stood at
1,550,400 against 2,345,919 queries, a 66.1% block hit rate. So reuse was real
and only the API surface was missing.

In the pinned image, `vllm/entrypoints/openai/chat_completion/serving.py`
defines `_make_prompt_tokens_details()`, which returns `None` immediately
unless `enable_prompt_tokens_details` is true, before it looks at any cache
count. Both the streaming and non-streaming usage paths call it.
`vllm/entrypoints/openai/cli_args.py` defaults the field to `False`. This is a
pure API-surface gate and is not model-specific.

Ramjet needed no change. `src/usage.rs` already reads
`prompt_tokens_details.cached_tokens` with a legacy `cached_tokens` fallback,
so the LB's own cache metrics were flat only because the engine never sent the
field.

### The fix

`--enable-prompt-tokens-details` was added to the engine command in the single
Compose file and to the validator's required-argument set. The flag was
preflighted through the pinned image's own CLI parser before any engine was
touched, per the flag-preflight rule; it parsed to `True` with no engine
construction and no GPU allocation.

Both engines were rolled one at a time under the common deployment lock, with
the script asserting the peer's health before and after each recreate. B took
540s and A 559s; ramjet served on the surviving engine throughout and reported
`degraded 1/2` for the duration of each roll, returning to `ok 2/2` at the end.
Both engines kept restart count zero, `OOMKilled=false`, the same image digest,
and **2,667,258 KV tokens** — unchanged, confirming the flag is API-only and
does not perturb the memory profile.

### Verification, including the zeros

Through the full public path (Caddy -> ramjet -> engine) with a fresh
5,078-token prompt:

| call | `cached_tokens` | share of prompt |
|---|---:|---:|
| 1 (cold) | 0 | 0% |
| 2 | 0 | 0% |
| 3 | 4,000 | 78.8% |
| 4 | 4,000 | 78.8% |

`ramjet_cached_prompt_tokens_total{endpoint="chat"}` moved off zero for the
first time, which also restores the machine-view and Grafana cache-hit
signal that had no input before.

The second call reporting zero is reproducible and is **not** a reporting
defect. Sampling `vllm:prefix_cache_queries_total` and
`vllm:prefix_cache_hits_total` around each request showed the API and the
native counters agreeing exactly on every call, zeros included: 5,114 queried
with 0 hits on calls 1 and 2, and 5,114 queried with 4,000 hits on calls 3 and
4. A 10-second pause after the cold call changed nothing, so it is not a
publication lag. The first repeat of a prompt genuinely pays a full prefill on
this engine. That is an engine caching behaviour worth understanding
separately; it is not what the report was about, and the field is now
trustworthy precisely because it reproduces the native counters including
their misses.

### Correcting the record

The 2026-08-26 campaign concluded that "OpenAI response `cached_tokens`
remained zero despite native prefix hits, so only vLLM's own counters were
accepted as cache authority", and the deployment README attributed the empty
field to the hybrid runtime. The observation was right and the fallback to
native counters was the correct conservative response, but the attributed
cause was wrong: the field was disabled by a default-off server flag, not
unpopulated by the model or runtime. The README has been corrected.

`bench/route_conflict.py` still emits `cached_tokens_authoritative: False` and
prefers native counters. That remains a sound benchmark default and was left
alone deliberately — flipping it changes reconciliation semantics that have
test coverage, and is a separate change rather than part of this fix.

### Fleet sweep: every other deployment already had it

All four model deployments were then swept, and no further change was needed.

| deployment | engine | flag | where it lives |
|---|---|---|---|
| `qwen38_flash_next` | vLLM | `--enable-prompt-tokens-details` | Compose command (added today) |
| `dspark_0731` | vLLM | `--enable-prompt-tokens-details` | baked into `serve-ds4-flash.sh`, recorded at `argv[45]` of the pinned r11 `serving-runtime.json` |
| `qwen38_27b` | SGLang | `--enable-cache-report` | Compose command |
| `glm53_flash` | SGLang | `--enable-cache-report` | `glm53-launch.sh` |

The first pass of this audit was wrong in both directions because it grepped
only `docker-compose.yaml`. That missed `glm53_flash`, whose serving arguments
live in its launch script, and `dspark_0731`, whose launcher is baked into the
image and whose real argv is visible only in the pinned runtime manifest. A
deployment's serving arguments legitimately live in any of those three places,
and an audit that checks one of them produces confident false negatives.

That `dspark_0731` carried the flag all along is the missing half of the root
cause. The gap did not exist while the DeepSeek stack was live; it appeared
when Flash-Next was brought up, because that deployment's Compose command was
written from the upstream vLLM recipe. Checking the upstream repository at
commit head: **178 model recipes, 164 of which publish a `vllm serve` command,
and none mention `--enable-prompt-tokens-details`.** Every server built from a
recipe silently returns no cache-hit statistics. Contributing the flag upstream
was considered and deliberately not done in this pass; the omission is recorded
here so the next recipe-derived deployment is not written from an incomplete
command.

`bench/test_cache_stats_flags.py` now enforces the property rather than leaving
it to the next audit. It resolves each deployment's serving argv across Compose
files, launch scripts, and pinned-manifest `argv` lists, requires the correct
flag for the engine, rejects the crossed spelling, and fails when a
GPU-reserving deployment is added without being registered. It was
mutation-tested against all three regressions: removing the flag, swapping the
vLLM and SGLang spellings, and adding an unregistered GPU deployment. The check
reads files only, so it runs in the ordinary Python lane with no Docker or GPU.

### Cost and scope

Two full engine reloads, about 18 minutes of rolling restart, at half capacity
for each half of it. Intake air was 40C at preflight and every request-generating
cell ran under the thermal guard. Evidence is on node06 under
`.experiments/20260827T220713Z-enable-prompt-tokens-details` and the
`cachehit-*` guard journals; the temporary probe scripts were removed from the
box afterwards.

## 2026-08-27 — Qwen3.8-Flash-Next restored to node06 after the GLM close-out; upstream recipe delta triaged

The GLM-5.3-Flash canary is finished, so node06 was returned to the qualified
Qwen3.8-Flash-Next-FP8 pair. This is an operational restore of an already
qualified deployment, not a new candidate: the immutable model revision, engine
image, launcher argv, and ramjet policy are the ones promoted on 2026-08-26.

### The pinned checkpoint is still the latest substantive revision

`Qwen/Qwen3.8-Flash-Next-FP8` mutable `main` moved to
`970c569adaca6b35532111fd6b27351b2baefe50` at 2026-08-27T05:04Z, after our pin
`bcd9f01ddc9cff2316eb84281bebcd5b058bddce`. Comparing the two revision trees
through the Hub API, both carry 144 files and the delta is `README.md` alone
(65,041 -> 65,400 bytes; a model-card URL casing fix and a dark-mode CSS block).
`config.json`, `chat_template.jinja`, `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json`, and all 131 safetensors shards are
byte-identical. No re-download, re-pin, or re-qualification is warranted. The
on-disk tokenizer hash `0997f410c57a1f4e...` independently matches the Hub LFS
object for both revisions.

### Switch mechanics

One detached systemd unit held `/run/lock/ramjet-node06-deployment.lock` for the
whole inspect/mutate/verify interval and failed closed, with no automatic GLM
restore path. It preflighted the Compose SHA-256, a loopback intake-air reading,
and local presence of the qualified ramjet image before mutating anything. Two
earlier launches of the same unit aborted inside their own setup — a
process-substitution log race, then a `pipefail` SIGPIPE from an early-exiting
`awk` — and both exited before the GLM teardown, leaving the stack untouched.
That is the intended shape: a fail-closed deployment script that dies in
preflight costs nothing.

Engines were started sequentially rather than together. Two concurrent TP4
loaders have never been proved safe on this 125 GiB host; the 2026-08-27 GLM
entry established only that one fits.

| step | wall time |
|---|---:|
| `glm53_flash` project down, all 8 GPUs released | 6s |
| `qwen38flashnext-a` (GPUs 0-3) to healthy | 630s |
| `qwen38flashnext-b` (GPUs 4-7) to healthy | 590s |
| ramjet 2/2 admission | 5s |
| total locked interval | 20m 20s |

Canonical and on-box Compose SHA-256 is now
`81490fcbce2b3b9e95faefe25b465bbd643b43fb37c074702580177249ae4359`. The on-box
copy had been one commit stale (missing only the default-off
`RJ_ROUTE_PROJECTED_LOAD` line, which is inert) and was resynced from the
repository before the switch rather than after it.

### Verification

Both engines run image
`vllm/vllm-openai@sha256:0aea30240f3e3d9ffae8526643950e170eb5fa07fc427016a9dd90892afa2aa3`
with restart count zero, `OOMKilled=false`, and **2,667,258 KV tokens each** —
exactly the qualified 2026-08-26 figure, which is the strongest available
evidence that the fixed `--kv-cache-memory` reproduced the same allocation.
`ds4-loadbalancer` runs the qualified
`rust-r133-qwen38-flash-next-df01c18@sha256:78f13c87...` and is owned by the
`qwen38_flash_next` project and its single Compose file.

The guarded deterministic five-case agent corpus scored **5/5 protocol valid**
through the load balancer (guard run `4eaafa0211ad3889fff217bdd24799e6`), with
requests landing on both engines (route counts 2/3), zero protocol errors, and
finish reasons of two `stop` and three `tool_calls`. Authenticated ingress
through Caddy on the canonical `http://100.89.187.17/v1` returned HTTP 200, the
`X-Ramjet-Upstream` header, the exact expected content, `finish_reason=stop`,
and reconciling usage; the unauthenticated request returned 401. `/v1/models`
exposes exactly `qwen3.8-flash-next`. Intake air peaked at 39C and GPU at 61C
across every guarded interval.

The first ingress probe is retained as a negative harness result, not a model
fault: at `max_tokens=16` the model spent all 16 tokens on reasoning and
returned `content: null` with `finish_reason=length`. This is the same
undersized-output-cap defect the 2026-08-26 multimodal cell hit. The 256-token
rerun with `reasoning_effort=low` returned `ready` exactly.

### Thermal guard drift found and corrected

`node06_gpu_guard.py` under `qwen38_flash_next/bench` predated the 2026-08-27
intake hysteresis change and was still enforcing a 50C admission / 55C abort
band — more permissive than the committed 46C/50C policy. It was resynced
along with `engine_metrics.py` and `node06_operational_moratorium.py`, and a
no-op guarded run confirmed `start_max_c: 46, abort_c: 50`. All twelve bench
scripts in that deployment now hash-match the repository. The drift did not
affect this run (39C throughout), but a per-deployment copy of a safety gate
silently retaining a retired threshold is exactly the failure the single-source
rule exists to prevent.

### Upstream source scan: one real candidate, one non-issue

`bench/watchlist_scan.py --all` plus a direct read of the vLLM recipes history
produced four findings that touch this deployment.

**The `qwen3_coder` -> `qwen3_xml` tool-parser rename is a no-op for us.**
vLLM recipes commit `6e688958257b` switched the Flash-Next guide's
`--tool-call-parser` from `qwen3_coder` to `qwen3_xml` in every variant, which
reads as a tool-calling correctness change against our production argv. It is
not, in our pinned image. Probing the live engine's lazy parser registry,
`qwen3_xml` and `qwen3_coder` both resolve to the *same class object*,
`vllm.tool_parsers.qwen3_engine_tool_parser.Qwen3EngineToolParser`, so the two
spellings are aliases with no behavioural difference. No A/B is justified. This
holds for image `sha256:0aea3024...` specifically and must be re-probed on any
future engine image, where the names may diverge.

**Upstream now claims our exact topology, with different tuning.** The same
commit added `rtx_pro_6000_4x: verified` to the Flash-Next recipe and a
hardware override block for FP8: `--max-num-seqs 16`,
`--gpu-memory-utilization 0.95`, `--max-num-batched-tokens 8192`,
`--enable-prefix-caching`. We run 64 sequences at 0.90 with an explicitly
pinned `--kv-cache-memory`. These are genuinely different trades and ours is
measured on this box, including the finding that automatic KV profiling varied
from 38.32 GiB to 4.48 GiB across identical boots. The recipe's fixed
`vram_minimum_gb` for FP8 also dropped from 265 to 250. Treat the override
block as a candidate for a bounded A/B, not as a correction.

**vLLM v0.28.0 released 2026-08-26**, the first tagged release since our
day-zero image. Our engine reports `0.1.dev20073+g8e685d198` and that commit
does not resolve in `vllm-project/vllm`, consistent with the image's own
`unknown` source label — the digest fixes the bytes but not the provenance.
A tagged release would replace an unprovenanced build, which is worth having.
But the recipe raised `min_vllm_version` from `0.28.0` to `0.29.0` on
2026-08-27T05:27Z, i.e. its current guidance targets a vLLM that is not
released yet. Do not chase the recipe head; v0.28.0 is a candidate requiring
the normal correctness-before-capacity gate, and the version bump is itself a
signal that something in Flash-Next support is still moving.

Also noted and not acted on: recipes commit `7997f1d1bf1b` fixes the Flash-Next
YaRN recipe from `--rope-scaling` to `--hf-overrides` (we have never enabled
YaRN, and 1M context remains untested), and `RadixArk/Qwen3.8-Flash-Next-NVFP4`
was revised on 2026-08-26. The NVFP4 export has no SM120 qualification, no TP2
recipe, and no reproducible accuracy comparison against the official FP8
checkpoint, which is precisely what its `watch_for` asks for before it becomes
a candidate.

### The synthetic liveness probe has been dark since the Flash-Next promotion

Post-restore log triage found both engines returning a steady ~1/minute 404,
`The model 'deepseek-v4-flash' does not exist`. The caller is
`/usr/local/bin/ds4-synthetic-probe.sh`, driven by `ds4-synthetic-probe.timer`
every minute. It still requests `BASE=http://127.0.0.1/deepseek-v4-flash` with
`"model":"deepseek-v4-flash"` in the body, a model this box stopped serving
when Flash-Next was promoted on 2026-08-26. `ds4_synthetic_probe_success` has
therefore been pinned at `0` with `http_code 404` since then.

This is not caused by the restore and it does not affect serving: the 404s
resolve in 3-9ms, never reach a GPU, and every Caddy path (`/v1/*` and both
legacy model-named aliases) returns 200. The cost is monitoring, and it is
pointed: this probe exists because the 2026-08-14 outage (#156) was invisible
to a check that only asked whether the endpoint responded. A probe stuck at
`success 0` for a stale reason cannot distinguish a real authenticated-inference
outage from its own misconfiguration, which is the exact failure mode #159 was
written to close.

The fix is two lines — `BASE=http://127.0.0.1` (the canonical `/v1` ingress
preserves its prefix, and there is no `/qwen3.8-flash-next/*` alias) and the
served model name `qwen3.8-flash-next`. Note that the probe's own header
comment overstates its check: the code requires only that `choices[0].message`
exists and `completion_tokens >= 0`, not that content is non-empty. Its
`max_tokens: 1` request will therefore still score a success against this
reasoning model, whose first token is a reasoning token. That gap is worth
closing separately, but it is not what is breaking the probe today. The script
is infra-owned and was left unmodified by this run.

### Not done

No Helix end-to-end session was run from this checkout; its app id and
credentials live in the infra repository. No performance cell was run — the
restore reproduces a qualified configuration and its headline numbers stand
from 2026-08-26. Evidence is on node06 under
`/home/luke/inference/qwen38_flash_next/.experiments/20260827T154055Z-switch-back-to-qwen`
and `.../20260827T160239Z-restore-correctness`.

## 2026-08-27 — Qwen3.8-Flash-Next closeout: deterministic memory and phase-aware routing won

The Qwen3.8-Flash-Next campaign is paused and node06 has been released to the
GLM-5.3-Flash deployment. This is an operational handoff, not a model failure.
At the final Qwen handoff capture (`2026-08-27T04:59:47Z`), its Compose project
had zero containers, every GPU reported zero allocated memory and utilization,
and chassis intake was 47C. No cap-8/cap-32 or projected-load GPU campaign ran
after the thermal gate closed. The active guard policy is now a 50C intake
stop with new work admitted only at 46C or below (the admission threshold was
40C at the handoff capture and was raised to 46C later on 2026-08-27 because
idle FP_TEMP sits at 42-43C, so the 40C gate never admitted work).

The qualified serving shape was the official FP8 checkpoint on two independent
NUMA-local TP4+EP engines: 262,144 native context, a fixed
`--kv-cache-memory=40190174004` setting, 64 sequences, an 8,192-token scheduler batch cap,
prefix caching, MTP3, and QSA index reuse. Each engine exposed 2,667,258 KV
tokens. The full pair completed 128/128 requests at c64, split exactly 64/64,
at 3,340.5 aggregate output tok/s. Correctness gates passed tool/reasoning,
multimodal, 199K deep-context, and a 251,009-token near-native-limit prompt.
YaRN extension to 1M was not tested.

The compact result matrix is:

| experiment | measured result | decision |
|---|---|---|
| no MTP -> MTP3 | c1 +72.1%, c8 +38.0%, c16 +17.3%, c32 -4.6% | keep for latency and low/mid batch; not a universal throughput win |
| QSA index reuse | paired average c8 +3.7%, c32 +0.9% | keep as a modest optimization |
| direct vLLM -> same-engine ramjet | c1 -0.03%, c16 -0.24%; 212/212 requests reconciled | no measurable proxy tax |
| load-only -> prefix routing | returning TTFT 1,119ms -> 908ms; prefix hits 23.9% -> 35.84%; blocker throughput 93.6% | useful, but failed the 20% TTFT and 95% throughput gates alone |
| legacy -> phase-aware load | warm returning TTFT 2,496ms -> 287ms; blocker throughput retained 99.1%; c32 throughput +2.7% | strongest ramjet win; promoted |
| routing alpha 4 -> 2 | prefix hits rose to 47.88%, but probe TTFT +15.1% and blocker output -7.3% | reject; retain alpha 4 |
| scheduler batch cap 8,192 -> 16,384 | median cold TTFT -0.12%, mean +29.32%, p95 +88.27% | reject and roll back |
| CPU KV offload | recipe required about 880 GiB per TP4 engine on a 125 GiB host | infeasible; do not run |

The largest serving improvement was not a more aggressive kernel or scheduler
knob. It came from making memory deterministic, using MTP only where the batch
shape justified it, and teaching ramjet that a request's expensive prefill
reservation should shrink once semantic output begins. Phase-aware routing
kept a returning prefix on the warm engine instead of sending it to an idle but
cold peer.

The campaign also exposed reusable failure modes. vLLM's automatic KV profile
varied from 38.32 GiB to 4.48 GiB across otherwise equivalent boots, so the
first valid allocation was pinned explicitly. OpenAI response
`cached_tokens` remained zero despite native prefix hits, so only vLLM's own
counters were accepted as cache authority. One rollback omitted the immutable
ramjet image override and briefly started an incompatible released binary;
another assertion omitted the machine-view agent's `/sample` suffix. Both
failed safe and restored the prior LB without changing either engine. Wrong
base paths, a doubled `/v1`, an undersized vision output cap, and a JSONL
terminal-record parser were benchmark-harness defects, not model failures, and
are retained as negative evidence in the detailed entry below.

The final retained ramjet policy is prefix affinity, alpha 4, 2KiB chunks, a
2MiB prefix window, overlap cap 32, a 32KiB load quantum, load cap 8, and
phase-aware accounting enabled. Candidate-specific projected-load scoring is
implemented fail-closed but remains explicitly off and unqualified. The exact
deployment, summarized results, and raw-evidence index remain in
`deploy/qwen38_flash_next/`, pull requests #224-#232, and the detailed
2026-08-26 journal below.

## 2026-08-26 — Qwen3.8-Flash-Next FP8 is live on two TP4 engines; fixed KV, QSA index reuse, and phase-aware routing qualified

The official `Qwen/Qwen3.8-Flash-Next-FP8` checkpoint now serves production
on all eight node06 GPUs as two NUMA-local TP4+EP engines. A owns GPUs 0–3, B
owns GPUs 4–7, and the canonical Flash Compose owns the r133 ramjet load
balancer at 2/2 HTTP admission. Both engines have restart policy
`unless-stopped`, restart count zero, the exact same serving argv, and
2,667,258 KV tokens each. The old single-GPU engines are stopped. Canonical
and on-box Compose SHA-256 is
`5cfcf93f9cb4ca552d3ae91cdb0b26b2740e43ac2768123ea014a4d197fb6e1a`.

Immutable inputs are model revision
`bcd9f01ddc9cff2316eb84281bebcd5b058bddce` (185,502,232,570 indexed bytes
across 131 shards) and linux/amd64 image
`vllm/vllm-openai@sha256:0aea30240f3e3d9ffae8526643950e170eb5fa07fc427016a9dd90892afa2aa3`.
The image contains vLLM `0.1.dev20073+g8e685d198`; its image labels do not
identify a source revision, so the digest establishes byte identity but not
source provenance. The official day-zero recipe and source were inspected at
`https://recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next` and vLLM recipes commit
`8bb447dc1f6e937afae0af777e53b3e452977ee5`.

The first 85%-utilization boot failed safely after weights and compilation:
vLLM measured -0.27 GiB available for KV blocks. At 90%, the first successful
automatic profile offered 38.32 GiB of KV, but an otherwise identical warm
boot charged a 34.91 GiB activation peak and offered only 4.48 GiB. The
qualified command therefore pins vLLM's first recommended
`--kv-cache-memory=40190174004`. The non-speculative engine reported 3,033,380
KV tokens (11.57 native 262K contexts); MTP3 uses extra draft state and reports
2,667,258 tokens (10.17 contexts). Startup evidence and immutable runtime
identity are under
`.experiments/20260826T154442Z-fp8-vllm-startup-b/` on node06.

All request-generating cells ran under the intake-air thermal guard. Intake
stayed at 37–38C and every successful cell reconciled client usage with native
vLLM speculative counters. The matched 512-token code-decode ladder shows why
MTP3 is retained for the latency-oriented candidate but is not claimed as a
universal throughput setting:

| direct TP4 load | no MTP tok/s | MTP3 tok/s | change | MTP3 median TPOT |
|---|---:|---:|---:|---:|
| c1, 3 runs | 108.6 | 186.9 | +72.1% | 5.160ms |
| c8, 3 runs | 628.3 | 866.9 | +38.0% | 8.233ms |
| c16, 3 runs | 1,113.1 | 1,305.1 | +17.3% | 11.007ms |
| c32, 2 runs | 1,844.1 | 1,759.2 | -4.6% | 16.502ms |

MTP3 strict acceptance stayed at 53.6–54.5%, or 1.61–1.63 accepted draft
tokens per target step. The deterministic five-case agent/tool/reasoning gate
passed 5/5 and improved from 50.9 to 56.4 output tok/s. A guarded multimodal
request against the supplied vLLM-recipe screenshot correctly returned the
expected label with HTTP 200; its 115 completion tokens and one finished
request reconciled exactly, despite the runtime warning that the draft path
receives text-only inputs. The first 64-token vision attempt is retained as a
negative harness result: it ended in reasoning at the artificial length cap;
the 256-token rerun passed.

The next isolated cell kept MTP3 and changed only
`index_share_for_mtp_iteration=true`. The pinned NVIDIA Qwen implementation
computes QSA's sparse top-k indices on draft step zero, compacts the final row
for each request, and reuses those indices for steps one and two. A fresh
MTP3 reference measured 874.0 tok/s at c8 and 1,744.4 tok/s at c32. The first
three-run index-sharing matrix measured 198.4, 859.3, 1,327.8, and 1,770.0
tok/s at c1/c8/c16/c32. Because the c8/c32 changes were below 5%, an A2/B2
crossover was required: A2 measured 782.8/1,793.9 tok/s and B2 measured
858.8/1,800.1 tok/s. Averaging the paired c8/c32 orders gives index sharing
about +3.7% at c8 and +0.9% at c32; it is retained as a modest low/mid-batch
optimization, not claimed as a high-concurrency breakthrough. Every cell had
zero request failures and exact client/native speculative reconciliation.

Index sharing also passed the five-case agent gate 5/5 at 59.2 output tok/s,
then the complete deep-context gate 4/4 with 492 reconciled completion tokens
and 94.57% strict MTP acceptance. A separate 33,553-token identical-prefix
cell measured 3.84s cold versus 1.15s warm TTFT; native engine counters
recorded 100,722 queried and 24,800 hit tokens across that guarded cell even
though response `cached_tokens` remained zero. Evidence is under
`.experiments/20260826T164842Z-mtp3-indexshare-b-gate/`,
`.experiments/20260826T165003Z-mtp3-indexshare-b-matrix/`,
`.experiments/20260826T170322Z-mtp3-a2-crossover/`,
`.experiments/20260826T171459Z-indexshare-b2-crossover/`, and
`.experiments/20260826T171632Z-indexshare-deep-context/`. The first 32K prefix
attempt used the wrong base path and failed immediately with HTTP 404; the
corrected passing evidence is retained separately under
`.experiments/20260826T171811Z-indexshare-prefix-32k-r2/`.

The fixed on-device KV pool also passed a guarded direct context frontier with
one cold, one prime, and one identical-prefix warm request per size:

| target | actual prompt | cold TTFT | warm TTFT | result |
|---|---:|---:|---:|---|
| 32K | 33,566 | 5.94s | 1.18s | passed |
| 128K | 133,916 | 16.07s | 0.75s | passed |
| 240K | 251,009 | 32.25s | 1.58s | passed |

The usage object's `cached_tokens` field remained zero on this hybrid model,
so it is not used as cache authority; the warm cells are reported only as
identical-prefix latency observations. This frontier proves near-native-limit
admission and prefix reuse behavior. Long-context correctness then passed the
existing synthetic depth/session corpus: 4/4 requests were protocol-valid,
including five needles at 1%, 25%, 50%, 75%, and 99% depth in both 99,875- and
199,482-token prompts, plus a two-turn tool session over a 50K-token prompt.
All 556 client completion tokens and four finished requests reconciled with
native engine counters; MTP strict acceptance was 90.07%. Guard run ID was
`d9e2df62c74cfe61adc9c3f046d20652`.

Host offload is intentionally rejected. The recipe's simple CPU KV connector
asks for 236,223,201,280 bytes per rank—about 880 GiB for one TP4 engine—on a
125 GiB host. Mooncake and LMCache require a real external memory tier, while
`VLLM_PLE_CPU_OFFLOAD=1` concerns the separate 51B N-gram table and needs at
least 51 GiB plus runtime headroom. The final two-engine stack has about 50
GiB available before allowing for safety headroom, so both KV and PLE remain
on GPU.

Ramjet image `rust-r133-qwen38-flash-next-df01c18` was built from commit
`df01c18` in 108.625s after a cold builder-cache fill and transferred to
node06 in 6.571s. Its 15,800,890-byte runtime image was published and pinned as
`sha256:78f13c87fcc928552593a8055293479dbbc2569d0b7a4b754d89e0d32a278385`.
An LB-only rollout first kept the same four production Qwen3.8-27B upstreams
and returned to 4/4 HTTP admission in seconds. A guarded production-path smoke
returned HTTP 200 with authoritative 58 prompt and 27 completion tokens;
evidence is under `.experiments/20260826T172416Z-r133-lb-smoke/`.

Promotion then used qualified B as the serving anchor. B passed a guarded
ramjet smoke before the old GPU 0–3 engines stopped. A reached health in 540s
without restarting and matched B's immutable image, model revision, argv SHA
`3961c1dd661d0627c268b648cc2b2834d599eb003e611ecfaa6f4ac5d74bf2d0`,
and 10.17-context KV capacity. Its direct five-case gate passed 5/5 with exact
speculation reconciliation and 90.39% strict acceptance. Its two-run scouts
measured 194.4, 870.7, and 1,727.3 aggregate tok/s at c1/c8/c32 with 82/82
requests successful. A's 33,556-token cold prefix measured 7.38s TTFT versus
1.25s warm; the 199K five-depth case passed with 139 reconciled completion
tokens and 97.22% strict acceptance. The deterministic in-memory red-square
multimodal probe passed with 227ms TTFT, authoritative usage, and exact native
reconciliation. Evidence is under
`.experiments/20260826T175100Z-engine-a-agent-gate-r2/`,
`.experiments/20260826T175200Z-engine-a-code-scout/`,
`.experiments/20260826T175400Z-engine-a-prefix-32k/`,
`.experiments/20260826T175500Z-engine-a-longctx-199k/`, and
`.experiments/20260826T180200Z-engine-a-multimodal/`. The first A agent-gate
attempt used `/v1` twice and returned immediate HTTP 404; it is retained as
negative harness evidence separately from the corrected run.

A then passed the same five cases through ramjet before pair admission. The
transition pair served a guarded c64 cell at 3,340.5 aggregate tok/s with
128/128 requests, an exact 64/64 route split, and exact combined native
speculation reconciliation. This is 1.93x A's c32 result. Evidence is under
`.experiments/20260826T175800Z-engine-a-ramjet-gate/` and
`.experiments/20260826T180000Z-pair-c64-transition/`.

The final LB migration explicitly retained the old bridge only for the host
machine-view agent while serving A/B on the Flash network. The first attempt
reached 2/2 but a diagnostic assertion omitted the agent URL's `/sample`
suffix; it automatically restored the proven transition LB at 2/2. The
corrected migration preserved fresh host telemetry and the final guarded
five-case gate passed 5/5 with requests split 2/3. The temporary engine links
to the old network were then removed. Final capture at 18:03Z reported 2/2,
41C intake, 50.3 GiB host memory available, 5.0/8.0 GiB swap used, zero
inflight, zero engine restarts, and fresh machine view for eight GPUs and two
engines. Evidence is under
`.experiments/20260826T180600Z-canonical-pair-lb-r2/`. Pull request #224
carries the source, deployment, validation, and complete rollout record.

The follow-up first measured ramjet's HTTP-path cost independently of its
routing value. Production was single-homed on B while direct A was compared
with a temporary loopback-only exact-r133 ramjet targeting the same A. The
order-balanced direct/proxy crossover measured 195.35/195.30 aggregate tok/s
at c1 (-0.03%) and 1,321.7/1,318.55 tok/s at c16 (-0.24%). Proxy TTFT and TPOT
were slightly better in both cells, confirming that the small throughput
differences are noise rather than a measurable proxy tax. All 212 requests and
native MTP counters reconciled. Thermal journals are the
`.experiments/20260826T1934*-q38-oh-*` files on node06.

The two-engine policy control then changed only `RJ_AFFINITY`: `load` disabled
prefix overlap while preserving the same binary, proxy, engines, and load
accounting. Prefix routing improved returning-probe median TTFT from 1,119ms to
908ms (18.8%) and raised native prefix hits from 23.9% to 35.84%, but retained
only 93.6% of blocker throughput. It therefore demonstrates cache-routing
value without meeting the declared 20% TTFT and 95% throughput promotion
gates. The Compose file now exposes `RJ_AFFINITY` with its existing `prefix`
default so this control is reproducible without an overlay. Evidence is under
`.experiments/20260826T194427Z-affinity-load-prefix-crossover/`.

The next cell addressed the observed affinity/load conflict. The strengthened
`route_conflict.py` can wait for the first semantic SSE delta, append bounded
unique non-reusable blocker tails, capture the exact router/engine state at the
probe boundary, and point the probe directly at a different engine. A direct
oracle proved the warm-but-busy target was correct: 301ms probe TTFT versus
2,481ms on the cold-idle peer. Under legacy accounting, two post-prefill
blockers still reserved 16 load units, forcing the returning probe cold. With
`RJ_ROUTE_PHASE_AWARE_LOAD=true`, their reservation fell to two decode units
after first token and the probe stayed warm.

The guarded three-run false/true/true/false crossover measured 2,496ms versus
287ms probe TTFT (-88.5%). Phase-aware mode retained 99.1% of blocker output
throughput, left blocker TTFT p95 flat, slightly improved effective speculative
tokens per step, and recorded zero failures or preemptions. A separate c32
false/true/true/false guard measured 2,639.9 versus 2,711.8 aggregate tok/s
(+2.7%), 10.205 versus 9.942ms median TPOT (-2.6%), and a 7.3% TTFT-p95
increase, inside the 10% guard. All 432 requests in the qualification matrices
completed and reconciled exactly. Evidence is under
`.experiments/20260826T194819Z-phase-aware-direct-oracle/`,
`.experiments/20260826T195123Z-phase-aware-abba/`, and
`.experiments/20260826T195744Z-phase-aware-c32-abba/`.

Phase-aware load accounting is now the Compose default and is live on the
exact r133 image. The LB-only promotion preserved both engine IDs, start times,
and restart count zero, returned to 2/2 admission, and passed the deterministic
agent corpus 5/5 with a 2/3 route split, 122.7ms TTFT p95, and 194.8 output
tok/s. Evidence is under
`.experiments/20260826T200009Z-phase-aware-promotion/`.

One rollout-procedure defect was caught before benchmarking: the first
automatic rollback restored the prior files but omitted the node-qualified
`LB_IMAGE` override, so Compose started released v0.4.0. That binary rejected
the Flash-Next renderer profile and restart-looped until exact r133 was
restored about 19 seconds later; neither engine changed or restarted. Every
subsequent forward, experiment, restore, and rollback Compose invocation
carried the immutable r133 reference explicitly. The negative evidence is
retained under `.experiments/20260826T194121Z-affinity-harness-rollout/`.

### Scheduler batch cap 16,384 rejected

The next engine-only cell bypassed ramjet and changed only B's
`--max-num-batched-tokens` from 8,192 to 16,384. Production was single-homed
on unchanged A for the whole comparison. A sanitized Compose render proved
that the candidate changed only that one argv value, and the pinned runtime's
`EngineArgs` preflight accepted it. B then reached authenticated readiness
with restart count zero, the same 2,667,258-token KV pool, 4,240MiB free on
each GPU, and no OOM, Xid, traceback, or EngineCore failure. Startup peaked at
54C intake and never crossed the 55C facility limit.

The direct-B 32K context comparison used three distinct cold prompts per arm,
64 output tokens, and exact client/native request, prompt-token,
generation-token, and MTP reconciliation. Response `cached_tokens` remained
non-authoritative. Raising the cap produced no steady cold-prefill gain and a
large tail regression:

| direct B | cold TTFT mean | cold TTFT median | cold TTFT p95 | median decode |
|---|---:|---:|---:|---:|
| batch cap 8,192 | 3,838.1ms | 3,839.4ms | 3,842.2ms | 304.9 tok/s |
| batch cap 16,384 | 4,963.6ms | 3,834.8ms | 7,233.8ms | 302.5 tok/s |

Median TTFT changed by only -0.12%, while mean and p95 regressed 29.32% and
88.27%. The candidate therefore failed the required 10% cold-TTFT improvement
before the decode ladder was necessary. It was never admitted to ramjet. The
pre-armed rollback recreated only B with 8,192, recovered the exact KV pool,
and restored the immutable r133 LB to 2/2. Final A and B argv both use 8,192;
both current incarnations have restart count zero.

Evidence is under `.experiments/20260826T203510Z-mbt-ab/`. The baseline code
guard also established the raw-vLLM reference at 172.7, 1,303.9, and 1,741.3
tok/s for c1/c16/c32 with 149/149 measured requests and exact native MTP
reconciliation. All three request guards passed; maximum intake was 53C and
maximum GPU temperature was 79C. Two pre-workload harness mistakes are kept
separate from model evidence: an uppercase guard label was rejected before a
child existed, and an image preflight first asked for absent `python` instead
of `python3`. A later comparison-report parser selected the guard's terminal
status record rather than the preceding context record; strict shell exit
there triggered the already-intended exact rollback, which completed before
the pair was restored.

Pull request #226 made the authority used here reusable: cache benchmarks can
now opt into aggregate native vLLM prefix counters without silently trusting
Qwen's zero response field, and context-frontier cells can require exact
native request/token/speculation reconciliation and report mean TTFT.

## 2026-08-25 — RadixArk BF16-lm_head checkpoint promoted on all eight Qwen engines

The AC repair was operator-confirmed, so the 2026-08-14 node06 operational
moratorium was retired while retaining the compatibility re-arm mechanism.
Every startup, request-generating qualification, rollback, and production
smoke remained under `node06_gpu_guard.py`, the common deployment lock, an
isolated engine/LB fence, and an exact rollback archive. Intake air remained
35–36C. Successful rollout intervals peaked at 70C GPU silicon; the one failed
e4 observer/recovery interval reached 81C, below the 85C throttle onset, with
35C intake and no active clock-event reason. The guard still decides on intake
air rather than silicon.

The immutable target is
`RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead` revision
`009632fef96dd349150baa780c984e62e70e91fe`, downloaded atomically to
`/prod/models/RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead-009632fef96d`.
The model index declares 23,749,063,264 bytes across three shards. Canonical
and on-box Compose SHA-256 is
`358bfbe7ec412d00041c92ef4d3654c0e599f9101301036ce993a242cae9345e`;
the SGLang source bind remains exact commit
`38b74d294b21ec5d64c85d84e8e11a58f64f5784`. The prior Compose is preserved
on node06 as `.docker-compose.yaml.pre-radix-009632-20260825` (SHA-256
`f04b88ec961fb6724fe9d001a88611d252ee93ac5bdab4d761480ddf123b0451`),
and the Inferact checkpoint remains available for per-engine rollback.

The isolated e7 gate changed only target weights. Evidence is under
`.experiments/20260825T080152Z-radix-bf16-lmhead-qualify` and its passing
thermal journal `20260825t080151z-radix-bf16-qualify3-thermal.jsonl`:

| gate | Inferact baseline | RadixArk BF16 head | decision |
|---|---:|---:|---|
| greedy objective answers | 7/8 | 7/8 | no regression |
| byte-identical greedy completions | — | 6/8 | expected weight change |
| deterministic agent protocol | 20/25 | 20/25 | no regression; the same known `parallel-required-stream` case fails |
| native SGLang requests | 25 | 25 | exact client/server reconciliation |
| native generation tokens | 1,946 | 1,853 | exact agreement with each client's usage total |
| speculative verify calls | 329 | 320 | DFlash active on both |
| batch-1 greedy decode median | 142.6 tok/s | 153.3 tok/s | +7.5%, above the declared 90% floor |

The first two qualification attempts were retained as negative harness
evidence: `--warmup` incorrectly hard-gated the known 80%-valid legacy corpus,
and the vLLM-oriented speculation adapter reported SGLang's counters as
unavailable. The admitted run removed the incompatible warmup and reconciled
SGLang's own request, generation-token, and speculative-verify counters
directly. This local corpus demonstrates no observed regression and a decode
improvement; it does not turn the upstream social post into a general proof of
significant accuracy improvement.

After e7 admission, e6 through e0 rolled one at a time, always leaving seven
healthy LB upstreams. Passing candidate startup times were e6 724s, e5 793s,
e4 823s, e3 692s, e2 698s, e1 694s, and e0 688s. e4 exposed two operational
issues without an outage: the guard lost a `/proc/<pid>/stat` race to a
short-lived readiness `sleep` and raised `ProcessLookupError`; after that was
fixed and covered by a focused regression, an intentionally conservative log
gate mistook a nonfatal Triton autotune `PassManager::run failed` traceback for
server failure. SGLang completed both CUDA graphs, passed its startup
generation, and returned health 200. The controller nevertheless completed
the exact rollback before retrying with fatal-only OOM/device/NCCL/process
markers. All 35 focused guard tests pass with the procfs race fix.

Final audit: e0–e7 all carry the exact model revision label and revision-named
mount, are running with restart count zero, and report 8/8 LB health. All GPUs
reported no active clock-event reason. Every engine reports 26 running slots
and a 582,246-token KV pool, for 208 slots fleet-wide. A final production-path
chat completion passed under guard journal
`20260825t095125z-radix-final-smoke-thermal.jsonl` (run ID
`9fdf7fdb0d213d06aca7bb35e164046f`).

## 2026-08-25 — RadixArk BF16-lm_head checkpoint is a real candidate, not yet a proved accuracy win

Source review only; no node06 rollout or GPU test. MiaAI-Lab commit
`a0743929ee2b` changed its RTX PRO 6000 recipe default from
`RadixArk/Qwen3.8-27B-NVFP4` to
`RadixArk/Qwen3.8-27B-NVFP4-BF16-LMHead`, and SGLang commit
`5030637c65ba` split the Qwen3.8 cookbook's NVFP4 cells by `lm_head`
precision. The SGLang recipes were measured against the BF16-head export;
the FP4-head export inherits the same memory pins because it is smaller.

The checkpoint at Hugging Face revision
`009632fef96dd349150baa780c984e62e70e91fe` is materially interesting to
this deployment:

* Its index declares 23,749,063,264 bytes, 1,827,635,192 more than the
  21,921,428,072-byte RadixArk FP4-head export but 2,632,186,048 (10.0%)
  fewer than the 26,381,249,312-byte Inferact dense-head checkpoint in
  production. RadixArk says the two RadixArk exports differ only in
  `lm_head`; MLP is NVFP4, attention projections are FP8, and `lm_head`, MTP,
  and vision remain BF16 in the new export.
* It therefore satisfies the compatibility shape the watchlist asked for:
  fewer streamed target bytes than Inferact without a quantized `lm_head`.
  That makes it a local correctness/throughput A/B candidate, not authority
  to replace production weights.
* The public evidence does **not** substantiate the social post's
  "significant accuracy improvement" as a general result. The current model
  card reports GSM8K 96.13% (1,268/1,319) for the BF16 head versus 96.36%
  (1,271/1,319) for the FP4 head on the same protocol, explicitly calling
  the delta single-run sampling noise. Its Terminal-Bench 2.1 number uses a
  different task/run protocol from the FP4-head card, so the two published
  percentages are not an A/B.
* The machine-readable qualification artefacts need scrutiny before pinning:
  `qualification.json` and `tensor-audit.json` still declare the old
  21,921,428,072-byte payload rather than the current 23,749,063,264-byte
  index. Treat the model-card description and the actual weights/index as
  current, but do not treat those copied audit files as proof of the final
  BF16-head payload.

The watchlist now tracks the checkpoint itself, expands the existing RadixArk
entry, and broadens the already-present `sgl-project/sglang` source to treat
cookbook checkpoint/precision defaults, accuracy qualifications, FP8-KV
guidance, and DFlash2 selector changes as deployment inputs.

Deployment preparation later the same day changed the canonical Compose
default to the full revision above, a revision-named host directory, and
inspectable model repository/revision labels; the infra mirror was synced.
Read-only node06 preflight found that the target directory is not staged yet
and all eight live engines still carry their retired five-file overlay labels,
whose four overlays are no longer present on the host. Their inspect-derived
command, mounts, CPU/GPU placement, ports, image, and SGLang source pin match
the consolidated one-file baseline, but the missing old render means rollback
must preserve that runtime contract explicitly before the first recreate.
No node06 file, container, model, or request path was mutated in this step; the
live fleet remains on Inferact pending an admitted canary window.

## 2026-08-22 — megakernel floor probe: the endgame is +2.8% over CUDA graphs; closed

Settles whether a Qwen3.8-shaped megakernel (the KernelBench-Mega
kimi_linear_decode structure: persistent grid, one CTA per SM, atomic-spin
grid barriers, fused streaming dequant-GEMV) is worth building for base
decode. Method: a same-shapes bandwidth-floor probe on carved-out GPU 6 —
the model's exact per-token streamed byte layout (from the safetensors
headers: 64 layers of 209MB–1081MB plus the 2.54GB dense bf16 lm_head,
23.84GB total; only the embedding table drops out) streamed through four
arms with `__ldcs` 16B loads and ~1 FMA/byte. 188 SMs, 512 threads/CTA,
`__launch_bounds__(512,1)` for guaranteed co-residency, medians of 20
timed passes:

| arm | ms/token | tok/s | effective GB/s |
|---|---|---|---|
| pure-read ceiling (no barriers) | 15.69 | 63.7 | 1,519 |
| megakernel (1 launch, 65 barrier phases) | 15.79 | 63.3 | 1,510 |
| naive multi-launch (449/token) | 16.33 | 61.2 | 1,460 |
| CUDA-graphed multi-launch | 16.24 | 61.6 | 1,468 |

Findings:

* Achievable device bandwidth on this streaming pattern is 1,519 GB/s =
  **95% of the 1,597 GB/s spec**. The honest base-decode ceiling is
  therefore 63.7 tok/s, not the 67.0 computed from spec bandwidth.
* Grid barriers are nearly free (0.6% over pure reads). The megakernel's
  whole advantage over a CUDA-graphed multi-kernel pipeline — which is
  what a production engine already runs — is **+2.8%** (63.3 vs 61.6).
* The engine's 57.4 tok/s no-spec base is at **90% of the achievable
  ceiling**; a perfect megakernel tops out at ~63.3 before subtracting
  the KV/activation/norm traffic the probe does not model. Maximum
  realistic prize: well under +10% base, i.e. a few tok/s before the
  speculation multiplier.
* Consequence for reading KernelBench-Mega: its 18–25x multipliers come
  from the naive-eager reference, not from beating graphed pipelines.
  The one structural lever it demonstrates that we can productionize —
  fusion — is exactly what `--enable-torch-compile` already banks.

Verdict: megakernel work for this model on this SKU is closed as not
worth pursuing. Per-token streamed bytes (23.84GB) and the 95%-of-spec
achievable-bandwidth figure are the reusable numbers for future roofline
math. Probe ran in seconds on the freed GPU (no sustained load; outside
guard scope), e6 restored on the compiled render (healthy ~230s), LB
back to 8/8 from the five-file render.

## 2026-08-22 — torch.compile promoted fleet-wide; production render now includes the overlay

The e7 canary held (healthy since morning, reasoning parser verified,
no capture failures), so the overlay was rolled across e0–e6, one engine
at a time under the deployment lock, each from the five-file render
(canonical four plus `torch-compile.override.yaml`). Every engine came
healthy in 230–250s (warm compile cache in `/prod/engine-cache-sglang`),
and the LB reported 8/8 after each roll. One operational note: the LB's
re-admission probe lags an engine's own `/health_generate` by up to
~30s; the first rollout attempt correctly halted on a 7/8 sample at e4
before a retry loop on the LB count was added. No engine failed first
capture at the overlay's pinned `--mem-fraction-static 0.85` (7/7).

The LB was then force-recreated from the same five-file render — its
service renders identically, but `up -d` had left the old container
holding a four-file `config_files` label, and that label is exactly what
the recreate discipline tells the next operator to trust; trusting it
would have rendered engines without compile flags. The label now names
all five files. **Any future recreate of any service in this deployment
must include `torch-compile.override.yaml`.**

> Superseded on 2026-08-23: the overlay stack was collapsed into a single
> `deploy/qwen38_27b/docker-compose.yaml` and this file no longer exists.
> The torch.compile flags it carried are now in that one file, and a
> recreate is plain `docker compose up -d`. The measurement below stands;
> only the `-f` instruction is obsolete. See the r133 entry.

Post-rollout verification through the production path (guarded,
`.experiments/fleet-compile-verify-thermal.jsonl`, passed):
`dflash2_bench` against the LB on :8006 measured **169.3 tok/s greedy
median** (137.6 min / 243.7 max), matching the compiled single-engine
class (167.8–170.7) against ~150 for the pre-rollout fleet. Watch
Grafana `minidynamo-rtx6000pro` (TTFT p95, 5xx, upstream split);
rollback is the same per-engine recreate from the canonical four-file
list.

## 2026-08-22 — fp8-quantized draft: the ~7% is real but the pin gives it back

Follow-up to the roofline correction below: with base decode at ~87% of the
Server Edition roofline, the draft's 3.8GB of bf16 weights (~14% of the
~28GB read per speculation step) are the largest remaining non-roofline
cost, worth ~7% of decode if halved. The pin supports online fp8 draft
quantization (`--speculative-draft-model-quantization fp8`), so this was
measured directly: e5/e6 carved out under the lock (LB scoped to six
upstreams, e7 compile canary left serving), reference b8-bf16+compile vs
the same plus fp8 draft, 15 cells each plus 82K probes, guarded
(`.experiments/sweep-w7-thermal.jsonl`, passed).

Result: a wash. Greedy 170.7 vs 168.4 median, official 149.8 vs 147.7 —
both inside the ~8% variance band; 82K cells noisy in both directions.
The mechanism is in the boot log: "DFLASH fused KV materialization
disabled: quantized qkv_proj is not supported for this path
(quant_method=Fp8LinearMethod)". Quantizing the draft halves its weight
reads but silently disables the draft's fused-KV path, and the giveback
cancels the gain. Do not ship fp8 draft quantization on this pin; recheck
when an sglang upgrade supports fused KV materialization with a quantized
qkv_proj — the bandwidth argument stands, the implementation debt is
upstream. Production restored to 8/8 after the cells (e7 canary
untouched throughout).

## 2026-08-22 — six-GPU DFlash2 config sweep: torch.compile is the promotable lever, FP8 KV is a memory feature

Follow-up to the 454-claim repro below, with authorization to hold six GPUs
(production single-homed on e0/e1, LB render diff exactly the `RJ_UPSTREAM`
line, engines e2–e7 stopped). Six standalone engines on GPUs 2–7 swept
block size × KV dtype × draft/target attention backend × torch.compile ×
acceptance knobs across six guarded waves (journals
`.experiments/sweep-w*-thermal.jsonl`, all passed). Screening cells are
15-rep greedy/official `dflash2_bench.py`; depth cells are an ~82K-token
prompt decoding 512 tokens; aggregate cells are `qwen_concurrency.py`
c1/c4/c8 repeated three rounds.

Headline table (batch-1 decode tok/s, min/median/max over 15 cells):

| config | greedy | official |
|---|---|---|
| b8 bf16 (production shape, control) | 148 / 149.8 / 214 | 138 / 155.7 / 213 |
| b8 bf16 **+ torch.compile** | 135 / **167.8** / 243 | 120 / 155.4 / 214 |
| b8 fp8 KV | 131 / 155.4 / 260 | 129 / 149.9 / 203 |
| b12 fp8 KV | 127 / 157.5 / 317 | 119 / 145.0 / 249 |
| b12 fp8 + compile | 125 / 164.6–166.3 / 272 | 125 / 151.3 / 255 |
| b16 fp8 (GPU4 replicate of the repro) | 120 / 147.5 / 332 | — |

Decode at 82K context: control 106–109; fp8 arms 93–104 (slightly *worse* —
on this hybrid-attention model halved KV bytes do not buy depth speed, and
fp8 numerics cost acceptance); compile arms 113–122 (**the only config
class that wins at depth**). Aggregate c4/c8: compile neutral across three
rounds (first-round c4 readings of 246-vs-357 flipped to 305/270-vs-244/249
on repeat; these 3–5s sampled cells swing ±30%, do not read one round).

Findings, strongest first:

* **torch.compile (+ max-bs 8, mem-fraction 0.85) is the promotable win**:
  +12% greedy median, +10–15% at 82K depth, official/aggregate neutral, and
  no numerics-class change to outputs. Costs: startup ~90s → ~8min, and 2/6
  first launches failed CUDA graph capture (`cudaErrorStreamCaptureInvalidated`)
  at auto mem fraction — explicit `--mem-fraction-static 0.85` succeeded on
  both retries and never failed first-try. Candidate overlay committed as
  `deploy/qwen38_27b/torch-compile.override.yaml`; canary e7 first.
* **FP8 KV is a capacity feature, not a speed feature**: halves both KV
  pools (644K-token capacity confirmed) but trades ±5% medians and loses at
  depth. Adopt if KV capacity ever binds, not for throughput.
* **Draft-pool dtype and both flashinfer backends are noise** (three-way
  ties at b8; fitarget 156.4–157.2 vs 156.9–157.5 at b12fp8).
* **Block size trades median for max**: 8 → 12 → 16 moves the greedy code
  max 214 → 317 → 332 while the median peaks at 12 (157.5) and the official
  median falls monotonically. Compile *caps* the best-case cells (b16 max
  332 → 254 with compile), so the record-number config (b16 fp8, no
  compile, 332–335) and the best-median config (b8 bf16 + compile) are
  different configs and cannot be combined.
* **Dead ends on this pin**: `--speculative-adaptive` logs "only
  EAGLE/EAGLE3" and falls back to static under DFLASH;
  `--speculative-accept-threshold-acc 0.7` (lossy) gains nothing on greedy
  (argmax path unaffected) and ~4% official — not worth a quality change.

Cross-checks that keep the data honest: the GPU4 b16-fp8 replicate matched
the previous day's GPU7 numbers (147.5/332 vs 148.9/335); the same-day
control matched the 2026-08-20 table (149.8/214 vs 151–158/218); official
medians carry ~8% day-to-day variance, so single-run official deltas under
~10% are not findings.

**Roofline correction to the 2026-08-20 entry.** That entry computed the
57.4 tok/s no-spec base rate as "78% of the 1.79TB/s GDDR7 roofline". The
1.79TB/s (1,792 GB/s) figure is the RTX PRO 6000 *Workstation Edition*
bandwidth; the Server Edition boards in node06 are specified at
**1,597 GB/s** (NVIDIA/Lenovo datasheets, and it reconciles exactly:
1,597 GB/s ÷ 512-bit ÷ 2 = 12,477 MHz against the cards' reported
12,481 MHz max mem clock). Redone: 57.4 tok/s × 24.2GB ≈ 1.39TB/s ≈ **87%
of the actual roofline**, not 78%. Consequence: target-side kernel work
(megakernels, deeper fusion) can recover at most ~15% of base decode on
this SKU; the remaining single-stream headroom lives in speculation
quality (accepted tokens per step) and draft-side cost, which is not
roofline-bound. External corroboration that fusion is the right family of
lever on this exact GPU: KernelBench-Mega's kimi_linear_decode problem
(batch-1 quantized hybrid-attention decode on RTX PRO 6000) is won by
persistent single-kernel-per-token designs — but its 18–25x multipliers
are versus naive PyTorch eager, not versus a production engine; CUDA
graphs plus torch.compile already capture most of that gap.

State restored: sweep containers removed, e2–e7 restarted (90s), LB back on
the canonical 8-upstream render under the lock, 8/8 up, LB chat smoke green.

**Canary live**: e7 was then recreated from the five-file render (canonical
four plus `torch-compile.override.yaml`) under the lock; the render diff was
exactly the three flags × 8 services with only e7 recreated. With the sweep's
warm compile cache in `/prod/engine-cache-sglang` it was healthy in ~250s
(vs ~8min cold), first-capture success at 0.85, `ramjet_upstream_up` 8/8,
and a direct e7 smoke shows the reasoning parser working under compile
(thinking separated, correct arithmetic). Watch Grafana
`minidynamo-rtx6000pro` TTFT p95/5xx/upstream split before rolling e0–e6;
rollback is the same targeted recreate from the canonical four-file list.

## 2026-08-22 — 454 tok/s claim repro: block 16 + FP8 KV gets a 335 best cell; the rest is a workstation card

A tweet (net_termina) claimed 454 tok/s single-stream on Qwen3.8-27B —
"Mia's NVFP4 W4A4, SGLang + DFlash2 block-16 drafter, FP8 KV, single RTX 6000,
+6000 mem overclock". Reproduced the reproducible parts on node06 GPU 7 and
decomposed the rest. Verdict: 454 is credible as a *best-case greedy code
cell* on a workstation RTX PRO 6000, and two of its three ingredients are
structurally unavailable on this box.

Setup: production single-homed to 7 engines (LB render diff was exactly the
`RJ_UPSTREAM` line; recreate under the common lock), `qwen38-sg-e7` stopped to
free GPU 7. Standalone container per the 2026-08-20 repro recipe (same image,
same sglang pin `38b74d294`, Inferact target, z-lab draft) plus the two tweet
deltas that run here: `--speculative-num-draft-tokens 16` and
`--kv-cache-dtype fp8_e4m3` (draft KV follows it; both pools confirmed
`float8_e4m3fn` in the boot log, selector folded into the draft graph).
Engine healthy in ~90s warm. Both bench runs under `node06_gpu_guard.py`
(journals `.experiments/dflash2-b16-fp8kv-{greedy,official}-thermal.jsonl`,
both passed; intake `FP_TEMP` 35C at preflight).

Batch-1 decode, `dflash2_bench.py`, tok/s from response usage, GPU 7:

| config (block 16 + FP8 KV) | min | median | max |
|---|---|---|---|
| greedy | 121.1 | 148.9 | 334.7 |
| official sampling | 115.6 | 135.4 | 281.1 |

Against the 2026-08-20 block-16/bf16-KV row (136/173/269): the code cell
jumped 269 -> 334.7 while the prose median softened 173 -> 148.9 — FP8 KV
changes target numerics, which moves borderline acceptance both ways.
Acceptance under block 16 ran 2.7–4.2 of 16 drafted (the draft is trained for
block 8; most of the block is wasted, as before).

The two ingredients that do not transfer:

* **+6000 memory overclock — locked out in hardware.** NVML
  `nvmlDeviceGetClockOffsets` reports an admissible mem-offset range of
  [0,0] at every pstate on these RTX PRO 6000 Blackwell **Server Edition**
  boards, and the legacy `nvmlDeviceSetMemClkVfOffset(+100)` fails (rc 999)
  without sticking. The tweet's card is the workstation SKU, whose vBIOS
  admits offsets. Do not retry OC paths on this box; the vBIOS is the wall.
* **True W4A4 target — rejected by the DFlash2 selector on this pin.** The
  tweet's "Mia" recipe (MiaAI-Lab/Qwen3.8-27B-RTX-6000-PRO-SGLang-DSpark)
  uses `RadixArk/Qwen3.8-27B-NVFP4` (21.9GB, quantized lm_head:
  `lm_head.weight_scale*` present in the index). DFlash2's
  `compute_candidates` matmuls through the *target's* lm_head (the drafter
  has no head) and hard-raises "requires a dense FP16/BF16/FP32 target
  lm_head" — same rejection as 2026-08-20. Inferact (24.2GB, dense head) is
  the runnable target here, ~10% more weight bytes per decode step.

The arithmetic closes without invoking anything mysterious: 334.7 (our best
cell) × ~1.2 (a +6000 offset in Afterburner units on ~GDDR7 stock clocks)
× ~1.1 (21.9 vs 24.2GB resident weights) ≈ 450. The claim is plausible on
the claimant's hardware and is a max, not a median: the same config's
*median* here is 149 greedy / 135 official, and the block-8 in-spec
production recipe remains the right default. Also noted: Mia's own repo
publishes "240+" as ratios projected from the drafter card, not a
measurement ("re-measure on your unit").

No block-16 Qwen3.8-27B drafter checkpoint exists publicly (incoai/z-lab
config still `block_size: 8`; only Muse-Glimmer-30B-DFlash2 ships block 16),
so "block-16 drafter" in the tweet is the block-8 draft run out of spec,
same as here.

State restored: experiment container removed, `qwen38-sg-e7` restarted
(healthy in ~95s), LB recreated on the canonical 8-upstream render under the
lock, `ramjet_upstream_up` 8/8, one LB chat smoke green. Mem clock offset was
never applied (hardware refused); nothing to revert.

## 2026-08-20 — v0.4.0 SGLang stack benchmark suite, and the cache-report flag

With the agents quiet, ran the standard suite against the released stack
(8× TP1 SGLang NVFP4 + DFlash2 behind `v0.4.0`), every request-generating
cell under `node06_gpu_guard.py` with fresh salts and journals
(`.experiments/sglang-v040-*.jsonl`). Results promoted to README and
RESULTS.md:

* Concurrency ladder (max256): c1 97.9, c8 707, c32 1,984, c64 2,938,
  c128 3,797, c256 **4,256.3** output tok/s; 489/489 requests, even
  62–66-per-upstream spread. The saturation ceiling sits at 54% of the vLLM
  MTP-off figure (7,890.9) — the expected price of verifying 8-token drafts
  at full batch, paid for ~2× per-stream decode.
* Same-app c12/max256: 714 tok/s aggregate, spread across 7 of 8 engines by
  load deflection (the shipped `concurrent_sameapp.sh` still parses a
  two-upstream A/B split and reports 0/0 on this topology; the split was
  read from the route journal).
* Locality 3×4×2: first run reported **0.0% cached** while turn-2 walls
  (0.5–0.65s for 18.9K-token prompts) proved the radix cache was hitting —
  SGLang omits `cached_tokens` from response usage unless
  `--enable-cache-report` is set. Added the flag to the overlay and rolled
  the fleet two engines at a time (LB never below 6/8); the rerun measured
  **87.3% cached prompt tokens**. The flag also restores the LB's
  token-weighted cache-hit metric and machine view's `response_usage`
  source, which had silently fallen back to the engine-reported ratio.

## 2026-08-20 — v0.4.0 released and accepted on node06

Drone main build #513 published `rust-1d0223e` (deps seed rebuilt once for
the version-bump lockfile change, as expected). Deployed the LB by immutable
digest `sha256:467e7edf…` under the common lock on the sglang topology file
list; `ramjet_upstream_up` stayed 8/8. Acceptance ran against the live
four-agent traffic plus probes: 200s across chat and tool-call requests,
`qwen3_coder` tool parsing intact, stream-TPS quantiles publishing
(p50 150 / p05 123 tok/s), no non-200 responses in the LB counters.
Tag build #514 promoted the same manifests to `v0.4.0` and
`companion-v0.4.0` with digest equality confirmed, so the deployed container
is byte-identical to the released artifact. Rollback is the v0.3.0 pin
`sha256:2489110a…` (predates the stream_tps fields — the Stream tok/s tile
goes empty on rollback).

## 2026-08-20 — r128 LB-only deploy: honest Gen tok/s tile, per-stream decode quantiles

Deployed `ghcr.io/helixml/ds4-loadbalancer:rust-r127-stream-tps-7e892b1`
(LB-only recreate under the common lock, sglang topology file list unchanged;
the tag says r127 but that number was already taken by the sleep-mode
measurement below — treat this as r128). Motivation: during the four-agent
soak the machine-view "Gen tok/s" tile read 11.7K with three requests in
flight. The proxy books a request's entire completion usage at finish, so the
tile's 30s-max-of-1s-deltas turned one big agent turn's completion tick into
a rate the fleet never sustained. The tile now shows a 30s mean, and serving
samples carry `stream_tps_p50`/`stream_tps_p05` — windowed quantiles over
the existing per-request `ramjet_decode_tokens_per_second` histogram — with
a "Stream tok/s" tile (median + slowest-5% tail). First live sample after
the deploy read p50 150 / p05 123 tok/s, agreeing with the hand-measured
~153 median through the LB. `ramjet_upstream_up` stayed 8/8 through the
recreate. Machine view remains observation-only.

## 2026-08-20 — node06 switched to SGLang NVFP4 + DFlash2 (8x TP1)

Following the repro below, the whole box now serves Qwen3.8-27B through the
new `topology.8gpu-sglang-dflash2.yaml`: eight single-GPU SGLang engines
(NVFP4 target, DFlash2 block-8 draft) behind the unchanged
`rust-r125-sleep-actuator-4d66605` LB. Same served name `qwen3.8-27b`, so no
client changed. Zero-downtime phased roll: sglang e4-e7 on the freed GPUs,
LB swing scoped to them, vLLM e0/e1 stopped, sglang e0-e3 up, final LB
recreate on the full default render. `ramjet_upstream_up` 8/8.

Two findings worth keeping:

* SGLang's `qwen` tool-call parser is the Qwen2.5 JSON detector and silently
  swallowed every Qwen3.8 tool call (26 completion tokens, empty content,
  `tool_calls: null`). Qwen3.8's template emits `<function=...>` XML — vLLM's
  `qwen3_xml` — and the SGLang equivalent is `qwen3_coder`. Verified through
  the LB: proper `tool_calls` with `finish_reason: "tool_calls"`.
* Through-LB batch-1 greedy: 125-216 tok/s, median 153 — identical to the
  direct-engine numbers, so the LB path costs nothing measurable.

The LB runs with `RJ_KV_EVENT_MODE=off` (SGLang publishes no vLLM KV events)
and idle-drain stays in observe (no vLLM sleep endpoints). Reasoning parser
`qwen3` confirmed working (clean `content`, populated `reasoning_tokens`).

Rollback: the four vLLM containers `qwen38-e0..e3` are stopped, not removed;
`docker start` them and recreate the LB from the previous file list
(`topology.8gpu-tp2.yaml` in place of the sglang overlay) with the same
pinned LB image. Not yet done: any aggregate-capacity qualification — the
c64+ regime is unmeasured on this stack, and NVFP4 quality has no gate yet.
Watch `minidynamo-rtx6000pro` per the checklist.

### Helix end-to-end, and the cold-prefill cost of TP1 (same day)

A real Helix agent session (`ses_01kzgrzwybcw3qcg8bj9jqbsyv`) exercised the
stack through the full path. All requests returned 200 and the router did the
right thing: the session's second turn hit 315/324 overlap blocks and stuck
to its engine. Turn-level numbers from the route journal:

| turn | prompt tokens | TTFT | decode |
|---|---|---|---|
| 1 (cold) | 196,521 | **56.8s** | 357 tok in 3.2s |
| 2 (cached) | 201,926 | 4.1s | 1,104 tok @ ~86 tok/s |
| 3 (cached) | 203,383 | 2.6s | 624 tok @ ~100 tok/s |

The 56.8s cold first turn is the TP1 tradeoff, not a defect: prefill measured
8.9K tok/s at 48K depth on one engine and decays with attention depth to
~3.5K tok/s at 196K, and a single GPU carries all of it where the old TP2
pair split it. A `--chunked-prefill-size 32768` candidate was A/B'd against
the 8192 default on a live engine and measured slower (7.5-8.3K vs 8.9K
tok/s at 48K), so the default stands and the candidate engine was restored
to the canonical render. Decode at 200K context runs ~86-100 tok/s — below
the short-context 150+ but above the vLLM+MTP class at the same depth.

Watchlist: cold sessions are one 57s TTFT per agent workspace; if Helix
traffic turns out to churn workspaces faster than it reuses them, that cost
dominates and the TP2 vLLM recipe wins back interactive feel.

## 2026-08-20 — DFlash2 + NVFP4 repro: the 300s tok/s claim is H200 bandwidth, not a software trick

A screenshot claimed "Qwen3.8-27B NVFP4 + DFlash2, 300s tok/s" (323 after,
308–335 before) on sglang. Reproduced the stack on node06 to see whether the
number transfers to our RTX PRO 6000 Blackwell cards. It does not, and the
decomposition says why.

Setup: production single-homed onto qwen38-e0/e1 (GPUs 0–3) via
`topology.4gpu-tp2.yaml` LB-only recreate under the deployment lock (render
diff was the three env lines plus e2/e3 leaving); e2/e3 stopped to free GPUs
4–7. sglang cookbook image `lmsysorg/sglang:qwen38-27b` (Aug 14) with sglang
main @ `38b74d294` python-tree bind-mounted over it — the cookbook tag has the
DFLASH worker but not the `DFlash2DraftModel` registry entry, which is what
the screenshot's "overlay" was for. Target `Inferact/Qwen3.8-27B-NVFP4`
(24.2GB on GPU; the RadixArk export quantizes lm_head, which the DFlash2
selector rejects — "requires a dense FP16/BF16/FP32 target lm_head" — and is
what the screenshot's "NVFP4 lm_head in-place apply" patch addressed). Draft
`z-lab/Qwen3.8-27B-DFlash2`, block 8. FlashInfer fp4_gemm autotuned for
sm120; selector folded into the draft cuda graph. All request cells under
`node06_gpu_guard.py` (three passing journals in
`qwen38_27b/.experiments/dflash2-repro-*`); intake air 44C throughout.

Batch-1 decode, thinking off, tok/s from response usage, GPU 4:

| config | min | median | max |
|---|---|---|---|
| no speculation | 57.1 | 57.4 | 57.4 |
| DFlash2 block 8, official sampling | 126 | 144 | 179 |
| DFlash2 block 8, greedy | 147 | 151–158 | 218 |
| DFlash2 block 16 (out of spec, draft trained for 8) | 136 | 173 | 269 |

Acceptance is healthy — 3.4–5.7 of 8 drafted (rate 0.54–0.66), matching the
model card — so DFlash2 delivers a real 2.6–3.8x. The wall is the base rate:
57.4 tok/s flat is 78% of the 1.79TB/s GDDR7 roofline for 24.2GB of resident
weights. Physics, not configuration. To reach 323 at this acceptance you need
a ~2.5x faster base, i.e. HBM-class bandwidth; the DFlash2 model card's own
eval is "SGLang on one NVIDIA H200" (4.8TB/s), where base ~150 x ~2.2
effective is exactly the low 300s. The claim is true on the claimant's
hardware and does not transfer to this box.

The recipe (client is `bench/dflash2_bench.py`; drop the three
`--speculative-*` flags for the no-spec baseline):

```bash
git -C /prod/src/sglang checkout 38b74d294
docker run -d --name sglang-dflash2 \
  --gpus '"device=4"' --shm-size 32g --init \
  -p 127.0.0.1:30002:30002 \
  -v /prod/models:/models:ro \
  -v /prod/engine-cache-sglang:/root/.cache \
  -v /prod/src/sglang/python/sglang:/sgl-workspace/sglang/python/sglang:ro \
  --entrypoint python3 lmsysorg/sglang:qwen38-27b \
  -m sglang.launch_server \
    --model-path /models/Inferact/Qwen3.8-27B-NVFP4 \
    --served-model-name qwen3.8-27b-nvfp4 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /models/z-lab/Qwen3.8-27B-DFlash2 \
    --speculative-num-draft-tokens 8 \
    --host 0.0.0.0 --port 30002

RAMJET_NODE06_AUTHORIZATION=supervised-2026-08-14 \
  python3 ./node06_gpu_guard.py --label dflash2-repro \
  --output .experiments/dflash2-repro-thermal.jsonl \
  -- python3 ./dflash2_bench.py http://127.0.0.1:30002 qwen3.8-27b-nvfp4 \
     --sampling greedy --repetitions 2 --max-tokens 1024
```

State left behind: prod on GPUs 0–3 (rollback: `topology.8gpu-tp2.yaml`
recreate + `docker start qwen38-e2 qwen38-e3`), `sglang-dflash2` on GPU 4
(:30002, block 8) and `sglang-baseline` on GPU 5 (:30001) for further poking.
Checkpoints under `/prod/models/{Inferact,RadixArk,z-lab}`, sglang checkout at
`/prod/src/sglang`.

LB-only deploy of `rust-14d1dc2` (image id `sha256:d6f60bfc…`), built from
merged PR #209. UI-only change: `StatTile` always renders its third line
instead of only when a hover timestamp or a `detail` string exists.

The tiles with no detail (`TTFT p95`, `In flight`) previously grew by one 10px
line the moment the pointer entered, and because the sparkline is positioned
against the bottom of the card's content box, the chart dropped 15px on hover
and sat 15px above its neighbours the rest of the time. Measured in the mock
dashboard, `.recharts-wrapper` tops for the eight tiles were 135px unhovered /
150px hovered before, and a uniform 150px in both states after.

### The rollout

Built locally with `bench/build_transfer.sh` against the deployment's real
repository (`RAMJET_IMAGE_REPOSITORY=ghcr.io/helixml/ramjet`): 180.3s build
(cold buildx builder, full crate compile plus the `ui` npm stage) and a 6.2s
transfer. The compose file list came from the container's
`com.docker.compose.project.config_files` label — base plus
`topology.8gpu-tp2.yaml` plus `machineview.override.yaml` — and the rendered
baseline/candidate diff was the single `image:` line. The recreate ran under
`/run/lock/ramjet-node06-deployment.lock` with an unconditional rollback trap
to the pinned baseline; readiness came back in 12.0s.

After the roll all four `qwen38-e*` upstreams reported `ramjet_upstream_up 1`,
`/v1/models` answered with the bearer, `/ui/` returned 200, and the served
bundle is `assets/index-CyM2jASl.js` — the same asset hash as the local build
carrying the fix. No engine was touched, no benchmark traffic was generated,
and no GPU work was performed.

Rollback is one `LB_IMAGE` flip to
`ghcr.io/helixml/ramjet:rust-37f5286@sha256:2489110adbed61b7a2a415784d817d48803c234c97509fd2e0eb180c5e7453b3`
through the same three-file render and the same lock.

## 2026-08-18 — v0.3.0: the metric prefix rename, and a self-inflicted blind dashboard

Deployed `v0.3.0` (`rust-37f5286@sha256:2489110a…`) LB-only. Every exported
metric moved from the `ds4proxy_` prefix to `ramjet_`.

### The rollout

Preflighted properly this time, using the lesson from the v0.2.0 outage. The
compose file list came from the container's
`com.docker.compose.project.config_files` label rather than being assumed, the
script refused to proceed if it derived fewer than two files, and the rendered
baseline was diffed against the rendered candidate before any mutation — the
only difference was the image line. Recreate took 5.0s, engines were untouched
(image, start time and restart count identical before and after), all four
upstreams were up within 2s, and `/health` reported `status: ok` with
`healthy_replicas: 4`.

The rename verified on the box after the roll: **1096 `ramjet_` series and zero
`ds4proxy_`**. The deploy script asserted that itself and would have rolled
back had any old-prefix series survived.

### The part worth writing down

Grafana was blind for roughly three hours, and it was a sequencing error, not a
deploy failure.

The dashboard mirror was merged to infra `main` before any binary exporting
`ramjet_*` existed. infra reconciles `clusters/bunker/` through Flux, so the
live dashboard began querying `ramjet_*` while node06 was still exporting
`ds4proxy_*`. Every serving panel read empty. Nothing alerted, because no alert
rule queries these metrics — which is exactly why it could sit unnoticed.

The rule that follows: **a dashboard that queries a renamed metric must not
land before the binary that exports it.** Where both must change, the producer
ships first and the consumer follows. Merging them in the other order creates a
window whose length is however long the release takes, and here that was a
release, a tag pipeline, and a deploy.

### What the rename costs

Prometheus holds no history under the new names. Panels whose window spans the
switch show a gap rather than a join until the old series age out of retention.
A dual-emitting transition was considered and rejected: it would have doubled a
258KB scrape payload polled at 1s for one retention window.

Rolling back to v0.2.0 restores the old prefix and therefore blanks the panels
again unless the dashboard is rolled back with it. The compose pin comment says
so where the rollback digest is recorded, because a rollback that silently
breaks observability is worse than a slow one.

### Also found and fixed

Prometheus was scraping only upstreams 0 and 1. node06 has run four TP2 engines
since 2026-08-14, so **half the fleet had no engine-native telemetry at all** —
no prefix-cache hit rate, no queue depth, no speculative-decode acceptance for
engines 2 and 3. The load balancer had been serving `/metrics/upstream/2` and
`/3` the whole time with nothing reading them; all four return 413 distinct
vllm series. Fixed in infra with two additional scrape jobs.

The scrape config needed no change for the rename itself: the only
`metric_relabel_configs` key on the GPU `uuid` label, so nothing filters by
metric name.

## 2026-08-18 — v0.2.0 rollout, and a 76-second outage from an incomplete Compose render

Deployed `v0.2.0` (`rust-68fb5dc@sha256:9a7e2a4b…`) LB-only. The release fixes
the machine view's cache-hit blind spot: the qwen3.8-27b engines never populate
`prompt_tokens_details.cached_tokens`, so `ds4proxy_cached_prompt_tokens_total`
sat at zero, all 419 chat responses classified `outcome="unknown"`, and
`serving.cache_hit_pct` was permanently absent while the engines themselves
reported ~90% through `vllm:prefix_cache_hits_total`.

### The outage — read this before the next deploy

The first recreate ran `docker compose up -d --no-deps ds4-loadbalancer` with
the **base Compose file only**. The running container had been created from
three:

```
docker-compose.yaml,topology.8gpu-tp2.yaml,machineview.override.yaml
```

The base file alone renders a two-replica topology pointing at `qwen38-a` and
`qwen38-b`, which do not exist on this box. The load balancer came up healthy
as a process, reported `total_replicas: 2` with zero healthy, and Caddy
returned **16 × 502 between 11:22:22Z and 11:23:38Z**. No 5xx occurred anywhere
else in the surrounding half hour.

The automatic rollback fired correctly on the failed upstream check, but it
inherited the same defect: it restored the baseline *image* under the same
base-only render, so the wrong topology survived the rollback. Service was
restored only by an explicit recreate naming all three files.

Two lessons, both already implied by the guidance and neither actually applied:

- The `com.docker.compose.project.config_files` label was read during
  preflight and then not used to build the command. Reading it is not the
  control; **rendering from it is**. Every recreate must pass the exact file
  list that label names.
- A rollback that does not reproduce the baseline render is not a rollback. The
  second attempt preflighted `docker compose config` for baseline and candidate
  and diffed them: **the only difference was the image line**. That diff is
  cheap and would have caught this before the mutation, not after.

### The successful roll

With the correct three-file render: recreate 2.9s, engines untouched (image,
start time, and restart count identical before and after), 4/4 upstreams up
within 2s, `/health` `status: ok` with `healthy_replicas: 4`, boot line
reporting `version: 0.2.0`, all four KV shadow consumers connected, and
machine-view state restored (17,268 samples, 23 token-hours).

### The fix, verified live

Before the roll `cache_hit_pct` was `null` on every sample. After it, an active
interval published **98.46%** with `cache_hit_source: engine_prefix_cache` and
27,834 cached tokens/s.

Cross-checked against the engines directly, sampling summed
`vllm:prefix_cache_{hits,queries}_total` at 10s intervals:

| interval | hits | queries | ratio |
|---|---|---|---|
| active | 27,200 | 28,451 | 95.6% |
| active | 27,200 | 28,820 | 94.4% |
| active | 28,000 | 29,371 | 95.3% |
| active | 60,800 | 63,648 | 95.5% |
| active | 31,200 | 32,513 | 96.0% |
| idle | 0 | 0 | absent |

The idle rows matter as much as the active ones: they are the case where a
naive implementation publishes `0%` and paints a stone-cold cache on a healthy
fleet. The published API returned `cache_hit_pct: null` for exactly those
intervals.

Note the ratio is summed-then-divided across engines, not a mean of per-engine
percentages. On this deployment one engine carried 373 of 444 requests at 94%
while a nearly idle peer sat at 44.9%; averaging those as equals is wrong, and
the previous dashboard fallback did precisely that.

### Not qualified

No request-generating benchmark ran. node06 carries live production traffic
under the cooling moratorium, so acceptance rests on observed production
traffic — 14 streaming chat completions, zero 5xx, `route_fail_open` 0 — and
not on a synthetic matrix. TTFT immediately after the roll is not comparable to
the pre-roll baseline: the approximate prefix index is in-memory and rebuilds
from empty on every LB restart, so early requests route without cache
knowledge. That is inherent to a stateless restart, not a property of 0.2.0.

Rollback target remains
`rust-29d9e92@sha256:e303ed167f2723cec0e2d6f57b027cebfc8efd5f78ecc4b6831d9c31994978a8`.

### Release cost note

Bumping the crate version rotates `.docker/rust-deps-key`, because `Cargo.toml`
is a keyed dependency input. Build #467 therefore paid a 255s cold dependency
compile despite changing no dependency; the app publishers took 170s and 132s.
The PR gate itself was 67s. If version-only rotation becomes a recurring
annoyance, excluding `package.version` from the key is the change to consider.

## 2026-08-18 — `rust-29d9e92` rename rollout and the state-path migration

The rename to ramjet finished in the repository, which moved two paths this
box actually holds: the deployment lock and the machine-view state
directory. Deployed `rust-29d9e92` with both, LB-only.

The state directory is the part that needed care. `/var/lib/mini-dynamo-machineview`
held 81MB — the sample ring and nine hours of token history — and Docker
would have created an empty `/var/lib/ramjet-machineview` and silently reset
the dashboard. The mutation therefore moves the directory before the
recreate. A bind mount follows the inode, so the running load balancer kept
writing through the move and nothing was lost between the `mv` and the
restart.

The lock rename has no such trick available, so the mutation held **both**
names nested: `flock /run/lock/mini-dynamo-node06-deployment.lock flock
/run/lock/ramjet-node06-deployment.lock`. Repository tooling switches names
in one commit, but a concurrently running older revision would not, and
mutual exclusion that only half the callers observe is worse than none.

| | |
|---|---|
| candidate | `ghcr.io/helixml/ramjet:rust-29d9e92@sha256:e303ed167f2723cec0e2d6f57b027cebfc8efd5f78ecc4b6831d9c31994978a8` |
| rollback | `ghcr.io/helixml/ramjet:rust-a4abc72@sha256:ce8f496ff95d…` **plus** `.compose-backup/20260818-010318` **plus** moving the state directory back |
| healthy after | 2s; 4/4 upstreams, `/health` 200, `/ui/` 200, stream handshake 101 |
| state | restored 17,275 samples and 9 token buckets from the moved directory; mount reads `/var/lib/ramjet-machineview` |
| engines | all four untouched, zero restarts |

Rollback is now a three-part unit — image, Compose files, and state path.
Restoring any two of them leaves a load balancer that starts and quietly
loses its history.

Four classes of name were left alone in the rename, and the reasons are
worth keeping: hash domain-separation constants (six tests caught the first
pass rewriting them, which would have changed every derived digest),
`mini_dynamo_engine_identity` and `/v1/mini-dynamo/identity` which the
engine-side middleware and a pinned `argv_sha256` already agree on,
`minidynamo-rtx6000pro` which Grafana history joins on, and the published
image digests and journal entries that record what actually ran.

## 2026-08-17 — post-rename `rust-261bef8` rollout on node06 (LB-only)

First deploy of a published post-rename image, and the first that had to move
the deployment's environment with it. `main`'s `MD_` → `RJ_` cut is hard: the
binary refuses to start on a stale `MD_` key rather than silently reverting a
setting to its default, so the Compose files and the image are a pair in both
directions.

node06's three Compose files were replaced with the canonical `main` copies
(they differed only in the prefix, the header comments, and the image
directive; the engine service definitions were byte-identical). A
`docker compose up --dry-run` before the mutation confirmed only
`ds4-loadbalancer` would be recreated with all four TP2 engines left
`Running`, and the rendered load-balancer service showed 0 `MD_` keys against
19 `RJ_` keys.

| | |
|---|---|
| candidate | `ghcr.io/helixml/ramjet:rust-261bef8@sha256:8bb4f9a1d8158e6d4eae1273e2d823df77d6836be12c62ef4cf80615660fb6a4` |
| rollback | `ghcr.io/helixml/ds4-loadbalancer:rust-livestream-4784993` **together with** `.compose-backup/20260817-233235` |
| healthy after | 2s; 4/4 upstreams, `/health` 200, `/ui/` 200, stream handshake 101 |
| container env | 0 `MD_` keys, 19 `RJ_` keys |
| token history | 7 buckets before and after; 32M tokens / 1,625 requests visible |
| engines | all four untouched, still up since 2026-08-15T07:48Z, zero restarts |

The rollback trap restored both files and the image as one unit, not the
image alone; restoring only half would produce exactly the healthy-but-inert
load balancer the hard cut exists to prevent.

Afterwards the canonical `LB_IMAGE` default was promoted to this digest
(PR #190). It had still named a pre-rename `mini-dynamo` image while the file
set `RJ_` settings, which cannot work. With that synced, a bare
`docker compose up -d` on node06 is now a no-op across all five containers —
the box is a true mirror of `main` and the default pin resolves to exactly
what is running.

Drone PR build #447 failed on this one-line Compose change while every step
of that pipeline passed locally, including the full `deployment-compose`
command list; #448 on an unchanged tree was green. Recorded as contention
with the concurrent `main` publish build (#446), consistent with the
#260/#261 note above, not as a repository failure.

## 2026-08-17 — 1 Hz WebSocket stream and dot heatmaps (LB-only)

Second LB-only recreate of the day. The dashboard refreshed every five
seconds because that is how often it scrapes engines and the host agent; the
numbers that move fastest come from the proxy's own in-process registry and
cost nothing to read. `/api/machineview/stream` now publishes those at 1 Hz
(`MD_MACHINEVIEW_STREAM_INTERVAL_MS`, 200–10000) and pushes the full sample
onto the same socket when it lands. The effect on real traffic is visible:
per-second prompt spikes above 60K tok/s that the 5 s series had averaged
away.

The stream is bounded on purpose. Nothing is published while no client is
connected and the rate tracker resets when the last one leaves, so an
unwatched dashboard costs what it did before; at most 8 clients stream at
once; a client too slow for the interval is dropped rather than served a
backlog. Engine- and host-derived charts stay on the sampling interval,
because a live frame carries no engine or host fields and interpolating them
would be invention. The UI keeps polling underneath and reconnects with
backoff, so no route, no upgrade, or a dropped socket degrades to the
five-second dashboard.

The heatmaps became dot matrices: area proportional to value over the same
quantile-stepped color, and `Tokens by day` regridded to one column per date
× one row per three-hour band.

| | |
|---|---|
| candidate | `ghcr.io/helixml/ds4-loadbalancer:rust-livestream-4784993` (local build, image ID `sha256:e0cd047f…`) |
| rollback | `ghcr.io/helixml/ds4-loadbalancer:rust-tokenheatmaps-89f7926` |
| build / transfer | 62.8s (cold deps) then 7.3s / 4.2s |
| healthy after | 2s; 4/4 upstreams, `/health` 200, `/ui/` 200, stream handshake 101 |
| token history | 4 buckets before and after the recreate — persistence held |

Verified before deploying by running the exact candidate image locally and
driving the socket from a browser: `hello`, then `serving` frames 1002ms
apart, with `sample` frames interleaved on the 5 s interval.

Enabling axum's `ws` feature moved the dependency content key to
`rust-deps-sha256-6b57bfd2`. That image was seeded locally
(`docker build -f Dockerfile.deps`) because it is not published yet; note
that the `docker-container` buildx builder cannot see the local daemon's
image store, so this build had to go through the default builder.

**Correction to the previous entry's gate claim.** The clippy run recorded
there returned "Finished in 0.13s" from cache without linting. Run properly
it found real violations (`float_cmp` in the new tests, unnested or-patterns,
identical match arms), all fixed here. The shipped binary was unaffected —
every finding was in test code or a style lint — but the earlier "clippy
`-D warnings` green" statement was not evidence.

**Both entries name `MD_*` settings because both images predate the prefix
rename.** Merging this work to `main` rebased it onto the hard `MD_` → `RJ_`
cut, so the settings are `RJ_MACHINEVIEW_TOKEN_HISTORY_DAYS` and
`RJ_MACHINEVIEW_STREAM_INTERVAL_MS` from the merge commit onward. node06 is
still running the pre-rename branch image against its pre-rename Compose,
which is self-consistent; the first deploy of a post-merge image must move
that deployment's whole environment in the same recreate, because the merged
binary refuses to start when it finds a stale `MD_` key rather than silently
reverting to defaults.

## 2026-08-17 — machine-view token history and the History heatmaps (LB-only)

Added a second, much cheaper store beside the machine-view sample ring:
hourly deltas of the existing `ds4proxy_*` token and request counters, kept
for 30 days (`MD_MACHINEVIEW_TOKEN_HISTORY_DAYS`) at 24 records a day and
served from `/api/machineview/tokens`. The dashboard's new History tab draws
it as a weeks-by-weekday calendar and a weekday-by-hour punchcard.

The ring was the wrong store for this question. It is seconds-resolution and
bounded to a day (a week at most), and node06's snapshot is already 84.7MB;
a month of it is not affordable, while a month of hourly buckets is 720 small
records. Counter resets are treated as unknowable rather than negative: a
backwards counter contributes nothing and the next scrape re-baselines, so an
LB restart loses only its in-flight interval. `MD_MACHINEVIEW_STATE_PATH` is
already set on node06, so the accumulated buckets persist; the state schema
moved to version 2 and still reads version 1 files (samples restore, history
starts empty).

**Deployment.** LB-only recreate of the live `qwen38_27b` project
(base + `topology.8gpu-tp2.yaml` + `machineview.override.yaml`), under
`/run/lock/mini-dynamo-node06-deployment.lock`, with an automatic baseline
rollback trap. The rendered diff against the baseline was one line — the
image — and the four TP2 engines were not touched.

| | |
|---|---|
| candidate | `ghcr.io/helixml/ds4-loadbalancer:rust-tokenheatmaps-89f7926` (local build, image ID `sha256:807bfa82…`) |
| rollback | `ghcr.io/helixml/ds4-loadbalancer:rust-machineview-1a48b70@sha256:2ceb9232…` |
| build / transfer | 58.3s / 4.1s (15.5MB image) |
| healthy after | 2s; 4/4 `ds4proxy_upstream_up`, `/health` 200, `/ui/` 200 |
| restarts | 0; ring restored 17,276 samples, `token_hours=0` as expected |

Two caveats. The candidate image exists only in node06's local image store —
it is a development build, not a GHCR publish, so the pin above is not
pullable until this merges and Drone publishes it; the rollback pin is. And
`ds4proxy_cached_prompt_tokens_total` is 0 for every endpoint on this stack,
because Qwen returns `prompt_tokens_details: null` (see the 2026-08-14 entry),
so the heatmaps' "cached" line is structurally zero here rather than measured.

The build also needed `--build-arg RUST_DEPS_IMAGE=…mini-dynamo:rust-deps-sha256-7da447…`.
The rename commit changed Cargo.toml's `repository` field, which moves the
content key to `rust-deps-sha256-9894f4b8`, and that image is not published
yet. Only the URL changed, so the previous key's dependency graph is
identical; the new key seeds itself on the next main build.

## 2026-08-14 — Qwen3.8-27B-FP8 replaces DeepSeek-V4-Flash on node06

Brought the whole serving stack over to `Qwen/Qwen3.8-27B-FP8` (vision-language)
at the user's explicit direction, after they authorised engine runs on an
otherwise-idle node06. No production traffic was being served. The AC repair
was **not** confirmed, so the 65C start gate and 78C abort ceiling were left
untouched and sustained load was kept to short cells; peak observed was 70C.

**No new engine image was needed.** Qwen3.8-27B declares
`architectures: ["Qwen3_5ForConditionalGeneration"]` (`model_type` `qwen3_5`),
and the pinned r34 image already registers that architecture among 362. This
was checked from registry/config metadata before anything was pulled or
stopped. Weights are ~31GB and `/prod` had 1.9T free, so the DeepSeek weights
stayed exactly where they were; nothing was moved or deleted.

The engines deliberately do **not** use `serve-ds4-flash.sh`. That launcher is
DeepSeek/DSpark-specific (`MODE=dspark`, `BACKEND=b12x-a16`, speculative
depth). Qwen runs plain `vllm serve` with an explicit argv in
`deploy/qwen38_27b/docker-compose.yaml`, so every setting is visible in one
place.

**Topology and cost.** Two TP4 engines mirroring the DeepSeek layout: A on
GPUs 0-3 (:8012), B on GPUs 4-7 (:8013), both behind the load balancer on
:8006. Each engine reports a **4,901,554-token GPU KV cache** at the model's
native 262144 window, using 87.8GB/GPU at `gpu-memory-utilization=0.90`. Engine
init took 310-334s, of which 152-169s was compilation.

**Block size is 784 tokens, not 256.** The engine logs
`Setting attention block size to 784 tokens to ensure that attention page size
is >= mamba page size` — the Gated DeltaNet state forces the attention page
up. This is the single most consequential difference for this load balancer:
AGENTS.md's rule that a request needs more than 256 prompt tokens to emit a KV
event becomes **more than 784 tokens** for Qwen, and prefix sharing is
correspondingly coarser.

**KV cache events do work on this hybrid model**, which closes the open
question in issue #167. A 6,321-token prompt sent directly to engine B moved
`ds4proxy_kv_event_blocks_total{action="stored"}` from 0 to 8, and
6321/784 = 8.06 matches exactly. Low counters during the concurrency sweep were
not a defect: those prompts were 60-100 tokens, far below one 784-token block,
so no full block ever formed. Prefix caching itself is plainly effective — a
repeated 12,025-token prefix went from 1.31s cold to 0.14s warm, a 9.4x
improvement.

Two caveats that stop this being a clean win. `usage.prompt_tokens_details` is
`null` on every response, so `cached_tokens` is unavailable and `cachebench.py`
reconciliation cannot work as written against this engine. The
`vllm:gpu_prefix_cache_queries_total` counters are absent as well; only
`external_prefix_cache_*` exist and they stay at zero. Cache accounting for
Qwen therefore has no engine-native source yet.

**A reasoning parser is mandatory.** Without `--reasoning-parser=qwen3` the
model's entire `<think>` block is emitted inside `content`, so every client
sees raw chain-of-thought with a stray `</think>` in the middle of the answer.
The parser registers lazily in this image under the name `qwen3`; with it,
`content` is clean and Helix receives `reasoning_content` separately.
`--tool-call-parser=qwen3_xml` and `--enable-auto-tool-choice` are set on the
same grounds but are not yet exercised by a test.

**Concurrency (warm, through the LB, 256 output tokens/request).** The first
sweep was discarded: its c8 cell read 41.9 tok/s with a 26.5s TTFT while c16
did 3.3s, and reruns gave 318-384 tok/s. That was first-traffic autotuning, not
load. Clean warm sweep, zero errors, upstream split exactly balanced at every
level:

| concurrency | output tok/s | wall | split |
|---|---|---|---|
| 1 | 75.5 | 3.39s | 1/0 |
| 4 | 262.1 | 3.91s | 2/2 |
| 8 | 384.8 | 5.32s | 4/4 |
| 16 | 1247.8 | 3.28s | 8/8 |
| 32 | 2180.0 | 3.74s | 8/8 |
| 64 | 3692.8 | 4.43s | 32/32 |

The c8 cell remains slower than c16 across repeats, which is not explained by
load and is not claimed to be. The TTFT column is omitted deliberately: with
thinking on by default, the measured "first token" is the first *post-thinking*
content token, so it tracks how long the model reasoned rather than queueing
delay. It is not comparable to the DeepSeek TTFT figures elsewhere in this
journal.

### Throughput tuning (same day)

Aggregate throughput went from **~5950 to ~7800 tok/s at c256, +32%**, from a
single change: `max_num_seqs` 64 -> 256. Two engines at 64 capped the stack at
128 concurrent sequences, so at c256 half the load queued instead of batching.

A `--max-num-batched-tokens` override was changed in the same restart and then
isolated afterwards: 8192 measured 7789 and 7812 tok/s, 16384 measured 7845.
That is noise, so the knob does not appear in the committed compose. The whole
gain is attributable to the sequence cap.

**The benchmark needed fixing before any of this was measurable.** With
thinking on, requests stop early after a variable amount of reasoning, so cell
wall-time tracked prompt luck rather than engine speed -- the same
configuration and concurrency read 3693 tok/s and 1496 tok/s on consecutive
sweeps. `bench/qwen_concurrency.py` now defaults to `ignore_eos` plus
`min_tokens` with thinking off, which makes every request emit exactly
`max_tokens`; token counts land on the nose (65,536 at c256) and repeats agree
to within 1%. `--thinking` restores the realistic-but-noisy behaviour.

**The first cell after an engine restart is not usable.** It ran 997 tok/s /
65.7s where the following identical cells ran 7789 and 7812. An earlier sweep
showed the same shape from the other direction: c256 read 5950 measured last
and 2830 measured first. This is presumably graph capture or kernel selection
for large-batch shapes. Operationally it means the first burst after a rolling
restart is roughly 8x slower, and any benchmark must discard its first cell.

**c512 is not a valid operating point.** It reaches ~9100 tok/s but the load
balancer returns 8-9 `503 Service Unavailable` out of 512, about 1.6%, with no
corresponding preemption or OOM in the engine logs. The shedding is on the
proxy side under load and is not understood yet; it should be diagnosed before
anyone treats 9100 as the headline number.

**Stopped here on thermals, not on ideas.** GPU temperatures reached 77C during
the c512 runs against a 78C abort ceiling, with AC repair still unconfirmed.
They recovered to 67-73C once load stopped and no throttle reason was ever
asserted. Two larger levers are consequently untested:

- **Data parallelism instead of tensor parallelism.** 27B FP8 is ~28GB and each
  GPU has 96GB, so the model fits on one card with room for KV. Eight
  independent TP1 engines behind this load balancer would remove every NCCL
  allreduce from the decode path, which for a model this size is usually worth
  more than anything tuned above. ramjet already fronts N upstreams.
- **MTP speculative decoding.** The checkpoint ships `mtp.safetensors` and the
  image registers `Qwen3_5MTP`. Expect this to help single-stream latency and
  possibly to hurt saturated throughput, so it should be measured at both ends.

### Shared-prefix workload and TP2x4: the configuration that actually fits

Every earlier sweep used unique prompts, which cannot see prefix cache
partitioning at all -- it measures the one thing this router is not for.
`bench/qwen_concurrency.py` gained `--apps` and `--prefix-kib` to model the real
shape: a few large system prompts, each shared by many short turns.

The two modes disagree substantially. The same TP4 pair reads 817 tok/s at c8
on unique prompts and 636 tok/s at c8 with four 24KiB shared prefixes, because
the shared-prefix requests carry ~6000 prompt tokens each even when cached.
Prefix caching is nonetheless doing heavy lifting: warm TTFT at c8 is 0.65s
against 68.8s cold, and the router attributed 104 of 208 decisions to prefix
overlap.

**Four TP2 engines beat two TP4 engines on identical hardware**, measured warm
on that shared-prefix workload:

| concurrency | TP4 x2 | TP2 x4 | delta | TTFT p50 |
|---|---|---|---|---|
| 8 | 636.3 | 659.1 | +3.6% | 0.65s -> 0.31s |
| 32 | 1804.6 | 2068.5 | +14.6% | 1.74s -> 1.03s |
| 64 | 2182.5 | 2725.6 | **+24.9%** | 2.50s -> 1.83s |

Two compounding causes, and the first is the interesting one: with four apps
and four engines each app can own a warm engine instead of sharing one, so the
router can reach a hit rate that two engines make impossible. TP2 also pays
less allreduce than TP4, which matters because this model realises only ~29% of
its bandwidth roofline at TP4.

Shrinking the shard cost nothing in context. Raising `TP2_MAX_MODEL_LEN` to
262144 restored the full 253,952-token advertised window and the KV pool
actually grew slightly, to 1,970,706 tokens per engine; throughput at c8 and
c32 was unchanged within noise (687.8 and 1949.2). The KV pool bounds
concurrency, not request length.

**The thermal guard fired, and the 84C ceiling was the right number.** The
c64 cell at full context drove GPU1 to exactly 85.0C in 92.7 seconds and the
guard terminated the workload with `thermal_abort`. 85C is this hardware's
throttle onset, so the run was stopped one degree into the ceiling and before
any throttled measurement could be recorded. Had the originally requested 95C
been set, GPU1 would have been throttling here and would have kept climbing
toward the 90C hardware shutdown on a live serving box. GPU1 remains ~5C hotter
than its neighbours, consistent with the older evidence.

The stack survived cleanly: all four engines healthy immediately afterwards,
4/4 upstreams admitted, vision still correct through the balancer and Caddy.

**Operationally this means c32 is the sustainable ceiling on this box**, not
c64. Sustained c64 with large shared prefixes is thermally bounded to about a
minute and a half, so it is a burst capability rather than a steady state.
Measure how long a configuration can hold a load, not only how fast it goes
while it does.

### Single-stream decode is half of DeepSeek-V4-Flash, and that is architectural

Comparing like for like against the DS4-Flash figures recorded earlier in this
journal (engine A direct, c1):

| | DS4-Flash | Qwen3.8-27B | Qwen3.8-27B + MTP |
|---|---|---|---|
| per-stream decode @ c1 | **245.1 tok/s** | 77 tok/s | 121 tok/s |

Even with MTP, single-user decode is roughly half the model it replaced. This
was not visible in the aggregate numbers and is the honest headline for
interactive use.

The cause is the model, not the deployment. DS4-Flash is a sparse MoE that
activates a small fraction of its parameters per token; Qwen3.8-27B is
**dense**, so all 27B participate in every token and decode is bound by weight
traffic in a way DS4 is not.

**Deeper speculation does not close the gap; it widens it.**
`num_speculative_tokens=4` was measured against 2:

| depth | acceptance | tokens/target step | c1 aggregate | c8 | c32 |
|---|---|---|---|---|---|
| 2 | 61.3% | 2.23 | **117.9** | **817.1** | **2888.9** |
| 4 | 37.8% | 2.51 | 91.2 | 769.1 | 2455.9 |

Doubling the draft depth buys only 2.23 -> 2.51 tokens per target step while
doubling the draft compute, because acceptance falls off fast with position
(77% at position 0, 46% at position 1). Depth 2 stays the setting. DS4's
DSpark depth of 5-7 does not transfer: it worked there because a sparse MoE
makes draft tokens far cheaper relative to the target step.

Also note Qwen is only behind at low concurrency. At c8 DS4 recorded 107.5
tok/s per-stream and 556.3 aggregate; Qwen+MTP records about 102 tok/s
per-stream and 817.1 aggregate. The regression is specifically single-user
latency, and it is traded for vision, a 262144 window, and better aggregate
throughput.

**Where the remaining headroom is.** 77 tok/s at TP4 is about 29% of this
model's weight-bandwidth roofline (27GB FP8 over four cards at roughly 1.8TB/s
implies ~3.75ms/token, or ~267 tok/s, against the ~13ms/token observed). The
missing ~9ms is not bandwidth, so it is kernel and tensor-parallel
communication overhead across 64 layers. That points at a TP-size sweep -- TP8
for maximum bandwidth per token, TP2 for fewer allreduces -- as the next
diagnostic. It is only a diagnostic: TP8 collapses the stack to a single
engine, which removes the redundancy and the load balancing that this
deployment exists to provide.

### Fail-open verified against the original saturation outage (#170)

The balancer fix from #172 was verified on node06 against the exact load that
produced the outage, on the TP4 pair with MTP, every run under the thermal
guard.

Before, the second c512 cell returned 503 to all 512 requests in 0.309s while
every engine was alive. After, across six c512 cells: 512/512, 505/512,
504/512, then 512/512, 512/512, 511/512. The total outage is gone.

Telemetry behaved as designed. `ds4proxy_route_fail_open` rose to 1 under
saturation and returned to 0 afterwards without sticking,
`ds4proxy_route_fail_open_dispatches_total` recorded 12 and 13 dispatches
across the two upstreams, and `ds4proxy_upstream_probe_suppressed_total`
counted a starved `connect` probe that correctly did not fence a replica that
was still serving. `ds4proxy_upstream_up` stayed 1/1 for both engines
throughout, so the gauge's meaning is intact for the dashboards.

What remains is 0-1.4% of requests failing with **502**, not 503, and it is a
different mechanism: the balancer now attempts the dispatch and the upstream
connection fails under 512 simultaneous connects, rather than the balancer
refusing to try. That is an engine accept-backlog limit and strictly better
behaviour. It deserves its own issue only if 512-way connection bursts turn out
to be a real workload rather than a benchmark artifact.

### MTP speculative decoding: large win below c128, a loss above it

Qwen3.8-27B-FP8 ships a trained MTP head (`mtp.safetensors`, 477MB) and the r34
image registers `Qwen3_5MTP`, so the checkpoint drafts for itself and no draft
model is needed. `--speculative-config={"method":"mtp",
"num_speculative_tokens":2}` passed the GPU-free `EngineArgs` preflight before
any restart, and the engine logs confirm activation ("Detected MTP model.
Sharing target model lm_head weights with the draft model"). KV cache drops
from 4,901,554 to 4,366,239 tokens because the draft head takes memory.

Matched methodology on both sides -- deterministic output length, first cell of
every sweep discarded, every run under the thermal guard at the new 84C ceiling
and 25-minute cap. All four guarded runs passed with no thermal abort, peaking
at 70C.

| concurrency | baseline | MTP | delta |
|---|---|---|---|
| 1 | 76.1 | 117.9 | **+55%** |
| 8 | 386.1 | 817.1 | **+112%** |
| 32 | 2201.4 | 2888.9 | +31% |
| 64 | 3810.1 | 4633.9 | +22% |
| 128 | 5571.1 | 5966.4 | +7% |
| 256 | 7890.9 | 6902.0 | **-12.5%** |

Draft acceptance is ~60% across two independent runs (61.3% and 59.5%), split
76.9% at position 0 and 45.8% at position 1, giving about 2.2 tokens per target
forward pass.

The crossover sits between c128 and c256 and the shape is the textbook one.
Speculative decoding buys fewer sequential steps with more compute per step.
Below the crossover the device is waiting on sequential decode, so 2.2 tokens
per pass converts almost directly into throughput. Above it the batch already
saturates the GPU, so the ~40% of draft tokens that get rejected are pure waste
-- which is exactly why acceptance being good is not sufficient to promote it.

**Recommended and left enabled.** Helix agent traffic runs far below c128,
where this is worth between +22% and +112%. The earlier headline of ~7800
tok/s at c256 is unchanged and remains the right number for a saturated box;
it is simply not the regime this deployment operates in. Drop the overlay for
workloads that genuinely sustain c256 or above.

Note that MTP and the TP1x8 data-parallel overlay were not combined. TP1x8's
+8% was measured at c256, which is precisely where MTP costs 12.5%, so the two
optimise opposite ends and stacking them is not obviously additive.

### Data-parallel TP1x8, and a raised thermal ceiling (same day)

The thermal policy was re-derived from the hardware rather than raised on
request. A 95C ceiling was asked for; these RTX PRO 6000 Blackwell devices
report T.Limit *margins*, not absolute thresholds, and reading them across all
eight cards gives a consistent **85C throttle onset and 90C hardware
shutdown**. 95C is therefore inoperable as an abort threshold: it sits above
the point where the driver cuts power, so it could never fire and would have
removed thermal protection entirely. The ceiling is now **84C** -- one degree
below throttle onset, so a run that reaches it has not yet been silently
slowed, and six below shutdown.

`node06_gpu_guard.py` gained a **25-minute continuous-inference cap**
(`--max-runtime-seconds`, exit code 79) checked in the same loop as the thermal
ceiling and terminating by the same bounded workload/owner grace. The clock
starts when the workload starts, not when the guard does, so waiting for a cool
start does not consume the budget.

The moratorium was lifted **per run, not globally**. A committed
`MORATORIUM_ACTIVE = False` would have been standing permission for every
future caller, and the module's own tests say so. Instead an authorized run
names a reviewed window in `RAMJET_NODE06_AUTHORIZATION`, and the window
carries its own bounds (84C, 1500s). An unnamed or unknown window still fails
closed.

**TP1x8 wins on throughput and loses on everything else.** Eight independent
single-GPU engines, no NCCL in the decode path:

| config | warm c256 | TTFT p50 | c512 |
|---|---|---|---|
| TP4 x2 | ~7800 tok/s | not captured | ~9100 tok/s, 1.6% shed |
| TP1 x8 | **8412 tok/s** | 0.265s | 12,948 tok/s, then total failure |

+8% at c256. The guarded run passed with no thermal abort, peaking at 78C on
GPU1 -- still the hottest card, consistent with the older evidence in
`node06_operational_moratorium.py`.

It is **not** promoted to production. Eight engines mean eight separate
818,471-token KV pools, so a shared system prompt is resident on one engine in
eight rather than one in two. Helix agent traffic is precisely the shared-prefix
workload that penalises, and the sweep behind the +8% uses unique prompts, so
it is structurally blind to that cost. The measured run also advertised only
57,344 tokens of context against the TP4 pair's 253,952; that part is an
artifact of the 65536 cap chosen for the run rather than of the topology, and
the committed overlay now defaults to 262144, unmeasured.

**The load balancer sheds all traffic when saturated (#170).** The second c512
cell returned 503 to all 512 requests in 0.309s while every engine was alive
and answering `/health` directly, and the balancer reported 8/8 up immediately
afterwards. Saturated engines starve the health probe, all upstreams are marked
down together, and there is no fail-open path. The 1.6% shed seen earlier on
TP4 is the same mechanism in milder form. This is a self-inflicted outage on a
stack that is merely busy, and it invalidates any measurement taken near
saturation.

**MTP speculative decoding is still untested.** It remains the one untried
lever with a plausible large win, and it is the natural next step now that the
guard permits a bounded window.

**Vision works end to end.** A 128x128 solid-red PNG sent as a base64
`image_url` part returns "Red" with 132 prompt tokens against 60 for the same
text alone, so roughly 72 tokens of image. Verified identically against the
engine directly, through the load balancer, and through Caddy. This is the
path that the `flatten_content_parts` fix protects: before it, the sanitizer
rewrote the forwarded body and the image was silently deleted.

**Helix integration.** Caddy gained a model-named compatibility alias to the
same balancer, validated and reloaded with the previous config backed up. Helix
provider `qwen38-node06` (`pe_01m012yhxyrax456npd50esf5k`) used that now-legacy
alias, and app
`app_01m01302yyvrqawv7vwk715atw` binds it in `org_01kx8crck2r9j31kts1gbew9an`.
A real `POST /api/v1/sessions/chat` returned "Tokyo" with `reasoning_content`
correctly separated. Note that `POST /v1/chat/completions` without an org
fails with `failed to check balance: org_id not specified`; the session path
is the one that works.

**Not done.** Local attested tokenization stays off (`RJ_TOKENIZER_MODE=off`,
`RJ_EXACT_ROUTE_MODE=off`): a Qwen compatibility manifest and a pinned chat
template digest do not exist yet, and the model ships its template as a
standalone `chat_template.jinja` rather than inside `tokenizer_config.json`,
which `load_chat_template` does not yet read. Tool calling is configured but
untested. The DeepSeek stack is stopped, not deleted, and its weights and
compose file are intact for rollback.

## 2026-08-14 — Infernal r12 registry admission (GPU-free)

Staged r12 admission artifacts entirely from registry metadata while the
cooling moratorium is active. No image layers were pulled and node06 was not
touched.

**r12 is r11 plus exactly one vLLM PR.** Verified from the images' own
`local-inference.*.integration.prs` labels rather than from the release notes:
the vLLM set gains `308@053e6351d0b3b3e35c969c9e3933db64d30a7164` and loses
nothing, while the b12x set is byte-identical (`145,146,148,149,150`) even
though its tree/commit was rebuilt. LMCache is unchanged in both cache
fingerprints. PR #308 records and zeroes recycled KV blocks for heterogeneous
attention-cache specifications, which is a correctness fix for long-context
token contamination, not a throughput change; upstream states performance was
not swept.

The rest of the delta is inert. Environment is 0 added, 0 removed, 22 changed,
and all 22 are the versioned cache-path fingerprint moving from
`vllm908522a320-b12x5d648d944a` to `vllmdc2934ef69-b12xd48c62bbbd` — no
functional setting differs. CUDA 13.3, Torch 2.13.0, NCCL 2.31.2, FlashInfer
0.6.18, InstantTensor 0.1.9, LMCache 0.5.2 and the base image are unchanged.
`CUTLASS_DSL_VERSION` is 4.6.2 on both sides, so the r4→r11 effective-
environment inconsistency recorded in AGENTS.md does not recur. Transfer cost
is 18 candidate-only blobs at 2.47GiB against 61 shared blobs at 11.27GiB, so
r11 must stay resident for Docker to reuse them.

**r12 does not qualify our topology.** Upstream qualifies TP2/DCP1 on two GPUs
and says so explicitly: r12 "does not qualify GLM-5.2, TP4, or alternate
DeepSeek checkpoints". Its reference compose defaults `TP_SIZE=2`, `GPUS=0,1`,
`BACKEND=b12x-a8`, `ALLREDUCE_MODE=auto`, `MAX_MODEL_LEN=131072`,
`MAX_NUM_BATCHED_TOKENS=8192`, `GRAPH=auto`, plus host networking and IPC.
node06 runs two TP4 pairs with `b12x-a16`, `nccl`, 393216 context, 4096 batched
tokens, graph 96, bridge networking and explicit device IDs. So the whole
serving stack sits outside r12's qualified envelope, and the trade is one
correctness PR against exercising an unqualified tensor-parallel width on the
production box. That is a decision to take before pulling, not after.

`bench/infernal_registry_candidate.py` had the candidate name hard-coded to
`infernal-r11-direct`; it now accepts a bounded `infernal-r<N>-direct` so each
release can ship its own manifest. Both manifests validate against the live
registry (r12 in 2.6s, r11 in 3.1s) and both compose validators pass; the r12
validator is wired into both Drone pipelines. 399 Python tests pass.

Not done, and each needs a supervised window: the pull, the
`--validate-engine-args` runtime probe that would first surface the TP4 gap, a
launcher-derived `serving-runtime.json`, and an `infernal-r12-b` gate profile.

## 2026-08-14 — rc6 gate reproduced, and the sustained-load thermal ceiling

Second supervised window, authorized with an explicit instruction to abort on
heat. Two questions: does the box still make the recorded rc6 number, and how
long can it hold that load.

**The rc6 gate reproduces.** Run as its actual harness —
`codebench.py <lb> deepseek-v4-flash 256 24 3`, 72 requests, synthetic probe
stopped so it did not contribute traffic:

| metric | recorded rc6 | this run | delta |
|---|---|---|---|
| aggregate (median) | 1,891.2 tok/s | **1,863.3 tok/s** | -1.5% |
| per-stream decode (median) | 125.0 tok/s | **123.9 tok/s** | -0.9% |
| TTFT median | 934 ms | 962 ms | +3% |
| TTFT p95 | 1,088 ms | 6,046 ms | see below |
| split | 35/37 | **36/36** | — |
| requests | 72/72 | 72/72, 0 failed | — |

That settles the earlier 1,377 tok/s reading: it was measurement shape, not
lost performance. `bench_serving.sh 24 256` runs a single 24-request wave, so
cold prefill and ramp dominate a 4.5s window. The real gate runs three waves
and reports the median, which discards the cold one — per-repetition rates were
733.8, 1863.5, 1880.9 tok/s. Warm steady state is ~1,863-1,881 tok/s, matching
rc6 within noise. No regression from the r132 LB.

The TTFT p95 of 6,046 ms is entirely the first wave against a cold scheduler:
every ~6s TTFT belongs to repetition 0, whose window was 8.37s versus 3.30s and
3.27s for repetitions 1 and 2. The engines had been restarted about ninety
minutes earlier and had served almost nothing.

**The sustained ceiling is about fifteen to twenty seconds.** Extending the
identical workload to 216 requests (`... 256 24 9`) drove GPU1 from 65 C to the
78 C abort in roughly seventeen seconds, and the guard terminated the workload.
Peak box draw 2,748 W. This is the finding that matters: the ramp cells peaked
at 72 C only because they were 3-15s bursts. Burst peak is not steady state,
and nothing in the earlier ramp justified extrapolating to sustained load.

GPU1 is the constraint rather than the box average. Per-GPU peaks were
73/78/71/73/75/74/74/73, and GPU1 also idles ~5 C above its neighbours, which
points at airflow on that specific card rather than ambient cooling. Worth
inspecting that slot before the next window.

The abort was clean: both engines stayed up with zero CUDA/NCCL/Xid/OOM markers
and an authenticated request returned 200 immediately afterwards. The 78 C
ceiling is an operational policy sitting ~13 C below the hardware limit — the
cards report 26 C and 22 C of margin at 59 C and 63 C respectively, both
resolving to an 85 C throttle point — so this abort was policy, not silicon.

Moratorium re-armed immediately after the window, locally and on node06.

## 2026-08-14 — r132 idle-drain rollout and supervised ramped load window

Deployed `f4ee0bc` (#162 idle drain) to node06 as
`rust-r132-idle-drain-f4ee0bc`. Local build 54s, transfer 7.7s, 14.6MB image;
LB-only swap took 1s with both engines untouched. Boot line confirmed
`idle_drain_mode=drain`, `idle_after=600s`, `min_warm=1`. Inference verified
green throughout.

**The drain policy works, and cannot currently fire in production.** At the
10-minute window the fleet never reached idle across a 14-minute watch:
`fleet_idle` stayed 0 while the request counter climbed 3 -> 10. The cause is
that `Proxy::serve` records idle-drain activity for *any* proxied request, and
Helix polls `/v1/models` (`endpoint="other"`) roughly every two minutes. Any
poll interval P therefore caps the achievable quiet period at P, so a window
longer than P can never elapse. Re-running at the 60s floor proved the state
machine itself is correct: two full cycles of warm -> draining (t=60s) ->
drained with `safe_to_stop` after the 15s grace (t=80s) -> immediate resume on
the next request (t=90s), with `ds4proxy_upstream_up` staying 1 for both
replicas the whole time — drained is genuinely separate from healthy, and the
warm floor never drained. Restored to 600s afterwards.

Two things must be settled before this saves any power. First, nothing stops a
container: the LB publishes `desired_running`/`safe_to_stop` by design and a
separately privileged converger does not exist yet, so both engines stay
resident and the ~800W idle draw is unchanged (measured peak box draw 2854W
under load against 809W idle). Second, the #159 synthetic probe runs a real
completion every 60s, which pins the fleet non-idle even harder than Helix
polling; the probe timer was stopped for this observation and restarted after.
Classifying non-inference endpoints as non-activity would fix both, but it is a
policy decision, not a bug.

**Supervised ramped load window.** The operator explicitly lifted the cooling
moratorium for one supervised, watchdog-aborted run, and it was re-armed
immediately afterwards. Admission was tight: eight GPUs idling at 57-62C at 0%
utilisation against a 65C cool-start gate and a 78C abort ceiling.

| cell | split A/B | failures | throughput | peak GPU | peak box |
|---|---|---|---|---|---|
| sameapp c4 | 2/2 | 0 | 219 tok/s | 70C | 2731W |
| sameapp c8 | 4/4 | 0 | 484 tok/s | 71C | 2624W |
| sameapp c16 | 8/8 | 0 | 672 tok/s | 72C | 2854W |
| aggregate c24/max512 | — | 0 (24/24) | 983.6 tok/s | 72C | 2712W |
| aggregate c24/max256 | — | 0 (24/24) | 1377.3 tok/s | 71C | 2680W |

Perfect 50/50 router split at every concurrency and zero failed requests. No
thermal abort and no throttling at any point: clocks held 2422-2430 MHz with
throttle reasons 0x0. The idle baseline drifted 59-63C -> 61-67C across the
ramp without fully recovering between steps, so the next window should still
start ramped.

The c24/max256 cell is the one comparable to the recorded 1,820-1,844 tok/s
box gate and came in at 1,377 tok/s. Do not read that as a regression on this
evidence: it is a single short cell on a box carrying live traffic, a 60s
synthetic probe, and a changed LB build, and no throttling was observed. It
needs a clean repeat before any capacity claim.

**Guard defect found and fixed.** The window could not start at first: node06's
driver intermittently exceeds the guard's 2s telemetry deadline — 1 call in 12
at 1Hz, with persistence mode already on and a typical call at 0.55s. All three
sampling loops failed the interval on the first miss, so any run over ~12s
aborted with `telemetry_unavailable`. Worse, the abort SIGKILLs the process
group, so the client's requests were already served 200 by the LB while its
output files never landed — presenting as `failures=4` when serving was fine.
The sample timeout is validation-capped at 2s and thermal thresholds are not
adjustable, so the fix is a bounded tolerance: three consecutive misses still
fail closed (~3s blind window at 1Hz), and misses are journalled as
`telemetry_retries`. The ramp engaged it on two of four steps, so without it no
interval would have completed.

## 2026-08-14 — serving-path tmpfs decoupling and engine-neutral model paths

Follow-up to the #156 outage: node06 served nothing for ~50 minutes after the
12:10 UTC reboot because the snapshot-companion overlay had bind-mounted seven
`/run` sources into the **serving** `ds4-loadbalancer`. `/run` is tmpfs, nothing
recreates it at boot, and runc failed the mount at container init (exit 127).
A create-time failure is not a process exit, so `restart: unless-stopped` never
retried and `RestartCount` stayed `0` — there was no crash loop to notice.

**#157 — serving-path isolation.** The LB's snapshot wiring moved out of
`docker-compose.snapshot-companion.yaml` into a separate
`docker-compose.snapshot-lb.yaml`. The companion overlay now adds only
companion and provisioner services and provably does not modify the LB, so
"the serving path gains a `/run` mount" is a discrete `-f` argument rather than
a side effect. `validate-snapshot-production-compose.py` gained two checks:
`validate_serving_path_isolation()` renders the base stack and the base stack
plus companion overlay and rejects any volatile bind mount or changed runtime
identity on `ds4-loadbalancer`; `validate_boot_authority()` rejects an LB
authority mount with no tmpfiles.d parent behind it. Six new tests; 397 Python
tests pass in 8.7s and the validator runs in 0.45s.

**#158 — boot authority.** `deploy/dspark_0731/systemd/` adds a tmpfiles.d
fragment (directory parents only, with the companion's own setgid/ownership
policy) and a `oneshot` unit running `setup_snapshot_production_host.py` plus
its read-only `--check`. The unit is ordered `Before=docker.service` but pulled
in by `WantedBy=`, not `RequiredBy=`. That is a deliberate deviation from the
issue text: `RequiredBy=` would make provisioner failure block Docker and
therefore block serving, contradicting the same issue's own acceptance bullet
that failure must leave only the companion down. Not installed on node06.

**#159 — liveness alerting (partial).** `ds4proxy_*` series are exported *by*
the LB, so when the LB is the thing that is down they disappear rather than
going to zero, and `ds4proxy_upstream_up == 0` structurally cannot fire.
`DS4ServingAbsent` (`absent()`, 3m) and `DS4EnginesResidentButNotServing`
(8 GPUs holding weights `and on() absent(...)`, 10m) were added to
`clusters/bunker/monitoring/` with promtool unit tests replaying the outage
shape; `./scripts/test-prometheus-rules.sh` is green. Two `absent()` subtleties
cost a cycle each: a series stays resolvable for the 5m lookback after its last
sample, and `count()` drops all labels while `absent()` keeps its selector's
equality matchers, so the `and` needs `on()`. Still outstanding: the Caddy
upstream-502 alert and the synthetic authenticated probe, both of which need a
new scrape target on node06 rather than a rules change.

**Engine-neutral model paths.** `/prod/models/sglang/DeepSeek-V4-Flash-0731` and
`/prod/sglang-cache` were named for an engine this stack does not run. Both were
renamed to `/prod/models/DeepSeek-V4-Flash-0731` and `/prod/engine-cache`, in
the canonical Compose, the bench metadata scripts, the three infernal candidate
overlays, and the infra mirror. `/prod/models/sglang/` keeps `DeepSeek-V4-Flash-FP8`
and `dsv4-sm120`, which the still-present `sglang_dsv4/launch.sh` genuinely uses;
that launcher's `CACHE_DIR` default was repointed so it would not dangle.

Executed on node06 under the deployment lock. Both renames are same-dataset
`rename(2)` (`prod/models` and `prod` are the two ZFS datasets), so the 152G
model tree and 152G cache moved in **0s** and the `down`/rename/`up` compose
window was **10s**. The engines then paid an ordinary cold weight reload:
both answered `/v1/models` at **~570s**. Verified after: both
`ds4proxy_upstream_up` = 1, a real completion through `:8006` (200, usage
reconciled), engine mounts resolving to the new paths, and zero
traceback/CUDA/NCCL/OOM/Xid markers in either engine's post-restart log. 14
`503`s on `endpoint="other"` were live traffic arriving during the warmup
window. This was a path rename only — no image, flag, or routing change.

Note for the next deploy: node06's live Compose has drifted **behind** this
repository's canonical file (node06 has `GPU_MEM_UTIL: "0.90"` and
`VLLM_USE_B12X_FP8_GEMM: "0"`; canonical has `GPU_MEMORY_UTILIZATION: "0.975"`
plus admission, DSpark-guard and session-affinity blocks node06 lacks). The
node06 edit was therefore made in place and restricted to the two path classes;
running `sync-compose.sh` or deploying the canonical file as-is would smuggle an
unqualified GPU-memory change into an unrelated rollout. Reconciling that drift
is its own qualified experiment.

## 2026-08-14 — exact-placement admission reservation reconciliation

Issue #146's local reconciliation was implemented without node06 access or new
serving measurements. Exact placement previously chose a warm replica while the
admission reservation stayed at the approximate block estimate computed before
the exact inventory was consulted, so a fully warm request still reserved
cold-prefill capacity. A shared `RequestLoadEstimator` now derives the
approximate and exact-overlap reservations under one quantum and cap.

The recompute is atomic across healthy candidates and fails closed to the
original reservations when any healthy candidate lacks a trusted overlap, so a
partially trusted inventory cannot produce a mixed accounting view. Replica
selection is unchanged: the gain/load gates still run against the pre-route
estimate. The recompute is confined to `placement` mode and applies whether or
not the exact winner moves the request; `shadow` mode remains strictly
observation-only and never alters admission accounting.

Journal v8 adds the reservation actually acquired to the finish record, which
under failover is the reserving candidate's value rather than the initially
selected candidate's estimate. Replay accepts v1-v8 and the serving-cost audit
prefers the admitted value with a v1-v7 candidate-estimate fallback.

Local gate: 425 Rust tests plus integrations, 391 Python tests, Clippy,
formatting, and the release build passed. No node06 experiment result was
produced and no live performance claim should be inferred from this entry; the
reservation change has not been observed against production traffic.

## 2026-08-14 — node06 cooling/AC operational moratorium

The operator prohibited all node06 request-generating tests after the cooling
failure, even if SSH and the GPUs become reachable. The moratorium also covers
vLLM engine start/restart, model load, JIT/warmup, and candidate rollout because
those phases can impose substantial GPU and chassis load before a benchmark
client starts. AC repair or healthy point-in-time telemetry alone does not lift
the restriction. A future live interval requires explicit authorization for a
specific supervised startup, workload, and rollback after the repair.

Permitted work while blocked is GPU-free and off-host: public/local image and
manifest inspection, development-host pulls/builds, exact runtime-receipt and
Compose dry-run validation, harness/unit/CI work, and offline analysis of
already-captured results. No node06 experiment result was produced and no live
performance claim should be inferred from this entry.

## 2026-08-14 — offline requested-output telemetry foundation

Issue #147's routing-neutral foundation was implemented without node06 access
or new serving measurements. The existing request-preparation parse now emits
only fixed requested/effective output-limit buckets, API-field source,
compatibility-strip action, and stream mode. Raw requested values are discarded.
Journal v7 remains replay-compatible with v1-v6, and malformed v7 combinations
collapse to a fixed invalid state rather than becoming labels.

Serving-cost audit schema v2 joins each bounded bucket to completion-token,
total/decode duration, TTFT, TPOT, client-disconnect, endpoint, stream, and
fixed initial-load-bucket summaries while explicitly counting missing
measurements. Successful-completion distributions stay separate from disconnect
and failure distributions. No routing score,
reservation, or admission behavior changed. The production-shaped observation
window and any decode-weighted proposal remain blocked by the cooling
moratorium; this entry is not RTX PRO 6000 performance evidence.

The release request-preparation example was rebuilt locally and run five times
with the new observation consumed by `black_box`. Median single-parse time was
604us for a 262,240-byte body and 6.90ms for a 2,097,240-byte body; the retained
two-parse oracle in the same executable was 1.11x and 1.03x slower respectively.
One of five 2MiB repetitions reversed that comparison, so these are a noisy
regression check rather than a new performance claim. A partial dependency
rebuild took 43.80s; the immediately repeated warm release-example build took
0.29s. After the final schema-alignment test edit, the complete Rust suite took
26.05s and the all-binary thin-LTO release relink took 44.24s; both passed.

## 2026-08-14 — offline SLO-goodput Pareto reporting contract

Issue #148's reporting layer was implemented without node06 access or new
serving measurements. It requires exact configuration/workload digests, GPU
count, observation window, complete repetition identity, explicit direct versus
serial domains, and per-request TTFT, TPOT, correctness, and token observations.
Missing fields fail schema validation; not-evaluated correctness or timing makes
the complete configuration ineligible rather than silently dropping a request.

The frontier uses qualified requests per GPU-hour at every supplied SLO.
Dominance is deliberately conservative: one configuration's minimum observed
repetition must meet or exceed the peer's maximum at every SLO and exceed one.
When conservative all-SLO dominance cannot be established, overlapping ranges
stay non-dominated and are labelled; medians are summaries, not significance
claims. Cohorts are bounded, hold offered request count fixed, compare GPU
allocations through the normalized objective, and require balanced direct
crossovers. Raw normalized cells and repetition metrics remain in the output,
and automatic promotion is always false. This is an offline decision artifact,
not new RTX PRO 6000 performance evidence.

Append-only record of controlled serving experiments. Configuration changes use
rolling engine restarts; the other TP4 engine stays available. Every comparison
must use the same workload, fresh cache-busting salts where applicable, and a
correctness/health check after the run.

## 2026-08-12 — calibrated baseline (no configuration change)

Effective runtime (from the live `vllm serve` process, not compose labels):

- 2 × TP4 on 8 × RTX PRO 6000 Blackwell, driver 595.84.
- image `gilded-gnosis-v20-...-20260810-r34`.
- B12X A8 MoE/linear and B12X sparse MLA; NCCL all-reduce with P2P disabled.
- DSpark depth 7, probabilistic draft sampling; FP8 KV, block size 256.
- 393,216 model context, 2.266M KV tokens/engine, max sequences 8,
  max batched tokens 8,192, CUDA graph capture 64.

Workload: the deterministic code prompt from the upstream RTX PRO 6000 recipe,
streamed usage accounting, three measured runs after warm-up.

| Target | Concurrency | Max output | Per-stream decode | Aggregate |
|---|---:|---:|---:|---:|
| engine A direct | 1 | 512 | 245.1 tok/s | 199.0 tok/s end-to-end |
| engine A direct | 8 | 256 | 107.5 tok/s | 556.3 tok/s |
| ramjet, both engines | 16 | 256 | 105.7 tok/s | **1,087–1,129 tok/s** |

The earlier ~947 tok/s box result used a different mixed/prose workload. The
new number is not a config win; it demonstrates why speculative-decoding results
must name the workload. Both engines remained healthy and had zero queued or
in-flight work after the run.

The comparable upstream recipe reports 345–358 tok/s single-stream and uses
DSpark depth 5. node06 uses depth 7, making K5 versus K7 the next controlled
engine experiment.

Fresh-salt prefix sweep through the LB (three samples/row):

| Prompt tokens | Warm TTFT | Cached | Cache-busted TTFT | Cache-busted prefill |
|---:|---:|---:|---:|---:|
| 362 | 456 ms | 256 | 475 ms | 763 tok/s |
| 891 | 459 ms | 768 | 467 ms | 1,907 tok/s |
| 2,203 | 450 ms | 2,048 | 471 ms | 4,679 tok/s |
| 8,482 | 494 ms | 8,192 | 1,395 ms | 6,079 tok/s |
| 33,575 | 614 ms | 32,768 | 4,858 ms | **6,911 tok/s** |

The long-prompt cache-busted rate is well below the matching recipe's ~11.2k
tok/s, strengthening the case for the NCCL versus B12X PCIe collective test.
The warm ratio is explicitly not hardware prefill throughput.

## 2026-08-12 — DSpark depth K5 versus K7

Method: rolling A/B on the same r34 image and NCCL configuration. Engine A ran
K5 and engine B retained K7. The prompts are shorter than the 256-token cache
block, so every measured request reports zero cached tokens. Five c1 runs and
three c8 batches followed a warm-up. K5 passed all 10 correctness gates.

| Workload | Concurrency | K5 aggregate | K7 aggregate | Delta |
|---|---:|---:|---:|---:|
| code, temperature 0 | 1 | 203.5 tok/s | 192.7 tok/s | **+5.6%** |
| code, temperature 0 | 8 | 613.6 tok/s | 576.0 tok/s | **+6.5%** |
| prose, temperature 0.6 | 1 | 141.5 tok/s | 138.5 tok/s | +2.2% |
| prose, temperature 0.6 | 8 | 445.8 tok/s | 397.4 tok/s | **+12.2%** |

K5 also reduced median/p95 TTFT at c8 in both workloads. Its CUDA graph maximum
is 48 rather than K7's 64 because r34 derives the graph size from
`max_num_seqs × (draft_tokens + 1)`; this is part of the depth configuration,
not a separately controlled compose knob. Decision: promote K5 to both engines.

After the rolling promotion, both engines were healthy and a fresh box-level
code run at c16/max256 completed 48/48 measured requests with zero failures:

| Configuration | Aggregate | Per-stream decode | Median TTFT | p95 TTFT |
|---|---:|---:|---:|---:|
| K7 baseline range | 1,087–1,129 tok/s | 105.7 tok/s | 1,087 ms | — |
| **K5 production** | **1,265.0 tok/s** | **119.0 tok/s** | **914 ms** | 1,632 ms |

That is a 12.0–16.4% aggregate improvement over the repeated K7 baseline.
Engine B also passed an authenticated direct streamed acceptance request after
its restart; engine A had already passed the full 10-gate API suite before the
promotion. The LB reported both upstreams healthy after the roll.

Startup emitted a useful follow-up: speculative decoding reduces the effective
scheduled-token ceiling to 8,160 under `MAX_NUM_BATCHED_TOKENS=8192`. Test a
small aligned increase and 16,384 in the mixed-prefill sweep; do not treat this
warning alone as evidence that a larger batch is faster.

## 2026-08-12 — NCCL versus B12X PCIe collective

Method: engine A used K5 + `ALLREDUCE_MODE=b12x`; engine B remained on the
promoted K5 + NCCL control. P2P stayed disabled and all other effective runtime
settings matched. Direct-endpoint runs avoided router placement effects. The
first A request raced the last seconds of API startup and was discarded; all
reported batches ran after authenticated readiness succeeded.

Decode results:

| Workload | B12X | NCCL | B12X delta |
|---|---:|---:|---:|
| code c1/max512 | 116.4 tok/s | 206.3 tok/s | **-43.6%** |
| code c8/max256 | 511.5 tok/s | 635.4 tok/s | **-19.5%** |
| prose c8/max256 | 456.5 tok/s | 463.8 tok/s | -1.6% |

Fresh-salt cache-busted prefill results (median of three):

| Prompt tokens | B12X | NCCL | B12X delta |
|---:|---:|---:|---:|
| ~362 | 575 tok/s | 829 tok/s | -30.6% |
| ~891 | 1,591 tok/s | 2,002 tok/s | -20.6% |
| ~2,203 | 3,922 tok/s | 4,854 tok/s | -19.2% |
| ~8,482 | 8,447 tok/s | 6,204 tok/s | **+36.1%** |
| ~33,575 | **11,835 tok/s** | 6,934 tok/s | **+70.7%** |

Decision: keep NCCL on both unified prefill+decode engines. B12X has a clear
long-prefill crossover between ~2k and ~8k tokens, but its decode regression is
too large for the mixed production path. Preserve it as a candidate for a
future prefill-only pool with KV transfer, or a router experiment that can
explicitly price the subsequent decode penalty. `B12X_PCIE_DMA=0` in this run.

## 2026-08-12 — scheduler quantum sweep

Added `bench/mixed_bench.py`. `prefill-first` starts one fresh 33.6k-token cold
prefill 50ms before decoder requests and measures queueing behind it.
`decode-first` waits until all decoders emit a token before admitting the
prefill, measuring interference with active generation. Input and output tokens
remain separate rather than being combined into a meaningless aggregate.

All runs used K5, NCCL, P2P disabled, max sequences 8, and the same r34 image.
Engine A swept the scheduler ceiling while engine B stayed on the 8,192
control. Effective scheduled tokens were 32 below the configured value for
2,048/4,096/8,192 because DSpark draft slots share the ceiling.

| Batched-token ceiling | KV tokens/engine | Full 393,216-token concurrency |
|---:|---:|---:|
| 2,048 | 5,930,470 | 15.08× |
| **4,096** | **3,880,329–3,880,487** | **9.87×** |
| 8,192 | 2,271,326 | 5.78× |
| 16,384 | 1,202,150 | 3.06× |

Three-run screening with one prefill + four decoders:

| Ceiling | Prefill-first prefill TTFT | Prefill-first decoder aggregate | Decode-first decoder aggregate |
|---:|---:|---:|---:|
| 2,048 | 7.67s | 180.0 tok/s | 243.0 tok/s |
| 4,096 | 4.95s | 238.8 tok/s | 297.5 tok/s |
| 8,192 | 4.97s | 238.3 tok/s | 308.5 tok/s |
| 16,384 | 5.01s | 235.0 tok/s | 297.0 tok/s |

The 2,048 quantum does not reproduce DwarfStar's decoder-protection result in
this vLLM scheduler: it slows both orderings. 16,384 provides no long-prefill
gain and halves KV capacity. 4,096 and 8,192 have the same median 33.6k prefill
time; 4,096 buys 71% more KV capacity and enough space for all eight configured
sequences at maximum context.

The 4,096/8,192 ten-run comparison found ordinary and active mixed throughput
within 1–2%. The cost is queueing variance: prefill-first p95 was 6.43s at
4,096 versus 4.91s at 8,192. Short code/prose c1/c4/c8 results were within
about ±3% except a cross-engine c1 sample; the same-engine historical c1 was
flat. Decision: promote 4,096 for the long-context agent workload and mitigate
the cold-prefill tail in the router.

After rolling both engines, box code c16/max256 completed 80/80 requests at a
1,224.9 tok/s median across five runs, 3.2% below the 8,192/K5 peak while
retaining most of K5's gain and increasing aggregate KV capacity from 4.54M to
7.76M tokens.

## 2026-08-12 — size-weighted prefill load

The unweighted router counts a 33.6k-token prefill and a 149-token decoder as
one in-flight request each. In a box-level prefill-first workload, it began
sending decoders back to the prefill engine after the other engine accepted one
request. Added configurable request-body load units: one per 32KB, capped at
eight. Literal request-count metrics remain unchanged; routing uses the weighted
value and exposes `ds4proxy_upstream_load_units`.

Ten-run A/B, both engines on K5/NCCL/4,096, one 33.6k prefill + eight decoders:

| Router | Decoder aggregate | Per-stream decode | Decoder TTFT median | Decoder TTFT p95 | Prefill TTFT median |
|---|---:|---:|---:|---:|---:|
| rc1, one request = one load | 485.5 tok/s | 145.2 tok/s | 1,523.8ms | 5,069.7ms | 4,925.0ms |
| **rc2, size weighted** | **598.5 tok/s** | 108.1 tok/s | **931.7ms** | **4,738.7ms** | **4,801.5ms** |

The weighted policy improved aggregate decode 23.3%, median decoder TTFT 38.9%,
and p95 6.5%; 80/80 decoder requests succeeded. Per-stream decode fell 25.6%
because more decoders intentionally share the non-prefill engine. At 108 tok/s
this is an acceptable exchange for avoiding multi-second first-token stalls.
Ordinary short-prompt c16 remains governed by one-unit request counts and
measured 1,224.9 tok/s across five runs after the change.

## 2026-08-12 — production acceptance after rc2 promotion

The local compose and `/home/luke/inference/dspark_0731/docker-compose.yaml`
on node06 had the same SHA-256 after deployment. Both TP4 engines were running
K5, NCCL with P2P disabled, and a 4,096 batched-token ceiling; the rc2 load
balancer reported both upstreams up with zero in-flight requests and zero load
units. An authenticated direct request to engine B and the final rc2 mixed
smoke both succeeded.

The required Helix control-plane smoke could not be completed: the only
credential documented in the infra checkout is retired and Helix returned
HTTP 401. This is an acceptance-credential gap, not evidence of an inference
failure. The plaintext copies were removed from the working tree; confirm the
old key is revoked, clean repository history if required, and provide the
current key through a secure environment before the next promotion.

## 2026-08-12 — 2K–259K context frontier

Added `bench/context_frontier.py` and ran it sequentially through the rc2 load
balancer. Each point used three cache-busted prompts, one warm-up of a distinct
prompt, then three cache-hit requests. Output was capped at 256 tokens and all
49 requests, including warm-up requests, succeeded. Effective cold prefill is
uncached prompt tokens divided by TTFT; it includes scheduler and first-token
overhead and is not a kernel-only rate. DSpark acceptance comes from deltas of
the two engines' vLLM speculative counters.

| Actual prompt | Cold TTFT | Effective cold prefill | Warm cached | Warm TTFT | Cold / warm decode | Cold / warm draft acceptance |
|---:|---:|---:|---:|---:|---:|---:|
| 2,202 | 0.47s | 4,641 tok/s | 2,048 | 0.45s | 305 / 283 tok/s | 54.1 / 52.6% |
| 8,481 | 1.58s | 5,376 tok/s | 8,192 | 0.46s | 297 / 293 tok/s | 52.0 / 55.0% |
| 33,574 | 4.82s | **6,966 tok/s** | 32,768 | 0.60s | 290 / 352 tok/s | 52.1 / 64.6% |
| 67,016 | 10.06s | 6,659 tok/s | 66,816 | 0.74s | 299 / 284 tok/s | 57.9 / 52.3% |
| 133,923 | 20.28s | 6,604 tok/s | 131,072 | 1.16s | 299 / 360 tok/s | 52.8 / 54.8% |
| 200,832 | 32.14s | 6,250 tok/s | 200,704 | 1.55s | 368 / 294 tok/s | 53.0 / 52.7% |
| 259,390 | 42.66s | 6,080 tok/s | 258,048 | 1.89s | 299 / 299 tok/s | 52.8 / 53.1% |

The engine remains useful at the 262,144-token advertised boundary: cold
prefill declines gradually after 33K rather than falling off a cliff, warm TTFT
stays below two seconds at the median, and draft acceptance stays near 52–58%
apart from one 64.6% sample. The 200K warm p95 was 2.58s, so long-context tail
latency still needs a larger repeated run before an SLA claim.

This run exposed a router limit before an engine limit. Request bodies grow
from 12.8KB at 2K tokens to 1.56MB at 259K, but the 256KB fingerprint window
saturates at 128 blocks starting at 67K. Warm routing still worked because the
leading prefix matched, but sessions that share the first ~43K tokens and
diverge later are indistinguishable. Do not simply raise the window: an
uncapped 700+ block overlap would permanently overwhelm the current load term.
The next router experiment must extend fingerprint fidelity while separately
normalizing the overlap contribution.

Effective runtime captured for the run: image ID
`sha256:820181fbbc975cd5291c411cda9771d58fecee1636d916f508f47230df20592b`,
model revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`, K5, NCCL with P2P
disabled, 4,096 batched tokens, 0.975 GPU memory utilization, CUDA graph size
48, FP8 KV, 3.88M KV tokens per engine, driver 595.84. The host has 125GiB RAM
and two NUMA nodes; neither container is CPU- or memory-pinned. Both upstreams
were healthy and idle after the run, with no CUDA, OOM, traceback, or fatal
errors since the benchmark began. `bench/capture_node06.sh` makes this capture
repeatable for subsequent experiments.

## 2026-08-12 — NUMA-local CPU placement

`nvidia-smi topo -m` maps GPUs 0–3 to NUMA node 0 CPUs `0-11,24-35` and GPUs
4–7 to node 1 CPUs `12-23,36-47`; both containers previously ran on all 48
logical CPUs. Engine A was drained from the LB while direct A/B phases
alternated between all CPUs/memory nodes and its local CPU/memory node. No
engine restart occurred during measurement.

Two c8/max256 code phases per state, three measured batches per phase:

| Placement | Aggregate | Per-stream decode | Median TTFT | p95 TTFT |
|---|---:|---:|---:|---:|
| all CPUs, median of phases | 599.0 tok/s | 117.8 tok/s | 1,104ms | 1,160ms |
| **NUMA-local, median of phases** | **622.5 tok/s** | 116.5 tok/s | **941ms** | **1,124ms** |

NUMA locality improved aggregate completion throughput 3.9% by reducing batch
startup/TTFT; steady per-stream decode was flat within noise. A repeated 33.6K
context test corroborated the latency effect:

| Placement | Effective cold prefill | Cold TTFT | Warm TTFT | Warm p95 |
|---|---:|---:|---:|---:|
| all CPUs | 6,910 tok/s | 4.86s | 573ms | 582ms |
| **NUMA-local** | **7,040 tok/s** | **4.77s** | **481ms** | **485ms** |

Decision: promote CPU affinity to both engines in compose. Because workers can
only first-touch memory from their local CPUs after a fresh start, this also
provides local host-memory placement without a non-portable compose
`cpuset_mems` key. Each engine was recreated separately and passed an
authenticated chat request before the other engine rolled; one TP4 remained
available throughout. Pinned warm startup took 475 seconds per engine, slower
than the previous approximately five-minute observation.

The post-promotion box c16/max256 run completed 80/80 requests. Aggregate
throughput was essentially unchanged at 1,220.5 tok/s versus 1,224.9 before
pinning, while median TTFT improved 5.3% (925ms to 876ms), p95 improved 21.6%
(1,302ms to 1,021ms), and per-stream decode rose from 116.1 to 120.0 tok/s.
Both upstreams were healthy and idle after the run.

## 2026-08-12 — rc3 long-prefix fidelity and bounded affinity

The context frontier proved that rc2's 256KB fingerprint window flattened all
67K–259K prompts to 128 blocks. rc3 expands canonical fingerprint coverage to
2MiB while capping the score contribution at 32 blocks:

```
affinity = min(raw overlap blocks, 32)
score    = affinity - 4 * in-flight load units
```

Raw overlap still breaks ties between equally loaded engines, so two prompts
that share a trunk beyond 256KB but diverge later remain distinguishable. A
deterministic replay of two such 400KB trunks improved exact placement from
4/8 with the rc2 window to 8/8. The cap ensures a maximum eight-unit cold
prefill can neutralize even the deepest affinity instead of a 700-block match
becoming immovable.

Canonicalization now includes prompt-affecting OpenAI/Anthropic system, tools,
functions, names, reasoning history, tool calls, tool IDs, thinking, and
response-format fields while ignoring generation-only JSON ordering and
temperature. Equivalent Anthropic top-level and OpenAI system prompts produce
the same fingerprints. Load units use the request bytes remaining after the
chosen engine's cached overlap: live 259K requests now report 760/760 raw
blocks, bounded affinity 32, and one load unit when warm, versus 0/760 and
eight units when cold.

Local 1.4MB fingerprint profiling showed the expanded window costs about
11.5–12.6ms versus 10.5–10.7ms for 256KB, with the same 47 allocations. This
is negligible beside 1.3s warm and 42s cold long-context TTFT, but should move
to token/block IDs if the engine exposes them.

Paired rc2/rc3 live gates on the NUMA-pinned engines:

| Workload | rc2 | rc3 | Result |
|---|---:|---:|---:|
| code c16/max256, five-run median | 1,220.5 tok/s | 1,221.4 tok/s | flat; 80/80 |
| 33.6K cold + 8 decoders/max256 | 358.8 tok/s | 362.2 tok/s | +0.9%; 80/80 |
| mixed decoder median TTFT | 923ms | 880ms | -4.6% |
| 67K cold effective prefill | 6,816 tok/s | 6,989 tok/s | +2.5% |
| 259K cold effective prefill | 5,848 tok/s | 6,110 tok/s | +4.5% |
| 259K warm TTFT | 1,627ms | 1,282ms | -21.2% |
| fresh 3-app locality token hit | 74.5% | 75.5% | one cold request/app in both |

The same-app shell benchmark's per-upstream split is derived from global
Prometheus deltas and was contaminated by concurrent production requests (one
nominal 12-request run counted 13 upstream requests). Its ten-run throughput
medians, 527.5 tok/s for rc2 and 501.5 for rc3, are therefore retained as an
adverse signal but not treated as a clean regression result. Add per-request
route correlation before using that benchmark as a promotion gate.

Decision: promote rc3 with the 32-block cap. Both upstreams stayed healthy;
the change is LB-only and did not restart engines or discard their KV caches.

## 2026-08-12 — rc4 exact route correlation

rc4 preserves rc3 routing and adds the opaque response header
`X-Ramjet-Upstream: 0|1`. The chat log records the same ordinal. This
allows a benchmark to attribute only its own responses without exposing Docker
service names or subtracting global counters. `concurrent_sameapp.sh` now uses
per-run temporary storage, checks curl/JSON failures, and requires every
response to contain a route ordinal.

Ten correlated 12-way shared-app runs completed 120/120 requests with zero
failures. Every exact split was 5/7, 6/6, or 7/5; median aggregate completion
rate was 480.5 tok/s under concurrent production load. This invalidates the
previous apparent 3/9 split and nominal 13-request sample: both came from
global Prometheus traffic, not the benchmark. Throughput remains load- and
acceptance-sensitive, but routing balance now has authoritative per-request
evidence. Decision: promote rc4 as an LB-only observability release.

The final post-promotion box c16/max256 code gate completed 80/80 requests at
1,259.7 tok/s, per-stream decode 119.2 tok/s, median TTFT 906ms, and p95 TTFT
1,254ms. This is 3.1% above the earlier repeated NUMA-pinned 1,220.5 tok/s
sample and within 0.4% of the 1,265.0 K5 peak, consistent with run-to-run load
rather than an rc4 throughput cost.

## 2026-08-12 — MAX_NUM_SEQS 8 versus 16

Production was isolated on one TP4 engine while the other was measured
directly, restarted at the candidate setting, and re-measured. Both used K5,
NCCL/P2P-disabled, a 4,096 batched-token ceiling, NUMA-local CPUs, and the same
r34 image. Five measured batches followed each warm-up.

| One TP4 | max seqs 8 | max seqs 16 | Delta |
|---|---:|---:|---:|
| code c8 aggregate | 633.4 tok/s | 615.5 tok/s | -2.8% |
| code c8 p95 TTFT | 1.34s | 1.61s | +19.5% |
| code c12 aggregate | 499.7 tok/s | **822.1 tok/s** | **+64.5%** |
| code c12 p95 TTFT | 4.54s | **1.56s** | **-65.6%** |
| code c16 aggregate | 477.8 tok/s | **942.4 tok/s** | **+97.2%** |
| code c16 p95 TTFT | 6.14s | **1.42s** | **-76.8%** |
| 33.6K prefill + 12 decoders | 289.3 tok/s | **397.4 tok/s** | **+37.4%** |
| mixed decoder p95 TTFT | 9.06s | **5.84s** | **-35.6%** |

The eight-sequence scheduler queues requests abruptly beyond c8; doubling the
active sequence slots removes that cliff. Candidate costs are modest: c8 had a
2.8% throughput sample and 19.5% p95 regression, warm startup increased from
475s to 535–540s, max CUDA graph capture rose from 48 to 96, and KV capacity
fell only 1.0%, from 3,880,487 to 3,842,835 tokens per engine (9.87x to 9.77x
full-context concurrency).

Decision: promote max sequences 16. Engine A passed authenticated direct and
then proxied acceptance before production moved to it; engine B was recreated
afterward and also passed direct acceptance. One engine stayed available
throughout. Post-promotion box results, 80/120/160 successful requests:

| Box concurrency | Aggregate | Per-stream decode | Median TTFT | p95 TTFT |
|---:|---:|---:|---:|---:|
| 16 | 1,214.5 tok/s | 116.9 tok/s | 887ms | 1,391ms |
| 24 | **1,625.1 tok/s** | 103.4 tok/s | 991ms | 1,198ms |
| 32 | **1,835.5 tok/s** | 85.3 tok/s | 1,085ms | 1,778ms |

The new throughput ceiling is 1.94x the earlier 946.6 tok/s mixed-workload
historical figure, though workload differences still prevent a direct config
speedup claim. At c32 the extra aggregate throughput trades per-stream rate;
c24 is the better latency/throughput operating point for routine benchmarking.

## 2026-08-12 — B12X MoE A8 versus A16

With max sequences 16 promoted, production stayed on engine B while engine A
was measured on `b12x-a8`, rolled to `b12x-a16`, and re-measured directly.
Both variants retained NCCL, K5, the 4,096 scheduler quantum, and the explicit
`VLLM_USE_B12X_FP8_GEMM=0` drafter-safety override; the changed variable was
the B12X MoE A8/A16 kernel selection. Five measured batches followed warm-up.

| Workload | A8 | A16 | A16 delta |
|---|---:|---:|---:|
| code c1/max512 | 207.0 tok/s | **240.4 tok/s** | **+16.1%** |
| code c4/max256 | 410.5 tok/s | **467.3 tok/s** | **+13.8%** |
| code c8/max256 | 631.4 tok/s | **688.2 tok/s** | **+9.0%** |
| code c16/max256 | 938.1 tok/s | **984.1 tok/s** | **+4.9%** |
| prose c1/max512 | 149.5 tok/s | **163.7 tok/s** | **+9.5%** |
| prose c8/max256 | 485.4 tok/s | **517.4 tok/s** | **+6.6%** |

A16 median TTFT was slightly better at every point, but some c4/c8 p95 samples
were noisier. Its one repeatable downside was the one-prefill + 12-decoder
single-engine workload: aggregate decode fell 397.4 to 384.7 tok/s (-3.2%),
median decoder TTFT rose 4.94s to 5.23s (+5.9%), and prefill TTFT rose 4.99s to
5.28s (+5.8%). KV capacity was unchanged within noise at 3.843M tokens.

Decision: promote A16 for the decode-heavy Helix agent workload and retain A8
as a one-variable rollback for a future prefill-heavy mix. Candidate A passed
direct and proxied authenticated requests before engine B rolled; B then
passed direct acceptance. One TP4 remained available throughout.

Post-promotion box A16 versus the fresh A8/max-seqs-16 box run:

| Concurrency | A8 | A16 | A16 delta |
|---:|---:|---:|---:|
| 16 | 1,214.5 tok/s | **1,384.4 tok/s** | **+14.0%** |
| 24 | 1,625.1 tok/s | **1,726.1 tok/s** | **+6.2%** |
| 32 | 1,835.5 tok/s | **1,909.7 tok/s** | **+4.0%** |

All 360 box code requests succeeded. At c32, median/p95 TTFT was 1.04/1.27s
and per-stream decode 87.7 tok/s. A c16 p95 of 5.62s was a production-contention
outlier; c24/c32 p95 remained 1.07/1.27s. A box mixed run with 12 decoders
completed 60/60 at 480.3 aggregate tok/s and 911ms median decoder TTFT, but is
not a direct backend comparison because no matched box A8 mixed sample exists.

A later c24 validation initially hit another live-traffic tail (1,523 tok/s,
5.79s p95). The benchmark was extended to record rc4's response ordinal and
rerun: 120/120 requests split exactly 60/60, producing 1,685.3 tok/s and 1.38s
p95. This confirms the clean 1,625–1,726 tok/s c24 operating range and makes
route imbalance an evidence-backed non-cause of the transient tail.

### A8-DGLin completion

`b12x-a8-dglin` keeps B12X sparse attention and A8 MoE but removes
`--linear-backend b12x`, using the upstream linear path. It started in 595s,
passed authenticated acceptance, and retained 3.844M KV tokens.

| Workload | A8 | A8-DGLin | A16 |
|---|---:|---:|---:|
| code c1 | 207.0 | 213.2 | **240.4** |
| code c4 | 410.5 | 419.0 | **467.3** |
| code c8 | 631.4 | 659.3 | **688.2** |
| code c16 | 938.1 | 951.8 | **984.1** |
| mixed aggregate | 397.4 | **400.4** | 384.7 |
| mixed median decoder TTFT | 4.94s | **4.88s** | 5.23s |

DGLin is 1–4% faster than A8 and essentially matches its mixed behavior, but
it is 3–11% slower than A16 on decode. Decision: reject it as the unified
default; retain it as the best measured prefill/mixed profile if separate
engine pools become useful. Engine A was restored to A16 and passed direct
authenticated acceptance while production stayed on A16 engine B.

## 2026-08-12 — rc5 privacy-bounded decision journal and replay

rc5 added paired route `start`/`finish` JSONL records and a static offline
policy replay tool. Start records contain a process-local sequence, endpoint,
request size, route parameters, rotation, and per-candidate opaque ordinal,
rank, overlap, bounded affinity, current/request load, and health. Finish
records contain the same sequence, actual upstream ordinal, result/status,
duration, TTFT, response size, and aggregate token counts. Prompt text,
request IDs, fingerprints, generated text, and upstream hostnames are omitted.
The feature is opt-in in the binary and enabled in node06's compose.

Local acceptance passed Python replay tests, `go test ./...`, `go vet ./...`,
formatting, build, and race tests for router/proxy. The LB-only rc4→rc5 swap
left both engines and their KV caches running. Both probes remained healthy;
startup confirmed prefix affinity, alpha 4, cap 32, 2MiB fingerprinting,
32KiB load units capped at eight, and journaling enabled.

Live validation used a fresh 12-way same-app batch and a sequential one-app ×
three-session × two-turn locality sample. The former completed 12/12 with an
exact 5/7 split. The latter cached 92,160 of 111,723 prompt tokens (82.5%); its
five warm requests each reused 18,432 tokens. The initial trace paired 18/18
starts and finishes, used unique sequences, and a schema scan found zero
forbidden prompt/fingerprint/hostname fields.

After a c24 code gate, the complete trace paired **114/114** records. Replaying
the deployed `(alpha=4, cap=32)` policy reproduced **100%** of choices. Every
positive alpha from 1 through 16 and cap from 8 through 64 also agreed on this
sample, while alpha 0 agreed only 77.2%; the workloads exercised cold load
balancing and idle warm affinity but not their conflict boundary. Therefore no
alpha/cap change is justified yet. A controlled prewarm-plus-load conflict
trace is the next router experiment.

The post-deploy c24/max256 code gate completed **72/72** requests with a 35/37
split, **1,654.2 tok/s** aggregate, **105.9 tok/s** median per-stream decode,
949ms median TTFT, and 1,375ms p95. This sits inside the prior clean
1,625–1,726 tok/s A16 operating range, so no rc5 throughput regression was
observed. Helix control-plane E2E remains an explicit open gate because the
documented credential was retired and no replacement secret was available;
direct authenticated LB traffic and both engine health probes passed.

### Controlled affinity-versus-load A/B

`bench/route_conflict.py` warmed a fresh 59-block (~21.5K-token) shared trunk,
started four returning long decodes on that engine, and admitted a short
returning probe. In the alpha-4 trace every probe snapshot saw 58 overlapping
blocks and four load units on the warm engine versus no overlap/load on the
other engine. Replay predicted alpha 4/cap 32 would retain all probes while
alpha 16/cap 32 would migrate all three.

The LB-only live A/B confirmed that prediction. Both variants ran on the same
unchanged engines and rc5 image; only `RJ_ROUTE_ALPHA` changed. Each sample
used three fresh trunks with four blockers and 1,024-token blocker budgets.

| Policy | Probe routes | Probe cached tokens | Median probe TTFT |
|---|---|---:|---:|
| alpha 4, cap 32 | warm engine 3/3 | **21,504 each** | **523ms** |
| alpha 16, cap 32 | cold engine 3/3 | 0 each | 3,198ms |

Aggressive migration made the returning probe **6.1× slower**. Decision: keep
alpha 4/cap 32. Restore was an LB-only recreation; startup confirmed alpha 4,
both upstream probes were healthy, and an authenticated `/v1/models` request
passed through rc5 with the opaque route header. This small controlled result
does not close the whole alpha frontier; vary blocker counts, prompt sizes,
and response lengths before considering adaptive policy.

## 2026-08-12 — native CPU KV offload 0 versus 1 GiB

The r34 launcher supports vLLM's experimental `OffloadingConnector`; its
`KV_OFFLOADING_SIZE` is total host capacity across all TP ranks. node06 had
only ~8.4GiB globally available host memory before the trial. Production was
single-homed on engine A, then engine B was measured directly, rolled with
exactly 1GiB offload, and re-measured. K5, A16, NCCL, max sequences 16, the
4,096-token scheduler quantum, and all other engine settings were unchanged.

The candidate initialized a shared 1.07GB mmap-backed CPU region and retained
3,843,150 GPU KV tokens (9.77 full-context concurrency), so offload augments
rather than shrinks the GPU tier. It reached readiness normally. Host available
memory settled near 7.4GiB, but physical free memory on its NUMA node fell to
about 0.4GiB.

| Direct engine B workload | Offload 0 | Offload 1GiB | Delta |
|---|---:|---:|---:|
| code c8 aggregate | **693.9 tok/s** | 571.2 tok/s | **-17.7%** |
| code c8 median TTFT | **849ms** | 1,194ms | **+40.6%** |
| code c8 p95 TTFT | **857ms** | 1,592ms | **+85.8%** |
| code c8 per-stream decode | 127.6 tok/s | 128.8 tok/s | +0.9% |
| 209K cold TTFT | **34.60s** | 36.23s | **+4.7%** |
| 209K effective cold prefill | **6,046 tok/s** | 5,775 tok/s | **-4.5%** |
| 209K warm TTFT | **2.03s** | 2.73s | **+34.5%** |
| warm cached tokens | 208,896 | 208,896 | unchanged |

Because even cache-resident and short decode workloads regressed before any
eviction/restore benefit was needed, and local RAM margin was poor, the costly
3.84M-token eviction-fill phase was not justified. Decision: reject native CPU
KV offload on this 128GiB box and roll engine B back to an empty
`KV_OFFLOADING_SIZE`. Keep the compose knob disabled for future higher-RAM
hardware qualification.

## 2026-08-12 — NCCL PCIe peer access disabled versus enabled

`nvidia-smi topo -p2p r/w` reports peer read/write support for every GPU pair
on node06, even though each TP4 group traverses PCIe host bridges (`NODE`) and
there is no NVLink. Production remained on engine A while engine B was rolled
between the recipe default `NCCL_P2P_DISABLE=1` and candidate `=0`. Both used
A16, K5, NCCL, max sequences 16, the 4,096 scheduler ceiling, no CPU offload,
the same pinned NUMA-1 CPUs, and fresh salts for long-context/mixed prompts.
The enabled candidate passed startup and authenticated direct acceptance; GPU
KV capacity changed only 0.1% (3,838,897 versus ~3,843,150 tokens).

| Direct engine B workload | P2P disabled | P2P enabled | Enabled delta |
|---|---:|---:|---:|
| code c1 aggregate | 233.4 tok/s | **240.8 tok/s** | **+3.2%** |
| code c8 aggregate | 658.3 tok/s | **677.7 tok/s** | **+2.9%** |
| code c16 aggregate | 986.2 tok/s | **1,147.4 tok/s** | **+16.3%** |
| mixed decoder aggregate | 388.4 tok/s | **539.9 tok/s** | **+39.0%** |
| mixed median decoder TTFT | 5.20s | **3.36s** | **-35.4%** |
| mixed 33.6K-prefill TTFT | 5.25s | **3.42s** | **-34.9%** |
| 209K effective cold prefill | 5,892 tok/s | **8,004 tok/s** | **+35.8%** |
| 209K cold TTFT | 35.51s | **26.14s** | **-26.4%** |
| 209K warm TTFT | 1.69s | **1.45s** | **-14.0%** |
| 209K warm cached tokens | 208,896 | 208,896 | unchanged |

Each c1 sample has five requests; c8/c16 and mixed have 24/48/36 measured
requests respectively; the 209K sample has three cold and three warm requests
per variant. Decision: promote P2P enabled through a rolling B-then-A update,
keeping `NCCL_P2P_DISABLE=1` as the one-variable rollback.

Promotion rolled B first while the LB served exclusively from A, passed direct
authenticated generation, moved production exclusively to B, then rolled and
accepted A before restoring the two-upstream LB. Both engines report P2P
enabled and both health probes are up. The post-promotion box c24/max256 gate
completed **72/72** measured requests at **1,879.4 tok/s**, **126.0 tok/s**
median per-stream decode, 937ms median TTFT, and 1,108ms p95, split 37/35.
Including its warm-up batch, rc5 journal replay reproduced 96/96 choices under
the deployed alpha/cap. This is 8.9% above the prior A16 c24 peak of 1,726.1
tok/s and 13.6% above the immediate pre-P2P rc5 gate of 1,654.2 tok/s.

## 2026-08-12 — scheduler ceiling 4,096 versus 4,160

With K5 and max sequences 16, vLLM reserves 64 speculative draft slots from
the configured 4,096-token batch ceiling and reports an effective scheduled
quantum of 4,032. Production stayed exclusively on P2P-enabled engine A while
engine B was measured directly at 4,096, rolled to 4,160, and re-measured with
the same A16/K5/NCCL/P2P profile. At 4,160 the reported effective quantum is
4,096. The setting generated a distinct compile-cache key, proving it was not
ignored.

| Direct engine B workload | ceiling 4,096 | ceiling 4,160 | 4,160 delta |
|---|---:|---:|---:|
| effective scheduled tokens | 4,032 | 4,096 | +64 |
| GPU KV capacity | **3,838,897** | 3,796,724 | **-1.1%** |
| code c8 aggregate | 757.6 tok/s | 760.7 tok/s | +0.4% |
| code c16 aggregate | 1,086.3 tok/s | **1,128.9 tok/s** | +3.9% |
| mixed decoder aggregate | 510.1 tok/s | **541.5 tok/s** | +6.2% |
| mixed median decoder TTFT | 3.66s | **3.26s** | -11.0% |
| mixed p95 decoder TTFT | **4.91s** | 5.52s | +12.5% |
| 209K effective cold prefill | 8,004 tok/s | 8,131 tok/s | +1.6% |
| 209K warm TTFT | **1.45s** | 1.60s | +10.3% |
| 209K warm cached tokens | 208,896 | 208,896 | unchanged |

The 4,160 candidate improves median throughput/latency at high concurrency but
regresses the mixed tail and long returning-session TTFT while reducing cache
capacity. Decision: retain 4,096 (effective 4,032) for the warm-context agent
fleet and roll engine B back. Revisit only if the workload becomes materially
more cold-prefill/high-concurrency oriented.

## 2026-08-12 — affinity/load boundary sweep and rc6 tie-break

`bench/route_conflict.py` was extended with configurable context and probe
sizes, then run sequentially at 4K, 20K, and 80K target contexts with 1/2/4/8
active 512-token blockers. Each point used a fresh trunk. The deployed alpha 4
and cap 32 retained warm 4K probes through two blockers, migrated at four, and
had replicated cache available at eight. It retained every 20K probe through
eight blockers. At 80K it retained 1/2/4-blocker probes with 87,296 cached
tokens and 0.71–0.92s TTFT, but the eight-blocker probe migrated cold, cached
zero, and took **8.34s**.

The 80K/eight-blocker journal snapshot showed 236 raw overlap blocks and eight
load units on the warm engine versus zero/zero on the cold engine. Both scored
exactly zero after the 32-block cap, so rc5's rotating load-neutral tie-break
selected cold. Static replay with an overlap tie-break changes exactly that
one of the four 80K probe decisions and leaves the other three untouched.

Decision: rc6 prefers deeper raw overlap on exact score equality. A strictly
better load-adjusted score still overrides affinity, preserving the useful 4K
four-blocker migration. Journal schema v2 records `score_tie_break=overlap`;
the replay tool understands v1 as legacy load-neutral behavior and can override
either with `--tie-break`. Local Go/Python unit tests, router/proxy race tests,
vet, build, and formatting passed before the LB-only deployment.

The rc5→rc6 deployment replaced only the stateless load balancer; both engines
and their KV caches stayed online. Three fresh 80K/eight-blocker validation
runs all retained the warm engine and reused **87,296 tokens**. Median probe
TTFT was **854ms**, versus the rc5 boundary miss at 8.34s. The v2 trace paired
30/30 starts and finishes, and replay reproduced all three decisive choices.

The post-deploy c24/max256 regression gate completed **72/72** requests at
**1,891.2 tok/s**, **125.0 tok/s** median per-stream decode, 934ms median TTFT,
and 1,088ms p95, split 35/37. This slightly exceeds the 1,879.4 tok/s P2P rc5
gate, so the tie-break change introduced no observed throughput regression.

## 2026-08-12 — native vLLM KV-event feasibility

r34 exposes vLLM's native ZMQ KV-event publisher with monotonically increasing
sequence numbers and a bounded replay socket. Production stayed exclusively on
engine A while engine B was rolled with only `--kv-events-config` added. The
publisher bound inside B's container; no event port was exposed on the host.
Raw `BlockStored` events contain exact token IDs, so a purpose-built probe kept
payloads in memory and emitted aggregate counts only.

During a 21K cold/warm context sample and c8 code run, the probe received 49
consecutive batches (sequence 0–48) with **zero gaps**: 321 `BlockStored`
events, 538 reported blocks, and no removals. It also exposed an important
integration constraint: DSpark emits several cache-group block sizes (256, 64,
8, and 4), so an exact consumer must honor group/cache-spec metadata instead of
assuming the configured 256-token physical block applies to every event.

After warming the same shapes, engine B was rolled back and rerun without the
publisher. Same-engine medians:

| Direct engine B workload | KV events on | KV events off | On delta |
|---|---:|---:|---:|
| code c8 aggregate | 769.6 tok/s | 754.7 tok/s | +2.0% |
| 21K effective cold prefill | 10,220 tok/s | 10,369 tok/s | -1.4% |
| 21K warm TTFT | 428.6ms | 430.9ms | -0.5% |
| warm cached tokens | 20,480 | 20,480 | unchanged |

The first long-prefill request after each restart paid shape/JIT warm-up and is
not used for the matched comparison. All 48 code requests and all matched
context requests succeeded. No material publisher overhead is visible at this
sample size; the interface is qualified for shadow-mode development, not yet
for routing production decisions.

Exact lookup also requires the rendered request token IDs. Direct r34
`/tokenize` measurements (three runs after warm-up) show why it must be
selective:

| Actual tokens | Median latency | Max latency | Response bytes |
|---:|---:|---:|---:|
| 299 | 3.70ms | 4.75ms | 1,553 |
| 4,279 | 8.37ms | 8.39ms | 21,453 |
| 21,000 | 41.34ms | 45.17ms | 105,059 |
| 83,721 | 202.78ms | 214.53ms | 418,665 |

Decision: leave native events disabled until a privacy-reviewed consumer has
gap detection, bounded replay, unrecoverable-gap fallback to the approximate
index, cache-group filtering, and shadow metrics. Do not put unconditional
`/tokenize` calls on the hot path; use exact lookup only for high-value
ambiguous decisions and/or a session-cached incremental design. Both engines
were restored event-off and healthy behind the two-upstream rc6 LB. Docker Hub
still listed r34 as the latest gilded-gnosis image at 05:08 UTC.

## 2026-08-12 — rc7 true first-token instrumentation

The route journal and `ds4proxy_ttft_seconds` previously timed the first SSE
response byte. A role-only chunk can precede generated content, so that value
is time-to-first-byte rather than TTFT and can bias both replay outcomes and
derived decode rates. rc7 detects the first non-empty content/reasoning/tool-
call delta for OpenAI and Anthropic streams. Journal schema v3 retains
`first_byte_ms` and makes `ttft_ms` the true generated-output timestamp;
offline replay treats legacy v1/v2 `ttft_ms` honestly as first-byte data.

Local acceptance passed ten Python replay tests, all Go tests, router/proxy/
usage race tests, vet, build, shell syntax, formatting, and diff checks. The
rc6→rc7 LB-only deployment left both TP4 engines and their KV caches running.
The first two live requests paired v3 starts/finishes; both fields happened to
share a read timestamp because vLLM delivered the first generated delta in its
first received chunk. Replay reproduced 2/2 decisions, and the Prometheus help
now describes first generated output rather than first response byte.

Two post-deploy c24/max256 gates completed **144/144** measured requests:

| Run | Aggregate | Route split | Median TTFT | p95 TTFT |
|---|---:|---:|---:|---:|
| rc7 gate 1 | 1,819.8 tok/s | 37/35 | 948ms | 1,319ms |
| rc7 gate 2 | 1,843.9 tok/s | 34/38 | 960ms | 1,270ms |

The 1,820–1,844 tok/s range is 2–4% below the single rc6 peak but remains above
the pre-P2P A16 range and has balanced placement, no failures, and normal TTFT.
Given the instrumentation-only data-plane change and known live-traffic noise,
no material regression is observed. rc7 is the production/default LB image;
both upstream health probes are up.

## 2026-08-12 — explicit KV-cache memory trial (rejected)

Production stayed single-homed on engine A while engine B was rolled with the
r34 profiler's conservative `--kv-cache-memory-bytes=53105596109` suggestion.
The candidate reserved 49.46GiB per GPU and raised reported KV capacity from
**3,838,897 to 3,883,559 tokens**: +44,662 tokens / **+1.16%**. It completed a
first-use 209K-token prompt plus three cold and three warm measured requests
without OOM, restart, or API failure. All warm samples reused 208,896 tokens.

| Direct engine B gate | Automatic control | Explicit bytes |
|---|---:|---:|
| 209K cold prefill | 7,728.2 tok/s | 8,097.9 tok/s |
| 209K cold TTFT median | 27,070.6ms | 25,834.5ms |
| 209K warm TTFT median | 1,527.4ms | 1,541.4ms |
| code c16 aggregate | 1,130.2 tok/s | 1,058.8 / 1,120.5 tok/s |
| code c16 requests | 48/48 | 96/96 |

The c16 repeat recovered to within 0.9% of control, so the first low result is
treated as shared-box noise rather than a reproducible regression. The repeat
also measured 50.0% draft-token acceptance and 3.50 effective tokens per
speculative step. Despite passing the safety and performance gates, explicit
bytes bypass vLLM memory profiling and couple available headroom to future
image, graph, and runtime changes. A 1.16% capacity gain does not justify that
operational fragility. Decision: retain automatic KV sizing; engine B was
rolled back before returning it to the production upstream set.

## 2026-08-12 — DSpark dynamic depth/capacity (rejected)

Production remained single-homed on fixed-K5 engine A. On engine B, the fixed
control and r34's supported `DSPARK_DEPTH_MODE=dynamic` default used the same
image, A16 backend, NCCL/P2P path, max-seqs 16, and 4,096 scheduler ceiling.
The candidate enabled compact varlen capacity verification, online sequential
temperature scaling, auto SPS profiling, and dynamic physical draft depth. It
auto-profiled a 40-draft-token budget and the following TP4 curve: 106.44
steps/s at one token, 84.71 at four, 54.30 at 12, 34.32 at 48, and 25.20 at
96. The six-point matrix completed 308/308 fixed+dynamic requests.

| Workload | Concurrency | Fixed K5 | Dynamic default | Delta |
|---|---:|---:|---:|---:|
| code | 1 | 227.5 tok/s | 175.7 tok/s | **-22.8%** |
| code | 8 | 742.2 tok/s | 671.7 tok/s | **-9.5%** |
| code | 16 | 1,130.4 tok/s | 1,029.7 tok/s | **-8.9%** |
| prose | 1 | 173.9 tok/s | 130.9 tok/s | **-24.7%** |
| prose | 8 | 564.1 tok/s | 519.6 tok/s | **-7.9%** |
| prose | 16 | 824.5 tok/s | 845.1 tok/s | +2.5% |

Dynamic mode's higher reported draft-token acceptance is not a throughput win:
it verifies a pruned denominator. Effective accepted tokens per engine step
fell from 3.22/3.48/3.53 to 2.87/3.16/2.86 on code and from
2.20/2.34/2.37 to 1.98/2.12/1.96 on prose. Reported KV capacity also fell
**1.1%**, from 3,838,897 to 3,796,598 tokens. Startup was about 670 seconds,
roughly two minutes longer than the fixed roll, including auto SPS profiling.

The 33.6K-prefill + 12-decoder gate completed 36/36 decoders and 3/3 prefills
at 501.0 aggregate tok/s, 3.48s median decoder TTFT, and 5.48s p95. Against the
same-profile fixed reference (510.1 tok/s, 3.66s median, 4.91s p95), that is a
1.8% throughput loss and 11.7% tail regression for a small median gain.

Aggregate diagnostics exposed two actionable r34 issues. First, the launcher
forces capacity activation at batch one even though hardware profiling chose a
threshold of eight and logged a mismatch warning. Second, the physical draft
controller repeatedly oscillated among depths three, four, and five; at one
c16 snapshot it retained only 21/80 possible draft tokens. Decision: retain
fixed K5. Revisit dynamic capacity only after profiled-threshold activation and
controller hysteresis are fixed or explicitly exposed for a matched retest.

## 2026-08-12 — Rust rewrite r1-r4 rolling qualification

The v1.1 Go work was merged before branching `agent/rust-rewrite`. The first
Rust checkpoint reproduces typed configuration, prompt canonicalization and
chain fingerprints, overlap/load routing, bounded per-engine LRU indexes,
request shims, health/failover, response streaming and usage parsing, true
generated-output TTFT, journal v3, native metric passthrough, and the existing
`ds4proxy_*` Prometheus surface. The Go implementation remains in-tree as the
cutover oracle; Go-generated fingerprint vectors are Rust golden tests.

Local gates passed strict fmt/clippy, 22 Rust unit/integration tests, release
build, the complete Go suite/vet/format checks, and a distroless container
smoke test. The optimized binary is 7.3MiB. Immutable public images were
published to GHCR. r2 fixed the journal protocol; r3 removes a duplicated
parse/fingerprint pass before cache observation. r4 makes the compatibility
shim and router consume one parsed object and adds persistent Cargo caches to
the container build. The current candidate is
`ghcr.io/helixml/ds4-loadbalancer:rust-r4-ace17cd` (digest
`sha256:6519a0c1bad25007d9ecea83b8b60923c2f329466a2772d4d2aafef71b2a9f6f`).

The Go→Rust deployment replaced only the stateless LB. Both TP4 engines and
their KV caches stayed online and both authenticated probes remained healthy.
Fresh-salt matched gates:

| Gate | Go rc7 control | Rust r1 |
|---|---:|---:|
| locality cache hit (2 apps × 2 sessions × 2 turns) | 74.1% | 74.5% |
| concurrent same-app split / failures | 6/6, 0 | 6/6, 0 |
| concurrent same-app aggregate | 626 tok/s | 676 tok/s |
| c16/max256 aggregate | 866.2 tok/s | 1,114.1 tok/s |
| idle LB RSS | 11.3MiB | 8.9MiB |

The throughput difference is treated as a non-regression rather than a Rust
speedup because GPU serving and live traffic dominate this small sample. Rust
completed every measured request and preserved exact route correlation.

The first live r1 review found one observability regression: JSON tracing had
escaped each journal record inside an outer JSON message, breaking the existing
replay parser. r2 emits the original literal `[route_journal] {json}` protocol.
After the LB-only r2 roll, a 4/4 request smoke paired all starts/finishes and
`route_replay.py` parsed and reproduced 4/4 decisions across the requested
alpha/cap sweep. This validates the experiment loop itself, not just serving.

The r3 post-roll repeat retained the 74.5% locality result and completed
c16/max256 at 1,086.0 tok/s, within 2.5% of r1 and still 25% above the adjacent
Go sample; every request succeeded and both probes stayed up.

r4's release-mode request-preparation microbenchmark measured 0.490ms for a
256KiB request and 4.531ms for 2MiB. That is 1.07× and 1.15× faster than the
initial two-parse Rust path, respectively. The retained Go shim + route +
fingerprint path measured 5.355ms and 44.347ms on the same development host,
about 10.9× and 9.8× slower. These are CPU preparation measurements, not claims
about GPU-serving throughput. BuildKit cache mounts reduced an unchanged local
container rebuild from 41.5s cold to 2.2s.

The r4 qualification used fresh salts and an adjacent LB-only Go rc7 control;
neither TP4 engine was restarted. The small locality gate matched exactly at
71.6%. Same-app requests completed without failures and split 6/6 on Rust at
682 tok/s versus 5/7 on Go at 667 tok/s. Three warmed c16/max256 runs produced
a 1,232.0 tok/s Rust median (`1267.3, 1232.0, 1222.3`) and 1,238.1 tok/s Go
median (`1164.8, 1238.1, 1286.0`), a -0.5% difference. The adjacent repeated
c24 points were 1,638.0 tok/s Rust and 1,636.7 tok/s Go. An initial post-roll
Rust c24 sample was only 1,420.3 tok/s, demonstrating why a single cold sample
must not decide an implementation comparison.

Every r4 measured request succeeded. A 36-request journal capture paired all
starts and finishes, reproduced 36/36 deployed decisions for the full
alpha/cap sweep, and showed an exact 18/18 engine split. Both upstream probes
remained up; idle LB RSS was 8.8MiB. Verdict: Rust r4 reproduces Go throughput
and routing behavior within run noise while materially reducing CPU-side
preparation cost. Leave r4 live; retain Go rc7 as the compose-default rollback.

An actual Helix control-plane request used the test account's authorized org,
explicit `ds4-flash-node06` provider, and `deepseek-v4-flash`; it returned HTTP
200, finish reason `stop`, and the requested exact response. The separately
documented unmanned-org test app correctly returned 403 for this account, so no
cross-org access was assumed. At the end of the r4 gate, both engines were
healthy and Go rc7 remained a one-command LB-only rollback.

## 2026-08-12 — Rust r5/r6 bounded tokenizer shadow

r5 added a selective remote exact-token adapter without putting tokenization on
the routing critical path. The one-pass preparation boundary derives a vLLM
`/tokenize` payload only for supported chat/completion requests in a configured
32KiB–2MiB window. After the client request completes, it uses a one-worker,
eight-slot non-blocking queue, a two-second deadline, authenticated direct
engine calls, and a 16MiB response cap. Any skip, queue pressure, timeout, HTTP
failure, or decoding failure leaves the approximate router unchanged. Token IDs
exist only for the lifetime of the background observation and are never logged,
journaled, or exported.

The first r5 shadow run found an observability-only bug: 48 short requests were
correctly labeled outside the size window but were also labeled
`invalid_payload` at completion. r6 made selection explicit across the relay
boundary so outcomes are exclusive. A post-roll short request then emitted only
`outside_size_window`. No client request or routing decision was affected by
the r5 accounting issue.

The live candidate is
`ghcr.io/helixml/ds4-loadbalancer:rust-r6-ed8e595` (digest
`sha256:49a04896fe22d1c29a962de1adb1d78f8df39fc84ea68ff871eac38d6ac8c1b4`).
The infra compose exposes all shadow controls with mode `off` by default; the
node06 experiment explicitly enables `remote-shadow`. Both TP4 engines remained
running through each LB-only roll.

Exactness and boundedness gates:

- The first eight long-prompt shadow requests succeeded 8/8. Their exact-token
  sum was **150,188**, exactly equal to the completion-usage prompt-token sum;
  aggregate background tokenization time was 373ms (46.6ms/request).
- `bench/tokenizer_parity.py` passed 7/7 direct-engine cases: plain chat,
  system/multi-turn, declared tools, tool-call history, reasoning effort,
  `think:false`, and normalized content. `/tokenize` count equaled real
  completion `prompt_tokens` in every case, and a repeated in-memory token-ID
  vector was identical. The harness prints neither prompts nor IDs.
- A 12-request eligible same-app burst completed 12/12 client requests, split
  6/6 at 646 tok/s, and completed all 12 shadow jobs. Queue depth returned to
  zero with no queue-full, timeout, HTTP, size, or decode failures.
- At capture, the r6 process had 73 intentional short-request skips and 13/13
  exact-token successes. Idle LB RSS was 10.6MiB versus 8.8MiB for r4.

Three r6 c24/max256 samples were 1,480.6, 1,672.8, and **1,637.4 tok/s median**.
The median matches r4 Rust (1,638.0) and the adjacent Go rc7 control (1,636.7)
to within 0.1%; the low first sample again shows cold/live-load variance. The
decision journal paired 86/86 requests, reproduced the deployed alpha-4/cap-32
policy exactly, and showed a balanced 43/43 split. Both readiness probes were
up and all inflight/load/queue gauges were zero after the run.

Verdict: leave r6 shadow mode live to accumulate cost and request-class data.
It validates the remote authority and backpressure seam, but exact IDs do not
influence routing until the KV-event index has sequence-gap replay, generation
fencing, and an automatic approximate fallback. Go rc7 remains the compose-
default rollback.

## 2026-08-12 — Rust r7-r9 local fastokens shadow

The local tokenizer gate used `dynamo-renderer` 5.0.1's native DeepSeek-V4
formatter and `dynamo-tokenizers` 1.8.0 / NVIDIA `fastokens` 0.3.1 against the
active node06 tokenizer artifact. A release-mode development-host probe found
identical Hugging Face and fastokens IDs at every size. Steady-state median
encoding cost crossed over strongly in fastokens' favor:

| Prompt tokens | Hugging Face | fastokens |
|---:|---:|---:|
| 4,180 | 3.03ms | 0.45ms |
| 20,564 | 16.46ms | 0.86ms |
| 82,004 | 90.28ms | 2.11ms |

The active vLLM r34 template has newer reasoning semantics than Dynamo 5.0.1.
Direct completion usage and `/tokenize` agreed in 13/13 cases and exposed four
effective classes: `none`/`low` render 9 tokens, default/`minimal`/`medium`/
`high` render 88, and `xhigh`/`max` render a newer 101-token "beyond maximum"
preamble. The local profile maps only equivalence-proven classes and fences
`xhigh`/`max` to remote authority. An initial r8 live matrix then found tool
history differed at the ID level despite matching counts; r9 also fences any
prior tool/function-call history while continuing to admit declared tools.

The first r7 distroless launch failed immediately because the newly linked
tokenizer stack required `libpcre2-8.so.0`. The restart loop was observed before
serving a request and the LB was rolled back to r6 within seconds; both engines
remained running and healthy. r8 added the exact runtime library and passed a
standalone container startup with the real read-only tokenizer mount before the
next LB-only swap.

r9's fresh live matrix produced **10/10 exact local-ID matches**, three explicit
remote-only fallbacks (tool history, `xhigh`, `max`), **zero mismatches**, and
13/13 remote-authority successes. A separate 18,762-token cold request matched
local IDs, remote IDs, and completion usage exactly. Across the subsequent
long-prompt and same-app gate, 14/14 admitted observations matched with equal
local/remote token sums of 254,844; local end-to-end worker time averaged
6.26ms versus 34.68ms remote, including JSON decode/render and first-use cost.
The queue returned to zero. Idle RSS is about 196MiB because the tokenizer is
resident, versus 10.6MiB for remote-only r6.

The 12-request same-app gate completed 12/12, split 6/6, and delivered 639
tok/s. Three c24/max256 samples were 1,523.9, 1,629.1, and 1,605.6 tok/s
(1,605.6 median), 1.9% below the r6 median and within the established shared-box
run noise; all 72 requests succeeded and were below the tokenization size
window. Both upstream probes remained up, all route load gauges returned to
zero, and the engines were never restarted.

r10 removes an unnecessary decoder from the resident tokenizer object by using
the underlying encode-only `fastokens::Tokenizer`. The full live matrix stayed
at 10/10 admitted matches, three remote-only fallbacks, and zero mismatches.
Idle/post-matrix RSS fell from r9's 196MiB to 108MiB; after two 18,762-token
observations it was 138MiB. The warmed second local worker observation took
6.53ms versus 34.59ms remote. This is a memory optimization, not a routing
change.

The live node06 image is locally built
`ghcr.io/helixml/ds4-loadbalancer:rust-r10-e32eae9`; GHCR rejected node06's
stored credential, so GitHub Actions owns public publishing. r10 remains
observation only: exact IDs do not influence routing. Next gates are an
Anthropic-input golden adapter, a versioned compatibility manifest, and the
fenced KV-event shadow index. Go rc7 remains the compose-default rollback.

r11 makes the first compatibility-manifest constraint executable: local mode
will not start unless the mounted tokenizer matches the configured SHA-256 and
the explicit `deepseek-v4-r34` profile is recognized. The node06 artifact hash
is `8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf`.
A standalone startup and LB-only roll passed; a fresh 18,762-token request
again matched local IDs, remote IDs, and completion usage, with both probes up
and no restart. The live local image is
`ghcr.io/helixml/ds4-loadbalancer:rust-r11-8e38ec7`.

The legacy `ghcr.io/helixml/ds4-loadbalancer` package also denied the
repository Actions token despite job-level `packages: write`; its package ACL
is not inherited from ramjet. The exact r11 image was retagged and
published publicly as `ghcr.io/helixml/mini-dynamo:rust-r11-8e38ec7`
(`sha256:e01f57188b87b80426bcf5a2e0b29964d27e4e78a272903705a4c303cdeda86b`).
An anonymous manifest read succeeded, node06 pulled that public tag, and the
post-swap 18,762-token observation matched local/remote/usage with both probes
up. CI now targets the repository-owned package.

## 2026-08-12 — r34 KV-event wire decoder and CI publish boundary

The exact installed vLLM r34 source on node06 defines a three-frame PUB feed:
topic, unsigned 8-byte big-endian sequence, and a MessagePack `KVEventBatch`
array. Events are tagged maps. `BlockStored` includes bytes-or-integer block
hashes, parent hash, exact token IDs, block size, and optional cache-group/spec
metadata; the replay ROUTER streams the same batches from an inclusive starting
sequence and terminates with sequence `-1`. No engine configuration changed
while inspecting this source.

`src/kv_wire.rs` now provides a transport-independent bounded decoder. A
synthetic fixture was encoded inside the active r34 container from its actual
`msgspec` classes, then checked into the Rust test without production hashes or
token IDs. Five tests cover exact decoding, payload and aggregate limits,
unknown-event fail-closed behavior, and block/token shape validation. Decoder
errors contain invariant names only. Strict Clippy, all **45 Rust tests**, all
retained Go tests, `go vet`, and both format gates pass. Sockets, event ports,
cache indexes, and routing remain untouched.

`examples/kv_wire_bench.rs` provides a reproducible release-mode allocation and
decode baseline using synthetic full-attention batches. On the development
host it measured 4.76µs for 256 token IDs (521 bytes), 324µs for 18,944 IDs
(56,660 bytes), and 1.408ms for 82,176 IDs (280,143 bytes): approximately
54–58M token IDs/s and 104–190MiB/s. Decode cost is far below the measured
local-render/tokenize cost at long context, so the initial consumer should
prioritize bounded queues, replay correctness, and index-update contention over
custom MessagePack parsing.

Manual workflow run
[`31579218509`](https://github.com/helixml/ramjet/actions/runs/31579218509)
passed fmt, strict Clippy, tests, release compilation, and the complete
distroless image build. GHCR rejected only the final push with
`permission_denied: write_package`. GitHub's documented package model requires
the private repository to be added separately under **Manage Actions access**
when a granular package was created by a manual push; repository linkage alone
is insufficient. The package remains public and node06 remains on immutable
`rust-r11-8e38ec7`. No package was deleted/recreated and no long-lived personal
token was added as an Actions secret.

A final read-only node06 check found the Rust LB and both engines running with
zero restarts, both probe gauges at one, all inflight/load gauges at zero, and
the tokenizer queue at zero. The engines were not restarted.

## 2026-08-12 — bounded exact index and recovery integration

The next shadow-only layer follows Dynamo's correctness model without taking
its multi-thousand-worker concurrency machinery into this two-engine process.
`src/exact_index.rs` stores exact token blocks in a per-engine trie, retains
opaque vLLM hashes only for reverse removal/parent lookup, and verifies full
token-slice equality on every prefix step. Store batches preflight parent,
hash, path, and capacity invariants before mutation; removals are idempotent and
prune unreachable tombstones. Main-attention group metadata is learned exactly
as events arrive, while non-main, unknown, non-local, non-GPU, LoRA,
cache-salted, and extra-key state fails closed.

The sequence fence and index now compose as one state machine. Startup events
remain observation-only, live gaps suspend queries until a complete inclusive
replay is validated, a clear inside replay can establish an authoritative
generation, and invalid replay/index/capacity state clears the inventory and
increments the generation. Exact lookup returns no result whenever the fence
is untrusted. Eleven index/integration tests cover branching, duplicate stores,
eviction/re-add, atomic failures, mixed block geometry, group/namespace
filtering, concurrent reads, startup fencing, replay recovery, and failure
cleanup. Together with the replay-boundary test, the full Rust suite is now
**57 tests**.

`examples/exact_index_bench.rs` builds 48 synthetic 80.9K-token sequences: a
3,883,008-token inventory matching node06's measured engine KV capacity. On the
development host it built 15,168 blocks at 619K blocks/s and increased RSS by
21,936KiB. Exact lookup measured 2.55µs at 4,096 tokens, 11.54µs at 18,944,
and 50.33µs at 80,896. Store+remove pairs sustained 1.59M/s. Eight concurrent
long-context readers reached 101.8K lookups/s, about 5.1× single-thread
throughput. The simple per-engine `RwLock` therefore has substantial headroom;
ZMQ queueing/recovery and real event-shape qualification remain the next gate.

This code is not constructed by the running binary and exact IDs still never
influence placement. No node06 container or engine configuration changed.

## 2026-08-12 — bounded pure-Rust ZMQ transport interoperability

`src/kv_transport.rs` adds a pure-Rust vLLM event source: SUB receives the
three-frame live stream and DEALER consumes the ROUTER replay stream because
one replay request has multiple responses. It validates exact frame counts,
topic and unsigned big-endian sequence fields, applies the existing bounded
MessagePack decoder, and enforces one total replay deadline plus explicit
requested-batch and newer-tail limits. Missing, duplicate, out-of-order, early
tail, malformed, or incomplete replay fails closed without rendering payload,
hash, or token values in errors. The release probe links only the standard C,
math, and compiler runtime libraries; it has no native `libzmq` dependency.

A temporary node06 CPU-only container from the already-local r34 image exposed
Python `pyzmq` PUB and ROUTER sockets with the exact vLLM framing. The standalone
Rust release probe received live sequence 3, requested inclusive replay 1–3,
and validated all three batches plus the `-1` end marker. The Python peer
confirmed the DEALER request arrived as identity, empty delimiter, and starting
sequence. The probe binary and temporary container were removed after the run.

All **62 Rust tests**, Rust formatting, and strict all-target/all-feature
Clippy pass. Both production engines and the live Rust r11 load balancer stayed
up with zero restarts and both readiness gauges at one. This transport is not
yet constructed by the serving binary, so exact IDs still cannot affect
routing. The next gate is a supervised per-engine shadow consumer with bounded
reconnect backoff, trust/gap/replay metrics, and real-feed observation.

## 2026-08-12 — supervised shadow consumer lifecycle

The serving binary now has a default-off `off|shadow` KV-event mode. Shadow
startup requires exactly one validated TCP live/replay endpoint pair per
configured upstream. Each task owns an independent fenced exact inventory,
bounded transport/replay configuration, capped initial-connect backoff,
graceful shutdown, and `ds4proxy_kv_event_*` connection, trust, generation,
batch-outcome, replay-size, and resident-index metrics. The inventories are not
passed to the router, so this cannot change placement.

An initial standalone node06 lifecycle run exposed that the pure-Rust SUB
socket reconnects transparently: its message receive stays pending when TCP
disconnects, which made a naive connection gauge remain at one. The transport
now consumes the library's socket-monitor stream alongside messages. A repeat
CPU-only Python-peer run proved the corrected transitions:

- after reconnect, 22 startup batches remained observation-only;
- an explicit `AllBlocksCleared` advanced generation 2 and set
  `up=1`, `trusted=1`;
- 21 subsequent batches applied authoritatively;
- peer shutdown advanced generation 3, immediately set `up=0`, `trusted=0`,
  and cleared the zero-entry synthetic inventory.

The standalone binary and temporary containers were removed. Both production
engines and the live r11 LB remained at zero restarts with readiness one. All
**67 Rust tests**, strict all-target/all-feature Clippy, release compilation,
the retained Go tests/vet, and both format gates pass. The next gate is a
rolling one-engine real-feed observation; neither production engine has been
reconfigured in this experiment.

The immutable node06 build
`ghcr.io/helixml/ds4-loadbalancer:rust-r12-5a455fe` has manifest-list digest
`sha256:fe5d5c409988ea7d703a76389d945b07ffd8015af62b18b5348b31754d93ba58`.
The first LB-only recreate exposed that r11's `local-shadow` setting had been a
one-off compose override: r12 correctly defaulted to off from the checked-in
compose. It was restored within seconds, and infra commit `c5316b3` now makes
local shadow the persistent compose default while keeping KV events off.

A fresh 18,762-token request completed in 1.95s and produced exact equal local
and remote token sums of 18,762 with one `parity_match`; the first warmed r12
observation took 21.1ms locally and 38.0ms remotely. The 12-request same-app
gate completed 12/12, split 6/6, at 567 tok/s. Three r12 c24/max256 samples
were 1,504.8, 1,508.3, and 1,596.2 tok/s. Because these were below the historical
box class, an adjacent r11 rollback control measured 1,497.2 and 1,507.3 tok/s;
r12 then measured 1,572.0 after re-promotion. The matched control rules out an
r12 regression and attributes the low absolute run to current shared-engine
state/noise.

r12 remains live with `LocalShadow`, `KvEventMode Off`, both probes at one,
zero inflight/load/tokenizer queue, and zero engine or LB restarts. No engine
configuration or process changed during this rollout.

## 2026-08-12 — real r34 KV-event replay and exact-index qualification

Production was first single-homed on engine A through a brief r12 LB-only
recreate; engine A stayed up with zero restarts throughout. Engine B was then
rolled with r34's native ZMQ publisher enabled on container-only ports
5557/5558. The accepted r34 CLI keys use underscores
(`enable_kv_cache_events`, `replay_endpoint`, `buffer_steps`, `max_queue_size`);
JSON quoting through Compose and hyphenated nested keys were rejected before
model load. The corrected B process booted with publisher `zmq`, topic `kv`, a
10,000-step replay buffer, 100,000 HWM/queue bounds, and zero restarts. B was
never advertised by the production LB during this gate.

The first real 18.6K-token request correctly exposed a decoder incompatibility
instead of silently accepting incomplete state. A privacy-bounded live probe
showed that one request produced five KV groups: group 0 `mla_attention` at
256-token blocks and four `sliding_window_mla` groups at 64/64/4/8 tokens.
Only group 0 had one hash per token block; the masked non-main groups retained
the full token slice while omitting hashes. Decoding now accepts that wire
shape so the existing semantic group filter can discard it, while the exact
main-attention index still enforces one hash per token chunk.

A bounded replay probe then checked only in-memory hash membership and emitted
counts, never token or hash values. Replay from zero returned 37 contiguous
batches and 220 stores with 1,259 hashes. Of 579 main-attention hashes, exactly
two 4-token partial stores referenced parents absent from the entire event
stream (sequences 22 and 32); the normal 256-token MLA chain was complete.
This matches r34's partial-block implementation: it can reference an internal
fine-grained chain hash that is not itself emitted. The index now filters only
missing-parent stores whose block size is smaller than the cache group's
already observed root geometry. A missing canonical-size parent remains a
generation-fencing error.

Startup recovery was also corrected. Sequence zero directly establishes the
new process generation; a late subscriber requests a bounded replay from zero
through its first live sequence. Transport and index errors now expose only a
fixed reason label (`invalid_messagepack`, `invalid_replay`,
`index_parent_not_found`, and peers), retaining privacy and bounded metric
cardinality. These reason codes drove the real-feed fixes without rendering a
payload.

The final isolated r17 consumer requested and applied sequences 0–37, set
`trusted=1`, and built 650 exact blocks / 166,400 resident token IDs. Two
fresh locality turns raised the live applied count to five while preserving a
49.5% cache hit (18,432 cached on the returning turn). An eight-request direct
B same-app load completed 8/8 at 327 generated tok/s; afterward the consumer
had applied 14 live batches, remained trusted, grew to 728 blocks / 186,368
token IDs, and had exactly one initial connection with no reconnect, decode,
replay, or index errors. Exact state remained unreachable from route selection.

The canary was stopped, B was recreated with `EXTRA_VLLM_ARGS` explicitly
empty, and its normal warm boot completed in 545 seconds with zero restarts.
After model and health probes passed, r12 was restored to both engines with KV
events off and local tokenization shadow on. The post-restore gates were:

- locality: 8/8 requests, 74.2% aggregate cache hit, exactly two cold prefills
  for two fresh apps;
- same-app c12/max128: 12/12, exact 6/6 split, 397 tok/s;
- aggregate c16/max512: 16/16, 1,230.8 generated tok/s;
- both upstream readiness gauges one, zero residual inflight/load, and zero
  unexpected container restart counts after the intentional recreates.

All **71 Rust tests**, Rust formatting, strict all-target/all-feature Clippy,
the retained Go tests/vet/build, Go formatting, Python probe syntax checks, and
`git diff --check` pass. The locally built r17 canary is intentionally not the
production LB; production remains immutable r12. Next qualify the same feed on
A, add a longer removal/eviction soak and filter-reason counters, then compare
exact-score shadow choices with the approximate router before exact placement
is considered.

## 2026-08-12 — symmetric A feed and forced-removal qualification

The matching A-engine gate kept production single-homed on healthy B through
r12 while A was rolled with the same r34 ZMQ publisher configuration used on
B. A and the isolated r18 consumer both started with zero restarts. The
consumer connected before the first publisher batch, so sequence zero directly
established trust without replay. A fresh two-turn 18.6K locality request and
eight direct same-app requests produced 16 contiguous live batches. The exact
inventory remained trusted with 151 main MLA blocks / 38,656 token IDs and no
decode, replay, transport, or index error. B-only production returned HTTP 200
throughout.

r18 adds `ds4proxy_kv_event_filtered_total{upstream,source,reason}` with a fixed
seven-value reason vocabulary. It counted 92 non-main-attention events and nine
unreconstructable partial-block events in that first A workload, directly
confirming the two conservative exclusions inferred during the B probe. The
metric contains only bounded labels and counts—no prompt, token, or hash data.

r34 does not expose its internal prefix-cache reset method through this API
build; an authenticated `POST /reset_prefix_cache` returned 404 and changed no
state. To exercise real removals, A was therefore rolled once more with its KV
allocation temporarily constrained to 10GiB while all other engine settings
remained fixed. It initialized a 785,171-token pool, still 2.00× the configured
393,216-token maximum request context. A fresh 48-app × one-turn sweep then
processed 893,232 uncached prompt tokens successfully off the production path.

The retained replay was contiguous from sequence 0 through 191 and contained
1,200 store events plus 2,442 removal events. Per-group removed hashes were
group 0: 882, group 1: 195, group 2: 195, group 3: 130, and group 4: 1,040.
The main MLA stream contained 3,456 stored hashes, no orphan parents, and exact
256-token geometry. The live Rust consumer applied all 192 batches, filtered
2,520 non-main events, stayed trusted, and retained exactly 2,574 main blocks /
658,944 IDs: `3,456 stores − 882 group-0 removals = 2,574`. There was one
successful connection after bounded boot retries and no post-connect reconnect,
decode, replay, index, or generation error. This qualifies real eviction and
reverse-hash removal behavior, not only store/replay startup.

The canary was stopped and A was restored to automatic KV sizing, event mode
off, and 3,838,897 KV tokens with zero restart count. r12 was then restored to
both engines with local tokenizer shadow on and KV events off. Post-restore
gates completed as follows:

- locality: 8/8, 74.2% cache hit, exactly two cold prefills for two fresh apps;
- same-app c12/max128: 12/12, exact 6/6 split, 199 tok/s during shared-box noise;
- aggregate c16/max512: 16/16, 1,213.6 generated tok/s;
- both upstream gauges one, no residual inflight/load, and zero unexpected
  container restart counts after the intentional recreates.

All **72 Rust tests**, strict all-target/all-feature Clippy, Rust release build,
the retained Go tests/vet/build, both format gates, Python probe syntax, and
`git diff --check` pass locally. The r18 canary remains shadow-only and is not
the production LB. With both engines, sequence-zero/replay startup, hybrid
filtering, and real eviction now qualified, the next gate is exact-score shadow
telemetry against approximate production choices before request-side exact IDs
can influence placement.

## 2026-08-12 — r19 revision-fenced exact-score shadow

r19 connects exact tokenization and the fenced KV inventories only to
counterfactual telemetry. A naive post-response lookup would be self-biased:
the selected engine may publish the just-completed request before tokenization
finishes. The implementation instead captures each trusted inventory's
generation and monotonic revision at the approximate decision, then uses the
selected engine's response-reported pre-request `cached_tokens`. Alternative
engines are queried only if their generation and revision are unchanged. The
original candidate health/load snapshot, alpha, and overlap cap remain fixed;
exact overlap replaces only the cache term and never reaches placement. All
outcomes and overlap/gain histograms are bounded and contain no identifiers.

Both r34 engines were rolled publisher-on one at a time. Production stayed
single-homed on the opposite engine through immutable r12 during each 531s/541s
boot, and a direct authenticated short completion passed before traffic moved.
Both publisher threads started with zero container restarts. After the isolated
r19 subscriber connected late, one fresh 18.8K prefill per engine triggered
bounded replay from zero. Both inventories became trusted at generation zero,
each initially holding 73 main blocks / 18,688 token IDs, with one connection
and no reconnect or error.

The controlled exact-score gates were:

- 3 apps × 3 sessions × 2 turns: 18/18 responses, 82.3% engine cache hit,
  18/18 local-fastokens versus remote-vLLM parity, 15 `agree`, three
  `all_zero`, and zero exact token gain over the selected engine;
- forced miss: a fresh prompt was warmed directly on A without teaching the
  approximate router, then the identical request was cold-routed to B. Both
  calls returned HTTP 200; B reported zero cached tokens while unchanged A
  exact state held 14,336 tokens, yielding one `would_move` and a 14,336-token
  gain;
- c12 same-app/max128: 12/12, exact 6/6 split, 379 generated tok/s. All twelve
  post-response comparisons reported `inventory_changed`, correctly rejecting
  alternatives mutated by concurrent requests;
- c16/max512 with `TOKENIZER_MIN_BYTES=0`: 16/16 at 1,130.7 tok/s; all sixteen
  comparisons again failed closed on concurrent alternative mutation. This is
  a correctness stress, not a production-threshold performance comparison.

A second r19 canary used the production 32KiB tokenizer admission threshold.
Five interleaved c16/max512 runs per image produced a 1,343.4 tok/s r19 median
versus 1,362.1 for r12, a -1.4% difference inside the normal shared-box noise
band; all 160 requests succeeded. The r19 canary split its 32-request initial
pair exactly 16/16 and admitted no tokenizer jobs for the small payloads. A
reverse-order 2-app × 2-session × 2-turn locality pair then reused exactly
112,128 tokens through each LB (74.1% r19 versus 74.5% r12 because the fresh
prompt strings tokenized to different totals), with overlapping 0.59–0.69s
warm wall times. r19 recorded 12 `agree`, four `all_zero`, zero gain, full
parity, zero queue depth, and no KV reconnect.

All **76 Rust tests**, strict all-target/all-feature Clippy, Rust release build,
the retained Go tests/vet/build, both format gates, Python bench syntax, and
`git diff --check` pass locally and the GitHub Actions check passed. The public
r19 manifest-list digest is
`sha256:0e04dca9cc2f44733ccb31b09820cc96f81b70550be7228ca9021f4296aacc95`.

After CI, production was swapped LB-only from r12 to r19 with both engines and
their KV caches untouched. Late-subscriber replay recovered 348 A batches and
430 B batches; both generation-zero inventories became trusted with one
connection and no reconnect. Post-deploy gates were 8/8 locality at 64.8%
(six `agree`, two `all_zero`), c12 same-app 12/12 with a 6/6 split at 568
tok/s, and c16/max512 16/16 at 1,351.9 tok/s. One c12 tokenizer job exceeded
the bounded queue and was dropped without affecting any user request. Infra
now persists public r19, both container-only publishers, and event shadow mode
as the recreate-safe defaults. Exact placement remains disabled; r12 plus
event mode off is the LB-only rollback. The next architectural gate is
selective pre-route tokenization plus a versioned renderer/engine attestation;
pre-route lookup is required to observe useful counterfactuals under concurrent
cache mutation.

## 2026-08-12 — r20 manifest-attested pre-route exact shadow

r20 moves selective local tokenization ahead of the approximate decision, but
still does not allow exact state to change candidate order. The new
`off|shadow` exact-route mode requires local-shadow tokenization, KV-event
shadow, and a SHA-pinned compatibility manifest. The node06 r34 manifest binds:

- model `deepseek-v4-flash`, root
  `deepseek-ai/DeepSeek-V4-Flash-0731`, and context 393,216;
- runtime `/version`
  `0.11.2.dev280+gilded.gnosis.v20.vllm4d006a4.b12xcd3ce19.fi1ac6942.cu132.20260810.r34`;
- engine-image provenance
  `sha256:820181fbbc975cd5291c411cda9771d58fecee1636d916f508f47230df20592b`;
- tokenizer SHA-256
  `8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf`,
  renderer profile `deepseek-v4-r34`, nine admitted request classes, and ten
  synthetic token-vector count/digest goldens.

The local tokenizer re-renders every golden at startup. Each 15-second health
probe also matches `/v1/models` and `/version` for every engine. Attestation is
cleared before the asynchronous version check; a monotonic attestation revision
rejects tokenization that overlaps an identity transition. Request admission
also rejects known template gaps and ungoldened combinations, including tool
history, `max`/`xhigh`, tools plus reasoning, custom templates/kwargs,
truncation, and non-generation-prompt rendering. Eight non-blocking CPU permits
are independent from the single post-response remote-parity worker. Permit
pressure, timeout, unsupported input, attestation change, untrusted KV state,
or an inventory revision change drops only the observation.

The committed manifest was generated twice from direct authenticated r34
`/tokenize` calls per case; all IDs were stable and only vector digests were
persisted. Loading the real node06 tokenizer artifact then passed all ten local
goldens before the test binary bound a port. The full local gate passed **84
Rust tests**, formatting, strict all-target/all-feature Clippy, release build,
the retained Go tests/vet/build and formatting, Python syntax, and
`git diff --check`.

Three isolated canary concurrency settings established the admission budget:

- one permit: c12/max128 passed 12/12, split 6/6, at 545 tok/s; 3 tokenized and
  9 immediately fell back as busy;
- four permits: matched c12 runs passed at 552–556 tok/s; 4–5 tokenized before
  the remainder fell back;
- eight permits: c12 passed at 561 tok/s with all 12 tokenized in one
  authoritative run. The final production-threshold build passed at 564 tok/s;
  eight tokenized, three were busy, and one deliberately conservative fallback
  overlapped the periodic identity recheck.

Sequential local tokenization averaged about 4.1ms across short and 18.8K-token
requests; revision-stable exact lookup averaged about 44µs. The final 32KiB-
threshold 3 apps × 3 sessions × 2 turns gate returned 18/18, reused 266,496 of
337,923 prompt tokens (78.9%), maintained 0.58–0.70s warm walls, and added 15
pre-route `agree` plus three cold `all_zero` decisions. All admitted jobs later
matched the remote r34 authority; short c16 aggregate inputs were correctly
outside the production admission window.

The decisive forced-miss control warmed a fresh 228,791-byte prompt directly
only on A, then sent the identical request through a cold approximate router.
The proxy chose B and B reported zero cached tokens, while the pre-route exact
inventory found **36,096** tokens on A and emitted one `would_move` before the
request could mutate either cache. A separate manifest with an intentionally
wrong runtime version kept both `ds4proxy_compat_attested` gauges at zero;
its request still returned HTTP 200 through approximate routing and recorded
only `unattested`.

Two reverse-order short c16/max512 pairs averaged 1,342.4 tok/s through r20 and
1,350.2 through production r19, a -0.6% difference inside shared-box noise.
All canaries had zero restarts and no proxy error/panic/fatal logs. A fresh
late subscriber stays connected but untrusted until a publisher emits its first
full-block event; a fresh long prefill then triggered bounded replay of roughly
436–523 retained batches per engine and restored trust. This is a safe readiness
property and should remain visible in rollout checks.

Production was then swapped LB-only to the exact commit image
`rust-r20-attested-shadow-195ea1f` (manifest-list digest
`sha256:53bdca913af8b48c76e5af76e5b938ad90a7efa003ea5baa29c9a4336150a08e`).
Both engine containers retained their original start times and zero restart
counts. The new LB started at 2026-08-12T13:54:46Z with both runtime identity
gauges attested and both event inventories connected and trusted. A fresh
2-app × 2-session × 2-turn locality gate returned 8/8 at 71.6% cache hit with
six exact/approximate agreements and two cold decisions. The c12 same-app gate
returned 12/12, split 6/6, at 578 tok/s; c16/max512 returned 16/16 at
1,370.3 tok/s. Across the startup trigger and gates, pre-route shadow admitted
17 requests, reported six `agree` and 11 `all_zero`, and fell back three times
under CPU-permit pressure. All containers remained at zero restarts and the LB
logged no error, panic, or fatal. A real internal-account Helix
`POST /api/v1/sessions/chat` through provider `ds4-flash-node06` also returned
HTTP 200 with the requested exact sentinel. The exact placement mode remains
absent; rollback is the stateless r19 LB image or
`RJ_EXACT_ROUTE_MODE=off`.

Verdict: r20 proves exact IDs and exact KV overlap can be joined before cache
mutation with bounded single-digit-millisecond frontend cost and independent
fail-closed fences. It was promoted only in `shadow` mode at the 32KiB
threshold with eight pre-route permits. Exact placement remains disabled until
production shadow distributions cover move gain, load conflict, attestation
transitions, and event recovery long enough to set a conservative route gate.

## 2026-08-12 — r21 health contract, Drone gate, and exact-placement canary

r21 makes replica health part of the serving contract and introduces an
explicit `RJ_EXACT_ROUTE_MODE=placement` canary without changing the
production default. `/health` returns opaque replica ordinals and aggregate
`ok`, `degraded`, or `unhealthy` readiness; zero healthy replicas returns 503.
The serving loop filters every known-unhealthy candidate before opening a
connection, while successful probes restore a replica to routing. Exact
placement is allowed only for a unique exact-score winner with at least 8,192
additional cached tokens and no more load than the approximate choice. The
existing renderer/runtime attestation, local-token admission, event trust,
inventory-revision, health, non-blocking CPU, and timeout fences all preserve
the approximate route on failure.

The local gate passed formatting, strict all-target/all-feature Clippy, release
build, all **96 Rust tests**, and the retained Go tests/vet/gofmt oracle. New
tests directly cover unhealthy exclusion, zero-healthy 503 without a dial,
retryable failover, probe recovery, `/health` aggregation, exact gain/load
gates, metric registration, Anthropic and Responses usage, malformed usage
preservation, and the existing tokenizer/attestation/fencing paths. A new Drone
pipeline runs the same Rust gates and Go oracle on push and pull request; both
Drone builds and GitHub Actions passed on draft PR #6.

The immutable node06-local image
`rust-r21-health-placement-0bdcb10` ran as an isolated canary on :8020/:8021.
Production remained on `rust-r20-attested-shadow-195ea1f`; neither engine nor
its cache was restarted. After one fresh full-block event triggered late-
subscriber replay, both canary inventories became generation-zero trusted and
both runtime identities attested. The controlled gates were:

- forced warm placement: four fresh 228,791-byte prompts were warmed directly
  only on A. All four proxy requests returned to A and reported 32,768 cached
  tokens; exact placement retained two approximate agreements and corrected
  two approximate misses (`moved=2`), with 4/4 fastokens/remote parity;
- locality, 2 apps × 2 sessions × 2 turns: r21 and the r20 control both reused
  107,520 / 150,188 prompt tokens (71.6%) with matching cold/warm structure;
- c8 same-app/max128: r21 split 4/4 with 8/8 success at 395 tok/s; r20 split
  4/4 at 406 tok/s;
- c16/max256: r21 completed 16/16 at 1,109.6 tok/s; r20 completed 16/16 at
  1,146.5 tok/s. The roughly 3% gaps are inside ordinary shared-box noise;
- degraded-health negative control: a disposable canary with replica zero set
  to a nonexistent host reported `degraded`, `0/1` health, and sent 4/4
  successful requests only to replica one. The disposable container was then
  removed.

Both the production r20 LB and the isolated r21 canary retained zero restarts
and both production upstream health gauges stayed one. r21 remains up only as
an isolated soak canary; production exact placement remains disabled pending
organic gain/load distributions and the recovery gate below.

The event-recovery gate then intentionally restarted only the isolated r21
container at 14:49:08Z. It returned to `ok` serving health with neither exact
trust gauge instantiated. The first fresh 18.8K-token request returned HTTP
200 cold through approximate routing and recorded one `inventory_untrusted`;
its B-side event triggered a 943-batch replay and trusted only B. A stayed
fenced until a direct full-block A event triggered an independent 885-batch
replay. Both generation-zero inventories then reported trusted, both runtime
attestations remained one, and the post-recovery four-request forced-warm gate
again produced two exact moves plus two agreements with 32,768 cached tokens
on every request. All five admitted local tokenizations matched remote vLLM.
There were no canary error/panic/fatal logs, no unexpected restart, and
production remained r20 with both upstream health gauges one throughout.

Verdict: startup and asymmetric per-engine replay fail closed without making
the inference path unavailable, and placement resumes automatically only after
both inventories are authoritative. The remaining promotion gate is an
organic distribution of exact gain versus load conflict, not another basic
recovery mechanism.

To make that distribution observable without enabling placement, commit
`718012c` splits the policy into an immutable evaluation and a separately
invoked mutation. `ds4proxy_exact_route_placement_total` now has a bounded
`mode="shadow|placement"` label. Shadow computes the same unique-winner,
8,192-token-gain, and zero-extra-load decision but never calls the candidate-
order mutation. Placement applies only a returned `Move(upstream)` outcome.
Unit tests compare the complete route before/after shadow `would_move` and
`kept_load_gate` evaluations; both remain identical. The full local gate passed
strict Clippy, release build, the Go oracle, and **97 Rust tests**.

The node06-local `rust-r21-shadow-policy-718012c` image replaced only the
isolated canary and ran with `RJ_EXACT_ROUTE_MODE=shadow`. A fresh A/B event
pair replayed 930/947 retained batches and made both inventories authoritative.
The controlled two-request proof then behaved as follows:

- an approximate agreement stayed on A and reused 32,768 tokens; policy
  telemetry reported `mode="shadow", outcome="kept_agree"`;
- the next prompt was again warmed only on A but approximately routed to B.
  It stayed on B, reused zero tokens, and telemetry reported
  `mode="shadow", outcome="would_move"` plus exact `would_move`.

Both tokenizations matched remote vLLM and both health, attestation, and trust
gauges remained one. A c8 same-app gate split 4/4 with 8/8 success at 388 tok/s
versus 401 for r20. Two reverse-order c16/max256 pairs measured 1,169.8 and
1,214.7 tok/s through r21 versus 1,252.5 and 1,189.2 through r20: 1,192.3
versus 1,220.9 tok/s averages (-2.3%, inside the established shared-box noise
band), with 64/64 successful responses. Production remained r20 and neither
engine restarted. One idle operational snapshot showed 234.2MiB RSS and 146
PIDs for r21 versus 235.0MiB and 146 for r20. The distroless image grew only
14,889 bytes (14,013,729 versus 13,998,840), so the additional controlled
metric dimension has no material deployment footprint.

The pre-existing r20 mixed production/qualification sample at this point held
120 routed requests and 33 admitted pre-route exact lookups: 12 agreements, 21
cold/all-zero decisions, zero `would_move`, and zero aggregate exact token
gain. Because that sample includes synthetic qualification traffic and lacks
the new gain/load-gate breakdown, it is not sufficient for placement
promotion; r21 shadow telemetry is the safe collection mechanism.

The post-merge public image workflow is a separate infrastructure blocker: the
image compiled successfully, then GHCR rejected the push with
`permission_denied: write_package`. Grant the repository package Actions
access and rerun; no source/build repair is indicated by that failure.

## 2026-08-12 — r21 production shadow promotion and replay-window recovery

The public multi-architecture image
`ghcr.io/helixml/ds4-loadbalancer:rust-r21-shadow-policy-718012c` (digest
`sha256:12bb463ad554099e856b3b5a8beb6a23002cdf2d3da96efea57b59f2834d49f3`)
replaced r20 in production with `RJ_EXACT_ROUTE_MODE=shadow`. This was an
LB-only swap: A and B retained their 12:11Z/12:21Z start times and zero restart
counts, so neither engine nor its KV cache was disturbed. `/health` returned
`ok` with 2/2 replicas, both runtime compatibility gauges attested, and the LB
had no error/panic/fatal logs.

The retained publisher histories had grown beyond the old 1,024-batch replay
limit. A 2,048-batch request with the old five-second deadline timed out on B;
raising the fail-closed deadline to 20 seconds recovered 1,051 batches in four
seconds in the isolated canary. During the production roll, overlapping full
replays from the old canary and the new LB initially timed out, and immediate
retries could remain queued behind stale ROUTER/DEALER identities. A direct
privacy-bounded protocol probe established that A's retained 0..1083 history
was intact and contiguous: 1,084 batches, 5,516 `BlockStored` events, and 5,946
indexable main hashes replayed in about one second with no gaps or removals.
After that drain, Rust recovered A's 1,076 retained batches in five seconds;
B independently recovered 1,084 batches in four seconds. Both inventories are
now generation-zero trusted at 5,985/4,963 nodes and
1,532,160/1,270,528 token IDs. The working diagnosis is stale replay-client
backpressure after aborted full requests, not corrupt publisher history. The
entire interval failed closed to approximate routing while `/health` remained
available.

Post-promotion qualification used fresh prompts:

- locality, 2 apps × 2 sessions × 2 turns: 8/8 successful, 71.6% cache hit;
- same-app c12/max128: 12/12, exact 6/6 split, 566 aggregate tok/s;
- aggregate c16/max512: 16/16, 1,343.2 aggregate tok/s;
- exact pre-route: 14 tokenizations, all remote parity matches; policy shadow
  recorded two `kept_agree` and 12 `kept_all_zero`, with no organic
  `would_move` in this small initial sample.

The populated LB used about 301MiB RSS. It retained zero restarts, both engine
health gauges stayed one, and both engine containers remained untouched. The
infra compose update pins r21 plus the qualified 2,048-batch/20-second replay
defaults; r20 is the LB-only rollback. Exact placement remains off until the
organic shadow distribution is large enough and replay cancellation/backpressure
has a deterministic recovery test.

The required real Helix workflow check did not reach inference. The supplied
internal-account credential received HTTP 403 for both the named test app and
`POST /api/v1/sessions/chat`; `/api/v1/users/me` returned 500. This is recorded
as an authentication/control-plane blocker rather than an r21 inference
failure. A current scoped smoke-test credential is still required to close the
end-to-end acceptance gate.

## 2026-08-12 — r22 immediate client-disconnect cancellation

r22 fixes a resource-lifetime gap in the Rust relay. Previously, the detached
upstream relay noticed a closed downstream only when its next chunk reached the
bounded channel. If an engine was silent during prefill or between chunks, its
request and the router's weighted load reservation could survive until that
next read. The relay now selects on `sender.closed()` and the reqwest byte
stream concurrently; downstream closure immediately drops the upstream stream,
which propagates transport cancellation to vLLM. Existing completion, usage,
journal, and error accounting remain unchanged, while
`ds4proxy_client_disconnects_total` increments exactly once.

The local gate passed formatting, strict all-target/all-feature Clippy, release
build, retained Go tests/vet/gofmt, and all **98 Rust tests**. The new loopback
test keeps an upstream response body permanently silent, drops the downstream
body, and proves within one second that the networked upstream body is dropped,
the disconnect metric increments once, and both inflight and weighted load
return to zero.

The isolated node06 image `rust-r22-client-cancel-16704db` then ran against
engine A only. A 4,096-token streaming request became active at 328ms; curl
closed at 2.000s, and the first 2.012s sample showed proxy inflight zero, route
load zero, vLLM running requests zero, and one disconnect. A normal
c8/max128 gate completed 8/8 at 338 tok/s. No production component changed
during the canary.

The public amd64 image (digest
`sha256:df6ff508caf54e09519a0106b6da7c131c76d4609500042644c55c41311e1fb2`)
was then promoted LB-only. Both engines retained their original start times,
container IDs, and zero restart counts. One fresh full-block event per engine
triggered clean 1,186/1,137-batch replays; both inventories became trusted at
6,529/5,071 nodes and 1,671,424/1,298,176 token IDs. The production
cancellation gate again activated engine A, closed the client at 2.000s, and
showed LB inflight/load plus both vLLM running gauges at zero by the first
2.019s sample, with exactly one new disconnect. Normal regressions passed:
c12/max128 completed 12/12 with a 6/6 split at 565 tok/s, and c16/max512
completed 16/16 at 1,354.0 tok/s. The LB and engines retained zero restarts and
`/health` remained `ok` with 2/2 replicas.

A separate, unpromoted replay-retry experiment changed reconnect progress to
mean "authoritative inventory restored" instead of merely "one live event
received," preventing a 250ms full-replay request storm after timeouts. Unit
tests passed, including fresh reconnect identities and bounded exponential
backoff, but live canaries encountered the known publisher-side backlog after
aborted full replays. That work remains isolated from r22 production until the
publisher supports cancellation/chunking or the recovery behavior is proven
deterministically.

## 2026-08-12 — r23 publisher-safe replay recovery and faster build loop

r23 resolves the replay-recovery blocker encountered after r21/r22 inventories
grew beyond 1,024 retained batches. vLLM r34 services replay synchronously on
its publisher thread: one DEALER request receives all retained batches followed
by an explicit end marker. Privacy-bounded framing probes showed that the
pure-Rust `zeromq` 0.6 client handled a 92-batch / 2.7MB tail in 11ms and a
102-batch / 3.0MB tail in 39ms, but a large replay could stop making progress
before the end marker. The same endpoint and request through the mature libzmq
implementation drained all 1,292 batches / 29.9MB in 77ms. This isolated the
failure below MessagePack decoding and exact-index construction.

Commit `c0c2874` retains the async pure-Rust SUB path for live events but moves
the exceptional replay burst to `spawn_blocking` with statically vendored
libzmq. Every attempt uses a fresh DEALER identity, a receive HWM sized for the
bounded response, one monotonic deadline, and zero linger. Framing, topic,
sequence, payload, and size errors are remembered while the worker continues
draining to the end marker, preventing a malformed response from stranding the
single vLLM publisher thread. A receive deadline or socket failure drops the
identity and fails closed. Reconnect backoff resets only after exact inventory
authority is restored, and an undrained timeout receives at least one full
replay-window delay before retry. The local gate passed formatting, strict
all-target/all-feature Clippy, release build, retained Go tests/vet/gofmt, and
all **104 Rust tests**.

The image
`ghcr.io/helixml/ds4-loadbalancer:rust-r23-replay-libzmq-c0c2874` has digest
`sha256:716dec709ffecc78b8b6ebf21ca984ab09dfa316d33bbd8996943cc9d13e53ee`
and a 14,245,839-byte runtime footprint. An isolated node06 canary connected to
both production engines. One 12.7K-token, one-output-token request per engine
was launched concurrently to generate the startup boundary. Both full replays
completed on the first attempt at 1,293 and 1,684 batches; both inventories
became generation-zero trusted at 7,384/6,063 blocks and
1,890,304/1,552,128 token IDs. Populated RSS was 270.3MiB versus 270.4MiB for
r22.

Canary serving gates then passed:

- downstream cancellation: curl closed at 2.013s, and 71ms later proxy
  inflight plus both vLLM running gauges were zero with exactly one new client
  disconnect;
- c12 same-app/max128: 12/12, exact 6/6 split, 562 aggregate tok/s;
- c16/max512: 16/16, 1,397.7 aggregate tok/s.

The public image replaced only the production LB. Engines A/B retained IDs
`2bc90280...` / `c8fd901e...`, their 12:11Z/12:21Z starts, and zero restarts.
One modest concurrent full-block trigger per engine restored 1,332/1,724
batches on the first poll, with both event and trust gauges one. Production
regressions completed 12/12 at a 6/6 split and 556 tok/s, then 16/16 at
1,462.9 tok/s for max512. `/health` remained `ok` with 2/2 replicas and all
three serving containers retained zero restarts. Exact placement remains
non-mutating shadow mode.

The development loop was measured as part of this run. The first local
Bookworm BuildKit image was cold—83.09s including base images, registry
downloads, and every dependency. The unchanged warm build took 2.31s, and the
14.2MB zstd-compressed Docker stream loaded on node06 in 3.80s. This replaces
source upload plus compilation on the live GPU host. `bench/build_transfer.sh`
prints build, transfer, and total wall time; `AGENTS.md` now separates the
2-5s focused Rust loop, the once-per-push full gate, and valid two-engine
crossover work from cache/routing tests that must remain serial.

Verdict: promote r23. It deterministically restores large retained inventories
without changing the serving policy or engine state and closes the replay-
backpressure prerequisite in issue #13. The next implementation priority is
issue #10's production-shaped DSML benchmark/correctness corpus, which becomes
the reusable oracle for the remaining P1 engine, routing, and effort-policy
experiments. The existing Helix credential blocker remains; no claim is made
for a new real-session E2E in this run.

## 2026-08-12 — issue #10 agent protocol corpus and fast CI loop

The first issue #10 slice adds a synthetic, versioned five-case JSONL corpus
and a standard-library-only runner. It covers deterministic non-stream text,
required streamed typed arguments, two parallel calls assembled by index,
automatic streamed tool selection with DSML-leak rejection, and a second pass
over preserved assistant reasoning plus tool history. The assembler accepts
both `arguments` and `input`, reconstructs arbitrary SSE and JSON delta
boundaries, parses typed values without printing them, and resets all state per
request. Eighteen GPU-free tests include deliberately broken split-marker,
typed-argument, and reasoning-history fixtures. Corpus validation plus the
complete Python test suite take about 0.2 seconds wall locally (the test body
itself reports 1-2ms).

Every live record carries the serving image, model revision/config digest,
tokenizer digest, router image, GPU count, official/deterministic sampling,
and controlled case identity. Per-request output is limited to structural
validity, route ordinal, finish/tool counts, usage, first response, streaming
TTFT, mean token interval, and wall time. Summaries add protocol-valid rate,
output/total token rate, cache hit ratio, and successful tasks per GPU-hour.
No completion, reasoning, tool argument, credential, fingerprint, or customer
content enters the artifact.

The first production-LB node06 gate used c1, zero synthetic prefix, and model
revision `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`. The metadata helper now
extracts that exact `--revision` plus the local Docker content IDs for engines
and router, rather than relying on mutable image tags. All 5/5
deterministic cases passed, including two parallel calls, null/boolean/number/
array/object arguments, preserved reasoning history, and automatic streaming
with no DSML fragments. After a corpus warmup, the measured five cases finished
in 2.522s at 163.8 output tok/s and 737.9 total tok/s, with 53.0% aggregate
cache usage, 360.8ms streaming TTFT p95, 2.00ms median mean-ITL, and 892.1
successful tasks/GPU-hour across the eight-GPU box. A separate official
agentic (`temperature=1.0`, `top_p=0.95`) auto+stream regression passed 5/5 in
2.452s: no DSML leak, structured tool calls every time, 366.4ms TTFT p95,
2.00ms median mean-ITL, and 122.0 output tok/s. These are correctness-runner
qualification numbers, not a headline capacity comparison.

A warm c8 development cell then passed 10/10 protocol checks in 1.494s with a
balanced 5/5 upstream split, 841.4ms streaming TTFT p95, 3.73ms median
mean-ITL, 560.4 output tok/s, 2,499.3 total tok/s, 26.5% cache usage, and
3,012.8 successful tasks/GPU-hour. This validates concurrent stream/tool-call
assembly and the runner's aggregate accounting; it is still a one-run smoke,
not the three-run variance-qualified matrix.

Iteration timing was treated as a deliverable. The warm local image path is
already 2-3s plus about 4s to node06; this slice makes protocol failures local
and sub-second. Drone now fans Rust, Go, and Python protocol gates out in
parallel. A cold GitHub-hosted run took 6m08s, compiled test dependencies for
3m11s, then exposed a fixture race: the in-process async ROUTER could be
dropped after enqueueing its end marker but before the blocking libzmq client
drained it. Retaining the fixture until explicit client acknowledgement passed
100/100 focused and 10/10 full local suites. GitHub now uses a dependency-aware
Rust cache, including failed runs, so later no-lockfile iterations do not repay
that cold compile.

The local parallel pre-push gate found a second workflow trap: `/tmp` is a
31GiB memory filesystem and was already full, so a new worktree's separate
Cargo target failed after 4.74s with `ENOSPC` despite 283GiB remaining on the
disk-backed filesystem. Only this task's 298MiB of partial build artifacts was
cleaned. Reusing the canonical checkout target with compiler scratch under
`$HOME/.cache/mini-dynamo-tmp` completed strict Clippy, all 104 tests,
and the release build in 26.32s; Go and protocol lanes independently took
1.59s and 0.12s. `AGENTS.md` now forbids Rust worktrees/build scratch on this
shared tmpfs and documents the shared-target escape hatch.

The full 0/256KiB cold/warm c1/c8/c16 matrix and three-run variance requirement
remain intentionally deferred until the corpus/runner PR is green. This keeps
the shared production box available and avoids spending GPU time before the
correctness oracle and its CI gate are reviewed.

## 2026-08-12 — issue #11 targeted partial-prefill instrumentation

Before any rolling engine restart, the exact pinned r34 binary was queried for
its scheduler contract. It implements `--max-num-partial-prefills` (default 1),
`--max-long-partial-prefills` (default 1), and
`--long-prefill-token-threshold` (default 0, which disables the long-request
cap). The live argv confirms the global 4,096 batched-token budget, 16 sequence
limit, chunked prefill, and async scheduling remain the production baseline.

`mixed_bench.py` now optionally snapshots the direct engine's Prometheus
counters around a cell: request queue/prefill histogram sum+count, prompt
tokens, and preemptions. A 20ms background sampler captures peak running,
waiting, and KV usage. This makes the planned 2/1 partial-prefill experiment
mechanistically testable without relying only on end-to-end TTFT. A tiny
2,245-token prefill plus one 32-token decoder direct-engine smoke completed
2/2 requests, saw two requests running, zero waiting/preemptions, 0.01ms mean
engine queue time, 361.39ms mean prefill time, and 690.7ms decoder TTFT. The
collector's 21 GPU-free tests pass in about 0.2s locally.

The subsequent rolling B-only trial first single-homed production on healthy A
and held the global budget at 4,096. The 1/1/disabled baseline used a fresh
roughly 52K-token prefill beside eight 128-token decoders for three runs in
each arrival order. Prefill-first completed 24/24 decoders at 173.8 aggregate
output tok/s, with 5,083ms median decoder TTFT, 5,135ms median prefill TTFT,
eight requests waiting at peak, 3,573.68ms mean engine queue time, and zero
preemptions. Decode-first completed 24/24 at 146.0 aggregate output tok/s,
833.9ms median decoder TTFT, 5,740ms median prefill TTFT, no waiting, 0.01ms
mean queue time, and zero preemptions. This confirms arrival order creates a
large, directly observable queueing effect under the current scheduler.

The candidate `2/1/2048` cell could not start: the pinned vLLM/DSpark binary
raises `NotImplementedError: Concurrent Partial Prefill is not supported`
during argument validation. It restarted four times before the readiness check
surfaced the failure; no candidate request was served. A remained healthy and
served production throughout. B was immediately recreated from the unmodified
compose recipe, its argv was checked to contain none of the candidate flags,
and the normal two-engine LB configuration was restored after readiness. The
baseline B recreation took 9m28s from container start to `/health`, dominated
by weight load, compilation, KV profiling, and CUDA-graph capture; the LB swap
back to two healthy replicas took under 7s. The equivalent read-only
`EngineArgs._check_feature_supported()` preflight rejected the candidate in
16.5s.

Verdict: do not sweep 1,024/2,048/4,096 on r34—the threshold is inert unless
`max_num_partial_prefills > 1`, and that mode is explicitly unsupported by this
backend. Retain 1/1/disabled. Revisit only after an engine upgrade advertises
concurrent-partial-prefill support; add a fail-fast capability probe before any
future rolling restart so an unsupported flag combination never enters a
restart loop again.

## 2026-08-12 — issue #17 prefix-match-unit capability audit

The exact pinned r34 source and one privacy-bounded 15-second live-event probe
were inspected without restarting either engine. `CacheConfig` exposes
`prefix_match_unit`; for a multi-group cache, the runtime defaults its logical
hash/match unit to the GCD of all effective group block sizes when the flag is
unset. The live B probe observed hybrid group block sizes 256 (main MLA), 64,
64, 4, and 8 tokens. Their GCD is four, so production already matches at a
four-token logical boundary even though its main physical KV blocks are 256
tokens. The probe retained no token IDs or hashes and emitted aggregates only.

An explicit unit must divide every group size. Values 1 or 2 are therefore
syntactically possible, but can recover at most three extra boundary tokens
over the current default while increasing hash/index work by 4x or 2x. Values
above four make matching coarser. No plausible end-to-end benefit clears the
cost of a rolling trial, especially after the adjacent #11 work measured a
9m28s engine recovery cycle.

Verdict: retain the unset/default four-token logical unit and close #17. Reopen
only if an engine release changes the hybrid group layout/default resolution,
or profiling identifies hash matching—not physical KV storage—as a material
bottleneck. Any future audit should repeat the aggregate event probe first;
the unit and group layout are runtime compatibility identity, not an assumed
constant.

## 2026-08-12 — issue #16 response-grounded cache scorecard, first slice

The Rust LB now classifies completed responses from authoritative usage only:
`cold` means zero reported cached prompt tokens, `partial` is greater than zero
but below the reported prompt count, `full` covers the prompt count, and
missing or nonsensical usage is `unknown`. The bounded outcome labels feed a
request counter and, for streams where TTFT is observable, a cache-outcome TTFT
histogram. Existing prompt/cached-token counters remain the token-weighted
view; no prompt, fingerprint, ID, tenant, or session becomes a label.

The focused loop took 4.85s for the first compile, 0.16s for the next test, and
2.07s after adding the proxy recording assertion. The three-lane pre-push gate
ran Rust, Go, and protocol validation concurrently. Strict Clippy rejected an
exact float comparison after 2.04s; after the local fix, all 106 Rust tests,
Clippy, and the release build passed in 23.49s. The independent Go and Python
lanes had already passed in 0.55s and 0.10s, so they were not rerun. This keeps
the critical path at the single Rust release lane rather than summing all three.

This is instrumentation, not yet a cache SLO. The next #16 evidence must
reconcile response-derived totals with native engine counters and run a
fresh-salt working-set sweep before making a 95%+ cache-efficiency claim.

The cached publisher built and transferred r24
`rust-r24-cache-scorecard-bec4110` in 28.36s (22.31s build, 5.98s transfer).
The stateless LB swap reached 2/2 healthy in 1.761s; engines and their KV caches
were untouched. A fresh repeated 7.3K-token streaming prompt produced exactly
one `cold` and one `partial` observation. Cold wall/TTFT were 2.742s/741ms;
the repeated request was 405ms/380ms and reported 7,168 cached tokens. The
token-weighted counters reconciled to 7,168 cached of 14,590 prompt tokens
across the pair. Both requests returned 200, no upstream/client error counter
appeared, and both exact inventories were trusted after one bounded event
trigger per engine. r24 remains the node06 LB candidate/production image.

## 2026-08-12 — issue #16 reconciled working-set runner

`cachebench.py` turns the cache scorecard into a repeatable gate. It generates
only synthetic prefixes, schedules a cold wave across apps before reuse, and
emits content-free request coordinates and summaries. Each cell snapshots the
LB plus both engines and fails closed when response usage, LB prompt/cache and
cache-outcome counters, native prompt/cache counters, native prefix query/hit
counters, or engine request samples differ. `engine_metrics.py` now also
reports cached tokens, prefix queries/hits, and their token hit ratio.
Twenty-eight GPU-free Python tests pass in under 0.1s. The full parallel gate
then passed: Rust/Clippy/106 tests/release in 22.04s, Go in 0.44s, and the
corpus plus Python suite in 0.16s.

The first four-request 8KiB smoke reconciled exactly at 9,552 prompt and 6,912
cached tokens, with zero preemptions and 0.03ms mean queue time. An initial
broader run grouped same-app sessions and accidentally phase-locked every cold
request to round-robin engine A. That was a workload-order artifact: the
runner now round-robins apps before the next session/turn, and a unit test fixes
the coordinate order.

The corrected, fresh-salt 32KiB sweep completed 52/52 requests:

| apps | requests | route split A/B | reuse distance max | token hit | request reuse | TTFT p50/p95 | native queue mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 4/0 | 0 | 72.99% | 75% | 380/1,183ms | 0.04ms |
| 4 | 16 | 8/8 | 3 | 72.99% | 75% | 378/1,239ms | 0.05ms |
| 8 | 32 | 16/16 | 7 | 72.99% | 75% | 375/1,067ms | 0.05ms |

Every cell had zero reconciliation spread and zero preemptions. The aggregate
prompt/cached totals were respectively 36,828/26,880; 147,312/107,520; and
294,624/215,040 tokens. This qualifies counter semantics and the low working-
set regime only; the largest synthetic prefix set was 0.25MiB of source text,
far below either engine's 3.84M-token KV capacity. No 95%+ capacity/SLO claim
is made. The next capacity experiment must increase both app count and prefix
size until evictions or hit degradation become observable, while preserving
the zero-spread contamination gate.

The new per-outcome report was then checked with a second four-app cell. Cold
TTFT was 1,054/1,289ms p50/p95 and partial-hit TTFT was 383/396ms, with an 8/8
route split and zero reconciliation spread. The immediately preceding cell had
one transient 6.26s cold tail that did not repeat and had only 0.05ms native
queue time. Therefore even the low-working-set cold p95 is not yet an SLA;
retain the roadmap's three-run variance requirement.

Iteration follow-up: Cargo's implicit package file set had made Python and
operational-document edits invalidate the local Rust package fingerprint and
pay an unnecessary roughly 18s thin-LTO relink. The crate is not published, so
its manifest now explicitly packages only `src/`, `examples/`, `compat/`, and
the Cargo manifests, with the implicit README disabled. `cargo package
--allow-dirty --list` confirms `bench/` and operational Markdown are absent;
the warm release check after the manifest change took 0.16s. After changing
these experiment/agent documents again, the release check remained warm at
0.15s instead of relinking, proving the intended inner-loop effect.

## 2026-08-12 — issue #16 content-free KV churn telemetry

The fenced consumer already computes how many semantically accepted exact-
index blocks each batch stores and removes, plus accepted generation clears.
The LB now exports those totals by upstream and live/replay source. This adds
no decoding, retention, content-derived label, or routing work. “Removed” is
the metric action rather than “evicted”: vLLM's event proves that a block left
the index but does not encode whether capacity pressure, explicit release, or
another lifecycle event caused it. `cachebench.py` snapshots the live counters
and reports removed/stored block churn alongside native preemptions.

Rust tests cover store, remove, clear, metric registration, and bounded action
labels. The Python parser now supports exact label filtering, and its 29 tests
cover live-churn reporting without upgrading a removal into an eviction claim.
All expected live/replay/action series are initialized to zero at consumer
startup, so a quiet interval is distinguishable from an old or missing metric
family. The final warm gate passed strict Clippy, 109 Rust tests, and the
release build in 1.19s; 30 Python/corpus tests passed in 0.06s and the Go
parity oracle in 0.35s. Building the final r25 image still paid the expected
18.34s Rust relink inside BuildKit; build plus transfer to node06 took 27.71s.

The final `rust-r25-cache-churn-873a201` stateless LB swap took 1.586s and
returned 2/2 healthy replicas with zero restarts. A fresh 32KiB, four-request
smoke then reconciled exactly across response usage, LB counters, and both
native engines: 38,544 prompt tokens, 28,416 cached tokens (73.72%), four
request samples, and zero spread. It observed six accepted live stores, zero
removals, zero clears, zero preemptions, and 0.04ms mean native queue time.
The cold request took 1,049ms TTFT; the three partial hits had 392ms median
TTFT. This validates the counter plumbing and quiet-interval zero series; it
does not yet exercise capacity-driven removal.

## 2026-08-12 — issue #16 cache-capacity boundary and parallel iteration

A 512KiB canary established the experiment cost and scale: each request
rendered to roughly 145–154K prompt tokens, with 15.4s cold TTFT, 1.1s warm
TTFT, 571 accepted live stores, and exact cross-layer reconciliation. Running
the boundary sequentially would leave one TP4 pair idle and take roughly twice
as long, so `cachebench.py` gained a wave-barrier `--concurrency` option. It
runs apps within each session/turn wave concurrently but never starts a reuse
wave before every cold app has completed. A two-app smoke used both engines,
split 2/2, reconciled with zero spread, and completed in 1.50s. The Python
suite is now 31 tests and the release build remained warm at 0.20s after the
benchmark/docs-only edit.

The first fresh 52-app × 512KiB cell used concurrency two and finished in
8m23s. All 104 requests succeeded; usage, LB, and both native engines agreed
exactly at 15,155,148 prompt and 7,565,824 cached tokens, with zero preemptions
and 0.05ms mean queue time. It observed 29,554 stores and 6,077 removals
(20.56% churn), but every second-wave request was still a partial hit. Aggregate
token hit was 49.92%, as expected for one cold and one almost-fully-cached
request per app. This proves removals alone are not an eviction or survival
signal and validates the deliberately conservative metric name.

The next fresh 64-app × 512KiB cell crossed the actual residency cliff. It
completed 128/128 in 20m33s with exact zero-spread reconciliation at 18,644,316
prompt and 4,363,520 cached tokens. The cold wave placed 30 apps on A and 34 on
B (60/68 requests after reuse). All 30 A-side repeats survived as partial hits;
all 34 B-side repeats were cold. Reuse-wave token hit fell to 46.81%; overall
outcomes were 98 cold and 30 partial. Cold TTFT p50/p95 were
20,462/35,038ms versus 836/868ms for partial hits. The cell observed 55,671
stores, 51,429 removals (92.38% churn), zero preemptions, and 3.75s mean queue
time as the overloaded side serialized cold prefills.

Verdict: the cache cliff is sharp and placement-sensitive. A modest 30/34 app
imbalance preserved every reusable prefix on one TP4 pair while the other
thrashed completely. The next router experiment should price persistent KV
residency or cold-app placement balance, not merely instantaneous inflight
load. Repeat the 52/64 cells three times after that candidate; do not define a
95% cache SLO from these single boundary observations.

## 2026-08-12 — issue #13 cold-residency counterfactual

The 64-app cliff motivates a narrow extension to the already fenced exact
pre-route evaluator. For an all-zero lookup only, it snapshots each healthy,
trusted inventory's resident token-ID count under the same generation/revision
checks as exact prefix matching. It reports `would_balance` only when the
approximate choice holds at least one whole prompt more resident token IDs than
the least-occupied replica and that replica passes the existing load-delta
gate. Smaller deltas and excess target load receive explicit bounded outcomes.
The residency delta is a histogram, never an upstream or request identifier.

This path is telemetry-only even if warm-prefix exact placement mode is active:
the decision and candidate order are unchanged. Unit tests prove both shadow
and placement modes cannot move an all-zero request, the one-prompt threshold
holds, and the load gate fails closed. Strict Clippy and all 111 Rust tests pass;
the focused edit/compile/test loop took under four seconds after the first
incremental build.

Before the r26 LB-only roll, the live counters showed 2,075 applied batches on
A and 3,453 on B. The canonical 2,048 replay cap could no longer reconstruct
B from generation zero even though the publisher retains 10,000 batches. The
deployment cap is therefore raised to 8,192, preserving 18% publisher-history
headroom and the existing 20-second fail-closed deadline. This is an LB memory
and recovery-window change only; no engine restart or publisher mutation is
required. After one fresh request triggered each live stream, r26 replayed
3,546 B batches and 3,617 A batches from generation zero. Both inventories
became trusted in 2.923s including the 1.122s trigger requests, well inside the
deadline, while both engines kept their original start times.

Four subsequent fresh 128KiB cold requests remained on the existing
round-robin path and completed successfully. The new shadow evaluator reported
two `kept_all_zero` and two `would_balance` outcomes; the latter represented a
combined 508,672 resident-token delta. Both inventories stayed trusted and the
final exact-index residency was 4,853,248 token IDs on A versus 4,665,856 on B.
This proves the counterfactual sees a production-shaped capacity imbalance
without changing placement. The published r26 image is
`ghcr.io/helixml/mini-dynamo:rust-r26-cold-residency-b4b3b55` at digest
`sha256:ae7dc14c2d19579bb721e475c8a0936b61d49309ea0579ec760c287d9780df8f`;
the registry push reused all but one layer and took 4.21s.

The final public-digest LB-only swap took 1.67s. Both vLLM engine start times
and restart counts remained unchanged, `/health` reported 2/2 healthy, the
container resolved the 8,192 replay limit, and node06's Compose SHA matched
the canonical repository file. A fresh direct request triggered the quiet B
publisher after the first balanced LB trigger reached only A's live event
stream; the final public process replayed 3,637 A and 3,568 B batches and made
both exact inventories trusted. The two-request LB trigger itself succeeded
and split 1/1, but its native-metric reconciliation sampled only one engine's
eventual counters, so it is not claimed as a reconciled benchmark cell.

The post-deploy Helix correctness probe could not reach inference: the
provided internal account authenticated but received HTTP 403 for the
documented test app, and its visible app list was empty. This is an account/app
authorization blocker rather than an LB result; synthetic and direct-engine
gates remain green, but the Helix workflow gate must be repeated with an app
shared to that account.

## 2026-08-12 — issue #16 replica-residency scorecard

The 64-app result required a manual join between route ordinals and raw
upstream-labeled exact-index gauges. The next benchmark slice makes that join
native and content-free: `/health` now nests trust, resident block count, and
resident token count under each existing opaque replica index. It still bases
HTTP readiness only on serving health and never emits upstream addresses,
hashes, or token vectors. `cachebench.py` snapshots these values before and
after each cell, retains signed residency changes, and fails closed to `null`
for old/non-LB endpoints, malformed/missing inventory state, or a replica that
was not trusted at both snapshot boundaries.

The implementation adds one O(1) inventory-stats read per replica per health
call and no request-path work. Focused Rust health tests took 3.21s including
the incremental compile; all 33 Python tests took 0.07s. This should remove the
manual telemetry reconstruction from the three-run 52/64 boundary matrix.

The first live r27 smoke demonstrated why the trust gate matters. One replica
was still reconstructing from retained replay at the initial snapshot, so its
raw inventory grew from zero to 4,626,688 tokens during the cell. That is
recovery, not workload residency. The gate now preserves the start/end values
and trust flags but reports both changes as `null` in this case. The smoke
otherwise completed 4/4, split 2/2, reconciled every usage/counter view with
zero spread, observed zero preemptions, and reached 98.85% reuse-wave token
hits in 5.24s.

A second trusted-boundary smoke completed 2/2 on one sticky replica and again
reconciled with zero spread. It reported that replica's exact inventory moving
from 4,797,696 to 4,779,008 resident tokens (-18,688) while the other remained
at 4,626,688, alongside 37 live stores and 110 live removals. This is the
intended output: it reveals net per-replica residency independently from gross
publisher churn without claiming removals are evictions.

The public `rust-r27-residency-health-48ff0bd` image has digest
`sha256:eceb463dd63954b826076d3eda7b7e4cd2695597c037e2a495fe91d05247a90f`.
Its registry promotion reused all but the changed binary layer and took 4.08s;
the canonical node06 Compose now pins that digest.

The public-digest LB-only swap took 1.55s; both engines again retained their
start times and zero restart counts. A became authoritative after a 3,647-batch
replay. B's first 3,500-plus-batch attempt failed closed as `invalid_replay`,
reconnected, and—because this publisher is quiet until another allocation—
required one more direct cold request before replaying 3,577 batches and
becoming trusted. Serving health remained 2/2 throughout because exact state
is shadow-only. This is a recovery-latency opportunity: a failed replay should
be able to retry its known range after reconnect without waiting for a second
live event, while preserving the current publisher-backpressure protections.

## 2026-08-12 — replay-range retry without a second allocation

The r27 recovery observation is addressed narrowly. When a replay fails after
the consumer has learned its upper sequence, reconnect now discards the prior
generation and re-arms only one bounded complete `0..through` replay. It never
continues a partial nonzero range against cleared state. A range outside the
configured replay limit remains fenced and falls back to waiting for an
authoritative boundary; a failed retry does the same instead of looping.
Retries retain r23's fresh libzmq DEALER identity,
drain-through-validation, timeout floor, and exponential backoff; serving and
approximate routing remain independent.

A real in-process PUB/ROUTER regression sends exactly one live sequence, makes
the first startup replay incomplete, then serves a valid second replay. The
consumer reconnects, requests zero again, and becomes trusted without any
second live message. The focused test plus incremental compile completed in
4.84s. Node06 qualification should reproduce the final public-roll condition:
force one malformed/invalid replay in an isolated mock only, never mutate the
production publisher, then confirm ordinary retained replay still restores
both real inventories.

The first node06 r28 attempt was rolled back in 0.97s after B repeated
`invalid_replay` five times and then hit the 20-second drain deadline. Serving
remained 2/2 and both engines retained their start times and zero restart
counts, but automatic retries were amplifying a persistent validation error.
A read-only replay probe found the root cause: B returned 2,040 event-bearing
batches across sequence 0..3,581 with 1,542 legitimate holes. vLLM increments
the sequence per scheduler step but retains/publishes only steps with KV
events. The old transport incorrectly required every integer in the interval.
It now accepts a sparse replay only when events are strictly increasing,
in-range, and end exactly at `through`; this preserves authoritative no-op
steps while rejecting duplicates, regressions, early tails, and out-of-range
messages. The retry path is also single-shot: another failure returns to the
live-event gate rather than forming a replay storm.

The corrected r28 node-local image then rolled LB-only in 1.00s. One fresh
allocation per engine triggered first-attempt replays of 3,653 A event-bearing
batches and 3,583 B batches; both inventories became trusted with no
`invalid_replay`, reconnect, or retry. Neither engine restarted. A subsequent
2-app/2-session concurrent LB smoke completed 4/4 with a 2/2 split, exact
zero-spread response/LB/native reconciliation, zero preemptions, and 98.45%
reuse-wave token hits in 3.69s. Both exact inventories stayed trusted, and the
r27 scorecard reported signed net residency changes independently for each
replica. This qualifies sparse-sequence validation on the real retained
publisher histories; the retry branch remains a bounded fallback rather than
the normal path.

The public `rust-r28-sparse-replay-0f49a6d` image has digest
`sha256:f7d79cff932bc514b632188b97ab8b48b8495058a05028d80ca43fb793895f74`;
its registry promotion took 9.24s. The canonical Compose pins this tested
digest.

The first public-digest roll found B's sparse transport replay valid but its
index replay failed at the probe's single full-size missing-parent event
(`sequence=3542`, block size 256). Runtime was rolled back to r27 in 1.02s;
serving stayed 2/2 and engines again remained untouched. A child whose parent
was already removed or omitted from the retained/indexable generation cannot
be placed in the radix index. Omitting that child is nevertheless safe: exact
lookup under-estimates cache state and cannot manufacture a false hit. Such
stores now increment the bounded `orphaned_parent` filter reason. True shape,
duplicate-hash, conflicting-path, or capacity errors still fence and clear the
entire inventory. Unit tests distinguish this safe under-estimation from a
structurally inconsistent store.

The r28.1 node-local candidate built in 22.80s and transferred in 6.08s
(28.88s total); its LB-only swap took 0.87s. One fresh 32 KiB allocation per
engine restored both inventories on the first retained replay. A applied its
replay normally; B conservatively filtered two `orphaned_parent` stores and
eight unsupported partial-block stores. Both inventories remained trusted,
there were no invalid-replay retries or reconnects beyond the initial
connections, and both engines retained their start times and zero restart
counts.

The post-replay routed scorecard completed 4/4 requests with a 2/2 replica
split in 1.52s for the two-app cell. Response usage, LB counters, and native
vLLM counters reconciled with zero spread; preemptions stayed at zero; the
reuse wave achieved a 98.88% token hit rate. Both per-replica exact
inventories were trusted at both snapshots. The public
`rust-r28.1-sparse-orphan-7ffc1d0` image has digest
`sha256:1a6c56820991f5fcdf3f6af2bdd0ec867967e9b84f7ce8f61e0985453a7a428f`;
promotion reused all but the binary layer and took 2.84s. The canonical
node06 Compose pins this qualified digest.

The final public-digest LB-only roll took 0.99s and again left both engines'
start times and restart counts unchanged. B restored on its first replay. A's
first replay and the one permitted automatic retry both exceeded the
20-second drain deadline; the consumer then stopped retrying and remained
fail-closed as designed. One subsequent A allocation opened the live-event
gate, and its 3,666-batch replay completed successfully, restoring both
inventories to trusted state. A final public-image scorecard completed 4/4,
split 2/2, reconciled with zero spread and zero preemptions, preserved trusted
inventory boundaries, and reached 98.07% reuse-wave token hits in 1.56s. This
qualifies both the bounded failure path and live-event recovery, while also
leaving replay-drain throughput as a follow-up optimization rather than hiding
it behind unbounded retries.

## 2026-08-12 — repeated 52/64 residency boundary and faster observability

Before spending another long cell on the cache cliff, a matched four-app
512 KiB concurrency check tested whether more host parallelism would shorten
the loop. Concurrency two completed 8/8 in 37.14s with 0.05ms mean native
queue time and 18.15s cold p95. Concurrency four was 13% slower at 42.06s,
introduced 4.35s mean queue time, and raised cold p95 to 40.42s. The existing
c2 wave schedule is therefore the efficient setting: it keeps one long
prefill on each TP4 pair without queueing a second behind it.

The first fresh r28.1 52-app × 512 KiB attempt completed 104/104 in 594.58s,
split 50/54, and reconciled response, LB, and native vLLM counters with zero
spread. All 52 reuse requests remained partial hits with 99.91% reuse-wave
token hits. There were zero preemptions. Live block removals reached 106.02%
of stores, again confirming that gross publisher churn is not itself a
cache-survival measure. Both exact inventories were trusted at both snapshots:
replica 0 changed by -547,072 resident token IDs and replica 1 by +40,704
while reuse still survived.

This is a valid stress cell but not a matched repeat: its prompts averaged
161,818 tokens, 11.0% above the original cell's 145,723. The generator had
repeated the caller-provided salt throughout the entire 512 KiB prefix, so the
new `r29-*` spelling changed tokenizer density on every repetition. The runner
now hashes the salt/app into one fixed-size leading nonce and repeats a fixed
representative payload. Fresh salts still invalidate cache identity at the
first block, but salt spelling can no longer change the bulk token density.
Future boundary runs must first calibrate the corrected generator's reported
prompt count and must compare actual tokens, not the nominal byte size alone.

The corresponding oversized 64-app stress cell completed 128/128 in
1,715.73s with exact zero-spread reconciliation, zero preemptions, and a 60/68
request split. It averaged 161,742 prompt tokens per request, 10.99% above the
original 145,723-token cell. All 64 reuse requests were cold, reuse-wave token
hits were zero, and live removals were 100.19% of stores. Both exact
inventories remained trusted at both snapshots and changed by only -19,456
and -18,944 resident token IDs after the full churn cycle. This usefully
confirms complete thrash above the boundary, but it is explicitly excluded
from the matched 64-app repetition count because of the generator-density
confounder.

Corrected one-app calibration at 512 KiB produced 140,952 initial prompt
tokens, 3.27% below the historical target. Scaling only the fixed payload to
529 KiB produced 145,631 tokens, within 0.063% of the original 145,723-token
mean. The matched repetition therefore uses 529 KiB and records its actual
initial-wave mean; the nominal byte change compensates tokenizer density and
does not enlarge the token working set.

The corrected 52-app cell completed 104/104 in 654.55s with an actual
145,632-token initial mean, a 50/54 request split, zero-spread reconciliation,
and zero preemptions. All 52 reuse requests survived as partial hits with a
99.85% reuse-wave token-hit rate. Both inventories stayed trusted; their
signed changes were +2,560 and +55,296 resident token IDs. The now-joined cold
shadow deltas were 26 `kept_all_zero`, 26 `kept_balance_delta_gate`, zero
`kept_balance_load_gate`, and zero `would_balance`; all 52 reuse decisions
agreed with exact lookup. At this below-cliff working set there is no admitted
cold-residency move to evaluate, so the calibrated 64-app cell remains the
decision point.

Long cells previously emitted nothing until their final JSON record, making
iteration progress dependent on manual SSH and production-wide metric reads.
`cachebench.py --progress-every N` now emits only cell size, bounded completion
and success counts, wave ordinal, and elapsed time to stderr; stdout remains
clean JSONL. The same snapshot now includes zero-safe deltas for exact shadow
agreement and cold-residency `would_balance`, delta-gate, load-gate, and
all-zero outcomes. This directly joins the counterfactual with per-replica
residency without exposing prompts, fingerprints, token vectors, or upstream
addresses. All 35 cache/benchmark Python tests pass.

## 2026-08-13 — issue #32 Infernal Invocation r4 preflight boundary

Parallel upstream, node06, and benchmark-tooling reviews found that issue
#32's r2 target had already been superseded by Infernal Invocation r4. The
candidate is pinned as
`voipmonitor/vllm:infernal-invocation-vllm3226eb7-b12x1584743-fi1ac6942-cu133-torch213-20260812-r4`
at registry digest
`sha256:21f048058375ccf00ea555f37addad326a7ee33bc2b4699ae53370f25af4ecb6`.
It retains the exact node06 model/tokenizer revision but moves to vLLM
0.26.1rc0, B12X 1.2.3, Torch 2.13, CUDA 13.3, and NCCL 2.31.2. The integration
trees remain the immutable identity because their constituent upstream PRs are
not all merged.

No engine or driver was changed. The image is not cached on node06; its
13.69GB compressed / 30.64GB unpacked footprint fits current disk headroom,
and the existing 152GB model snapshot is reusable. Driver 595.84 meets CUDA
13.x minor compatibility but is below CUDA 13.3's corresponding 610.43
driver. The image carries the forward-compat path, but CUDA/CuTe/FlashInfer/
B12X PTX/JIT startup remains an empirical hard gate. The first candidate must
therefore isolate B, keep A on r34, run a disposable GPU compatibility smoke,
force NCCL, and preserve current A16/K5/standard/MNS16/MBT4096/393K/GMU0.975
settings. Custom all-reduce is a later maintenance-window experiment because
node06 lacks the upstream direct-P2P registry configuration.

Benchmark provenance was the first implementation slice. The new one-engine
capture records configured image, local image ID and repo digests,
model/tokenizer revisions and artifact hashes, runtime packages, container
start/restart identity, CPU/NUMA placement, topology hash, an allow-listed
effective serving contract, and a secret-independent argv hash. An optional
upstream receipt is compacted to immutable source trees/packages and hard-fails
bounded image/digest/model/tokenizer/runtime mismatches. It never writes the
raw argv or credential values. Live r34 B capture succeeded and matched its
deployed digest/revisions; a synthetic live-r4 fixture verified against the
immutable upstream receipt. Thirty-eight Python tests pass across the full
benchmark suite.

The next local slice centralizes speculative accounting for direct decode
cells. It reports strict accepted/proposed tokens, proposed and accepted
tokens per speculative step, effective tokens per target step, and bounded
per-position deltas. Target-only, absent, partial, reset, no-draft, and
contaminated intervals remain distinct states. A cell is reconciled only when
native generation-token and finished-request deltas equal client completion
usage and successful request count; acceptance from production cross-traffic
can no longer appear valid silently. Direct requests also require generated
output and authoritative usage before counting as successful. The full Python
suite is now 41 tests.

The calibrated 64-app cell completed 128/128 in 1,634.03s with an actual
145,632-token initial mean, a 62/66 request split, zero-spread reconciliation,
zero preemptions, and trusted inventory boundaries. It reproduced the cliff:
31 reuse requests remained partial hits and 33 were cold, for 48.36%
reuse-wave token hits. Partial TTFT p50/p95 was 841/878ms; cold p50/p95 was
28.27/46.75s. Replica residency changed by +117,760 and -58,880 token IDs,
while live removals reached 99.58% of stores.

The joined counterfactual explains why the current cold-balancing proposal is
not yet a fix. It recorded 35 all-zero decisions, four below the one-prompt
residency-delta threshold, 26 blocked by the existing load-delta gate, and
zero `would_balance`. Under the efficient c2 schedule, the other TP4 pair is
already processing one full-load cold prefill when the residency imbalance is
observable. Removing that gate would trade cache capacity against known queue
isolation; keeping it means the candidate cannot affect this workload. Do not
promote cold-residency placement from this evidence. The next policy slice
must either model projected post-request residency under equal parallel load
or add an admission/capacity budget, and must remain shadow-only until it can
predict the 31/33 survival outcome without collapsing both requests onto one
engine.

A quiet direct r34 B smoke validated the new speculation reconciliation on
real native metrics. One measured 64-token code response reconciled exactly to
64 engine generation tokens and one finished request. Fixed K5 proposed five
tokens per speculative step, accepted 4.077, and delivered 5.077 effective
tokens per target step at 81.54% strict accepted/proposed tokens. Per-position
accepted deltas were 11/11/11/11/9. This is an accounting gate, not a new
performance result; it proves a clean interval is accepted before the r4 A/B.

## 2026-08-13 — Infernal Invocation r4 live canary rejected

The exact r4 registry manifest was pulled in 313.95s. Its manifest digest is
`sha256:21f048058375ccf00ea555f37addad326a7ee33bc2b4699ae53370f25af4ecb6`;
the manifest config digest is the receipt's historical Docker image ID,
`sha256:b0cac4ef4037ed8880809df87c14ddc592ef234d59499864e1468448eb928cbf`.
Docker 29's containerd image store reports the manifest descriptor as `.Id`,
so identity capture now records and verifies descriptor and config digests
separately. The live process verified against the immutable upstream receipt,
including model/tokenizer revision and observed runtime packages.

The pull exposed a disk-safety boundary: root fell from 57GB free to 14GB
(97% used). Three exact, unused historical inference images were removed
(`vllm-openai:latest`, `ds4-flash:upstream-84cc882-sm120`, and the June DS4 v7
image), recovering 44GB and returning root to 58-59GB free / 85% used. Live
r34, r4, the Helix runner, and all load-balancer rollback images were retained.

Production was single-homed on r34 A before B changed. A first LB recreate
failed closed because one upstream was paired with two KV live/replay
endpoints; it was corrected in under a minute with matching A-only endpoint
lists. The reusable canary overlay now documents this cardinality requirement.
The exact image passed a one-GPU CUDA 13.3 / Torch 2.13 FP16 matmul on driver
595.84. The real B startup completed in 12m51s with NCCL 2.31.2/PyNCCL, A16,
fixed probabilistic K5, standard rejection, graph96, 393216 context, MBT4096,
GMU0.975, and no offload. It exposed 4,198,887 GPU KV tokens, 9.3% above
r34's approximately 3.843M.

The first smoke and first six-cell matrix were rejected because the inference
JIT monitor found ten late Triton/CuTeDSL compilations. With the persistent
75MB r4 cache populated, the repeated matrix had zero JIT, CUDA, NCCL, OOM,
Xid, or traceback markers. Every measured request and native engine interval
reconciled exactly:

| workload | c | r34 tok/s | r4 tok/s | delta | r34 TTFT ms | r4 TTFT ms |
|---|---:|---:|---:|---:|---:|---:|
| code | 1 | 236.4 | 232.4 | -1.7% | 342.4 | 345.0 |
| code | 8 | 736.4 | 641.1 | -12.9% | 851.7 | 759.0 |
| code | 16 | 1110.0 | 902.0 | -18.7% | 1031.8 | 820.0 |
| prose | 1 | 165.6 | 141.0 | -14.9% | 334.2 | 344.5 |
| prose | 8 | 547.1 | 471.9 | -13.7% | 858.3 | 754.2 |
| prose | 16 | 758.7 | 716.4 | -5.6% | 1055.1 | 814.0 |

The high-concurrency TTFT reduction and larger KV pool are useful, but matched
throughput regressed. More importantly, the production-shaped agent corpus
rejected r4 independently of performance. Its deterministic parallel-required
tool case emitted the requested two calls but leaked a DSML marker into
response content (4/5 valid). Its seeded temperature-1 profile also failed the
same case with three malformed/non-unique calls (4/5 valid). The adjacent r34
deterministic control passed 5/5 cold and 5/5 warm with the same model revision
and corpus. No response content or tool arguments were retained.

Verdict: reject r4 for node06 and do not spend another engine roll on MBT8192
or MTP0 until the deterministic DSML leak is fixed upstream. B was recreated
from the exact r34 control; production remained on A during its warm start.
The r4 image and versioned JIT cache remain available for a fixed successor.
The rollback smoke reconciled 64 client/engine tokens and one finished request;
the dual-homed LB then returned 2/2 healthy. B's fresh KV publisher became
authoritative after a direct 8K-token seed (32 blocks / 8,192 token IDs). A's
long-lived replay history was already too old for the new LB generation and
remained fenced, so exact routing safely stayed shadow-only. Do not restart A
for telemetry; this is a production reproduction of the snapshot/tree-dump
recovery gap already tracked in the KV-event roadmap.

## 2026-08-13 — fail-fast candidate gate and retained-replay boundary

The rejected r4 ordering was unnecessarily expensive: its deterministic
five-case agent corpus was already a hard correctness stop, but the first
qualification paid the 204-request code/prose matrix (154 measured requests
plus 50 warmups) before that oracle ran. `candidate_gate.py` now makes the
ordering executable. It binds the engine metadata/optional verified receipt,
container image and lifetime, agent provenance, model, and hashes of every
invoked runner into one plan. The ordered stages are a five-request
deterministic direct-engine correctness smoke, a one-run code/prose c8 scout,
and the existing full c1/c8/c16 matrix. A failed child, container restart,
identity drift, late JIT compilation, CUDA/NCCL/OOM/Xid/traceback/fatal marker,
or unreadable log interval stops the run before the next stage. Resume skips a
green stage only under identical candidate and plan hashes.

The journal persists no command, environment, credential, prompt, response,
reasoning, tool arguments, or container log. It records bounded status classes,
hashes and byte counts for privacy-safe child artifacts/log intervals, process
identity, and stage timing; benchmark JSONL artifacts retain mode 0600 beneath
a mode-0700 directory. `engine_matrix.sh` now accepts bounded workload,
concurrency, and run lists for scouts and emits per-cell plus total wall time
without changing its default matrix.

Eight focused unit tests cover ordering, agent fail-fast behavior, runtime
markers, process restart fencing, candidate/plan-bound resume, metadata
matching, journal privacy, and the real secret-free Docker inspect format. The
first live preflight found that Docker's Go template prints a literal `\\t`
unless the argument contains a real tab; identity therefore failed closed in
0.10s before any request. After the test-backed fix, an idle direct r34 B smoke
passed 5/5 protocol cases in 2.99s wall (2.731s child wall), with no runtime
marker, zero engine restart, and load back at zero. The same journal resumed in
0.09s without issuing GPU work. This is a workflow result, not a new engine
performance claim.

The same read-only node06 audit sharpened the remaining exact-KV recovery
boundary. A's r34 replay endpoint still retained a complete generation from
sequence 0 through 9,392: 8,380 sparse event-bearing messages and 408,572,558
serialized bytes, delivered by the publisher in roughly 0.2s. The current
8,192 fence correctly declines it. Raising the limit alone is unsafe on a host
with only about 8.5GiB available because the current transport collects every
decoded batch before applying it. The next router slice is a streaming full
replay into a scratch exact inventory followed by end/cursor validation and an
atomic swap. That recovers histories still inside vLLM's 10,000-step window;
Dynamo-style worker snapshot/tree-dump remains necessary after zero ages out.

## 2026-08-13 — r31 streaming full replay recovers long-lived A

Commit `23abc26` changes only full replay ranges that start at sequence zero.
The blocking ZMQ worker now validates and folds each decoded batch directly
into a private `FullReplayStage`; the trusted inventory is not visible or
mutated until the requested end/cursor is complete and the stage is committed
atomically. Invalid transport, index, capacity, or boundary state discards the
entire scratch generation and leaves the engine fenced. Nonzero gap replay
retains the existing bounded vector path. Unit tests cover invisibility before
commit, successful atomic replacement, failed-stage discard, transport fold,
and the consumer's failed-startup/reconnect path. Review then found and closed
two additional boundedness gaps: a dropped async replay now wakes its libzmq
worker within 50ms instead of retaining scratch state until the deadline, and
filtered cache-group metadata shares the exact index's node-count capacity.
The strict local Rust gate passed 119 tests, Clippy with warnings denied,
formatting, and a locked release build.

The LB-only image
`ghcr.io/helixml/ds4-loadbalancer:rust-r31-streaming-replay-23abc26`
(`sha256:f3a4a730f7c1bcd3d35382e81677bb39ed5943b15dac8e4a49f4e478ec6031a6`)
was built locally and loaded onto node06 in 29.38s total (23.42s build, 5.96s
transfer). The first diagnostic used the new 10,000-message limit but stopped
its observation after 60s and rolled the LB back automatically; both engines
remained untouched and healthy. A read-only tail probe then confirmed that the
publisher delivered sequences 9,300–9,392 in 83.9ms, narrowing the uncertainty
to full decode/index construction rather than replay availability.

The repeated canary recovered both exact inventories in roughly six seconds.
A applied 5,610 replay batches containing 69,262 stores and 32,220 removals,
ending trusted at 36,612 resident blocks / 9,372,672 token IDs. Fresh B applied
19 batches and ended at 59 blocks / 15,104 token IDs. Sampled LB RSS peaked at
427,184,128 bytes (407MiB) and host available memory never fell below
8,891,994,112 bytes (8.28GiB). Both engines retained restart count zero. A
post-recovery request through the LB returned HTTP 200 in 171ms and health
remained 2/2 with both exact generations trusted.

The review-hardened image
`ghcr.io/helixml/mini-dynamo:rust-r31-streaming-replay-99da044`
(`sha256:5c560e5b8a56c8ff40f43b17baff33edb53eab5b4610d00292e26967ed2b750b`)
was built and transferred under an equivalent staging tag in 28.30s total
(22.38s build, 5.92s transfer), then published byte-identically to the public
package above. Its LB-only final canary retained the qualified 10,000/20s
settings, re-established both exact inventories two seconds after the direct
event triggers, and left both engine restart counts at zero.

Verdict: promote the streaming replay path and set node06's deployment replay
limit to the publisher's 10,000-step retention. Keep the existing 20-second
timeout: the temporary 180-second value was diagnostic only and measured replay
does not justify slowing failure detection. Exact placement remains shadow-only.
Histories whose sequence zero has aged out still require a Dynamo-style
snapshot/tree-dump recovery protocol.

## 2026-08-13 — r32 session-stable exact-placement canary

r32 replaces the global placement switch with deterministic HMAC-SHA256
admission over one bounded `X-Session-ID`. The percentage is expressed in
basis points, zero is an instant rollback, and missing, duplicate, empty, or
oversized headers fail closed to shadow. The session header is removed before
both initial and failover dispatch. The secret has a redacted `Debug`
representation and its value is absent from logs, metrics, journals, and
Compose. Cohort
assignment happens at ingress before tokenization and inventory gates, avoiding
success-biased denominators. A current-health check is now atomic with load
reservation, closing the route-to-dispatch window for replicas already fenced
by probes.

Journal v4 records only a typed bounded cohort, the original approximate
choice, and the actually served choice. Offline replay remains valid for
approximate alpha/cap counterfactuals and can filter canary cohorts, while
observed cache/TTFT attribution follows the served engine. Review caught both
the pre-exact snapshot requirement and a previously free-form journal string
before deployment. Local gates passed 126 Rust tests, 52 benchmark tests,
strict all-feature Clippy, Go parity/vet/formatting, a locked release build,
and Compose validation. HMAC coverage includes standard short- and long-key
vectors plus a domain-separated cohort golden.

The LB-only staging image was built locally and transferred in 3.9 seconds;
no engine was recreated. With placement at 10,000 basis points, four fresh
32,768-token forced-warm requests produced two `moved` and two `kept_agree`
decisions. All four were served by warm A with 32,768 cached tokens. The
negative control omitted `X-Session-ID`: telemetry recorded
`missing_session` and `mode="shadow", outcome="would_move"`, while the request
remained on cold B with zero cached tokens. Recreating only the LB with
placement plus zero basis points recorded `disabled` and again preserved the
approximate cold route. This proves both useful correction and the rollback
path without admitting ordinary traffic.

Repeated LB canaries also exposed a new replay-scale boundary. Long-lived A
had reached sequence 9,485; its 9,426 event-bearing batch replay timed out
undrained at 20 seconds, then recovered authoritatively once inside a 60-second
window at 20,335 resident blocks / 5,205,760 token IDs. B recovered to 871
blocks / 222,976 token IDs. The timeout remains fail-closed and affects only
shadow inventory restoration. Later promotion rolls below show that this was
not a stable bound near the publisher's 10,000-step retention edge. Both
engines remained healthy with
restart count zero throughout. Production was returned to the public r31
image in shadow mode, 2/2 healthy and 2/2 exact trusted; the next LB promotion
can use r32 after its public package is available.

The byte-identical qualified image was published manually after the repository
`GITHUB_TOKEN` again received GHCR `write_package` denial despite an otherwise
green main quality job. The public artifact is
`ghcr.io/helixml/mini-dynamo:rust-r32-exact-canary-4c63eed` at
`sha256:77f287741188277825abddb9fa684e39fe54e91ca4bdbe86b17b8fb9e02ed0df`.
The Compose default is promoted to that immutable digest in shadow mode; the
percentage remains zero and no canary key is stored in either repository.

The public-image promotion reproduced an important limit: A's full replay
timed out undrained twice at 60 seconds before a final capped 180-second
attempt restored both inventories near the end of its window. A finished at
19,517 blocks / 4,996,352 token IDs and B at 909 / 232,704; health remained
2/2 and engine restart counts stayed zero. The default is temporarily 180
seconds because exact state remains fail-closed shadow telemetry, but this is
not considered a scalable fix. The next recovery work must use a publisher
snapshot/tree dump or another compact authoritative transfer rather than
replaying roughly 9,500 scheduler steps through the live ROUTER protocol.

## 2026-08-13 — r33 replay attribution and snapshot protocol decision

A read-only production audit resolved the main uncertainty left by r32. A's
successful startup reconstruction consumed 9,506 event-bearing batches and
about 483MB of LB network input, then committed 19,517 resident blocks /
4,996,352 token IDs. Across the eleven-minute observation the LB cgroup used
only 6.45 CPU-seconds, peaked near 610MB, and showed zero throttling, OOM,
memory pressure, or lingering socket queues. Docker events prove that the old
LB had exited before its replacement started. Rust decode/index work, final
inventory swap, host pressure, and overlapping consumers therefore cannot
explain the minute-scale replay wall time.

The pinned vLLM publisher services replay synchronously on its single Python
publisher thread with one blocking ROUTER send per retained batch. It cannot
publish live events while that loop runs and exposes no cancellation request.
This makes publisher delivery / ZeroMQ backpressure the leading diagnosis.
r33 adds privacy-safe replay profiles for total wall, request-to-first-frame,
post-first-frame stream wall, receive wait, maximum receive gap, decode, fold,
commit, wire/payload bytes, and requested/tail/message progress. Unlike the old
success-only batch histogram, partial progress is retained under a timeout.
The absolute deadline now begins at worker entry rather than after request
send, so the configured limit cannot silently become connect timeout plus
replay timeout. Unit tests cover delayed first frame, timed-out partial
progress, fold time, tail accounting, stale-profile clearing, and timeout
metric export. The strict local Rust gate passed 127 tests and all-feature
Clippy; Go and 52 Python benchmark tests also passed. The release build took
19.38s, Go gate 0.41s, and Python gate 0.13s.

Primary-source protocol review found that bare vLLM has only PUB live events
and bounded ROUTER replay from an eight-byte starting sequence through an end
marker; it has no initial-sync snapshot. Dynamo's `LocalKvIndexer` provides the
correct recovery shape: an event-range request can return an authoritative
`TreeDump`, real-event watermark, and reset scope when requested history is too
old. A direct wire implementation is not possible yet because Dynamo's tree
dump contains block hashes while ramjet's forward radix index is keyed by
exact token slices. The selected incremental design is a long-lived per-engine
companion that consumes the existing r34 stream, keeps a bounded memory-only
block-digest index, and serves an atomic dump plus engine incarnation and
watermark. An LB subscribes live before loading the dump, drains and validates
the tail, then swaps atomically. This avoids engine restarts and removes LB
recovery time from vLLM's growing scheduler-event ring. The first offline gate
is the captured 36,612-block / 9.37M-token shape with a target below three
seconds and bounded RSS, followed by shadow comparison against the raw-token
index.

The LB-only node06 roll then produced decisive phase data. One bounded direct
seed per engine triggered late-subscriber recovery. B replayed 69 batches /
3,793,913 payload bytes in 137ms: 101ms to first frame, 34ms decode, 0.84ms
fold, and 0.04ms commit. A received 5,500 requested batches / 254,487,816
payload bytes, spent only 2.12s decoding and 0.16s folding, then stopped
receiving for one 177.52s maximum gap and failed closed at 180.04s. No tail
batches arrived. Both engines remained restart-zero and serving health stayed
2/2; B became exact-trusted and A remained correctly fenced in shadow mode.

Verdict: stop tuning replay timeouts and do not issue another full-history
probe against the production publisher. The measured 98.7% receive-wait share
and 177.52s gap prove synchronous publisher/HOL behavior strongly enough that
a no-op-fold replay would add production pressure without changing the design
decision. Build the snapshot companion behind shadow/fail-closed gates;
separately require a fixed Infernal successor to pass GPU-free DSML/parser and
C128A stride gates before spending another engine warm start on issue #32.

PR #40 merged as `afdd3ed`. The byte-identical node-qualified image was
published as `ghcr.io/helixml/mini-dynamo:rust-r33-replay-profile-afdd3ed` at
`sha256:26f7a30fb5523be5b8fdecc251545a33580eb9b4fb8c66eba4b512de7a32052f`.
The canonical and infra-mirror Compose defaults are pinned to that digest.
The already-running local candidate has the same manifest and was deliberately
not recreated after publication: doing so would trigger another synchronous
full-history replay against A without changing serving bytes or policy.

Operational follow-up found that A's one permitted automatic retry also timed
out after another 180.03s, with cumulative decode/fold still only 4.37s/0.32s
and cumulative maximum receive gaps 355.03s. The consumer then stopped the
immediate retry chain and returned to live observation, but any later live A
event could request `0..current` again while the configured 10,000-step limit
claimed that range was recoverable. The node06 default is therefore restored
to 8,192. A sequence beyond that bound now stays fenced/observe-only without
opening replay, while younger B histories remain recoverable. Exact placement
is shadow with zero canary basis points, so this reduces publisher pressure
without changing request routing.

The public r33 image was recreated once with the 8,192 limit and reached 2/2
serving health after the normal startup socket transition. One 256-repeat /
one-output-token direct seed per engine proved the boundary: A stayed fenced
and emitted no replay-duration series or replay reconnect, while B completed
its short replay and became trusted at 926 blocks / 237,056 token IDs. Both
engine restart counts remained zero. This is the final full-replay transport
experiment; further recovery work proceeds through issue #41's snapshot
companion and captured-shape mock gates.

## 2026-08-13 — issue #41 compact snapshot foundation

The first snapshot slice stays entirely GPU-free. A versioned named-MessagePack
contract carries an exact engine incarnation, real event watermark, reset
scope, digest algorithm/key identity, indexed and filtered group geometry, BFS
block records, redundant capacity declaration, and an opaque-body SHA-256
corruption check. Decode bounds the frame/payload, verifies the checksum before
the body, validates the expected incarnation/reset/digest before records, and
returns only a fully validated private body. Every error and reason label is
static and content-free. Cancellation is checked between phases and per record;
schema, checksum, capacity, group, parent order, cross-group, incarnation, and
contract failures never return partial state. SHA-256 is deliberately only a
corruption guard in this prototype. Production UDS sessions require an
authenticated, permission-restricted handshake and HMAC before accepting a
snapshot as authoritative.

The companion and LB use per-block commitments, not cumulative prefix hashes:
parent ordinals provide path scope and the LB hashes each request block once.
A separate arena-backed digest-index prototype retains no raw token vector,
uses a 256-bit SHA-256 commitment split into primary/guard halves, preserves
opaque engine hashes only for parent/removal identity, and poisons a compact
edge on any detected commitment/identity conflict. Seven tests cover exact
prefixes, branches, variable geometries, removal/reinsert, lookup budgets, and
forced primary/full collisions. This is computational exactness under a
cryptographic commitment; it is not information-theoretic equality after raw
tokens are discarded, so production remains shadow-only until golden parity
with the current raw-token index passes.

The captured node06 shape uses 36,612 resident blocks / 9,372,672 logical
source token IDs. Its snapshot is 5,710,914 bytes, encodes in 10.34ms, decodes
and fully validates in 10.79ms, averages 8.29ms across ten repeated decodes,
and peaks at 27,672KiB standalone RSS. This clears the issue's three-second
gate by roughly two orders of magnitude before index construction. The digest
prototype stores 65,536 commitment bytes instead of 2,097,152 raw token bytes
for a 2,048-block/524,288-token chain (32x smaller); build is 1.96ms and a full
path lookup averages 1.36ms across 100 runs, with 7,468KiB peak RSS.

Lifecycle decision: keep lookups LB-local. A companion UDS is lifecycle-only:
subscribe live, transfer snapshot plus watermark, stream strictly-newer deltas,
emit a caught-up fence, then let the LB atomically swap local digest state.
This adds no IPC/queueing failure mode to TTFT. One independently pinned
long-lived companion owns both per-engine states; missing companion state
fences exact routing while approximate serving continues. It binds engine
incarnation with the existing compatibility attestation plus engine
`process_start_time_seconds`, never mounts Docker's socket, and never retries
an unrecoverable same-incarnation bootstrap storm. Next: production digest
module/interface parity, snapshot-to-index benchmark, authenticated UDS
handshake, actor bootstrap, then a shadow-only node06 rollout with no engine
restart.

## 2026-08-13 — issue #41 production digest index and differential gate

The prototype is now a bounded production module, still disconnected from the
serving path. Its canonical commitment is HMAC-SHA256 over a versioned domain,
little-endian `u32` token count, and little-endian `u32` token IDs. The owned
32-byte secret is neither cloneable nor serializable, debug output is redacted,
and snapshots carry only its domain-separated key identity. RFC 4231 and fixed
wire goldens pin the implementation. Primary/guard halves preserve compact
radix lookup while every detected commitment or external-identity collision
poisons the edge until the whole generation is discarded.

Snapshot schema v2 adds `present` so a removed parent with live descendants
round-trips without losing the exact index's reinsert behavior. Import accepts
only a full-engine snapshot with exactly one indexed group until multi-group
overlap semantics are defined. It preserves the prior index on key, scope,
shape, capacity, cancellation, or record failure, bounds retained tombstone
hash memory, and preserves bytes/signed/unsigned external-hash identity.
Snapshot SHA-256 remains only corruption detection: authenticated UDS session
binding plus incarnation and monotonic-watermark freshness are still hard
preconditions for authority.

The public differential oracle ran 32 deterministic seeds x 1,000 mutations,
with two or more queries after every mutation, plus explicit variable-geometry,
opaque-hash, parent tombstone, and reinsert cases. Raw `ExactKvIndex` and
`DigestKvIndex` matches and normalized resident statistics were identical;
there were zero digest overclaims.

Matched release measurements on the development host:

- 316 blocks / 80,896 tokens: raw lookup 50.534us, digest lookup 235.350us
  (4.66x); raw build 0.254ms, digest build 0.331ms.
- 2,048 blocks / 524,288 tokens: digest lookup 1.529ms.
- 36,612-block / 9,372,672-token captured-shape snapshot: digest-index import
  13.063ms and 1,171,584 commitment bytes.
- Separate fresh-process 15,168-block / 3,883,008-token builds: raw exact RSS
  delta 21,548KiB, digest RSS delta 8,124KiB (37.7% of raw); build 13.022ms
  versus 17.066ms.

All CPU gates passed: 80K <=250us and <=5x raw, 524K <=2ms, snapshot import
<=100ms, and digest RSS <=60% of raw. This confirms the intended trade: much
smaller recoverable state with modest additional lookup CPU, not faster HTTP
or prefix lookup. No node06 process, container, or engine was changed. Next is
the authenticated companion session/tail lifecycle and a shadow-only gate of
at least 100,000 revision-stable comparisons before any placement use.

## 2026-08-13 — issue #41 authenticated snapshot exchange and tail fence

The next GPU-free slice closes the replay/mix-and-match boundary without
wiring any socket or serving behavior. A separate 32-byte session-auth key now
authenticates a fixed-width client hello before a companion may do snapshot
work. The response uses a fixed binary envelope; declared total, metadata, and
payload lengths are checked against aligned 32MiB/131,072-record limits, then
the exact borrowed prefix, named-MessagePack metadata, and snapshot bytes are
HMAC-authenticated before any response field is deserialized or payload copied.
This prevents attacker-controlled pre-auth owned-vector allocation. Response
metadata binds the fresh challenge, independently observed exact engine
incarnation, exact 32-byte block-digest key identity, monotonic real-event
watermark, companion generation, checksum, type, direction, version, and
lengths. The decoded snapshot is opaque and exposes read-only accessors; no
ordinary caller can manufacture authenticated snapshot state.

The lifecycle fence also separates the engine's sparse real-event watermark
from the companion's dense authenticated delivery sequence. vLLM advances its
sequence with scheduler steps but retains only event-producing steps, so strict
`+1` on the real sequence would incorrectly fence healthy sparse streams.
Instead the snapshot is delivery item zero; authenticated tail delivery must
be dense while real watermarks need only increase. Opaque tail, caught-up, and
identity frames have no public constructors until their authenticated decoder
lands. Incarnation/key/generation changes are checked before duplicate
handling and immediately revoke Ready; gaps, regressions, overflow, disconnect,
cancellation, unsupported reset scope, or caught-up mismatch are terminal
content-free fences.

Eight exchange tests cover authenticated hello/round-trip, wrong keys,
metadata/payload tamper, malicious u32/u64 lengths, stale floors, identity and
challenge mixups, truncation/trailing bytes, version/type/direction, domain
separation, and redaction. Eleven lifecycle tests cover sparse 1,000 -> 9,000
-> 100,000 real watermarks, dense delivery gaps/duplicates, watermark
regression, identity changes before duplicates, exact caught-up, resets,
disconnect/overflow/cancellation, and sequence overflow. An integration test
runs authenticated response -> bounded snapshot decode -> private digest-index
build -> lifecycle CatchingUp transition. Strict all-target Clippy is green.

This remains intentionally unwired. Production still requires UDS
`SO_PEERCRED`, fixed distinct UIDs/shared GID/socket permissions, separate
read-only secret files, authenticated tail/control decoding, absolute IO and
bootstrap deadlines, bounded clients/queues, atomic tail catch-up/swap,
metrics, and failure tests. No node06 process, container, or engine changed.

## 2026-08-13 — issue #41 authenticated Unix exchange and tail wire

The third GPU-free slice puts the authenticated snapshot protocol on a real
one-request Unix stream without taking ownership of pathname lifecycle. Both
client and server verify Linux peer UIDs through `SO_PEERCRED` before sending or
reading protocol bytes. One absolute timeout covers connect, authenticated
hello, snapshot production, I/O, and decode. Responses are bounded with a
max+1 read, malformed/truncated exchanges fail content-free, and dropping the
client drops the server's pending producer future immediately. The transport
does no path lookup, chmod, bind, rename, or unlink; those operations remain in
the future companion-owned listener where directory and inode invariants can be
enforced together.

Tail and control frames now use fixed authenticated binary envelopes. Their
ephemeral HMAC key is derived from the separate snapshot-session secret and is
bound to the fresh session challenge, companion generation, and direction.
Every MAC covers schema/type/direction, message and delivery sequences, sparse
real-event watermark, exact engine incarnation, digest-key identity,
generation, lengths, and payload. Authentication and bounds checks precede
MessagePack identity decode and payload copying. Replay, direction/session
mixups, tamper, gaps, and identity changes fail closed. An authenticated payload
is released only after the lifecycle accepts that exact delivery; any later
payload decode or private-index application error has an explicit terminal
`application_failed` fence and can never publish the partially updated
generation.

The warm focused gate completed in 3.4 seconds: seven Unix transport tests, nine
tail-wire tests, and twenty filtered tail/lifecycle tests all passed. Coverage
includes success, wrong peer UID/key, truncation, max+1 oversize detection,
single-deadline timeout, dropped-client cancellation, full authenticated-region
tamper, replay, sparse real watermarks, key derivation separation, redaction,
and application failure. This is still not connected to the proxy or node06.
The next slice is the safe socket/listener lifecycle plus bounded companion
actor and atomic private-index catch-up/swap; only after offline fault/load
tests pass should it be deployed shadow-only.

## 2026-08-13 — issue #41 filesystem boundary and atomic publication actor

Four isolated CPU tracks were integrated behind the authenticated exchange.
The verifier is now the sole production constructor of an opaque prepared
generation: it cross-checks outer and inner incarnation, digest identity,
watermark, and full-engine scope, builds the digest index privately, and returns
the already-accepted CatchingUp lifecycle with that exact index. The actor no
longer accepts a caller-supplied reset scope or arbitrary ready index. Three
integration tests reject outer/inner watermark mismatch, partial reset scope,
and a wrong digest secret before private state escapes.

Secret loading is synchronous startup-only and accepts exactly 32 raw bytes.
It walks an absolute normalized ancestor chain, rejects symlinks and unsafe
writers, requires the expected owner, regular file, one link, safe mode, and
matching pre-open/opened/post-open device+inode, reads at most 33 bytes, and
clears its temporary buffer. Seven tests cover valid loading, short/long/
newline/hex inputs, target/parent symlinks, unsafe modes, hard links,
non-regular files, owner policy, relative paths, and redaction.

Socket publication requires an absolute symlink-free companion-owned parent
that is not group/world writable. It binds a unique private Unix socket, sets
0660, publishes with an atomic no-clobber hard link, records device+inode, and
removes only that same socket inode. A pre-existing file, directory, symlink,
or socket is preserved; this deliberately requires a fresh runtime directory
after an unclean companion exit rather than guessing that a socket is stale.
Six real Linux tests cover connectivity/mode, all pre-existing target kinds,
unsafe parents, ownership/path policy, idempotent cleanup, and replacement
inode preservation.

The deterministic single-owner actor has a hard two-session ceiling and a
bounded tail queue per private replacement. Same-identity catch-up preserves
the published index; authenticated identity/key/generation changes revoke it
immediately. Tail application occurs only inside actor-owned state, application
failure and queue overflow fence only a private replacement, caught-up swaps
the whole index atomically, and monotonically allocated session epochs prevent
an old disconnect from revoking a newer publication. Thirteen focused tests
cover those race orderings, including prepared-identity mismatch and invalid
owner transitions. Focused actor/integration/Clippy validation completed in
5.8 seconds after the API review correction.

This is still offline: there is no runtime accept loop, long-lived tail stream,
KV delta decoder/application adapter, metrics, container service, or proxy
publication consumer yet. No node06 process changed. The next gate wires those
pieces under absolute deadlines and bounded cancellation, then exercises two
fast clients, a stalled third/slow reader, overflow, disconnect, and late CPU
completion before any shadow deployment.

The first PR #48 Drone attempt ran two identical cold Rust lanes concurrently
(`push` and `pull_request`) after the local 29.5-second and GitHub full Rust
gates had passed. An exact cold reproduction found one root-sensitive test
assertion: with a deliberately wrong expected UID, a non-root run rejects the
parent first as `UntrustedParent`, while Drone's root-owned directory remains a
trusted ancestor and the root-owned target is then rejected as
`UnexpectedOwner`. Both are the intended fail-closed result; the test now
accepts either content-free policy rejection. The reproduction also passed the
new Linux socket tests in 46.5 seconds and all Go/Python container gates.

To remove avoidable CI contention independent of that test correction, Drone
now runs feature work once for PRs targeting `main` and again only for the
post-merge `main` push. Its redundant release build was removed: the required
local pre-push gate still builds release, and GitHub builds the published
release container on `main`. Drone continues to enforce format, strict Clippy,
all Rust tests, Go parity/vet/format, and Python protocol tests.

## 2026-08-13 — issue #41 bounded runtime supervision and KV deltas

The first runtime slice remains transport-composable and offline. A Tokio Unix
listener supervisor owns a hard two-permit semaphore and never waits for a slot
inside the accept loop: a third accepted connection is dropped immediately, so
a slow client cannot stop admission or another client. Each handler receives
the same absolute deadline that encloses its future. Completion, failure,
panic, timeout, and watch-based shutdown all drop the owned stream and release
the permit. Four real Unix tests prove two-client isolation, stalled-hello
timeout and slot reuse, immediate third-client capacity rejection, and shutdown
cancellation; the focused supervisor plus strict Clippy gate took 10.2 seconds.

The actor callback now has a bounded digest-delta adapter. It decodes the exact
vLLM MessagePack batch contract, selects only the configured data-parallel rank
and cache group, local/GPU state, known main-attention stores, and unnamespaced
events, then applies store/remove/rank-scoped clear directly to actor-owned
digest state. Decode or index failure clears the whole index even when an
earlier event in the same batch succeeded; the actor then fences/discards that
generation, so partial overclaims cannot survive. Seven tests cover shaped
store/remove/clear, mixed and unsupported groups, malformed/wire bounds, a
capacity failure after partial mutation, wrong-rank clear, and content-free
errors. The warm focused delta gate is below one second after compilation.

This is not yet a runnable companion. The remaining runtime joins are distinct:
an LB-side authenticated consumer connecting the one-shot snapshot, long-lived
tail decoder, actor, and delta adapter; and companion-side production behind the
accepted-stream supervisor. Cancellation must reach bounded CPU work on both
sides. Metrics/config and Compose sandbox must land before an offline two-client
end-to-end fault test or node06 shadow trial. No production state changed.

## 2026-08-13 — issue #41 companion config and bounded observability

The companion's startup contract is now typed and off by default. Serve mode
requires distinct non-root companion/client UIDs, normalized absolute socket
and secret paths, and one matched live/replay endpoint pair per engine. Every
client, queue, deadline, frame, decoded-batch, and event count is bounded before
any listener or network work begins. Custom debug output reports only typed
state and presence/cardinality, never socket paths, secret paths, or endpoint
hosts.

The Prometheus surface is likewise content-free and pre-initialized. Its only
labels are fixed engine/client slots and closed enums. It records readiness,
active lifecycle states, terminal session outcomes and capacity rejection,
snapshot prepare/decode/apply/catch-up time and bytes, decoded tail batches and
events, fences/discards, identity changes, and published generation/index/token
counts. Protocol keys, hashes, incarnations, paths, endpoints, request/session
identities, and arbitrary error strings cannot create labels. Focused config
and metric tests cover safe defaults, all validation boundaries, debug
redaction, fixed cardinality, zero-valued series, and typed updates.

This remains library-only and off by default. It does not bind a listener,
export the collectors through the production metrics endpoint, change Compose,
or deploy to node06. The authenticated session join, sandbox, offline fault
matrix, and shadow comparison gate remain outstanding.

## 2026-08-13 — issue #41 authenticated LB snapshot consumer

The LB/client half of the runtime now consumes an already-connected Unix
stream under one absolute deadline. It verifies `SO_PEERCRED` before sending an
authenticated hello, reads a length-bounded authenticated snapshot, and builds
the private digest index on a cancellation-aware blocking worker. Authenticated
tail frames are read concurrently and queued by the actor during the build;
their dense delivery sequence is checked independently of sparse real vLLM
watermarks. The generation becomes visible only after exact caught-up.

A synchronous guard fences the actor epoch and signals blocking work whenever
the future returns or is dropped. Six real Unix-pair tests cover sparse happy
publication followed by authenticated disconnect, malformed tail MAC, delivery
gap, stale generation before actor admission, EOF revocation, and task-abort
revocation. The full Rust test suite and strict Clippy pass.

This is not deployed or connected to routing. The next runtime joins are an
outbound connect/reconnect owner with fresh challenge generation and reuse
prevention, plus companion/server snapshot and tail production behind the
separate accepted-stream supervisor. The offline fault matrix must still add
explicit deadline, oversized/truncated framing, slow-build cancellation,
two-session replacement, live store/remove after publication, and coordinated
incarnation/key rollover cases before node06 shadowing.

## 2026-08-13 — issue #41 companion snapshot/tail producer

The companion/server protocol half now fits directly behind the bounded Unix
accept supervisor. It checks peer credentials and authenticates the fixed hello
before source work, establishes bounded live-tail capture before starting the
snapshot build, emits one authenticated length-framed snapshot without relying
on EOF, and derives the companion-to-router tail key for the remaining stream.
Tail message/delivery sequencing is dense while real engine watermarks may be
sparse. Identity rollover sends an authenticated fencing control and ends the
session.

The engine-independent source interface returns owned snapshot work, exposes a
bounded publisher with async backpressure plus non-blocking `try_send`, and
receives cancellation. Split read/write halves detect client EOF while the
snapshot or tail source is pending. One supervisor-provided absolute deadline
also bounds slow writes; no engine or global lock is held across serialization
or I/O. Seven real Unix tests cover the full snapshot/event/caught-up/live-
event/disconnect sequence, bad hello and peer gating, immediate client-drop
cancellation, queue/payload bounds, slow-reader backpressure, pending-build
deadline, and identity rollover. Focused test runtime is 0.12 seconds.

This remains an offline library seam. A concrete long-lived vLLM index source,
outbound LB reconnect/challenge owner, runtime command, and shadow-only wiring
are still required before the sandbox can use real images or node06 can run it.

## 2026-08-13 — issue #41 adversarial LB consumer matrix

Nine public-API Unix-stream integration tests now cover absolute-deadline
revocation after publication; oversized snapshot and tail prefixes rejected
before body allocation/read; truncated snapshot and tail frames; abort during a
60,000-record, greater-than-8MiB private build; same-identity two-session
replacement with stale-disconnect isolation; generation rollover and republish;
authenticated vLLM-shaped live store/remove mutation; and content-safe
error/debug/reason output. No runtime bug was found.

The warm test body takes about 1.6 seconds. The intentionally large
cancellation fixture peaks around 1.1–1.3GiB RSS, so keep it in the full gate
rather than duplicating it across parallel local loops.

## 2026-08-13 — issue #41 outbound reconnect and rolling handoff

The LB now has a transport owner around the authenticated consumer. It
revalidates the normalized, trusted-parent socket path before every Unix
connect, generates 256-bit challenges from the OS random source, retries a
collision at most sixteen times, and retains a bounded 65,536-entry FIFO reuse
ledger. A process restart does not persist the ledger; 256-bit OS randomness is
the freshness guarantee across restarts. One absolute deadline spans path
validation, connect, and consumption. Failures use half-to-full jittered bounded
exponential backoff, and shutdown drops the consumer future immediately.

Normal reconnects are serial. A capacity-one explicit replacement command is
the only path that overlaps two sessions: same-identity publication remains
available while the new session catches up, then the owner observes a new
published actor epoch and drops the old future. A failed replacement retains
the old session. Seven focused tests cover connect failure/backoff/recovery,
connected-session deadline, prompt shutdown, distinct challenges across
reconnect, republish, explicit caught-up handoff, collision-ledger eviction,
and jitter bounds. Focused test runtime is 0.04 seconds.

This stays outside approximate serving and is not wired into proxy startup.
The 2ms publication poll should eventually become an actor notification, and
refreshed expected engine incarnation remains a control-plane responsibility.

## 2026-08-13 — issue #41 off-by-default companion runtime coordinator

The library runtime now composes typed companion configuration, Prometheus
collectors, hardened 32-byte secret loading, safe bind-last socket publication,
the two-client supervisor, authenticated producer, bounded shutdown drain, and
inode-safe cleanup. Off mode returns before requiring a source or touching the
filesystem. Serve-mode startup validates and constructs every fallible object
before publishing the socket; readiness clears and the exact inode is removed
after normal exit, supervisor error, or bounded shutdown.

The current hello does not carry an engine selector, so the coordinator accepts
exactly one configured source and fails closed otherwise. It also uses the
stricter of snapshot and tail-idle durations as the producer's single absolute
session deadline; separate phase semantics remain future work. The supervisor
currently erases typed handler failures, so aggregate failures map to one closed
`application` metric reason rather than an arbitrary error label.

Four focused tests cover off mode without source/filesystem state, post-bind
supervisor failure cleanup, bounded shutdown cleanup, and terminal/capacity
report mapping. The full Rust suite and strict Clippy pass. This is still not a
CLI command and changes neither ordinary LB startup nor node06.

## 2026-08-13 — issue #41 true offline stack and captured-shape gate

The public modules now run together in one offline lifecycle harness: hardened
socket bind/publication and inode guard, two-client supervisor, authenticated
producer, reconnect owner, consumer, actor, and digest index. It covers initial
publication, live store/remove, rolling replacement, LB owner restart, companion
shutdown/socket cleanup/restart, identity rollover, and leak-free teardown. Two
authenticated slow readers hold both slots while a third is rejected. Ten runs
passed 20/20; the focused body is about 0.07 seconds.

At the captured 36,612-record / 9,372,672-token shape, the snapshot is 6,040,438
bytes and authenticated response 6,040,952 bytes. Measured locally: encode
11.509ms, decode 12.543ms, repeated decode 8.750ms, wire encode 6.961ms, wire
decode 7.519ms, private rebuild 22.355ms, total process wall 0.15s, and about
58MiB RSS/HWM. This clears the sub-3s offline gate with wide margin.

## 2026-08-13 — issue #41 long-lived companion digest source

The concrete engine-neutral source owns one bounded digest index across LB
session churn. Full replay is staged privately and committed atomically;
sessions are registered under the same boundary lock before the index is cloned,
while breadth-first export and MessagePack encoding run off-lock. Live batches
reuse the already-qualified bounded vLLM payload for authenticated tails. The
source supports at most two subscribers, drops only a slow or cancelled
subscriber, and leaves the long-lived index running when an LB disconnects.
Payloads are shared `Bytes`; every session now has both an entry bound and an
aggregate queued-byte semaphore (16MiB default, 64MiB maximum), plus at most one
separately frame-bounded in-flight payload. Byte overflow and rebuild signal
out-of-band cancellation that the producer prioritizes over queued events and
socket writes. Concrete Unix tests prove both paths close within 250ms without
draining a queued stale frame, and reservation permits return on dequeue/drop.

Replay disorder, digest-index failure, transport authority loss, rebuild, or an
attested engine-incarnation change fences all sessions, clears authority, and
advances the generation. vLLM watermarks are sparse, so strictly increasing
forward jumps are valid here; the process-level replay fence must distinguish
omitted scheduler steps from lost event batches. Focused tests cover boundary
ordering, cancellation isolation, slow-reader backpressure, two-client capacity,
sparse watermarks with explicit rebuild/recovery, incarnation rollover, and a
full-engine clear.

This remains offline. The next seam is a process-level owner that constructs
`ZmqKvEventSource`, subscribes live before replay, drives complete sparse replay
and live ingestion across reconnects, and refreshes the authenticated engine
incarnation. It is not yet a CLI command, Compose source, shadow consumer, or
node06 deployment.

The remaining atomic `DigestKvIndex` clone is synchronous under the source lock.
Ten release repetitions measured a 36,612-record single clone at 7.66ms median
and two serialized starts at 22.99ms wall; 131,072 records measured 28.45ms and
82.27ms. Real authenticated one/two-session captured-shape paths measured
38.96/50.94ms median with roughly 58/83-89MiB peak RSS; maximum-shape paths took
140.94/192.67ms and roughly 196/286-312MiB. These clear the 3s recovery gate but
do not meet a sub-10ms ingestion pause target. Instrument clone duration before
shadow and prefer immutable/COW generation ownership if that p99 is required.

The runtime readiness surface now follows the exact source rather than socket
publication. A conservative trait default reports unknown/not-ready; the
concrete source exposes replay, building, ready, and fenced phases plus bounded
watermark-presence, indexed-block, and active-session gauges. Runtime polling is
25ms with missed ticks skipped. `listening` and `source_ready` remain distinct,
while the existing operational `ready` is their conjunction and returns to zero
when the listener exits even if the in-memory source remains authoritative.

## 2026-08-13 — Dynamo, Kimi-K3, and DwarfStar upstream refresh

Primary-source refresh found Dynamo v1.3.1 as the newest stable release and
`v1.4.0-kimi-k3-dev.1` as an explicitly non-QA-gated preview. Dynamo v1.3's
router direction now includes a standalone selection service, branch-sharded KV
indexing, a compressed concurrent radix tree, topology-aware routing, separated
chat/tool/reasoning parsers, and offline trace replay. Its standalone router
exposes `best_worker_id` plus `get_overlap_scores`, including device, pinned-host,
disk, and shared-cache tiers. The actionable node06 lesson is to keep exact
inventory and counterfactual overlap observable independently of request proxying;
branch sharding is not justified for two engines until measured lock/index cost
requires it.

The Kimi-K3 Dynamo preview targets aggregated and disaggregated TP8 GB300 / TP16
GB200 deployments and explicitly does not cover RTX PRO 6000. K3 itself is a
2.8T-parameter hybrid KDA/Gated-MLA model with a one-million-token context, so
this refresh does not change the existing node06 feasibility rejection. Its
applicable lessons remain model-aware cache geometry, request-class budgets,
failure-bounded affinity, and strict frontend parser/reasoning/tool parity.

DwarfStar's current native agent treats the rendered conversation and saved KV
state as one session truth, persists complete KV sessions to disk, keeps tool
syntax native to the model, and can rebuild a stripped session by prefilling its
saved rendered text. This supports the current companion/session direction but
does not make its local GGUF cache format compatible with vLLM. The next
persistent-tier experiment should therefore prove engine-rendered-token parity,
session snapshot/rebuild correctness, and output parity before measuring NVMe
recovery benefit. No node06 state changed during this refresh.

Sources inspected: [Dynamo v1.3.1 release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.3.1),
[Dynamo v1.3.0 router release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.3.0),
[standalone router contract](https://github.com/ai-dynamo/dynamo/blob/main/components/src/dynamo/router/README.md),
[Dynamo Kimi-K3 preview](https://github.com/ai-dynamo/dynamo/releases/tag/v1.4.0-kimi-k3-dev.1),
[Kimi-K3](https://github.com/MoonshotAI/Kimi-K3), and
[DwarfStar](https://github.com/antirez/ds4).

## 2026-08-13 — r43 companion phase and tail-idle deadlines

The temporary producer-wide absolute session deadline is split at the wire
phase boundary. One absolute snapshot timeout now includes authenticated hello,
source start/build, response authentication, and the complete snapshot write.
After the response, every dequeued tail event receives a fresh bounded write
budget and every successful write starts a fresh tail-wait budget. Healthy live
progress can continue beyond the snapshot deadline; silence and a client that
stops reading remain bounded. Client EOF, source revocation, and supervisor
shutdown are still selected ahead of timer and data work.

The companion runtime uses the supervisor's handler-managed mode. This removes
only the accidental total lifetime: admission remains capped at two clients,
tail queues remain bounded by entries and bytes, wire frames retain size caps,
and both bootstrap and each idle/write interval have finite validated budgets.
Tokio paused-time tests cover slow snapshot expiry, tail-idle expiry, and two
progress events spanning six snapshot budgets. Real Unix tests cover immediate
client disconnect, a blocked multi-megabyte tail write, byte-overflow
revocation, and shutdown cancellation. This is library-only; no node06 or
Compose state changed.

The integrated local gate passed 274 library tests plus 31 integration tests
and all doc-test targets in 25.56s, strict all-target/all-feature Clippy in 4.67s, Go
test/vet/format parity in 1.17s, and 52 Python protocol tests plus corpus
validation in 0.22s. The first release build took 67.03s because this isolated
disk-backed worktree had a cold release target; after keeping Tokio's paused-
time support dev-only, the narrower production-feature rebuild took 33.97s.
The focused warm producer suite took 5.9s including its crate rebuild.

## 2026-08-13 — r43 process-level per-engine KV owner

The library-only owner now constructs a fresh subscribed transport per engine,
uses the first live batch as the authoritative replay watermark, streams sparse
full replay directly into generation-guarded private digest state, and then
applies buffered/new live batches. Transport disconnect, replay/apply failure,
task abort, explicit authority loss, and an attested incarnation change fence
the source and every snapshot session before retry. Reconnect uses bounded
backoff; repeated connection failures do not churn an already-fenced source.
Observer events expose only closed reasons and bounded replay profiles.

Independent integration review rejected two initially green behaviors. First,
replaying only through the last pre-disconnect watermark could miss events
published before the new SUB socket existed and falsely restore authority. A
silent reconnect now remains fenced until a fresh live watermark arrives.
Second, incremental replay returned a `Vec<SequencedBatch>` whose theoretical
retention was `replay_limit * max_payload_bytes`. Until the source has a
transactional bounded gap stage, every detected gap now fences immediately and
streams a full private replay through the triggering live watermark. Existing
SUB delivery remains installed, while the replay ROUTER's bounded post-watermark
tail is folded into the same private generation before publication; later SUB
delivery deduplicates against that final watermark. This closes the interval in
which libzmq is draining and the async SUB receiver is not polled. A third guard
makes an already-created clean replay stage idempotent so a source apply failure
and its owner retry spend only one companion generation.

Focused tests use both injected transports and real TCP ZMQ. They cover sparse
startup/full replay, a live gap/full rebuild, live delivery buffered during
replay, disconnect remaining fenced without a new watermark, reconnect replay,
authority loss/refresh, stalled replay cancellation, task-abort fencing,
stale blocking-worker generation rejection, and connection-failure generation
stability. The full integrated gate passed 284 library tests plus 31
integration/E2E tests, strict Clippy, Go parity, 52 Python tests, the five-case
agent corpus, and a 25.72s warm release build. This remains off-path: there is
no CLI, Compose, runtime, or node06 change yet.

## 2026-08-13 — Infernal r4 C128A source-lock preflight

The immutable Infernal r4 vLLM source was reconstructed GPU-free from base
`ce5f50f6d01b02336c4207f11277fd7bedacb4d6` and its locked integration patch.
The computed tree exactly matched the public receipt's
`3226eb7ff642702908f502a2402f9d083d16511c`. The relevant source blobs are now
pinned by `bench/infernal_c128a_preflight.py`, together with the r4 image,
Docker recipe, integration-patch, and vLLM #51318 head identities. Reports are
limited to public hashes, booleans, and closed reason codes; source, paths, and
request data are never emitted.

The upstream #51318 patch does not apply verbatim because r4 PR 289 refactored
the same batch-dependent expression into `get_c128a_active_topk_width`. Its
semantic port is nevertheless one production assignment: use the already
preallocated `self.c128a_max_compressed` row capacity and pass that same value
to the build kernel. Against the reconstructed source, baseline mode accepted
the exact r4 blobs, candidate mode rejected r4 with
`layout_batch_dependent`, and candidate mode accepted the semantic port. The
gate also proves that CUDA-graph capture selects `max_model_len` and that the
capacity is allocated from `max_model_len`, so it fails closed if either side
of the invariant moves. Nine focused unit tests passed in 0.004s. No image was
built or pushed and node06 was not touched. A packaged successor still needs
the retained parser fixtures before any GPU smoke.
## 2026-08-13 — Infernal r4 parser source reconstruction and GPU-free gate

The Infernal r4 receipt was reconstructed without touching node06. The exact
composition is Docker source `0040f0af0670d0e5bb0f6bea6ee7cd2de2990b01`,
vLLM base `ce5f50f6d01b02336c4207f11277fd7bedacb4d6`, integration-patch SHA256
`dec8963846acbd52dd76500900286fa596da83cafbe1abbc55a8b190e16b8279`, and
result tree `3226eb7ff642702908f502a2402f9d083d16511c`. Applying the immutable
release patch to that base and running `git write-tree` reproduced the receipt's
result tree exactly. The probe's deterministic V4 candidate-surface identity
for r4 is
`sha256:149a52d9d606899a47adb55f460de22ab06eee1d00e4c1e68e5065efeab3ade3`;
it includes every V4 runtime file modified by #49117, including the shared
parser engine and tool-property helper even though the lightweight streaming
fixture stubs their heavyweight dependencies.
The image tested in issue #32 was
`voipmonitor/vllm:infernal-invocation-vllm3226eb7-b12x1584743-fi1ac6942-cu133-torch213-20260812-r4`
at registry digest
`sha256:21f048058375ccf00ea555f37addad326a7ee33bc2b4699ae53370f25af4ecb6`.

Upstream vLLM PR #49117 head
`7ef0ae2480799e95fb7cb801a8105c1db2585164` was compared from its base
`34bb795ff3efee6cc08c9dd104deceefff2c4d55`. Its DeepSeek V4-only delta
applies cleanly to four source files and `deepseek_v4.py`. There is one small
source conflict in `streaming_parser_engine.py`: retain both r4's projected
skip-state cleanup and #49117's recovery-hold abort. The V4 test file conflicts
only because r4's duplicate-closer regression and #49117's new recovery suite
were inserted at the same location; retain both. R4's duplicate-closer
transition itself is orthogonal and applied cleanly.

A new stdlib-only probe imports the actual composed `deepseek_v4_config` and
`StreamingParserEngine`, without torch, a vLLM environment, or GPUs. Seven
synthetic cases cover wrapped and orphan parallel calls, split markers,
undeclared tools, `tool_choice=none`, and the malformed `toolcalls` opener from
vLLM #51914. The immutable r4 source matched its profile in 0.04 seconds:
orphan parallel output produced zero calls and leaked DSML. R4 plus #49117 also
matched its profile in 0.04 seconds: both orphan calls were recovered with no
content leak, including split markers, while undeclared and suppressed calls
remained content.

#49117 is necessary but not sufficient for #51914. Given
`<｜DSML｜toolcalls><｜DSML｜invoke ...>`, it recovers the valid declared invokes
but emits the malformed opener as content, so the agent correctness gate still
fails. The minimal adjacent patch should hold that exact malformed opener and
suppress it only after a following orphan invoke validates against a tool
declared by the request; otherwise it must replay the prefix and invoke
byte-for-byte as content. Two literal terminals combining the malformed opener
and following invoke prefix (inline and LF-separated) can reuse #49117's hold
without changing the engine: that three-constant/two-transition prototype made
all seven `complete` cases pass in 0.05 seconds, including split chunks. Its
V4 candidate-surface identity is
`sha256:29c4307be05c78bfde1fbc043cc9189de66b85817a19e33b17eb76104319bbef`.
The
committed `complete` fixture profile encodes this remaining gate.

Issue #48089 should not receive a parser workaround. Its concurrency-dependent,
no-tools, and non-streaming corruption is now attributed to the C128A FULL-graph
row-stride defect tracked by vLLM #51318. A parser can fail closed on corrupt
markup but cannot repair arbitrary KV/graph output. The exact issue #32 live
response cannot be replayed byte-for-byte because the privacy-bounded journal
correctly retained only structural outcomes; the synthetic fixtures reproduce
the parser shapes, not production content.

## 2026-08-13 — r44 stable observe-only owner for old engine history

The process owner now treats history older than its bounded replay window as a
stable fenced state on the already-installed live subscription. This matters
for node06 engine A: a newly started companion can encounter a current sequence
beyond its 8,192-event recovery budget. Retrying the transport for every new
event cannot recover missing history and would churn connections, companion
generations, and logs while remaining unable to route exactly.

On startup, over-limit events now advance only the private fence's observation
watermark. After an over-limit live gap, the source and all sessions are fenced
once, then the same behavior applies. Neither case requests replay, applies
partial index state, reconnects, or reports ready. A genuine
`AllBlocksCleared` event on that subscription resets and publishes an empty
authoritative boundary; an attested incarnation change still takes the normal
fresh-authority path. The replay-too-large rebuild reason remains visible as a
closed, content-free observer value.

Two async lifecycle tests cover startup at sequence 10 with a replay limit of
2 and a ready source receiving a gap from 0 to 4. In each case another ordinary
event causes zero reconnects, zero replay requests, and zero generation churn;
the following clear restores readiness on the original connection. The full
library suite passed 286/286 tests in 0.68 seconds. This is still library-only;
node06, images, and production Compose were not changed.

## 2026-08-13 — dual per-engine companion Compose/security harness

The standalone offline companion contract now follows the runtime's deliberate
one-source limit with one process and authority domain per engine. The explicit
profile renders four fixture-only services: companion/client A and
companion/client B. A normal render still selects zero. The two domains use
different companion UIDs (12001/12003), host-tmpfs runtime directories, Unix
socket paths, root-owned 32-byte session-secret inodes, fixture subpaths,
healthchecks, and engine labels. The future LB fixtures retain UID 12002 and
only the shared numeric GID 12000 crosses the domain boundary. Synthetic fixture
directories are per-engine and read-only.

The semantic validator rejects networking or ports, host IPC/PID namespaces,
GPU/device access, privileged mode/capabilities, Docker socket or broad host
mounts, writable client roots, implicit host-path creation, cross-engine
runtime/secret visibility, peer socket names in commands or healthchecks, and
service dependencies that would couple readiness. Its authority projection is
keyed to each validated companion/client/socket tuple: with A failed and B
healthy, only B remains authoritative; the reverse holds independently. It
cannot substitute one engine's state through the other socket.

Local Docker Compose 5.0.0 rendered the explicit profile and passed the
validator; the default `config --services` output contained zero lines. Six
GPU-free mutation tests passed in under 1ms. A real disposable `/run` tmpfs
preflight passed exact UID/GID/mode/link/size/inode checks for both domains, and
an intentionally aliased runtime directory failed closed before metadata
validation. The disposable files and directories were removed afterward. This
changes no production Compose, executable, image, or node06 state; reserved
`.invalid` images keep the harness non-startable by default.

## 2026-08-13 — source-locked Infernal r5 correctness overlay

A build-only successor overlay was prepared from the exact rejected r4 image
digest and source tree without building an image, contacting node06, or changing
the canonical Compose deployment. The full-index patch changes exactly six
allowlisted Python files: the DeepSeek V4 sparse-MLA metadata builder, its V4
parser, and four shared parser-engine/helper files required by the V4-only port.
It contains the semantic r4 adaptation of vLLM #51318, the V4 runtime subset of
#49117, and the conservative inline/LF malformed-wrapper extension for #51914;
it does not contain the V3.2 parser delta.

The resulting vLLM tree is
`0eb3d442a49b78d194903d37fbff6dd86140e420`, the overlay patch SHA256 is
`603673eb721df372cd5807097deea7d1605d100ee3fa88c87a52c45c002cf553`,
and the complete parser-source identity is
`sha256:29c4307be05c78bfde1fbc043cc9189de66b85817a19e33b17eb76104319bbef`.
The image recipe rejects any base whose staged source is not the exact r4 tree,
checks the patch and resulting tree, proves imports resolve from that staged
checkout, and moves every inherited JIT/autotune cache to revision-specific
fingerprint
`cu133-torch213-vllm0eb3d442a4-b12x1584743fd9-lmcacheccccdfc37f`.

The end-to-end source gate took 1.15s and passed the baseline and candidate
C128A invariants, all seven parser cases, and syntax compilation of all six
changed sources. The normal wrapped-parallel fixture has identical r4 and
complete-profile expectations. Six focused overlay tests took 0.032s; the
canonical+overlay Compose render also passed and retained the base mounts while
replacing only the candidate image and revision-specific cache targets.
Verdict: the immutable source/build input is ready for an explicitly authorized
local image build. It remains unqualified for node06 until a built digest passes
the existing runtime source, corruption smoke, deterministic agent, and c8 scout
boundaries.

## 2026-08-13 — Infernal r5 embedded-index build preflight fix

The first real thin-overlay build on node06 failed closed in 7.14 seconds
before producing an image or allocating a GPU. The r4 source checkout's six
candidate blobs exactly matched its staged index, but Docker layer extraction
left their Git stat-cache entries stale. `git diff-files` therefore reported
them modified with an unknown worktree object, and `git apply --index` refused
the otherwise valid full-index patch with `does not match index`.

The recipe now refreshes the index stat cache for exactly the six allowlisted
paths after verifying the base tree and patch digest, then retains the stronger
`apply --index` behavior and exact candidate-tree check. A disposable container
against the immutable r4 digest proved all six refreshes, applications, and the
resulting `0eb3d442...` tree. The focused contract test locks the refresh list to
the manifest allowlist. No production container, Compose service, or GPU state
changed during the rejected build.

After the refresh fix, the same node06 build completed in 16.25 seconds and
produced the local immutable image ID
`sha256:1f3a54246d5ecdb1bae53360b89881b629921b557c44e739c0034b373fa21d26`.
Its labels report base digest `21f048...`, candidate tree `0eb3d442...`, parser
identity `29c4307b...`, patch `603673eb...`, and the expected revision-specific
cache fingerprint. A separate network-isolated, no-GPU container rechecked the
Git tree and imported `vllm.parser.deepseek_v4` from the staged source path.
Root remained at 58GB free / 85% used, and the LB plus both r34 engines retained
their prior uptime. The image is local-only and still must pass the corruption
smoke and deterministic agent gate before B may serve a measured request.

## 2026-08-13 — Infernal r5 direct-engine correctness rejection

Production was first single-homed on unchanged r34 A and verified 1/1 healthy.
The exact local candidate image
`sha256:1f3a54246d5ecdb1bae53360b89881b629921b557c44e739c0034b373fa21d26`
then replaced only B. Its effective argv matched the prior r4 canary contract:
A16/K5 probabilistic-standard, TP4, graph96, MNS16, MBT4096, 393,216 context,
GMU0.975, and the native KV publisher. B reached API-ready in 12m32s with zero
restarts, OOM, CUDA, NCCL, Xid, traceback, or fatal markers during startup.
Startup populated only the new `vllm0eb3d442a4` JIT namespace.

The fail-fast direct candidate gate stopped in 7.70s after its first stage. Five
deterministic agent cases completed, but only three were protocol-valid:

| case | result | structural failure |
|---|---|---|
| text non-stream | pass | — |
| typed required stream | reject | two calls instead of one; one argument was invalid JSON |
| parallel required stream | reject | three calls instead of two; `engine` was duplicated |
| auto-tool DSML stream | pass | — |
| reasoning/tool history | pass | — |

The same bounded log interval also contained a late JIT marker, so performance
would have required a warm rerun even if correctness passed. Correctness is the
independent hard stop: the C128A and synthetic parser fixes do not make this
model/runtime composition agent-safe. No c8 scout, six-cell matrix, LB route,
or Helix workflow was attempted. B was immediately recreated from canonical
r34 while production remained on A; the local candidate image and privacy-safe
gate journal were retained for diagnosis. The next Infernal successor must add
goldens for real model-emitted extra calls and malformed arguments rather than
only wrapper/orphan parser fixtures.

The rollback B became API-ready on canonical r34 without a restart. Direct
`/health` and `/v1/models` probes returned 200, and a deterministic 32-token
smoke stopped normally with reconciled usage (88 prompt + 24 completion = 112
total tokens). Its rollback interval contained zero CUDA, NCCL, OOM, Xid,
traceback, or fatal markers. The load balancer was then recreated from the
canonical dual-upstream Compose: `/health` reported 2/2 healthy, both
`ds4proxy_upstream_up` gauges were one, and both A and B resolved to r34 image
ID `sha256:820181fbbc975cd5291c411cda9771d58fecee1636d916f508f47230df20592b`
with zero restarts. The candidate remained unserved throughout.

## 2026-08-13 — immutable upstream audit after Infernal r5 rejection

A read-only public refresh at `2026-08-13T07:04:44Z` found no newer Infernal
candidate. Docker Hub still exposed only r2, r3, and r4; r4 remained
`sha256:21f048058375ccf00ea555f37addad326a7ee33bc2b4699ae53370f25af4ecb6`.
The [DS4 runbook at `999653a8`](https://github.com/local-inference-lab/rtx6kpro/blob/999653a839121bca58ef46ebdf9743fb3a9284f8/models/deepseek-v4-flash.md)
still selected r4, the [container repository at `1429cb30`](https://github.com/local-inference-lab/blackwell-llm-docker/commit/1429cb3010be38e68bcaa069322bc0a587db452f)
still ended at its r4 qualification receipt, and the Infernal vLLM branch was
unchanged at [`ce5f50f6`](https://github.com/local-inference-lab/vllm/commit/ce5f50f6d01b02336c4207f11277fd7bedacb4d6).

The two relevant upstream fixes also remained unmerged. vLLM
[#49117](https://github.com/vllm-project/vllm/pull/49117) was open/dirty at
`7ef0ae2480799e95fb7cb801a8105c1db2585164` (audited patch SHA-256
`5a56dfd4cf8d12a237a39df2993522ad9f5f2cd65603c1a0340a0eac7d585907`), and
[#51318](https://github.com/vllm-project/vllm/pull/51318) was open/blocked at
`b5a04d25e8e9f3b01a26b57ea6644b71ce44c414` (patch SHA-256
`ae80086e6de06712524c3f7b5060c958623e3fd7bbde9bbdd1d34594b5d2795a`).
Rejected r5 had already ported both changes. Issue
[#51914](https://github.com/vllm-project/vllm/issues/51914) still had no public
fix, and official vLLM main at [`373592ef`](https://github.com/vllm-project/vllm/commit/373592ef57d4a19b057237fb015b0bd1382daa03)
still lacked both the required DSML hardening and a capture-stable C128A row
stride.

Track, but do not roll, vLLM
[#51538](https://github.com/vllm-project/vllm/pull/51538): its audited head was
`e468291b196a9d6f6c8700c28f95916e02484dea` (patch SHA-256
`706a371ad72aebbc00428302722d684af60929f33a2c1e1dcc82da3b18c6db81`),
open/blocked with CI incomplete. Its RTX PRO 6000 sparse-MLA/DSpark hardening is
valuable, but r4 already contains the workspace, sample-mapping, output-lifetime,
and null-block protections relevant to this stack. The remaining changes harden
FlashInfer, padded MTP, and top-k hangs; they change neither DSML parsing nor the
C128A stride and do not explain r5's sequential extra calls and invalid JSON.

Verdict: **no-go** for another image or node06 experiment from current public
upstream. Reopen only for an immutable r5+ artifact or a narrow source-locked
patch that first passes the retained real-output and synthetic parser goldens.

## 2026-08-13 — direct-P2P tool build and read-only node06 preflight

The Phase-B prerequisite tooling was exercised through its zero-serving-impact
boundary. Its first exact-r34 cold build failed closed after the 181.9-second
base extraction plus compile because the Python NCCL package exposes only
versioned `libnccl.so.2`, while `nccl-tests` expects an unversioned development
link. A build-only link to that exact packaged library fixed the contract; the
warm rebuild completed in 26.8 seconds and exported 10.9MiB. The immutable
receipt is:

- manifest SHA-256 `ede7b69919c1346aae01c718a8c09e8546b684c6d92c08a7c0406933b70878e0`;
- `nvbandwidth` SHA-256 `ba0b486efb1a83ceb535243730fe51fb7104a21a7e3f90dd590b4bed465fb023`;
- `all_reduce_perf` SHA-256 `17f2cca118295e4d16d1a1adbe62c6e69b03d188de68f14fc3fa8427b2c74257`.

Two read-only attempts then exposed and locked node06 CLI compatibility: Docker
accepts `top -eo pid` but rejects the empty-header `pid=` form, and NVIDIA 595's
topology header contains a non-adjacency `GPU NUMA ID` column. Both attempts
failed before any LB or GPU action. The corrected preflight completed in 4.0
seconds and verified exact r34/driver/process ownership, the NUMA-1 reservation
on GPUs 4–7, directed `NODE` topology, directed P2P read/write support, and
1,830MiB free on each target GPU.

LB and engine container IDs, start times, image IDs, and zero restart counts
were identical before and after; ramjet remained 2/2 healthy with both
`ds4proxy_upstream_up` gauges at one. Tools are staged root-owned and
non-writable under `/tmp` on node06, but no tool container, CUDA context, LB
recreate, or benchmark ran. The next gate remains the separately acknowledged
1MiB/two-GPU scout during a low-traffic window.

## 2026-08-13 — r46 standalone single-engine snapshot companion

The previously separate owner, source, producer, supervisor, and metrics pieces
now compose into the off-by-default `mini-dynamo-snapshot-companion` executable.
Serve mode accepts exactly one live/replay endpoint pair and one group geometry.
Before binding metrics, connecting ZMQ, or publishing its Unix socket, it
hardens and loads three distinct protected files: the session secret, digest
secret, and an HMAC-authenticated engine-incarnation envelope. The refresh
watch removes authority immediately on any filesystem, schema, field, or MAC
failure and restores it only after a valid changed envelope. Owner telemetry is
closed-label and content-free, including the stable `replay_too_large`
observe-only state required by long-lived node06 engine A.

One absolute shutdown deadline covers the owner, snapshot runtime, metrics
server, and attestation watcher; tasks that miss it are aborted. The ordinary
LB Dockerfile now names only `--bin mini-dynamo`, while the companion has a
dedicated `Dockerfile.companion`. With one shared BuildKit target cache, the
measured source builds were 42.3s for the LB followed by 9.7s for the companion;
no-op warm builds were 2.16s and 3.38s. Final images were 14.27MB and 11.50MB.
This preserves the fast LB-only loop instead of paying the observed extra
roughly 41-second companion relink for every router image.

Review then closed three rollout defects before merge: serve mode now rejects
any client cap other than exactly two before side effects; root-container tests
use explicit non-root service identities without weakening production UID
validation; and the binary implements a passive `healthcheck <socket>` that
checks parent/socket ownership, type, mode 0660, and link count without consuming
an authenticated client slot. The misleading container `EXPOSE 9091` metadata
was removed because a loopback listener in a bridge container is not externally
scrapable. Production metrics need a separate permission-isolated UDS and must
not share the snapshot/session authority group.

The final gate passed 299 library tests plus 35 integration/E2E tests (334
total), strict Clippy, formatting, release builds, off-mode executable/container
smoke, and the dual-domain offline Compose validator. Drone #207 completed this
gate in 59 seconds. No production Compose, image push, or node06 state changed.
The executable is intentionally not deployment-ready yet: a bounded host
provisioner must derive and atomically write the authenticated incarnation from
current engine metadata before either per-engine service can be enabled.

## 2026-08-13 — issue #41 permission-isolated companion metrics UDS

The standalone companion metrics server now has an explicit endpoint type:
loopback TCP remains available for local use, while
`RJ_SNAPSHOT_METRICS_SOCKET_PATH` selects a Unix listener only when a dedicated
non-root `RJ_SNAPSHOT_METRICS_GROUP_GID` is also supplied. TCP and UDS settings
are mutually exclusive. UDS configuration rejects non-normalized/oversized
paths and any parent shared with the snapshot socket before filesystem work.

Runtime validation goes further than path inequality. Both parents must be
symlink-free, companion-owned, and non-writable by group or other. The metrics
parent and snapshot parent must both be setgid and group-traversable, its
configured group must differ from the snapshot/session parent's actual group,
and the published mode-0660 metrics socket must inherit that group. Publication
reuses the hardened unique-private
bind plus hard-link no-replace protocol; shutdown removes only the same device
and inode, so a replacement pathname is never unlinked. Protected session,
digest, and attestation inputs still validate before either metrics endpoint is
bound. Endpoint debug and typed errors expose no path, address, or group value.

Focused tests cover TCP/UDS ambiguity, group requirements, parent separation,
live HTTP metrics over UDS, inherited mode/group, graceful cleanup, rejection of
the snapshot authority group, and preservation of a pre-existing target. The
first shared-target compile plus focused config test took 26.36s after the
module changed; the immediately warm two-test UDS loop took 0.82s. Because a
parallel branch legitimately owned the canonical cache, the widened gate used
an isolated disk-backed target: strict Clippy was green after a 53.96s cold
dependency build and 6.70s incremental rerun, all 336 Rust tests passed in
61.00s, and the cold thin-LTO release build took 115.21s. In parallel, the Go
gate took 1.12s, 101 Python tests took 0.68s, and offline Compose validation took
0.42s. This is a concurrency tradeoff, not a new normal inner-loop baseline;
the final warmed focused test and strict Clippy took 8.81s and 3.48s. The final
all-test rerun took 7.23s and the source-change thin-LTO relink took 34.63s in
that isolated cache. No Compose, Caddy, node06 process, container, engine, or
production route changed. The next deployment gate is to extend the offline
dual-domain fixture and validator with
per-engine metrics-only groups and scraper paths.

## 2026-08-13 — r52 offline host engine-attestation provisioner

Issue #41's remaining host writer is now implemented as the separate one-shot
`mini-dynamo-attestation-provisioner`. It accepts no arguments and receives only
three protected paths, numeric output ownership, and a bounded capture age from
the environment. Docker inspection stays in the independently privileged
`node06_engine_metadata.sh` capture step; the helper now records the actual
vLLM process start from `/proc/<pid>/stat` and host boot time rather than using
the earlier, weaker container start as the authoritative process epoch. The
provisioner has no Docker or network capability and rejects schema changes,
unknown identity fields, missing verification state, stale/future/pre-process
captures, malformed digests, and unqualified supplied receipts.

The derived incarnation hashes a canonical allow-listed immutable evidence set
while intentionally omitting capture time and normalizing repository-digest
order. Publication holds an exclusive lock on the trusted output parent, checks
the preexisting inode, writes a random `create_new` file in the same directory,
fsyncs content, assigns exact owner/group/mode `0440`, fsyncs again, atomically
renames, fsyncs the directory, and performs an authenticated read-back. An
authenticated same identity is a no-write success; an older process, different
evidence for the same process, corrupt existing envelope, unsafe output inode,
or competing publisher fails closed without replacement. CLI errors contain
only bounded reason labels; success emits nothing.

Focused tests covered create/idempotence, stable capture refresh, valid process
replacement, rollback, same-process conflict, stale/future/pre-start inputs,
receipt authority, unsafe metadata permissions, symlink output, corrupt output,
unknown fields, parent-lock contention, redacted config, no-argument CLI, and a
real subprocess round trip. Final local gates passed 309 Rust unit tests plus 38
integration/E2E tests (347 total), strict all-target/all-feature Clippy,
formatting, release build, Go parity/vet/format, 101 Python tests and agent
validation, shell syntax, and the offline dual-domain Compose validator. Warm
timings were 0.28s format, 3.70s Clippy, 7.45s Rust tests, 34.49s all-bin release,
0.89s Go, 0.50s Python, and 0.18s Compose; the first isolated provisioner release
build was 69.75s and produced a 561,736-byte binary. No node06, Compose, CI,
container, image, secret, or production state changed. Per-engine service
manager/Compose capture wiring remains the next deployment boundary.

## 2026-08-13 — Drone-only quality and release-cache iteration gate

All CI tests moved from GitHub Actions into one Drone pipeline. Cargo fetches
once, then strict Clippy and the full Rust suite use independent target
directories in parallel while Go parity, the Python/agent corpus, and canonical
plus offline Compose validation run alongside them. The first complete PR run,
Drone #205, took 58 seconds versus 69 seconds for the previous successful serial
Rust lane. The merged companion surface remained in the 59-second class on #207.

The image publisher exposed a separate cold-build problem: the legacy DinD
daemon is ephemeral, so `purge: false` did not retain its BuildKit cache (#208
still spent 100 seconds publishing). A max-mode registry exporter was rejected
after #210 proved the new Buildx plugin was not privileged on this runner; it
failed before Dockerfile or GHCR work, and no broader runner trust was granted.
The safe replacement keeps the allowed publisher, makes the Cargo dependency
build an ordinary Docker layer, embeds inline BuildKit cache metadata in the
private `rust-edge` image, and imports that image in the next fresh daemon.
Drone #212 successfully seeded the cache in 113 seconds. Documentation-only
main build #214 then imported it in a fresh DinD, published in 14 seconds, and
completed the entire pipeline in 72 seconds. Relative to #208's 100-second
publisher and 171-second pipeline, that is an 86% publisher reduction and 58%
end-to-end reduction for a non-Rust change. The measured PR quality loop remains
58–66 seconds. Retain this design and treat a no-Rust publisher materially above
14 seconds as a cache-regression investigation, not normal variance.

## 2026-08-13 — r54 GPU-free correctness, eviction, and image iteration gates

Three independent pre-deployment gates were integrated without touching
node06. The agent response harness now has source-locked forced-choice JSON
fallback fixtures for streaming and non-streaming output and an `n=2` case
that proves tool-call assembly is isolated per choice. The complete Python
suite passed 105 tests. This validates the northbound response shape and local
assembly contract; it deliberately does not claim to execute a candidate
vLLM parser.

The captured companion eviction shape was replayed for 20 iterations: 3,840
apply calls, 2,442 removals per shape (882 selected main-attention blocks and
1,560 filtered non-main blocks), and the exact expected final inventory of
2,574 blocks. Measured apply latency was 0.38us p50, 0.95us p95, 1.55us p99,
and 45.45us maximum. This is a conservative no-subscriber upper bound on the
source critical section and clears the 10ms optimization trigger by more than
two orders of magnitude; immutable/COW index generations are not justified by
the current profile.

The companion image now carries both the default snapshot-companion entrypoint
and the separately invoked attestation provisioner, so deployment does not
need a third publisher. A cold local Docker build after adding the `chrono`
dependency spent 58.25s on dependencies and 33.38s on the source/thin-LTO
relink; an unchanged rebuild completed in 2.3s with every build layer cached.
Container smoke proved default off mode exits successfully, while the
provisioner fails closed with content-free `missing_setting` and
`invalid_arguments` reasons. The integrated local gate passed 311 library
tests plus 38 integration tests and strict all-target/all-feature Clippy.

Drone's rolling edge tags are now path-gated to actual image inputs. Build
#223 showed why: a docs-only publish completed quickly but replaced reusable
intermediate metadata, so the next Rust build paid a 57s dependency rebuild.
Markdown, benchmark, and deployment-only changes now finish after the quality
gate and cannot rewrite either edge tag. The next source-changing main build
is the registry-cache seed/acceptance measurement for this combined image.

Drone PR #224 passed the integrated quality gate in 59 seconds: fetch 8s,
Clippy 32s, full Rust tests 48s, with Go, Python, and Compose running in
parallel. Main #225 then caught a timing-test flake before either publisher:
socket setup and executor scheduling share the replay's absolute 200ms budget,
so receive-only telemetry cannot deterministically retain a 150ms lower bound.
The end-to-end deadline contract was unchanged. After replacing that scheduler-
sensitive assertion with positive, internally consistent telemetry checks, 50
focused repetitions, the full suite, and Drone #226 passed. Main #227 passed in
186 seconds and published `rust-e20a928` plus `companion-rust-e20a928`; quality
remained 58 seconds and the two 125–128s one-time cache-seed publishers ran in
parallel. The companion digest is
`sha256:b0d403ad6fe294c071662dab42af2c32310fce8ffefa6418f3cef6997ca9a89f`.

## 2026-08-13 — r56 off-by-default LB snapshot shadow join

The LB now has a representation-independent exact-inventory boundary: existing
direct consumers retain raw-token indexes, while snapshot companions publish
compact digest indexes behind the same revision-stable lookup contract. Typed
configuration requires one socket, companion UID, session secret, digest
secret, authenticated incarnation, and selected KV group per upstream. Every
protected authority and socket parent is validated before reconnect owners are
spawned, and direct raw-event and snapshot authority cannot be enabled together.

Snapshot mode is deliberately limited to `RJ_EXACT_ROUTE_MODE=shadow`.
Configuration rejects placement and the scorer independently forces compact
inventories back to shadow, so they feed only the exact
counterfactual scorer, and approximate routing plus `/health` remain backed by
their existing independent state. Each owner uses a bounded absolute attempt,
fresh challenge, retry backoff, immediate shutdown signal, and two-second join
bound. Missing, stale, changed, or malformed authority leaves that inventory
unpublished and the scorer fails closed. Engine-incarnation rotation currently
requires a stateless LB restart because the expected attestation is pinned at
startup.

On current main, the integrated local gate passed 320 library tests plus 38
integration/E2E tests (358 total), formatting, and strict all-target/all-feature
Clippy. No Compose, Caddy, node06 process, container, image, secret, route, or
GPU state changed. The next boundary is fixed-cardinality LB reconnect/readiness
metrics and production-shaped dual-domain Compose/Caddy validation; shadow
deployment remains gated behind those pieces.

## 2026-08-13 — r57 Rust cutover cleanup and server-neutral deploy layout

The Rust implementation is now the sole source of truth. The obsolete Go
module and 12 implementation/test files were removed (14 files, 2,528 lines),
while frozen legacy fingerprint vectors remain covered by Rust tests. Drone no
longer pulls a Go toolchain or spends runner CPU on the duplicate parity lane;
strict Rust lint/tests, Python protocol tests, and Compose validation remain the
quality gate. Historical Go/Rust benchmark evidence in this journal is retained
unchanged.

The canonical serving bundle moved from `deploy/node06/dspark_0731` to the
server-neutral `deploy/dspark_0731` path for eventual open-source publication.
Drone, the candidate-overlay tooling, documentation, validation commands, and
the infra mirror helper now resolve the new location. This is a repository-only
move: the existing node06 runtime and infra mirror paths are unchanged, and no
container, process, route, secret, or GPU state changed.

## 2026-08-13 — r58 LB snapshot reconnect/readiness telemetry

The LB-side companion owners now export an operationally complete but bounded
metric surface. `ds4proxy_snapshot_route_enabled` is always present, and every
configured ordinal `engine-N` pre-creates readiness, active-attempt, active-
connection, three attempt-kind, and six terminal-outcome series before a task
starts. Labels are selected only from closed Rust enums and configuration
ordinals; URLs, hosts, socket paths, peer identities, keys, protocol content,
and free-form errors cannot enter the registry.

Readiness is intentionally stricter than connectivity. The gauge becomes one
only after the publication actor exposes an authoritative caught-up generation,
and returns to zero synchronously when its owning future fences or is dropped.
An attempt-local drop guard balances attempt and connection gauges across
normal failure, timeout, explicit rolling overlap, and shutdown cancellation.
The existing 2ms publication poll emits a metric update only on an epoch/
readiness transition, so the new telemetry adds no steady per-tick Prometheus
mutation. Approximate routing and `/health` remain independent, and snapshot
placement remains prohibited.

Focused tests exercise a connected timeout, publication-after-connection,
synchronous shutdown fencing, balanced gauges, zero-series initialization in
off mode, exact series cardinality, and absence of path/URL label material. The
final local gate passed formatting, strict all-target/all-feature Clippy, 323
library tests plus 38 integration/E2E tests (361 total), the release build,
agent validation, and 105 Python tests. The first focused
source compile/test was 11.14s; warm metric and route tests were 0.53s and
0.20s, `cargo check` was 3.55s, final Clippy was 3.89s, the full Rust gate was
16.01s, Python was 1.52s, and an unchanged release verification
was 0.13s. After rebasing onto the Rust-only cutover, strict Clippy was 3.99s,
all tests were 14.59s, Python was 0.59s, and the source release relink was
52.30s while another isolated Rust worktree was compiling concurrently. That
contended relink is recorded, not accepted as the warm-loop baseline. No
node06, container, engine, Compose, Caddy, secret, route, or GPU state changed.
Hot LB attestation refresh, production dual-domain Compose/Caddy wiring, and
100,000 revision-stable shadow comparisons remain deployment gates.

## 2026-08-13 — r59 LB hot engine-attestation rotation

The off-by-default snapshot route no longer pins its expected engine
incarnation for the lifetime of the stateless LB. Startup still preflights all
session secrets, digest secrets, attestation envelopes, socket parents, and
upstream cardinality before spawning anything. Each per-engine watcher then
reloads the attestation at the bounded
`RJ_SNAPSHOT_ROUTE_ATTESTATION_REFRESH_MS` interval using the same symlink,
owner, permission, link-count, inode-stability, size, schema, field, and HMAC
checks as startup.

The LB channel carries a monotonic, redacted authority revision as well as the
optional incarnation. This closes the value-watch race where a rapid
`valid -> invalid -> same valid` sequence could otherwise coalesce back to the
same value: any new revision revokes the published actor state before the
active consumer is dropped. Missing, malformed, unsafe, unauthenticated, or
closed authority suppresses new exact-session attempts. A later valid envelope
recovers with a fresh non-reused challenge and the newly captured expected
identity. An identical refresh at the same revision does not reconnect.
Authority loss affects only the compact exact-shadow inventory; approximate
routing, upstream health, `/health`, and request serving remain independent.

Focused filesystem tests covered unchanged atomic replacement, valid atomic
identity rotation, unsafe mode, malformed content, loss, and recovery. Real
Unix-stream reconnect tests covered same-identity no-churn, immediate stale
publication/session fencing, new-identity recovery, no attempts while authority
is absent, fresh challenge use, and a deliberately coalesced loss/recovery
revision. The warm focused check/test loop was 3.43s/11.53s for the shared
module rebuild and 0.04s for each attestation and reconnect test set. This was
a GPU-free control-plane change. After rebasing onto r58's fixed-cardinality
readiness metrics, the widened gate passed strict Clippy in 6.87s, 329 library
plus 38 integration tests in 28.17s, and 105 Python tests plus agent validation
in 1.04s; the final release relink took 43.58s. The isolated release profile
had earlier paid a one-time 102.56s cold dependency build and then completed an
immediate no-op rebuild in 1.72s. No Compose, Caddy, image, node06 process,
container, route, engine, secret, or production state changed. Production
shadow rollout remains gated on the dual-domain Compose/Caddy wiring.

## 2026-08-13 — r60 explicit content-keyed Drone dependency image

Main build #233 exposed that the rolling inline-cache scheme was not durable on
the publisher's Docker 20.10 daemon. A `.drone.yml`-only change still matched
both publisher path guards; each imported its edge image but rebuilt the Cargo
dependency layer anyway. The LB publisher took 135s and the companion 129s.
This contradicted the 14s no-source acceptance from #214 and made the rolling
edge tag both an output and a fragile cache authority.

The replacement makes dependencies an explicit shared build input. A new
`Dockerfile.deps` contains no repository source or secret: it starts from the
pinned Rust 1.95 Bookworm manifest digest, compiles every locked dependency
against dummy package targets, removes the package's own artifacts, and retains
the registry plus dependency outputs. Its GHCR tag includes the full SHA-256 of
`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, and `Dockerfile.deps`.
`bench/rust_deps_image.py` derives, updates, and validates that key across the
committed key, both release Dockerfiles, and Drone. Both real images inherit the
base and use `cargo build --locked --offline`, so a missing, stale, or incomplete
base fails closed instead of silently downloading or rebuilding dependencies.

Drone builds the dependency image only when one of those inputs or its derived
key changes. Both release publishers depend on it; Drone's skipped-step graph
correction lets source-only publishers proceed against the existing immutable
tag. `.drone.yml` was removed from both release path filters, so a CI-only merge
now runs zero publishers and cannot retag either edge image. A dependency change
is safe in one merge: the dependency publisher completes before both release
publishers start.

Local measurements used the final locked graph and the same pinned Rust base.
The one-time seed was 918,503,269 uncompressed bytes. Docker 29 built that cold
seed in 132.19s, then built the LB fully offline in 49.57s and the companion in
35.30s. An isolated Docker 20.10.24 daemon—the Drone engine generation—built
the seed in 90.00s and pushed it to a disposable local registry in 27.52s. A
second fresh Docker 20.10.24 daemon pulled it in 15.34s and built the LB offline
in 50.18s: 65.52s pull-plus-build versus #233's 135s publisher, a local 51.5%
reduction. These local-registry timings are kept separate from the following
real GHCR acceptance result.

Main Drone #241 then passed the real GHCR acceptance. The one-time dependency
seed took 140s; after it completed, the LB and companion publishers ran in
parallel and finished in 90s and 85s respectively. That reduces the LB
publisher from #233's 135s by 33.3% and the companion from 129s by 34.1% on the
actual runner. The whole dependency-changing build took 294s because it paid
both seed and application publication; ordinary source-only changes skip the
seed, while deployment/CI-only changes now skip every publisher.

The dependency tag is content-derived and normal CI never overwrites an old
key, but GHCR tags remain mutable registry objects rather than cryptographic
deploy attestations. Only trusted `main` pushes receive package credentials,
the dependency image contains public dependency sources/artifacts only, and
release compilation has no network access. Image signing or a post-seed digest
pin would be a separate supply-chain improvement. No node06 process, container,
image, route, engine, secret, or GPU state changed in this experiment.

## 2026-08-13 — r59 production-shaped dual snapshot admission contract

The canonical deployment now has a separate, explicitly profiled snapshot
overlay instead of promoting the earlier fixture-only Compose file. It pins a
snapshot-capable LB and companion image, runs one companion per engine under
UIDs 12001/12003, gives the LB only client UID 12002, and keeps session GID
12000 separate from per-engine metrics GIDs 12004/12005. Companions have
read-only roots, dropped capabilities, no host IPC, no devices/GPU, no
published port, exact engine-local ZMQ endpoints, and five narrowly scoped
mounts. The one-shot root provisioners are behind their own profile, have no
network/Docker/device access, and receive only metadata, digest secret, and
attestation-output mounts.

The LB overlay forces raw KV events off, defaults snapshot routing to off, and
mounts exactly two read-only runtime/session/digest/attestation domains. Its
pinned snapshot build independently permits compact state only in exact shadow;
ordinary approximate routing and `/health` remain independent. A Caddy snippet
can scrape only the two dedicated metrics sockets at
`/metrics/snapshot/0|1`; it explicitly forbids adding Caddy to session GID
12000.

The semantic validator renders companion-only and companion+provisioner
profiles and rejects cross-engine mounts, mutable images, raw/snapshot dual
authority, TCP metrics, shared metrics/session groups, Docker sockets,
GPU/device grants, broad mounts, incorrect identities, and implicit privileged
provisioning. Ten focused Python tests exercise the real render plus negative
mutations. The separate host preflight requires distinct symlink-free tmpfs
parents, exact owner/group/mode contracts, 32-byte one-link secrets, bounded
root-only metadata, provisioned attestations, and unique authority inodes.

This slice is repository-only. It does not create host users, groups, files,
directories, Caddy routes, containers, or node06 processes. Fixed-cardinality
LB reconnect/readiness metrics and hot LB attestation refresh are now merged.
Repin current images, pass host preflight, and first start with snapshot routing
still off.

Independent pre-merge review caught two production-contract gaps. First, the
base Compose exact-shadow default survived the intended off-mode overlay and
would have made the LB reject startup when both exact authorities were off.
The overlay now derives both `RJ_EXACT_ROUTE_MODE` and snapshot authority from
the same bounded `RJ_SNAPSHOT_ROUTE_MODE=off|shadow` control, with positive
renders and a divergence rejection test. Second, the initial Caddy validator
required both metrics sockets but did not reject an additional session-socket
proxy. It now accepts exactly the two ordered metrics UDS upstreams and rejects
every extra reverse proxy, including the peer session socket.

## 2026-08-13 — r61 Drone publisher path guard correction

The real deployment-only main acceptance contradicted r60's final claim. Drone
#245 changed only `.drone.yml`, operational documentation, one benchmark test,
and `deploy/dspark_0731`; nevertheless all three publisher steps were compiled
without a condition. The dependency image rebuilt for 138s, then the LB and
companion publishers ran for 87s/84s. Drone 2.12.1's native condition schema
does not include `paths`; lint accepted the unknown field but the server dropped
it. Moving the field to a pipeline trigger would have repeated the same
unsupported assumption.

The corrected pipeline keeps main-push event guards for secret isolation and
adds `bench/drone_publish_guard.sh` as the first command in each publisher
container. The installed `plugins/docker` image already contains POSIX shell,
Git 2.47.2, and `/bin/drone-docker`; it contains no Python and downloads
nothing. The guard verifies both `DRONE_COMMIT_BEFORE` and the documented
`DRONE_COMMIT_SHA` are available commit objects, verifies the range is nonempty,
and queries it with explicit top-rooted Git pathspecs for each owned-input
matrix. This avoids parsing filenames while retaining rename/delete coverage.
Matching inputs `exec /bin/drone-docker`; nonmatches return a distinct
skip status that the same command block maps to success before plugin startup.
Missing revisions, diff errors, and empty ranges fail closed.
The dependency guard remains a graph predecessor of both app publishers, so a
manifest/toolchain/key change seeds the required content-addressed base first.

Eight subprocess tests cover the #245-equivalent zero-publisher matrix, source
fan-out, manifest fan-out and ordering inputs, LB-only and companion-only build
inputs, deletions, an owned filename containing a newline, and every revision
failure. Two structural tests reject any
future unsupported `paths:` field and require each publisher to retain the
guard/skip/error/exec wrapper, push-only condition, and dependency ordering.
Against the actual #245 range, all three guards returned `skip`; none invokes
Docker, uses registry credentials, or touches GHCR. The first main build after
merge remains the real compiled-environment acceptance and should finish each
publisher guard in the seconds class. No node06 process, container, image,
route, engine, secret, or GPU state changed.

## 2026-08-13 — r62 Drone shallow predecessor recovery

The first r61 main acceptance, Drone #247, failed safely before Docker startup:
the server's shallow clone contained `DRONE_COMMIT_SHA` but not
`DRONE_COMMIT_BEFORE`, so all downstream publishers were blocked by the
dependency guard's `unavailable_revision` result. The guard now requires both
environment values to be exact 40-character hexadecimal object IDs before any
Git operation. It still requires the after commit locally, but if the validated
predecessor is absent it performs one quiet, noninteractive exact-object fetch
from `origin` with depth one, no tags, no submodule recursion, and no
`FETCH_HEAD` write, then revalidates the commit object. Fetch and validation
errors remain closed.

A real local `file://` shallow clone proves that an uppercase predecessor and
after SHA recover the missing predecessor and correctly skip a deployment-only
range. A PATH-wrapped Git regression proves malformed, short, non-hex, and
oversized revisions never reach `git fetch`; unavailable after objects and a
failed exact predecessor fetch also remain errors. No node06 state changed.
An additional real GitHub `--depth=1` clone of `fc4aa91` fetched predecessor
`fa6cd2f` by exact object ID in 0.8s, left no `FETCH_HEAD`, and returned skip for
the r61 CI/docs/bench-only dependency publisher range.

## 2026-08-13 — r63 workspace-independent Drone publisher plan

Drone #249 showed that even after the clone step checked out `b652abd`, the
`plugins/docker` command workspace did not expose that revision as a usable Git
object and the guard failed safely with `unavailable_after`. Git decisions now
happen once in the ordinary `rust-fetch` step after Cargo fetch. The planner
verifies workspace HEAD against the exact after SHA, recovers only a missing
exact predecessor in a shallow clone, evaluates all three pathspec sets, and
atomically replaces a private `.drone-publish-plan` directory. Publisher
containers perform no Git operations: they require a regular, non-symlinked
plan and revision-bound marker, skip on an absent marker, or fail closed on
unsafe/stale state before starting Docker.

Tests cover the full publisher matrix, real shallow-clone recovery, pull-request
inertness, replacement of a malicious directory and directory symlink without
touching its target, stale and symlinked markers, unusual filenames, deletes,
and revision/range failures. No node06 state changed.
A real GitHub depth-one clone of `b652abd` recovered predecessor `fc4aa91`,
published the empty-marker plan in 0.85s, left no `FETCH_HEAD`, and all three
publisher consumers returned skip.

## 2026-08-13 — r64 fail-closed semver tag releases

A second Drone document now owns release tags independently of normal PR/main
publishing. Only a `tag` event whose ref matches `refs/tags/v*` can instantiate
it. Before fetching dependencies, the Rust step verifies an exact 40-hex
checkout identity, `DRONE_TAG`/`DRONE_COMMIT_REF` agreement, checkout HEAD, and
an exact `v<Cargo package version>` match. It atomically publishes private LB
and companion markers bound to both SHA and tag. The Docker steps revalidate
those markers and the tag event without Git, wait for the complete Rust lint,
Rust test, agent-protocol, and deployment-Compose gate, then publish only
`${DRONE_TAG}` and `companion-${DRONE_TAG}` by registry manifest copy. The
publisher verifies OCI source, semantic version, and exact Git revision on the
existing SHA-tagged candidates, and requires copied destination digest equality.
It performs no build and no edge alias is present.

Eight focused behavioral/static tests finished in 0.74s. They cover a valid
prerelease, push/PR rejection in both planner and publisher, tag/ref/version/HEAD
mismatches, invalid revisions, Docker-incompatible Cargo build metadata,
malicious plan symlink replacement, stale/symlink marker rejection, trigger
isolation, immutable tag names, and full-quality dependencies. Drone lint also
accepted both pipeline documents. No tag, release, image, registry write, or
node06 change was made.

The first `0.1.0` dependency seed exposed a separate normal-main issue in Drone
#256 and its single retry #258. Both passed all quality steps, selected the
dependency publisher, then failed in 16–17s because `/usr/local/bin/dockerd`
never became reachable; the dependent LB and companion publishers correctly
stayed skipped. Compared with successful pre-guard #245, the compiled step no
longer carried plugin schema metadata after `commands` was added, so automatic
privileged-plugin treatment was absent. The repository API reports
`trusted=false`; the supplied account's apparently successful trust update did
not change server state, and normal lint rejects explicit privilege. Main
publishers now use a digest-pinned unprivileged Kaniko executor with the same
fail-closed plan and a GHCR remote cache. The tag pipeline uses unprivileged
`crane` manifest copies. A third blind retry was not attempted.

Pre-merge review found that #256/#258 never published the referenced dependency
image, so a source-only main build could have skipped its seed and failed both
application builds. `Dockerfile.deps` now separates the locked registry fetch
into its own reusable Kaniko layer, intentionally rotates the content key, and
the merge diff selects dependency, LB, and companion publishers together. The
same review closed a release immutability gap: an existing destination with the
source digest is idempotent success, a different digest is a hard conflict, and
only an explicit registry not-found result permits a copy. Ambiguous lookup
failures remain closed.

## 2026-08-13 — v0.1.0 tag publisher shell failure and bounded recovery

The immutable `v0.1.0` tag correctly peeled to qualified commit
`b0e070073d4266018d2f907ff35a7ee88adfdcd4`. Drone release build #266 passed
clone, authority/version planning, Rust lint, all Rust tests, agent protocol,
and Compose validation, then both four-second publisher steps ended with runner
status 255. Their logs contained only the pinned Crane image pull. The image's
entrypoint is `/ko-app/crane` and it provides `/busybox/sh`, not the `/bin/sh`
that Drone attempted for commands, so neither authentication nor any registry
read/write ran.

An initial source fix attempted to set `/busybox/sh` explicitly. Main build #268
passed in 61s and all ordinary publisher guards skipped in 0-1s with no Kaniko
or registry action. The one authorized command
`drone build promote helixml/mini-dynamo 268 release-v0.1.0` created recovery
build #269. Its tag/commit/version validation passed in one second, but Drone
2.12 silently discarded the entrypoint field and both publishers again failed
before commands with no logs. No registry operation occurred.

The durable fix is a content-keyed release-tools image built from digest-pinned
Alpine with the Crane binary copied from the digest-pinned upstream image.
`Dockerfile.release-tools` executes `/bin/sh -c 'crane version'` while building,
and all tag/recovery publishers use its generated content tag. A fourth guarded
Kaniko main publisher owns that image; release-tools input changes select it and
only it. A local cold build and actual `/bin/sh` invocation passed in 5.97s.

The separate one-purpose Drone promotion recovery accepts only target
`release-v0.1.0`; its validation
step fetches and peels the existing tag, requires the exact qualified commit and
the tag's Cargo version `0.1.0`, and emits revision/target/tag-bound private
markers. Its two Crane steps reuse the ordinary label/digest validation and
missing/same/conflict semantics to copy only `rust-b0e0700` to `v0.1.0` and
`companion-rust-b0e0700` to `companion-v0.1.0`. It cannot build, run Docker or
Kaniko, move a Git tag, update edge aliases, or overwrite a conflicting digest.
This entry records the source correction and design only; no promotion or
registry mutation was performed while preparing it.

Main build #271 passed in 83s and published only the new content-keyed tools
image; dependency, LB, and companion guards skipped in 0-1s. The tools Kaniko
step took 24s and produced
`release-tools-sha256-244bfd3b...@sha256:1d0d9c383119f43b832008d2b2866c43472175bf0d814d27032b677e30dcac43`.
An independent pull of that exact tag and digest ran `/bin/sh`, resolved
`/usr/local/bin/crane`, reported Crane revision
`7b32099eb119a9fdd715d84ef18c088cbe434c7f`, and found the Alpine CA bundle.
All four then-active normal/recovery consumers were pinned to that digest while
the sole publisher destination remained its content tag. This digest-only
change is not an image input and had to select zero publishers. No second
recovery promotion was attempted before that pin reached a green main build.

Main build #273 then passed in 61s: clone 2s, dependency planning 6s, Clippy
33s, Rust tests 50s, agent protocol and Compose 3s each. The dependency, tools,
LB, and companion publisher guards all explicitly skipped in 0-1s, proving the
digest-only merge performed no image or registry work. The single final command
`drone build promote helixml/mini-dynamo 273 release-v0.1.0` created recovery
build #274, which passed in 10s: clone 2s, immutable tag/commit/version authority
validation 1s, and concurrent LB/companion Crane copies 6s each. Its logs contain
no Kaniko, Docker daemon, Docker build, Cargo build, or edge update.

Independent registry reads confirmed `v0.1.0` equals qualified `rust-b0e0700`
at `sha256:62d949e0e6b3880796fab6c12f148f24d3f76449cb8397da6e81fe6e57dd70a1`,
and `companion-v0.1.0` equals `companion-rust-b0e0700` at
`sha256:4af08be5c011ac56d1bde2463e525c1d57d9ddd21391a3565ec55183566d9f95`.
Both retain source `https://github.com/helixml/ramjet`, version `0.1.0`,
and revision `b0e070073d4266018d2f907ff35a7ee88adfdcd4`. The GitHub release was
subsequently verified by the release owner. With recovery complete, the
one-purpose promote pipeline, its scripts/tests, and plan ignore are removed;
the permanent normal tag pipeline keeps its two digest-pinned release-tools
consumers. There is no remaining Drone promote trigger or version-specific
recovery authority.

## 2026-08-13 — v0.1.0 candidate publication and node06 acceptance

The first public-release boundary is commit `b0e0700`. Stable v0.1 scope is the
OpenAI-compatible Rust proxy, approximate prefix/load routing, health-gated
failover, immediate downstream cancellation, compatibility shims, and the
existing `ds4proxy_*` serving telemetry. Local/remote tokenization, raw KV
events, compact snapshot companions, and exact placement remain observation
only, default-off where applicable, and outside the release contract.

Drone #263 passed the complete quality gate and the new daemonless main
publishers. The one-time cold content-keyed dependency seed took 286s; LB and
companion Kaniko publishers then ran concurrently for 142s/141s. Total wall was
503s. Dependency compilation itself was 52.19s and the two application compiles
were 45.53s/41.54s; snapshot, cache export, and registry upload dominated the
remaining cold wall. The published identities were independently checked with
the pinned registry client:

- dependency: `rust-deps-sha256-7da447db...` at
  `sha256:bdde49027da3c71761f7b86371d98cdfb5231b63f6779cd3424fc1944cdacdcd`;
- LB: `rust-b0e0700` at
  `sha256:62d949e0e6b3880796fab6c12f148f24d3f76449cb8397da6e81fe6e57dd70a1`;
- companion: `companion-rust-b0e0700` at
  `sha256:4af08be5c011ac56d1bde2463e525c1d57d9ddd21391a3565ec55183566d9f95`.

Both application configs carry source
`https://github.com/helixml/ramjet`, semantic version `0.1.0`, and full
revision `b0e070073d4266018d2f907ff35a7ee88adfdcd4`. Edge aliases resolved to
the same SHA-tag digests. At qualification time no release tag existed; the
subsequent immutable tag points to this exact commit, and promotion may only
copy these already-qualified manifests while rejecting a conflicting destination.

The LB-only node06 swap completed in 6.9s under the shared deployment lock.
Both TP4 engines retained their containers and zero restart counts. Startup
reported version 0.1.0 with approximate prefix routing active, local tokenizer
and raw KV routing in shadow, exact placement canary zero, and snapshot routing
off. `/health` remained `ok` with 2/2 replicas.

A label-isolated cold cancellation gate deliberately used otherwise-idle engine
A while live Helix affinity traffic occupied B. The request entered vLLM at
631ms, curl closed at 2.016s with no response bytes, the LB's A-specific
inflight/load reservation reached zero 46ms later, vLLM A reached zero running
requests 269ms later, and the disconnect counter advanced exactly once. The
privacy-bounded journal recorded `client_disconnect` at 2.002s.

Fresh serving gates then measured:

- locality 3 apps x 4 sessions x 2 turns: 24/24 success, 371,712 / 450,564
  cached prompt tokens (**82.5%**), with exactly three cold app prefills;
- concurrent same-app c12/max256: 12/12, exact 6/6 split, **452 tok/s**;
- direct idle-engine-A c12/max256 while production remained on B: 12/12,
  **794.5 tok/s**, within 3.4% of the 822.1 tok/s matched control;
- the first box c24/max256 cell completed 24/24 at 1,306 tok/s but is rejected
  as a regression comparison: a live 1,495-token Helix turn occupied B for
  roughly 4.5-5.4s of every 5.4s throughout the cell.

The live workload continued rather than yielding a homogeneous c24 window. It
therefore became the production soak instead of being interrupted for a
synthetic number. At the final acceptance sample the candidate had served 206
chat requests (84 non-streaming and 122 streaming), all HTTP 200, plus ten
successful compatibility/other requests. There were no upstream-error series,
warning/error logs, or container restarts; both probes remained up. B's exact
shadow inventory stayed trusted at 6,178 blocks / 1,580,560 tokens while A's
old retained replay stayed conservatively untrusted, which did not affect
ordinary serving. The uncontaminated A-pair capacity control and balanced
same-app gate close the performance check; the contaminated c24 number is not
used as a release claim.

The previous immutable LB digest
`sha256:26f7a30fb5523be5b8fdecc251545a33580eb9b4fb8c66eba4b512de7a32052f`
remains the rollback. The candidate is accepted and stays live: correctness,
locality, balanced routing, isolated capacity, cancellation, health, restart,
and real-workflow soak gates all passed. A future idle-box c24 sample may update
the operating-range record but is not needed to manufacture a release result.

## 2026-08-13 — r70 snapshot host-authority setup

The remaining production-admission blocker for issue #41 was reproducible host
authority. A fixed, idempotent helper now owns the exact service identities,
six tmpfs authority directories, and four independent create-once secrets used
by the dual-engine snapshot overlay. It has no production path or numeric-ID
overrides, rejects name/number collisions and unsafe existing material before
ordinary setup mutation, never repairs or overwrites secrets, and keeps Caddy
membership behind a separate explicit metrics-only opt-in. Metadata and signed
attestation outputs remain owned by their existing provisioners.

Twelve in-memory policy tests passed in 0.001s, covering first apply and rerun,
read-only completeness, identity collisions, unsafe paths/filesystems, hard
links, invalid or reused secrets, bounded metadata, non-login accounts, and
Caddy session-group exclusion. The existing Drone Python-discovery lane picks
them up without a CI-pipeline change.

A read-only node06 audit under the deployment lock found no conflicting names,
UIDs, GIDs, paths, or secrets. `/run` is tmpfs and `/run/secrets` is currently
absent, which is the expected safe first-run shape. The LB and both TP4 engines
were running with zero restarts after the audit. No identity, group, directory,
secret, Caddy membership, container, route, image, engine, or GPU state changed.
The helper must land and pass Drone before an operator applies it; the first
companion deployment remains snapshot-routing-off and engine-restart-free.

## 2026-08-13 — r71 node06 snapshot off-mode admission

The qualified v0.1.0 LB and companion manifests were pinned in #104, then the
production snapshot contract was exercised under the node06 deployment lock.
The hardened helper created the fixed non-login UIDs/GIDs, six distinct setgid
tmpfs directories, and four independent create-once secrets. Read-only setup
validation and the production `pre-provision` gate passed. Fresh metadata was
captured from both unchanged r34 engine processes and both authenticated
attestations were published; the full host gate then passed.

The first attestation attempts demonstrated two useful fail-closed edges. One
metadata capture exceeded the default 30-second freshness bound while the
companion image was pulled and was rejected as `stale_metadata`. A subsequent
capture used an older node06 helper without the process-start field and was
rejected as `malformed_metadata`. The current repository helper was installed,
each engine was recaptured immediately before its one-shot provisioner, and the
resulting root/session-group mode-0440 attestations passed full validation. No
engine was restarted or otherwise changed.

Both digest-pinned v0.1.0 companions started as UIDs 12001/12003 with zero
restarts and became Docker-healthy in about five seconds. Their private metrics
sockets reported listening and connected owner tasks, but both source phases
were fenced with zero indexed blocks. This is the honest recovery boundary:
both vLLM publishers have aged past a reconstructable sequence-zero generation,
so a newly introduced long-lived consumer cannot infer current exact state.
Snapshot shadow was not enabled and no engine was restarted to create a pass.

The LB was then recreated with the protected mounts and UID 12002 while both
snapshot and exact modes were explicitly off. Admission took 2.062s, `/health`
remained 2/2, and an actual c1/max16 streamed completion succeeded at 131.4ms
TTFT and 364.9 per-stream decode tok/s. Both engine container IDs, start times,
and zero restart counts were unchanged. Since neither compact source was yet
authoritative, the normal raw-event-shadow LB configuration was restored in
2.282s rather than sacrificing useful observation telemetry; approximate
routing remained the serving authority throughout.

The two companions stay running to retain future live generations. The next
issue #41 experiment starts only after each engine's next natural rollout makes
its companion source authoritative: enable snapshot shadow, perform repeated
LB-only restarts, require recovery p95 below three seconds, and then begin the
100,000-decision exact-versus-approximate comparison. Caddy metrics membership
and routes remain unapplied until that state is useful, so no Caddy restart or
external traffic interruption occurred.

## 2026-08-13 — r73 agent-corpus output-budget correction

With issue #41 waiting on natural engine generations, the idle two-TP4 box was
used for the next non-disruptive issue #10 slice. A fresh deterministic c1
smoke passed all five agent/DSML cases in 3.099s: 100% protocol validity,
833.8ms streaming TTFT p95, 2.06ms median mean-ITL, 135.9 output tok/s, and
726.1 successful tasks/GPU-hour. The subsequent bounded 0/256KiB cold/warm
c8/c16 run used both replicas concurrently and stopped on its first protocol
failure rather than continuing through the full matrix.

All four zero-prefix cells passed, 60/60 requests total. Their route splits
were 6/4, 6/4, 11/9, and 10/10. Cold c8/c16 produced 117.7/450.9 output tok/s
and 2.087/2.575s TTFT p95; warm c8/c16 produced 107.5/277.3 output tok/s and
7.064/0.986s TTFT p95. The warm-c8 tail and throughput inversion make this a
correctness pass, not a variance-qualified performance result.

The first 256KiB/c8 cell was 9/10 valid. One `typed-required-stream` response
used exactly the case's 192-token maximum and omitted the required nested
metadata object while still returning a structured tool call. A fresh
single-request schedule at the same 192-token cap passed 5/5, using 184-186
tokens, which showed that the cap was marginal rather than a deterministic
parser break. Raising only this synthetic case to 256 passed 8/8 at c8; valid
calls used 184-206 tokens with a balanced 4/4 route split. No content or tool
arguments were retained.

The committed corpus now reserves 256 tokens for that required nested JSON and
a unit test prevents lowering the bound. This is a benchmark correction, not a
serving-policy change: a correctness oracle must not create intermittent
truncation and misclassify it as an engine regression. The full matrix resumes
from the corrected corpus. LB, both engines, and both companions stayed healthy
with zero restarts after the experiments.

## 2026-08-13 — r74 corrected 256KiB agent matrix

The corrected deterministic 256KiB c8/c16 cold-first/warm slice ran three
times through the released v0.1.0 LB, using both TP4 replicas concurrently.
All 180 requests were protocol-valid. Aggregate route counts stayed bounded:
c8 cold-first 14/16, c8 warm 17/13, c16 cold-first 32/28, and c16 warm 33/27.
The LB, both engines, and both snapshot companions remained healthy with zero
restarts after the runs.

| cell | TTFT p95 median (range) | output tok/s median (range) | tasks/GPU-hour median (range) | cache-hit median |
| --- | ---: | ---: | ---: | ---: |
| c8 cold-first | 8.365s (8.200-8.799) | 57.6 (48.1-98.5) | 285.4 (248.2-496.3) | 79.5% |
| c8 warm | 1.563s (1.294-1.691) | 138.9 (134.3-317.2) | 692.2 (690.6-1,633.3) | 99.7% |
| c16 cold-first | 8.920s (8.830-9.482) | 159.8 (151.0-166.9) | 824.8 (780.1-835.6) | 89.7% |
| c16 warm | 2.138s (1.755-2.187) | 448.9 (416.5-461.3) | 2,207.6 (2,117.7-2,380.5) | 99.8% |

At the median, reuse reduced TTFT p95 by 81.3% at c8 and 76.0% at c16;
successful-task capacity was 2.43x and 2.68x the corresponding initial wave.
Output throughput was 2.41x and 2.81x. The wide c8 throughput range remains
visible rather than being averaged away.

"Cold-first" is intentionally precise: each cell launches concurrent sessions
with one shared 256KiB prefix and a fresh salt. The first request placed on an
engine is cold, then its peers may reuse that prefix before the wave finishes;
the 79.5%/89.7% cache rates therefore do not describe independently cold
requests. Likewise, total-token throughput is dominated by cached prompt-token
accounting and is not a compute-throughput claim. The meaningful result is the
protocol pass plus the matched cold-first/warm TTFT, output-token, and
successful-task comparison.

End-to-end matrix wall times were 46.771s, 42.387s, and 35.017s (42.387s
median), demonstrating a sub-minute iteration loop for this bounded two-pair
slice. The remaining issue #10 work is the c1 and 0KiB three-run coverage plus
sovereign redacted trace-shape ingestion; no serving-policy change is justified
by this workload alone.

## 2026-08-13 — r77 completed deterministic agent matrix

The first attempted 0KiB repeats revealed a benchmark isolation bug rather
than a serving result: `add_prefix` returned the committed corpus unchanged at
zero, so `agent_matrix.sh` generated a fresh salt that never reached the
request. Those nominally cold cells inherited old KV state and reported a 53%
median hit rate. Their latency and throughput results are rejected.

#108 derives a fixed-size BLAKE2 cache namespace for every salt, including
zero-prefix runs. The digest is placed at the start of the first system message
so the first content-bearing cache block changes across runs; cold and warm
within one pair remain identical. Positive prefixes retain exactly their
requested byte size. Two focused tests prove per-salt identity, same-salt
stability, corpus immutability, privacy of the raw salt, and positive-prefix
size. The focused test took 0.05s; 168 Python tests took 2.08s. The widened gate
also passed strict Clippy in 6.76s, 330 Rust unit tests plus all integration
suites in 24.26s, and a 0.49s warm release verification. Drone #288 passed in
60s before the corrected script was mirrored to node06.

Three fresh-salt corrected 0KiB runs then passed all 210 requests:

| cell | TTFT p95 median (range) | output tok/s median (range) | tasks/GPU-hour median (range) | cache-hit median |
| --- | ---: | ---: | ---: | ---: |
| c1 cold | 0.354s (0.343-0.378) | 176.5 (168.0-182.1) | 892.4 (809.6-934.6) | 0.0% |
| c1 warm | 0.444s (0.442-0.466) | 171.1 (161.6-182.1) | 871.7 (853.3-901.4) | 64.3% |
| c8 cold | 1.494s (1.445-1.643) | 353.7 (326.1-365.6) | 1,765.4 (1,757.3-1,784.3) | 0.0% |
| c8 warm | 0.839s (0.725-1.010) | 491.1 (485.0-528.7) | 2,480.1 (2,361.2-2,536.3) | 64.7% |
| c16 cold-first | 2.194s (2.184-2.335) | 474.7 (458.9-504.8) | 2,510.3 (2,371.0-2,529.5) | 32.5% |
| c16 warm | 0.863s (0.846-0.985) | 811.6 (714.3-818.5) | 3,922.6 (3,624.0-4,286.5) | 65.1% |

The short serial c1 workload did not benefit from caching, so no latency claim
is made there. At c8, warm reuse reduced median TTFT p95 by 43.8%, raised
output throughput 1.39x, and raised successful-task capacity 1.40x. At c16 it
reduced TTFT p95 by 60.7%, raised output throughput 1.71x, and raised task
capacity 1.56x. The c16 initial wave already reused some identical concurrent
case state, hence `cold-first` and its 32.5% hit rate rather than `cold`.
Aggregate route counts remained balanced: c1 7/8 in each phase, c8 15/15, and
c16 29/31 cold-first plus 28/32 warm. Matrix walls were 21.793-22.665s with a
22.516s median.

The previously captured 256KiB c1 slice was unaffected because positive
prefixes already incorporated the fresh salt. It passed 30/30. Cold-first
medians were 0.755s TTFT p95, 41.5 output tok/s, 213.8 tasks/GPU-hour, and
79.6% cache hit; warm medians were 0.739s, 97.7 tok/s, 504.3 tasks/GPU-hour,
and 99.7%. One B-routed cold run reached 4.230s TTFT while the two A-routed
runs were 0.750-0.755s, so the wide 0.750-4.230s range remains explicit and no
c1 latency improvement is claimed. Its median matrix wall was 19.687s.

Together with r74's 180/180 corrected 256KiB c8/c16 slice, the complete
deterministic 0/256KiB × c1/c8/c16 × cold-first/warm × three-run matrix is now
420/420 protocol-valid. The three slice medians imply an approximately 84.6s
deterministic iteration, while keeping every result independently resumable.
The LB, both TP4 engines, and both snapshot companions were healthy with zero
restarts after qualification. Issue #10 now needs only the optional sovereign
redacted trace-shape ingestion; this matrix does not justify a serving-policy
change by itself.

## 2026-08-13 — r80 sovereign trace-shape calibration

The optional issue #10 trace lane now accepts only a strict versioned JSONL
shape schema containing numeric and enumerated fields. Input must be an
owner-only mode-0600 regular file directly below a mode-0700 directory. The
runner creates all messages, tool schemas, nested shared prefixes, and salts
synthetically; raw prompts, arguments, identifiers, credentials, token IDs,
and customer fingerprints cannot enter the schema or output. Seventeen focused
tests and all 185 benchmark tests passed locally, and Drone #294 passed the
repository quality gate before #110 merged as `0102769`.

The first four-shape synthetic node06 smoke proved why target lengths cannot be
estimated from filler alone. All four responses were protocol-valid, but their
authoritative prompt-usage deltas were +22, +407, +552, and +494 tokens, so
only one passed the bounded density gate. No tolerance was widened. Instead,
the runner now sends one small synthetic `/tokenize` probe per unique
protocol/history/tool/reasoning structure before GPU execution. It caps the
request at 30 seconds and the response at 1MiB, discards returned IDs in
memory, and adjusts only repeated synthetic filler. Missing, malformed,
oversized, or implausible calibration fails before inference; response usage
remains the final authority.

The corrected fresh-salt smoke calibrated four structural profiles with a
maximum 541-token template overhead. All four target prompt shapes then passed:
512/512, 4,610/4,608, 5,010/5,000, and 2,058/2,048 tokens. Routing split 2/2
across the replicas and the run completed in 3.31s. Three requests were fully
protocol-valid; the official-agentic auto-tool shape returned one structured
call with the wrong typed argument, so protocol validity remained 3/4 rather
than being retried until green. That failure is model-quality evidence and is
reported separately from the now-correct 4/4 workload-shape reproduction.

Only synthetic hand-authored shapes were used in this qualification; no
production or customer trace was captured. After the run the released v0.1.0
LB, both TP4 engines, and both snapshot companions were healthy with zero
restarts. This closes the issue #10 implementation surface without changing a
serving policy or restarting an engine.

## 2026-08-13 — r82–r84 reasoning-effort and output-budget matrix

Issue #14's first bounded policy experiment reused the five-case qualified
agent/DSML corpus rather than adding a content classifier to the proxy. #112
added explicit benchmark-only low/high/max reasoning and output-cap overrides,
fixed-cardinality finish outcomes, request latency, valid completion tokens per
task, and total tokens spent per successful task. A Rust regression test proves
that normal bounded caller `reasoning_effort`, `max_tokens`, and
`max_completion_tokens` pass through unchanged. Local gates passed 331 Rust
unit tests plus all integrations, strict Clippy, 188 Python tests, and a 0.41s
warm release verification; Drone #300 passed before merge as `9e02ca7`.

The initial node06 matrix ran 18 cells: deterministic and official-agentic
sampling, low/high/max effort, 96/192/256 output tokens, three corpus repeats
per cell, and concurrency five. It completed 270 requests in 88.43s with zero
transport failures. Every 96-token cell was 9/15 protocol-valid. The typed and
parallel required-tool cases consumed exactly 96 tokens and failed their
structural oracle; the three simpler cases passed. This rejects a universal
96-token cap without hiding the class-specific signal.

Two more fresh-salt rounds repeated all 192/256 cells in 57.39s and 54.70s.
Across the three rounds, 192 tokens passed only 256/270 requests: deterministic
low 37/45, high 44/45, max 45/45; agentic low 43/45, high 43/45, max 44/45.
The max/deterministic exception is not a promotion candidate: its median task
rate was 1,376/GPU-hour versus 1,478 at 256, while valid completion cost moved
only from 89.3 to 88.6 tokens/task. A cap that intermittently truncates the
same fixed tool oracle cannot be the default.

All six 256-token policy cells passed 45/45, 270/270 total. Official-agentic
median successful tasks/GPU-hour were 1,625 low, 1,565 high, and 1,525 max;
output throughput was effectively flat at 319.5, 317.3, and 318.3 tok/s.
Median TTFT p95 was 1.250s, 1.109s, and 1.198s, respectively. Deterministic
task-rate medians were 1,569/1,547/1,478, but the low cell ranged from 832 to
2,008 and its TTFT p95 ranged from 0.926s to 4.406s. The overlapping ranges and
small sample do not prove a reasoning-effort capacity win. High also used the
fewest median agentic completion tokens per task (85.7 versus 88.5 low and
94.3 max). Retain high as the default rather than optimizing noise.

The three-round 192/256 slice routed 261/279 across the two replicas; including
the 96 scout, all 630 requests split 311/319. No result had a missing/other
route or transport error. The released LB, both TP4 engines, and both snapshot
companions stayed healthy with zero restarts after the experiment.

Decision: do not change ramjet or the global serving policy. The useful
next boundary is Helix-owned and explicit: shadow a small versioned step-class
table, retain at least 256 tokens for typed/parallel tools, consider 96 only for
the simple classes that passed, honor caller overrides, and require equal real
workflow success before enforcement. No completion content, reasoning, or tool
arguments were retained.

## 2026-08-13 — r86 projected cold-residency pressure

The 64-app capacity cliff previously produced 35 exact all-zero decisions,
four raw-residency delta gates, 26 load gates, and zero `would_balance`
decisions. The load gate was doing useful queue isolation: by the time one
cold prefill's resident blocks were visible, the nominally emptier replica was
already processing its peer. Removing the gate would not distinguish reserved
prefill work from genuinely available cache capacity.

#114 adds a separate observation-only counterfactual. For an exact all-zero
request it combines each replica's authoritative resident-token count with a
conservative translation of bounded active load into current-request-
equivalent token pressure. It retains the full-prompt delta and existing
maximum-load gates and cannot mutate the selected route. The value is pressure,
not predicted future KV: active load may include decode work that never becomes
resident. Five bounded outcomes are exported for each fixed endpoint, and
`cachebench.py` captures them alongside the original raw-residency decisions.
No prompt, token vector, fingerprint, session, or upstream label is added.

The complete local gate passed strict Clippy, 333 Rust unit tests plus every
integration suite, 188 Python tests, the agent-corpus validator, and a warm
release build. The Rust lane took 5.35s through tests and 0.15s for the already
warm release verification; Python took 1.93s. Drone #304 passed before merge as
`ddcb956`.

The first image build had to pull and extract the dependency image into a cold
BuildKit worker, so it took 109.166s rather than the normal warm edit/relink
loop. The 14,467,850-byte runtime image transferred to node06 in 6.336s,
115.502s total. This is a cache-warmth regression in the development workflow,
not application build time; retain the populated builder before the next LB
iteration.

`rust-r86-projected-pressure-ddcb956` was deployed under the node06 LB lock.
Only `ds4-loadbalancer` was recreated. It reported two healthy replicas, zero
restarts, and all 25 projected counter series at zero. A normal chat smoke
returned HTTP 200 with choices and authoritative usage in 181ms. Two direct
2,135-prompt-token allocations then ran concurrently on the separate TP4 pairs
in 0.385s and 0.371s; both returned HTTP 200. Both engines remained on the r34
image with zero restarts.

The intended 64-app measurement was not admissible after the LB restart. The
two live consumers connected and received one batch each, but both publishers'
long-lived sequences were beyond the bounded 8,192-batch replay window. They
therefore remained `trusted=0` with `observe_only` batches, exactly as the
startup fence requires. Approximate serving remained healthy; projected
telemetry cannot evaluate without authoritative residency and emitted no
misleading result. Run the fresh-salt 52/64 boundary only after both engines
establish a new authoritative generation (or the production snapshot path is
qualified), then compare raw residency, projected pressure, route split, and
second-wave cold/partial/full survival before considering any placement change.

## 2026-08-13 — r89–r90 companion replay-churn fence and rollout

The first production-shaped companion audit found both services listening and
attested but correctly reporting `source_ready=0`. Engine B had accumulated 50
structurally invalid full replays plus four transport failures. Invalid replay
work consumed 33.57s in aggregate; transport failures held bounded attempts for
1,200.02s. Reissuing a completed, structurally invalid history against the same
synchronous publisher generation cannot make that history authoritative and
adds avoidable publisher work.

#116 changes only that terminal state. A structurally invalid completed full
replay now discards its private generation and retains the already-installed
SUB connection in fenced observe-only mode. Ordinary later events cannot cause
another replay or reconnect; an authenticated incarnation change or explicit
all-blocks clear may establish a new boundary. Transport failure remains
retryable because it does not prove the replay content invalid. A dedicated
test proves one incomplete replay request, no reconnect under a later ordinary
event, zero partial publication, and recovery on an authoritative clear.

The local gate passed strict Clippy, 334 Rust unit tests plus every integration
suite, 188 Python tests, both Compose validators, and release builds of the
companion and attestation binaries. The focused lane rebuilt for 28.50s but ran
its 12 tests in 0.04s. The widened Clippy and test walls were 12.03s and 16.85s;
the companion release relink took an unexpectedly slow 53.87s. Drone #308
passed, and main build #309 spent 131s/134s publishing the companion/LB images
in parallel after its quality gate. Keep these compiler and publisher cache
regressions visible; they are iteration costs, not serving measurements.

#117 pins the production overlay and validator to the immutable `4203b06`
artifacts: LB digest `sha256:9151c298...aa292` and companion digest
`sha256:86805b8c...d2578`. Both pulled images report the full merge revision in
their OCI labels. The complete host-authority check, production host validator,
semantic Compose validator, and dual-profile render passed on node06. The first
validator pass also caught a missing mirrored metrics-only Caddy snippet before
any container changed; syncing the repository artifact closed that admission
failure.

Under the common deployment lock, only `snapshot-companion-a` and
`snapshot-companion-b` were recreated with `--no-deps`. Both became healthy
with zero restarts. The LB and r34 engine start timestamps were unchanged, and
ordinary `/health` remained 2/2. Parallel direct allocations returned HTTP 200
with 2,137 prompt tokens in 0.369s and 0.371s. After the allocations, each
companion retained exactly one connect attempt/connection, authenticated
authority, and a listening socket; neither emitted replay/reconnect churn.

Both sources remain `source_ready=0`: by this rollout both engine generations
were already beyond the companion's bounded 10,000-step bootstrap window. This
is a safe admission failure, not a sub-3s recovery result. Do not clear or
restart a healthy engine solely for the experiment. Keep the companions alive
through the next independently justified engine generation, require source
readiness there, then enable snapshot `shadow`, perform an LB-only restart, and
measure authenticated recovery before collecting the 52/64-app capacity cells.

## 2026-08-13 — r92–r94 bounded replay diagnostics and companion rollout

#119 adds a closed `apply|boundary|tail|commit` reason to the existing
companion owner-event metric when the single bounded private replay fails. A
private commit failure now follows the same stable fenced observe-only rule as
other structurally invalid completed replays; transport failures remain
retryable. The dedicated metric test and 12 owner tests passed, followed by
strict Clippy, 334 Rust unit tests plus every integration suite, 188 Python
tests, both production Compose gates, and a companion release build. The warm
walls were 0.29s for formatting, 5.96s for Clippy, 7.34s for Rust tests, 1.93s
for Python, and 29.92s for the companion release link. Drone #314 passed in
69s; main build #315 published the LB and companion in 123s and 119s.

#120 pins the production overlay and its admission validator to the immutable
`123dd9d` artifacts. The companion is
`companion-rust-123dd9d@sha256:386c88b9...57cfa3`; its OCI revision is the full
merged commit `123dd9d94d883e9096de8176d3db49e1fdf0ed84`. The unchanged LB
admission pin is the corresponding `rust-123dd9d@sha256:9ffc514d...f105c`.
The semantic validator, all 10 adversarial Compose tests, and both-profile
render passed locally. Drone #316 completed the configuration-only PR gate in
27s.

On node06, the host-authority check, full production host validator, semantic
Compose validator, and both-profile render all passed before mutation. Under
the shared deployment lock, only `snapshot-companion-a` and
`snapshot-companion-b` were force-recreated with `--no-deps`; the complete
locked recreate/healthy/identity verification took 8.3s. Both new containers
are healthy with zero restarts. The LB and both r34 engine start timestamps and
restart counts remained unchanged. LB and direct A/B chat probes all returned
HTTP 200 in 0.131–0.139s.

Each companion remains authenticated and listening with exactly one connect
attempt and one connection. Both report `source_ready=0` and no
`replay_invalid` series because these already-aged engine generations cannot
start a bounded replay; importantly, the counts remain stable and there is no
publisher/reconnect churn. Snapshot routing remains off and approximate
serving remains 2/2 healthy. The next admissible readiness and sub-3s LB-only
recovery measurement still waits for an independently justified fresh engine
generation; this rollout does not manufacture one.

## 2026-08-13 — r95 fail-closed snapshot recovery gate

The next natural engine generation previously required another manual
inspect/Compose/poll/rollback sequence before issue #41's sub-three-second
claim could be tested. `bench/snapshot_recovery_gate.py` now packages that
operational boundary without weakening it. Read-only mode runs the production
host/Compose validators, immutable companion pin checks, current-container
health checks, and a base-service config-hash comparison that proves the exact
rollback is reproducible. It samples each metrics UDS twice and returns a
dedicated not-ready result before any mutation unless both sources are
authoritative, watermarked, in the ready phase, listening, and stable.

Explicit apply mode reserves a new mode-`0600` journal before mutation and
holds the common node06 deployment lock through five LB-only shadow recreates
and the mandatory rollback. Every sample requires two connected authoritative
LB inventories, 2/2 serving health, and unchanged engine container/image/start/
restart identity. Recovery is measured from the new LB process start; the
nearest-rank five-sample p95 must be at most three seconds. Success, timeout,
identity drift, or SLO failure all restore and verify the original base image
and Compose hash before releasing the lock. The journal excludes commands,
environment, secrets, socket paths, prompts, token IDs, responses, and logs.

Eleven focused tests cover authoritative metric parsing, duplicate/missing-
series fencing, exact-health cardinality, read-only and apply-mode refusal,
five-sample p95, mid-run failure, engine replacement/restart detection, locked
rollback, rollback-failure dominance, and no-overwrite journals. The first
node06 audit took 7.8s
including all validators and the one-second stability sample. It returned
`companion_source_not_ready` with both sources at zero indexed blocks and one
stable connection each. All five container IDs, start timestamps, and restart
counts were identical before/after, and `/health` remained 2/2. No Compose
mutation was attempted. The first `--apply` run remains correctly deferred
until a naturally fresh engine generation establishes authority.

The widened local gate passed strict Clippy, 334 Rust unit tests plus every
integration suite, 199 Python tests, the synthetic agent corpus, both Compose
validators, full profile render, and the release build. Python completed in
2.02s and deployment validation in 0.40s beside the single Rust lane. The Rust
lane took 60.12s, including a 33.28s release link from this worktree; no second
Cargo lane competed for the shared target.

## 2026-08-13 — r96 K5 standard versus block rejection

The checkpoint and pinned r34 runtime narrow issue #12 before GPU work. The
model declares `dspark_block_size=5`, and r34's own engine configuration rejects
K3 and K4 with an explicit incorrect/garbled-output error because speculative
depth must be at least five. K5 with standard or block rejection both pass
configuration validation. The supported one-variable matrix is therefore K5
probabilistic/standard versus K5 probabilistic/block, not six nominal cells.

`agentbench.py` now optionally snapshots the direct engine's bounded native
speculative counters after warmup and again after the measured work. Every cell
reports draft steps, proposed and accepted tokens, strict acceptance, accepted
tokens per step, and effective tokens per target step. A required mode exits
nonzero unless engine generation tokens and finished requests exactly reconcile
with authoritative response usage. The matrix wrapper exposes this only through
an explicit direct-engine metrics endpoint; it cannot accidentally claim
reconciliation for a two-engine LB cell. Two focused tests plus the complete
201-test Python suite passed in 1.76–1.78s.

Production was single-homed on engine A under the common deployment lock while
the unchanged r34 engine B was measured directly. Three mature K5/standard
rounds covered deterministic and official-agentic profiles, cold and warm
cells, and c1/c8/c16. All 420/420 requests were transport-successful,
protocol-valid, and exactly counter-reconciled. Across the 36 heterogeneous
summary cells, median output was 323.0 tok/s, median successful work was
3,154.2 tasks/GPU-hour, median strict acceptance was 87.65%, median effective
tokens/step was 5.365, and the worst TTFT p95 was 1.489s. The five-case
reconciliation smoke independently matched 459 generation tokens and five
finished requests exactly.

The committed `docker-compose.k5-block-canary.yaml` changes only engine B's
draft/rejection environment and leaves the base Compose as the one-command
rollback. B's effective environment was verified as K5, probabilistic, block;
A's container identity never changed. Candidate readiness took 563s. The first
block smoke was discarded because nine post-readiness JIT/warmup markers
overlapped it. After an additional warmup, a clean interval had zero late-JIT
or fatal markers and passed 5/5 at 184.8 output tok/s, 346.1ms TTFT p95, 91.46%
strict acceptance, and 5.573 effective tokens/step. That narrow c1 result
justified, but did not qualify, the matrix.

The broader result rejected block mode. Its first two rounds completed 280/280
measured requests with valid protocol and exact counter reconciliation, but the
candidate emitted 267 compile/warmup markers during the matrix, so those
performance intervals are observational rather than admissible. Even on that
generous basis, their median was 157.1 output tok/s and 1,619.6 successful
tasks/GPU-hour versus 321.0 and 3,154.2 for the matched first two standard
rounds. Median strict acceptance rose from 87.65% to 88.25% and effective
tokens/step from 5.361 to 5.398, demonstrating why proposal acceptance alone is
not a serving objective. Block's maximum cell TTFT p95 reached 7.967s versus
1.489s for standard.

Round three then stopped at the official-agentic warm-c8 boundary because its
warmup failed structural validation. The nine summaries completed before that
boundary remained 90/90 valid and reconciled; the failed warmup itself is the
correctness guardrail and ends the candidate. Decision: retain K5 probabilistic
drafting with standard rejection, do not run locality/box/Helix promotion gates,
and preserve the negative overlay for reproducibility. The rollback recreated
only engine B; normal dual-engine serving was restored after authenticated
readiness and identity checks.

The independently justified rollback also supplied issue #41's first fresh
engine-B generation under the production companion. A new mode-`0600` engine
identity was captured and the one-shot provisioner atomically published a
mode-`0440`, `0:12000` attestation for the restored process. The companion
accepted the authority change, attempted the bounded replay, and failed closed
at its `apply` boundary with zero indexed blocks; its attempt/connection/invalid
counters then stayed unchanged across two samples. The post-rollback recovery
audit therefore returned `companion_source_not_ready` in 2.66s without any
Compose mutation. Both engines remained healthy with zero restarts and ordinary
2/2 approximate serving was unaffected. This replaces the previous “wait for a
fresh generation” uncertainty with a concrete compact-index replay defect to
diagnose before snapshot shadow mode can be enabled.

## 2026-08-13 — r97 compact replay orphan parity and live B proof

A read-only probe against fresh engine B reproduced the compact companion's
`apply` failure without replaying long-lived A or changing either engine. In
4.484s it received six contiguous batches at sequences 0–5 containing 28
`BlockStored` events. The main MLA group contained six root hashes at canonical
block size 256 and one observed parent, plus one four-token partial MLA store
whose internal parent was absent. The probe recorded only bounded counts and
shape classes; it did not print token IDs or hashes.

The mismatch was local and conservative. `ExactKvInventory` already classifies
an absent-parent store as a filtered unsupported partial/orphan and makes no
residency claim. `SnapshotDigestDeltaAdapter` instead propagated
`DigestIndexError::ParentNotFound`, fenced the otherwise complete generation,
and published nothing. r97 now increments the compact adapter's filtered-event
count for that one error class while retaining fatal treatment for malformed
geometry, capacity, and other index failures. A unit test preserves the
canonical root while proving the orphan cannot be found; an owner-level full
replay test proves the source can commit at the final watermark with only the
authoritative root published. The pre-existing fatal-source test now uses a
zero block size, which is a genuinely inconsistent wire shape.

The widened local gate passed formatting, strict all-target/all-feature
Clippy, all 336 Rust unit tests and integration suites, all 202 Python tests,
and the locked release build. The candidate companion image was 11,808,478
bytes. A warm source edit rebuilt in 2.345s, transferred to node06 in 3.458s,
and completed the build/transfer loop in 5.803s.

Only `snapshot-companion-b` was replaced under the common deployment lock;
both r34 engine identities, the LB, and companion A remained unchanged. An
initial 86-token request correctly emitted no complete KV block and supplied no
watermark. A direct B request with 3,684 prompt tokens and eight completion
tokens then made the source authoritative within the next two-second sample,
with 19 indexed blocks and zero invalid replays. Two later three-second samples
remained ready and stable. A second fresh request with 2,485 prompt tokens
produced one live apply and increased the index to 28 blocks while replay
completion, watermark presence, and readiness all stayed one.

This is the first real fresh-generation proof that the compact source can
bootstrap and continue live ingestion on r34. The unpublished candidate was
removed and companion B restored to the immutable production `123dd9d` image.
Snapshot routing remained off throughout. The final qualification rollback
returned the LB to its safe A-only topology and cleanly stopped B with exit code
zero; A continued serving 1/1 with no restart. Publish and digest-pin r97 before
the next dual-engine restore so the fresh B generation is not spent on the
known-bad companion again.

## 2026-08-13 — r98 dual compact authority and canonical engine restore

The r97 companion fix was merged and published as immutable manifest
`companion-rust-979ff7b@sha256:5cc99e33308d4cd707c0fa77629b830870ec27d05b7381320a3d948132f476f2`,
then pinned and deployed on both snapshot domains. The companions remained
healthy with zero restarts. Restoring engine B initially exposed an unrelated
operational defect: its container still carried a stale campaign Compose label,
Triton MoE selection, and `VLLM_USE_B12X_FP8_GEMM=1`; auto-NUMA then restarted
the process repeatedly. The canonical base did not contain those settings.
Churn was stopped, the current metadata helper and render were synced, and B was
recreated only after its rendered config hash matched the canonical service.

The subsequent top-p safety default rollout recreated B and then A under the
common lock. B took 582s end to end (569s to readiness) and A took 576s (565s
to readiness); both finished with zero restarts, fresh protected metadata and
attestation, and no LB topology gap beyond the intended rolling single-home
interval. The deterministic five-case agent smoke passed 5/5, split 3/2 across
the replicas, measured 1.397s TTFT p95 and 86.5 output tok/s. Both corrected
companions bootstrapped the fresh generations and remained authoritative with
zero invalid replay events. The stable read-only audit reported 36 blocks /
9,216 tokens on A and 173 blocks / 44,288 tokens on B while normal approximate
serving remained 2/2.

Decision: treat running-container Compose labels and rendered config hashes as
part of every engine preflight. A repository file alone is not evidence of the
active service configuration. The long iteration in this experiment was the
two unavoidable model loads; stale-override detection itself should stay a
sub-second inspection before paying either load again.

## 2026-08-13 — r99 selected exact health and snapshot recovery proof

The first snapshot recovery attempt exposed two gate false negatives without
touching either engine. First, recovery timing waited for ordinary upstream
health even though both authenticated snapshots were already published. The
gate now records the first snapshot-ready wall/monotonic timestamps separately,
then allows the normal 15-second health loop to complete inside a 30-second
outer attempt. Second, `/health` still read the unused raw KV-event inventories
while routing selected compact snapshot inventories. The Rust proxy now obtains
content-free trust/block/token status from the same `ExactRouteInventory`
backend used by routing, for both direct and snapshot modes.

Formatting, strict all-target/all-feature Clippy, all 336 Rust tests, and all
203 Python tests passed. The 14,467,718-byte candidate LB took 34.14s for its
release link, 40.646s to build, 5.687s to transfer to node06, and 46.333s for
the complete edit-to-host loop. No engine or companion was recreated.

One manual trial accidentally supplied `.env.snapshot` as Compose's sole
`--env-file`. That correctly connected both snapshots but hid `.env`'s private
engine-probe token, producing authoritative exact fields beside a false 0/2
serving result. It was rolled back and normal 2/2 serving was verified. The
correct production-shaped trial exported the snapshot authority variables while
preserving Compose's default `.env`. Both snapshot route-ready gauges, 2/2
upstream health, and exact inventories of 36/173 blocks were established at
2.150s; the candidate had zero restarts. Its unconditional rollback restored
the pinned `rust-b0e0700@sha256:62d949e0e6b3880796fab6c12f148f24d3f76449cb8397da6e81fe6e57dd70a1`
LB with 2/2 health and released the common lock.

Decision: publish and digest-pin r99, then use only the repository gate for the
five-cycle sub-three-second qualification. Keep snapshot placement disabled
afterward; a successful recovery gate admits the 100,000-decision shadow
comparison, not production placement.

## 2026-08-13 — r100/r101 five-cycle snapshot recovery qualification

Drone #331 published the r99 LB as immutable
`rust-81f648c@sha256:531f341b86506427e6fc2bd28fd1e689cb4f38767a15661e919ec726ab4526be`;
the production overlay and semantic validator were pinned to that manifest.
Only those two stale node06 files needed synchronization. The candidate image
was pulled before measurement so registry transfer could not inflate recovery.
The read-only admission audit passed in 2.74s with both companions stable and
authoritative at 36/173 blocks, both engines and companions restart-zero, and
an exactly reproducible baseline rollback hash.

The first five-cycle apply stopped safely at iteration one after the 30-second
deadline and restored the baseline in 2.033s. Direct metrics showed this was a
gate defect rather than a recovery failure: both snapshot-ready gauges and both
connections were one from about two seconds onward, but each reconnect owner's
`attempts_active` gauge also remained one. That is the intended lifecycle—the
attempt future owns the authenticated consumer until disconnect. The gate had
incorrectly required zero. A production-shaped one-second diagnostic again
proved both exact inventories and 2/2 serving at 2.073s, and SHA-256 comparison
proved the local candidate and published image contained the identical Rust
binary. r101 changed the gate to require exactly one attempt plus one connection
and added negative tests for zero or multiple owners. Thirteen focused tests,
all 204 Python tests, the agent corpus, and Drone #334 (60s) passed.

The corrected immutable five-cycle gate passed every iteration. Process-start-
to-publication samples were 0.862262s, 0.884060s, 1.117349s, 1.137929s, and
0.880456s; nearest-rank p95 was 1.137929s against the 3.0s SLO. Compose-call-to-
ready samples were 1.658–2.399s. Every recovery reconstructed exactly 36/173
blocks and 9,216/44,288 logical tokens. Mandatory rollback passed in 2.024910s,
restored the immutable `rust-b0e0700` baseline with snapshot mode off, and
released the deployment lock. Both engine image/container/start identities
were unchanged and restart counts remained zero; final ordinary health was 2/2.

Decision: the issue #41 LB-only recovery acceptance gate is complete. Compact
snapshots remain observation-only. Next run the authenticated 52/64-app capacity
boundary and accumulate at least 100,000 revision-stable exact-versus-
approximate shadow decisions before considering placement.

## 2026-08-14 — r102/r103 cancellation proof and 52-app capacity boundary

An interrupted SSH scout initially appeared to leave one request on each
replica. Process inspection instead found the remote `cachebench.py`, its
`time`, shell, and `tee` still alive in one validated process group: the local
SSH client had gone away without terminating the remote benchmark clients.
After sending `TERM` only to that group, the first poll found both LB inflight
gauges and both vLLM running-request gauges at zero. This was a harness orphan,
not evidence that ramjet retained work after a client disconnect.

The serving cancellation path already races every upstream response body with
the downstream channel closing, drops the `reqwest::Response`, and releases the
load and inflight guards. The existing silent-SSE regression passed 20/20, and
the earlier r22 node06 close test measured 46ms to release LB state and 269ms
to reach zero vLLM running requests. r102 extends the deterministic coverage to
silent `application/json` responses and to cancellation before upstream
response headers. Closing a real raw-TCP client against an Axum proxy released
the pending upstream and load state in a 0.03s test. All new cases passed. The
final full Rust gate passed 337 unit tests plus all integration
suites in 15.05s including the test-binary rebuild. No production cancellation
change was needed.

The first 52-app snapshot-shadow capacity scout completed 104/104 requests but
was observational only: two unrelated requests changed the LB/native counters.
A second scout was stopped after 10/104 when post-engine-start B12X dense-GEMM
disk-cache-miss compilation appeared in the engine log. After those shapes had
warmed, r103 reran with a fresh salt, authenticated engine access, 52 distinct
529KiB prefixes, two waves, concurrency two, and strict zero-tolerance
reconciliation. It passed 104/104 in 711.81s with exact equality across response
usage, LB counters, and the summed native engine counters for requests, prompt
tokens, and cached tokens. There were no preemptions or new JIT/CUDA/NCCL/OOM/
Xid/traceback/fatal markers, both engines and the LB remained restart-zero, and
both compact inventories remained trusted.

The cell exercised a 26.86MiB synthetic working set and 15,146,762 prompt
tokens. The route split was 48/56. All 52 first-wave requests were cold; all 52
returning requests, after a reuse distance of 51, were partial hits. Returning
cache hit was 99.83% (7,561,216 cached tokens), overall hit was 49.92%, and
returning TTFT p50/p95 was 0.980/1.493s versus cold 25.790/33.773s. The shadow
policy recorded 50 exact/approximate agreements, one cold `would_balance`, and
only conservative delta/load gates otherwise. This cleanly qualifies the
52-app side of the capacity boundary and quantifies the high TTFT value of
preserving a long shared prefix.

The matched r104 64-app cell used the same 529KiB prefix, concurrency two,
two-wave ordering, strict reconciliation, and a fresh salt. It passed 128/128
in 1,801.80s with zero reconciliation spread across response usage, LB, and
native engine request/prompt/cache counters. There were again zero preemptions,
no forbidden engine markers, unchanged restart-zero process identities, idle
2/2 serving afterward, and both compact inventories remained trusted. The
route split was 56/72 across 18,642,276 prompt tokens and a 33.06MiB synthetic
working set.

This bracket found a sharp capacity cliff. All 64 first-wave requests were
cold. After a reuse distance of 63, only 28/64 returning requests retained a
partial prefix and 36/64 were fully cold. Returning-wave cache hit fell to
43.68% and overall hit to 21.84%. Partial-hit TTFT p50/p95 stayed excellent at
0.860/0.890s, but cold TTFT p50/p95 reached 33.527/51.240s; mean native queue
time rose to 5.370s. The 52-app cell's 48/56 route split leaves roughly balanced
per-engine state below capacity, while 64 apps split 56/72: the busier replica
receives about 36 distinct 145.6K-token prefixes, crosses its roughly 5M-token
resident boundary, and the ordered second-wave scan then thrashes. The exact
shadow saw 27 agreements and no safe move; for cold state it retained 71
projected choices, gated 25 on instantaneous load and three on less than one
full-prompt residency delta, and proposed no balance move under the current
zero-load-delta policy.

Decision: the 52/64 authenticated boundary is complete. The box-wide capacity
is close to 64 such prefixes only if first-touch placement is more even; a small
28/36 skew converts one replica's whole returning scan from warm to cold. Do
not infer that exact warm-prefix routing alone fixes this: the failing requests
had already been evicted. Use the planned revision-stable soak to sweep the
projected cold-balance load gate on the real captured decisions, then validate
one conservative shadow policy before any canary. Exact placement remains off.

## 2026-08-14 — r105 first served-source soak stopped by host loss

r105 added the off-by-default capture mode needed for the remaining issue #41
gate: marked, bearer-authenticated requests follow ordinary preparation,
routing, dispatch, streaming, usage, and cache observation; their marker is
stripped upstream; and only a complete primary-route HTTP 200 commits a bounded
exact-token source. After 104 served sources an explicit authenticated metrics-
listener control starts 100,000 serial marker-before/lookup/marker-after compact
comparisons with no additional inference. The runner requires two trusted
inventories before and after, exact response/LB/native usage reconciliation,
positive non-all-zero overlap, fixed policy-row totals, and zero hard trust,
lookup, candidate, attestation, timeout, or attempt-limit failures. This is 104
real served policy samples plus 100,000 revision-fenced compact lookups, not
100,000 independent served requests or a raw-versus-compact performance claim.

Strict Clippy, 347 Rust tests plus integrations, 209 Python tests, the agent
corpus, both ordinary and capture Compose validators, and the release build
passed. The release link took 34.92s; the complete cached image build and
Tailscale transfer took 45.67s. The candidate LB recovered two authoritative
inventories without touching either engine: 21,103 blocks / 5,402,368 tokens
on A and 18,177 / 4,653,312 on B. Both upstreams remained healthy while the
52-app, 529KiB, two-wave, concurrency-two source workload ran.

The first workload did not reach a result. At 96/104 logical requests only 57
had succeeded; content-free live metrics showed 49 committed sources at the
88-request progress point, with stable nonzero exact overlap. Many other marked
requests failed fast with HTTP 503 while ordinary 2/2 health and exact authority
remained present. The candidate lacked a terminal counter for the early
`pre_route_tokens == None` path, so this trial cannot distinguish tokenizer
busy/unattested/timeout from a revision change and is not admissible evidence.
At approximately 96/104 the SSH connection closed and node06 disappeared from
Tailscale. The remote shell had installed an unconditional rollback trap, but
the host remains unreachable at the time of this entry; rollback, engine
identity, and host reboot/OOM state are therefore unverified. Nothing observed
before connectivity loss establishes that the LB caused the host outage.

Decision: reject the r105 trial. r106 must retry only an explicit proxy-signed
pre-dispatch tokenizer/attestation admission, place all attempts under one
absolute logical-request deadline, and require retry-reason/source-counter
equality so an upstream or health failure cannot be hidden. Run the next trial
through the detached, common-lock-owning `node06_shadow_soak_gate.py`; it must
verify the exact snapshot-shadow/soak-off baseline rollback before releasing
the lock. Do not resume node06 mutation until connectivity returns and the r105
rollback plus unchanged engine identities have been proved.

## 2026-08-14 — r106 local shadow-soak recovery qualification

r106 classifies and signs only the two safe pre-dispatch retry conditions,
`tokenizer_unavailable` and `attestation_changed`; upstream, no-healthy, and
generic HTTP 503 responses remain non-retryable. The client gives every logical
request one 330-second deadline, caps retry count and delay, and requires its
aggregate retry reasons to equal the proxy's fixed-cardinality source-attempt
counters. This prevents a retry from concealing serving or upstream failure.

The detached node06 owner now binds the immutable candidate, digest-pinned
baseline, Compose project/config/file identities, engine process starts,
companion identities, protected environment, and every executed helper digest.
It copies rollback inputs into a private directory, proves that the frozen
baseline and candidate reproduce the admitted hashes before mutation, and
holds the common deployment lock until rollback verifies. A canonical rollback
failure forces the second attempt onto the already-proved frozen inputs; signals
are latched while rollback is active, and the documented 900-second systemd
stop budget covers the maximum admitted double-attempt recovery window.

The full local gate passed: strict Clippy and 348 Rust unit tests plus every
integration suite completed in 5.87s; all 230 Python tests completed in 1.86s;
the five-case agent corpus and both ordinary/capture production Compose
validators passed; and the warm release build completed in 0.15s. Two
independent blocker-only reviews found no remaining code-level rollout issue.
The cached serving-image build took 36.22s, of which 31.64s was the expected
thin-LTO source relink; the resulting runtime image was 14,492,167 bytes.
node06 still timed out over both Tailscale and SSH, so this is local recovery-
tool qualification only. The 104-source/100K live journal, r105 rollback audit,
and unchanged engine-identity proof remain mandatory before issue #41 can
advance.

## 2026-08-14 — r107 local session-affinity shadow foundation

r107 adds a default-off, observation-only primary/secondary assignment for the
existing bounded `X-Session-ID`. An independent 32–256-byte key drives
HMAC-SHA256 rendezvous ranking over opaque upstream ordinals. The prospective
primary is admitted only within a configurable delta of the least-loaded
healthy replica; otherwise the preassigned secondary is considered under the
same gate. A small cache-equivalent bonus is then compared with the complete
approximate-router ordering: weighted score, raw-overlap tie-break, and rotated
ordinal. The normal and exact serving decisions remain untouched.

The first review found that the initial shadow implementation treated a
weighted-score equality as a migration without applying raw overlap and
rotation. That would have corrupted promotion evidence despite being
serving-safe. The comparator and tests now match the router exactly. Telemetry
also separates secondary consideration caused by primary health from load
gating, distinguishes an unavailable assigned pair from a global outage, and
preinitializes every endpoint/outcome series. A proxy integration proves a
session mapped away from the cold approximate winner still dispatches to the
approximate replica and strips the private header upstream.

Route journal v5 records only the policy version, bonus/load bounds, typed
outcome, and primary/secondary/target ordinals. It contains no session ID,
HMAC score, key, prompt, token, or hostname. `route_replay.py` independently
reproduces the Rust decision and target, reports record mismatches, filters
outcomes, and sweeps the bonus/load delta. This is deliberately stateless
prospective assignment—not learned previous-replica affinity and not serving
failover. Placement still requires an explicit exact/session composition,
dispatch-time atomic health/load admission, a percentage gate, and live
cache/TTFT evidence.

Local qualification passed: strict all-target/all-feature Clippy; 363 Rust
unit tests plus every integration suite in 18.04s; 232 Python tests in 2.54s;
the five-case agent corpus; ordinary Compose rendering; and both snapshot
Compose validators. A second independent read-only audit found no remaining
actionable blocker after rechecking every initial finding. The source-changing
thin-LTO release link completed in approximately 28s wall time; the warm locked
release verification took 0.15s and produced a 12,419,480-byte stripped LB
binary. The accidental worktree-local Cargo target was removed, recovering
5.7GiB while preserving the shared canonical cache. node06 remained
unreachable, so no live r107 inference or TTFT claim is made.

## 2026-08-14 — r108 local compatibility serving-admission foundation

Issue #15 had an availability gap between existing renderer attestation and
ordinary inference: a mismatch fenced exact tokenization but the same replica
could still pass `/v1/models` and receive traffic. The first r108 draft tried
to enforce the existing separate `/v1/models` and `/version` observations. An
independent availability review rejected it: a process restart between those
requests could combine two incarnations, the router stayed healthy during the
second await, initially fenced replicas were probed serially, and the timeout
was incorrectly coupled to tokenization.

The retained design adds a separate default-`http` admission policy whose
explicit `compatibility` mode requires local golden validation plus the
SHA-pinned manifest and one atomic engine identity response. That schema binds
an opaque process incarnation, model ID/root/context, engine version and image
digest, tokenizer hash, and renderer profile in a single bounded document.
The incarnation is syntax-checked but never retained, logged, labeled, or
journaled. A normal compatibility recheck first removes that replica from
serving/failover; when it is the last admitted replica, its previous admission
stays published only for the bounded request. Match admits it, mismatch keeps
or makes it fenced, and a later match restores it. Router health is cleared
before publishing a failed admission, preventing a post-mismatch dispatch
window. Transport/unavailable and semantic-mismatch outcomes are separate
bounded metrics. `/health` exposes only mode, ordinal, health, and a
compatibility boolean.

The gate is independent of KV events and does not enable exact placement.
The node06 Compose surface exposes it with the unchanged `http` default, so
merging or deploying this image cannot alter serving admission until an
operator explicitly opts in. The mode requires at least two upstreams.
Initially fenced replicas are probed concurrently; later rounds try unhealthy
replicas first. Probe concurrency is capped at eight. The last admitted replica
continues serving only during its bounded atomic identity request; mismatch or
unavailability then fences it instead of preserving stale admission. A
dedicated 5s/30s-max timeout is independent of tokenization. Focused
config/manifest/proxy tests prove explicit parsing, atomic schema mismatch,
startup fencing, concurrent peer admission, match-to-real-dispatch, fencing
during an in-progress check, mismatch-to-zero-dispatch, and recovery.

The engine-side atomic endpoint does not yet exist on node06, so compatibility
mode must remain off and no live serving or performance claim is made. After
the full local gate, the next step is to publish the endpoint from the complete
engine runtime-bundle manifest, then single-home production on the peer and
qualify mismatch/recovery without restarting either engine.

Final qualification after independent review passed `cargo fmt --check`,
strict all-target/all-feature Clippy (3.85s), 371 Rust unit tests plus every
integration and doc-test (7.97s warm), agent corpus validation and 232 Python
tests (2.18s), ordinary Compose rendering, and both snapshot Compose validators
(0.62s). The final thin-LTO `ramjet` release relink took 32.72s and produced
a 12,446,264-byte binary. The removed Go oracle was not run because the Rust
cutover no longer contains a Go module. The independent final audit found no
remaining merge blocker. node06 was still unavailable, so no runtime mutation
or inference claim was attempted.

## 2026-08-14 — r109 local in-process vLLM identity endpoint candidate

The first issue #15 engine publication design considered a separate identity
sidecar. That would either put another proxy hop on every inference request or
require a second LB endpoint/authority mapping. The retained candidate instead
uses vLLM's supported `--middleware` import surface. A standard-library-only
ASGI class intercepts exactly `GET /v1/mini-dynamo/identity` inside the same
frontend process and passes every other scope directly to the existing app.

Startup loads the committed compatibility manifest through a no-follow regular
file descriptor, caps it at 1MiB, authenticates its SHA-256 in constant time,
and validates the exact model/engine/tokenizer/renderer schema. It then compares
the live vLLM distribution version, configured served-model name/context, and
the no-follow tokenizer artifact digest. The response does not include goldens
or request classes. Its opaque incarnation combines the kernel boot ID with
`/proc/self/stat` process-start ticks and is rebuilt on the control request,
binding the document to the current API frontend process. The
endpoint performs its own constant-time, exactly-one bearer check rather than
depending on vLLM middleware ordering. Initialization failures and HTTP errors
are content-free.

The production-shaped overlay is explicit and still leaves LB admission at
`http`. Review found that the first draft incorrectly mounted on Infernal's
Python path while targeting Gilded r34. The corrected overlay pins the immutable
r34 digest and mounts inside its `/opt/vllm/vllm` package. Both engines retain
the exact qualified KV-event publisher and top-p JSON; the middleware and
manifest mounts are read-only binds with host-path creation disabled. A
semantic validator rejects implicit base activation, an admission-mode change,
mutable/wrong engine images, stale pins, wrong mounts, missing auth, duplicate
options, or semantically changed qualified engine arguments. Six middleware
and six Compose tests cover this local contract.

A seven-round, 200,000-call-per-round synthetic ASGI fast-path microbenchmark
measured a median 53.1ns direct no-op await and 169.7ns through the middleware,
or 116.6ns added per ordinary request on this development host. This isolates
the Python wrapper only; it is not a vLLM HTTP or inference latency claim. The
candidate still re-publishes the manifest model-root and renderer claims without
a live golden-render proof; the image binding is proved by Compose rather than
inside the process; and its incarnation identifies the API frontend rather than
the separate EngineCore/KV publisher. It is therefore diagnostic only and MUST
NOT authorize LB compatibility mode. It still requires pinned-image import
preflight and one-engine node06 correctness/performance qualification before
any rollout, and node06 remained offline during this work.

Public inspection of the exact OCI digest confirmed the image config digest
`sha256:0ff4b1de4e950cf48dd0405562908a2f81597f4524698c0291ac2c40514ae17e`,
`/opt/vllm` source copy, and pinned vLLM commit. That is sufficient to select
the package mount path but is not a substitute for importing inside the full
image. A full local pull was deliberately avoided because this is a large GPU
runtime image and the same no-GPU import can run against node06's warm image
cache when the host returns.

Final local qualification passed 12 focused middleware/Compose tests (0.54s),
244 complete Python tests plus agent corpus validation (2.40s), ordinary
Compose rendering, all three semantic deployment validators, `git diff
--check`, Rust formatting (0.31s), strict all-target/all-feature Clippy
(0.26s), 371 Rust unit tests plus all integration/doc tests (5.22s), and the
cached release build (0.16s). Both normal and tag Drone deployment lanes run
the serving validator and Docker-capable Compose mutation tests; the generic
Python lane may safely skip those tests when Docker is absent.

## 2026-08-14 — r110 live renderer/model proof and exact r34 preflight

r109 deliberately re-served the pinned renderer and model-root fields without
live proof. Source inspection of the exact r34 vLLM fork showed that a custom
class middleware is outermost but can call its inner ASGI chain without
recursion. The initialized `/v1/models` and `/tokenize` handlers read the real
FastAPI app state, while `/health` observes `AsyncLLM.errored`. EngineCore is a
separate child, but the pinned client monitors it, marks the frontend dead on
exit, and has no respawn path. This permits a stronger frontend-process proof
without a loopback HTTP hop or a vLLM patch.

The first implementation exposed two source-level bugs that the happy-path
mock missed. First, calling the inner chain with a fresh ASGI scope omitted the
real FastAPI `app`, so every actual handler would fail at `request.app.state`.
The retained code clones the authenticated outer scope and replaces only the
synthetic request fields. Second, vLLM's `with_cancellation` decorator spawns a
handler and disconnect listener but has no cancellation `finally`; directly
timing out the wrapper orphans both. The retained adapter shields the inner app,
signals `http.disconnect`, waits 250ms for cooperative cleanup, and uses
emergency cancellation only after that. An exact-decorator-shaped regression
proves no child remains after timeout.

The first authenticated identity request now checks live health, the exact
model ID/root/context from `/v1/models`, all ten committed `/tokenize` token
counts and big-endian-u32 digest goldens, and health again. Only a complete
match is process-cached; every later identity request still checks health. A
fixed 4s proof deadline is below the LB's 5s admission deadline. Responses and
failures remain content-free, token IDs never leave the inner call, concurrent
first checks share one lock, and failed/timed-out proofs are retryable rather
than cached. The real inner middleware records one models and ten tokenize HTTP
observations on that first proof; they are bounded control traffic and never
reach inference scheduling.

The exact-image runtime preflight also disproved r109's inferred mount. r34
contains a source copy under `/opt/vllm`, but its `sys.path` imports the installed
package from `/opt/venv/lib/python3.12/site-packages`; importing the overlay from
the source-tree mount failed in 6.68s. Mounting the standalone module in the
installed `site-packages` root passed in 0.47s warm with network disabled and no
GPU. The image's installed vLLM version exactly matched the manifest, and its
Python 3.12 runtime loaded all ten committed goldens. The locally cached image
is 12,525,646,780 bytes, so this pull stays outside normal local/Drone loops.

A seven-round, 200,000-call-per-round synthetic ordinary-path check measured a
66.3ns direct no-op median and 219.0ns wrapped median, or 152.7ns added on this
run. The control-path additions do not execute on inference requests; this is
Python call overhead only, not HTTP or inference latency. node06 remained
offline, so the live first-proof duration, metrics side effects, normal
inference correctness, and rolling availability gate are still unqualified.
Compatibility admission therefore remains prohibited.

Final local qualification passed 12 middleware tests in 0.37s, 7 semantic
Compose tests in 0.56s, all 251 Python tests in 2.85s, agent corpus validation,
all three deployment validators, formatting, strict all-target/all-feature
Clippy, 371 Rust unit tests plus every integration/doc target in 5.41s, and a
locked release build in 10.15s. The removed Go oracle was not run because the
completed Rust cutover has no Go module. After the final schema/test edits, a
network-disabled import of the current middleware in the exact pinned r34
image passed in 0.50s; the mounted file SHA-256 was
`85362e6c35d4f7d0decf1e26b2baacb83d06243c622046cc072e98a1b4c4ca0d`.

## 2026-08-14 — r111 separate serving-runtime authority and EngineCore ownership proof

r111 leaves the renderer/tokenizer compatibility manifest at schema v1 and
unchanged SHA-256
`4ae2503554fa7089bc455e2ee89af0677c5cabec523d6b08d91a93d9ec9259aa`.
It adds a separate default-off serving-runtime manifest at SHA-256
`a8937e6a5801fef6df3df58d341950d65b515896212c30ce6695c90df17f65a4`.
That document links back to the exact compatibility digest and pins one
EngineCore plus the qualified ZMQ event endpoint `tcp://*:5557`, replay
endpoint `tcp://*:5558`, buffer steps 10,000, HWM 100,000, maximum queue
100,000, and empty topic. Keeping the two authority domains separate allows a
runtime-only change to fail closed without silently changing renderer scope.

The candidate schema-v2 endpoint obtains the exact pinned
`AsyncLLM`/`AsyncMPClient`/`CoreEngineProcManager` structure, requires one live
direct-child `BaseProcess`, and publishes separate frontend and EngineCore
boot-ID/PID/process-start incarnations. It compares the live typed
`KVEventsConfig` with the runtime manifest, requires the frontend and child to
share a network namespace, and maps the child's socket FDs to exactly one
wildcard `LISTEN` socket for each configured port. Process state is read before
and after the socket inspection to reject exit or PID reuse during proof. Rust
schema-v2 admission independently validates the linked manifest digest,
incarnations, cardinality, and exact KV configuration.

This evidence binds a process and its listening sockets. It does not show that
the publisher thread is live, that events advance, that sequence zero remains
available, or that replay is complete within its deadline. Those remain live
node06 event/replay qualification gates, so compatibility admission remains
default-off and `RJ_UPSTREAM_ADMISSION_MODE=http` remains required.

The exact cached r34 image remains
`voipmonitor/vllm@sha256:820181fbbc975cd5291c411cda9771d58fecee1636d916f508f47230df20592b`
(12,525,646,780 bytes, created `2026-08-10T18:44:25.216866263Z`). Its vLLM
base commit is `e2666d9a65f41fc376607531453cbd57c4c71016`, integration tree
`4d006a43928cdee01306691a766542c1e9bebb59`, integration lock
`e5cb5140cb2ec6a52cde5403d9e8ba2b7f30d2c31df25a70e3bb5e0c09b6a403`,
and patch SHA-256
`8a7269851ab5bfff8f730db9af6f19ac6c0fc26620ba32108ba17cfe4e51c903`.
The installed API, auth, health, model, tokenize, cancellation, `AsyncLLM`, and
core-client sources were byte-identical to that pinned base commit during the
offline audit.

The intended focused development loop is:

```bash
cargo test --locked compat::tests
python3 -m unittest bench.test_engine_identity_middleware \
  bench.test_serving_identity_compose
python3 deploy/dspark_0731/validate-serving-identity-compose.py
```

The final gate passed 374 Rust unit tests plus every integration and doc test
in 6.89s, warning-denied all-target Clippy, the release build, all 262 Python
tests in 3.222s, and the five-case agent corpus validator. The focused Python
subset included 18 middleware and 12 Compose tests. An exact
cached-image, network-disabled publisher probe initially exposed a real
`/proc/<pid>/fd` enumeration race: the descriptor used by `listdir` could close
before `readlink`, incorrectly rejecting a healthy process. r111 now ignores
only vanished descriptors and still requires both distinct publisher socket
inodes. The repeated exact-image probe constructed the pinned
`ZmqEventPublisher`, verified the real 5557/5558 wildcard sockets through the
shipped middleware, rejected a Unicode-numeral endpoint outside the Rust
grammar, and passed in 15.44s (28,400 KiB host-observed maximum RSS for the
Docker client/import run). The final middleware SHA-256 at that probe was
`8e3163f5b9d0ab766508c7767a5fbd17a2e1a37db72f5c595caf8d4a1e697c3d`.

At inspection time Tailscale reported
node06 offline (`LastSeen=2026-08-14T00:40:00.1Z`), and a three-second
batch-mode SSH probe timed out with status 255. No node06 mutation occurred;
live endpoint behavior, event/replay readiness, serving performance, and
rolling availability remain unmeasured for r111.

## 2026-08-14 — r112 exact launch/package/artifact authority and sub-second preflight

Post-merge Drone build 349 completed successfully in 194 seconds after every
quality lane passed. It published the LB as
`rust-02eb19d@sha256:2a6ffc70865604e5cfa2be4233cd71c9e4a93ce9d742f1ac7b875950d258c3d5`
and the companion as
`companion-rust-02eb19d@sha256:ea656e949b039ebe99542912bc45bc4ee4c3220d19a0d8454b86bb2efb8ea4d5`.

r112 expanded the separately pinned serving-runtime document to schema v2 at
SHA-256
`294b3130d696fdcfb2884f9e41bb705e439c63fd7c7c321a764121707af95ff4`.
It now carries the complete normalized vLLM argv, 68 allow-listed non-secret
environment values, eight package versions, the launcher hash, and the active
224,798,672-byte NCCL 2.30.4 library hash. The in-process middleware compares
all of those facts before it can publish schema-v3 identity. Only four
SHA-256 values cross the authenticated endpoint; raw argv/environment never
enter LB logs, metrics, or journals. Rust admission compares each evidence
domain independently and emits only bounded mismatch labels.

The new GPU-free `bench/serving_runtime_image_probe.py` renders the actual
base plus identity overlay, runs the immutable r34 entrypoint with networking
disabled and a read-only root, and replaces only the terminal vLLM executable
with a bounded evidence collector. Both service shapes matched the committed
argv, environment, packages, and artifacts. A took 0.88s wall / 28,360 KiB
host-observed maximum RSS; B took 0.60s / 28,768 KiB. This turns process
contract drift into a sub-second stop before a nine-minute model load.

The final local release gate passed warning-denied all-target/all-feature
Clippy, 374 Rust unit tests plus 38 integration tests (412 total), and the
locked release build in 54.79s wall. The five-case agent corpus and all 269
Python tests passed in 3.90s, all three deployment validators passed in 0.67s,
and the repeated two-service image probe passed in 2.61s total (A 1.871s, B
0.589s). The final middleware SHA-256 was
`52970a1ee285a9d61f609db3884677568b8d6b07c3a7bf603e41d76061cb02e3`.

The first exact probe disproved three assumptions before any GPU allocation:

- Production does not launch `/workspace/model`; the real command uses
  `deepseek-ai/DeepSeek-V4-Flash-0731` plus immutable revision
  `9e165c30e2704aec5d9d593cce3eebd58bbef1cb`.
- Compose's `GPU_MEM_UTIL=0.90` was never consumed by the launcher; the
  effective value was its 0.975 default. Canonical Compose now sets the real
  `GPU_MEMORY_UTILIZATION=0.975`, preserving current behavior while making
  overrides effective.
- The b12x-a16 launcher overwrites a Compose
  `VLLM_USE_B12X_FP8_GEMM=0` with one. Canonical Compose no longer makes the
  ineffective zero claim, and the runtime manifest records the actual value.
  The historical A8/A16 comparison remains an A8-versus-A16 comparison, but
  its statement that both cells retained effective FP8-GEMM zero was wrong.

The image already namespaces JIT/autotune paths by
`vllme2666d9a65-b12x7cecbb2c48-136ce64f2c43f0f8` under `/cache/jit`.
Base Compose still mounts the historical host cache at `/root/.cache`, so it
does not persist those runtime writes across a container recreate. Do not
blindly move the mount: a first bind would hide image-baked cache contents and
could create an avoidable cold compile. The next cache slice should inventory
and preseed the fingerprinted tree, use one engine only, compare first and
second restart readiness/JIT markers, and retain the peer throughout.

Node06 remained unreachable and no deployment state changed. Live driver,
kernel/topology, persistent-cache mount, representative warmup, event/replay,
and compatibility-admission qualification remain open.

## 2026-08-14 — r113 persistent JIT-cache pre-admission scaffold

r112 merged as PR 137 at `91fbf41`. Drone PR build 350 passed in 63 seconds;
main build 351 passed in 190 seconds and published
`rust-91fbf41@sha256:d7d0c1a146f95aaf79b34fdc55bcdec686b9941123f5c41abeee743a0608fbcb`
and
`companion-rust-91fbf41@sha256:ef343a53f0f0474bd4c23c42c10d784dee23ce91fd659d35e26396ff72841cd1`.

The first shallow r34 cache inventory appeared empty at 118,784 allocated
bytes. A new recursive, network-disabled exact-image probe correctly found the
deeper exception: one zero-byte FlashInfer JIT log under 26 directories. Its
SHA-256 is the empty-file digest and there are no non-empty files, links, or
special nodes below `/cache/jit`. The bounded repeatable probe passed in 407ms
without a GPU. For this immutable digest, mounting an empty host directory
hides no reusable compiled payload; a future image must be re-probed rather
than inheriting that conclusion.

r113 stages but does not enable a persistent-cache overlay. It pins the exact
r34 digest and fingerprint, gives engine A and B distinct writable host paths,
and refuses Compose-created directories. Semantic validation proves the
overlay changes only engine image identity plus `/cache/jit`, leaves the LB
unchanged, and keeps every selected runtime cache path inside one fingerprint
namespace. A read-only host gate requires canonical root-owned mode-0700,
disk-backed, distinct directories and at least 16GiB free.

The final local gate passed warning-denied Clippy, all 412 Rust tests, and the
warm locked release build in 6.15s wall; the five-case agent corpus plus all
276 Python tests in 3.69s; all four Compose validators and host-script syntax
in 0.68s; and the cache plus both serving-runtime exact-image probes in 2.04s.

Node06 remained offline at the same Tailscale last-seen timestamp, so no host
directory or engine changed. The admissible live experiment is one engine at a
time with production single-homed on its peer: compare first/second restart
readiness, JIT markers, cache bytes/inodes, correctness, and steady serving,
then retain the overlay only if the second start is clean and faster.

## 2026-08-14 — r114 deterministic image-derived runtime manifest

The r112 process authority was verified from the immutable image but its 68
environment values, package/artifact evidence, KV-event object, and four
domain hashes were still committed through a manual capture/edit cycle. r114
extends the existing real-launcher probe with an explicit `--output` mode. It
uses the exact same network-disabled, GPU-free entrypoint execution, retains
only the reviewed template's environment/package keys and artifact paths, and
atomically emits canonical schema-v2 bytes. Existing output replacement is
explicit and accepts only a one-link regular file under a non-symlink,
non-group/world-writable parent.

The generator derives normalized argv, selected environment, eight package
versions, artifact hashes, the exact KV-event JSON, and all four domain
digests. It rejects shape changes, sensitive argv, secret/password/credential,
access-key/private-key/bearer environment names, non-ASCII/NUL/oversized
values, unexpected KV fields, malformed artifact hashes, and unsafe output
targets with bounded messages. The Compose-to-launcher environment is also an
exact reviewed allowlist, so a newly introduced setting cannot silently affect
generation. Raw argv/environment remain absent from stdout.

The exact r34 generation completed in 637ms and was byte-for-byte identical to
`compat/deepseek-v4-r34-serving-runtime.json`, retaining SHA-256
`294b3130d696fdcfb2884f9e41bb705e439c63fd7c7c321a764121707af95ff4`.
This closes hand-edited field/hash drift inside ramjet. It does not claim
the external engine build emits or signs the evidence; that upstream
supply-chain integration and live node06 qualification remain open.

The final warm local gate passed warning-denied Clippy, all 412 Rust tests,
and the locked release build in 6.11s wall with 251MiB peak compiler RSS. The
five-case agent corpus plus all 280 Python tests passed in 4.06s, all four
deployment validators plus host-script syntax passed in 0.82s, and the exact
image/cache probes plus canonical generation comparison passed in 3.91s.

## 2026-08-14 — r115 fail-closed GPU thermal experiment guard

node06's cooling failed after the r105 workload and the host remained offline.
The closest admitted history was thermally substantial: the completed 52-app
cell ran 104 long-context requests for 711.81s and processed 15.15M prompt
tokens; the completed 64-app cell ran 128 requests for 1,801.80s and processed
18.64M. Both repeatedly prefetched roughly 145.6K-token prefixes across the two
TP4 replicas. r105 then began another matched 104-request source workload and
lost host connectivity around request 96. No temperature/power/fan telemetry
was captured, and the completed cells had no Xid, CUDA, NCCL, OOM, restart, or
fatal-runtime markers. The evidence therefore says the tests imposed sustained
all-eight-GPU load, but cannot attribute the cooling failure to software.
NVIDIA specifies the RTX PRO 6000 Blackwell Server Edition as passively cooled
and configurable from 400W to 600W per board, so eight cards represent a
3.2-4.8kW GPU power envelope before the rest of the server. Actual draw during
these cells was not captured. The product and `nvidia-smi` documentation are:
<https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-family/>
and <https://docs.nvidia.com/deploy/nvidia-smi/index.html>.

r115 adds `bench/node06_gpu_guard.py` as the required outer owner for sustained
request-generating GPU benchmarks. It validates an exact default-eight GPU
inventory with stable UUID/name identity, waits up to five minutes for every
GPU to reach a conservative 65C cool-start ceiling, and then samples per-GPU
temperature, power, power fraction, GPU utilization, and memory occupancy plus
box aggregates on a nominal one-second poll. Each query has a separate
two-second bound, so worst-case loss detection is approximately three seconds,
not an instantaneous one-second guarantee. Any completed 78C reading or
malformed, missing, or timed-out `nvidia-smi` sample cancels the complete
benchmark descendant tree.
On an abort request-generating descendants get a separate at-most-five-second
cancellation grace before KILL; a subsequent hot or lost sample escalates
sooner, while the deployment owner may retain a 780-second
rollback grace. Telemetry continues while available; loss immediately kills
request work but leaves the owner its bounded baseline-restoration grace. This stays below systemd's
900-second `TimeoutStopSec`, avoiding a race with baseline restoration. The
rollback-owner exception is explicit and reserved for the shadow gate; direct
and candidate roots remain request work and receive only that bounded grace.
The
mode-0600, create-once journal is append-only JSONL in an owner-only directory:
it fsyncs a start record, periodic checkpoints, and the final result. Records
contain stable GPU names and hashed UUID identities plus bounded aggregates,
thresholds, reason, label, timing, and child exit status; they never record argv
or the environment. A crash can truncate only the last line rather than erase
all prior telemetry. Stdout emits only run ID, status, reason, and exit code,
so journald does not duplicate the hardware fingerprint or telemetry.

This wrapper is only a last-resort request-generator stop. The server edition
is passively cooled, and `nvidia-smi` core sensors do not prove chassis airflow,
inlet/exhaust temperature, coolant state, unsupported board/memory sensors, or
the absence of thermal slowdown. Cooling repair, BMC/facility validation, and
independent inspection of driver slowdown reasons remain external
prerequisites.

The wrapper releases a command only after the outer process has installed its
descendant-tree owner. A universal exec shim arms parent-death handling before
launch, latches termination without interrupting child registration, supervises new
sessions as a subreaper, and forwards a sealed fresh capability to guard-aware
candidate/shadow owners. A regression SIGKILLs the outer guard and proves the
active candidate-owned request process stops; an injected tree-construction
failure proves the launch gate never releases the command.

The especially heavy 104-source/100K shadow gate and every fail-fast engine
candidate request stage now refuse to start unless they inherit the live guard
capability for all eight GPUs and an abort ceiling at or below 78C. Stable
policy is plan-bound; every candidate record separately links its fresh guard
run ID so a safe resume can use a new thermal journal. Candidate container startup, model
load, and JIT happen before `candidate_gate.py`, so this wrapper cannot protect
that phase. Until a container-aware rollout owner exists, candidate startup
requires one-TP4 isolation plus a manual BMC/facility and driver-telemetry
watch. Twenty-one focused guard tests plus the
existing shadow-gate suite cover exact telemetry parsing, internally
inconsistent data, cool-start rejection before child launch, successful child
exit with a final sample, thermal and telemetry-loss descendant-tree
cancellation, journal non-overwrite/permissions, and threshold policy. This is
local safety qualification only. Once cooling is repaired, the restart sequence
is idle read-only evidence including device-reported thermal thresholds, one
isolated TP4 soak, then a bounded dual-pair cell; no
52/64-app repeat is admissible before those gates pass.

The final local gate passed formatting, warning-denied Clippy, all 412 Rust
tests, and the warm locked release build in 8.07s wall; all 306 Python tests in
6.95s; and the five-case agent corpus, four production Compose validators,
capture-script syntax, and diff checks in 0.78s. The focused 51-test
guard/candidate/shadow loop took 3.43s, dominated by real parent-death and
process-tree regressions. No GPU or remote host was touched.

## 2026-08-14 — r116 default-off DSpark degeneration circuit breaker

With node06 deliberately untouched after the cooling failure, the open-issue
audit kept #41 open rather than substituting local evidence for its interrupted
live gate. Its authenticated LB-only recovery is already qualified at 1.138s
p95, but the revision-stable 104-source/100,000-comparison journal did not
complete before the host disappeared. The highest-value independent GPU-free
gap was therefore #32 Phase C: the proxy could observe DSpark acceptance in
bounded benchmark intervals, but it could not contain the reported sustained
all-position-zero failure while keeping the healthy replica available.

r116 adds a Rust-native `off|observe|quarantine` guard. Each engine is polled
independently through a two-second, 4MiB-bounded native `/metrics` request. The
strict parser accepts only the four required cumulative DSpark families and
exactly one coherent label domain, requires every configured K position, and
rejects multiple series rather than aggregating away a shard reset. It also
rejects malformed, duplicate, partial, non-finite, oversized,
unexpected-position, label-mismatched, identity-changing, or overflowed
samples. Detection requires positive draft steps, at least 256 new proposed
tokens, aggregate accepted delta zero, and zero accepted deltas at all five K5
positions for three consecutive complete windows. Idle, reset, inconsistent,
or unavailable windows break consecutiveness and can never cause an
availability action.

`observe` publishes only fixed-cardinality state and window telemetry. Valid
windows additionally expose strict acceptance, effective tokens per draft
step, and per-position acceptance ratios by opaque replica ordinal.
`quarantine` uses the same detector but atomically composes its sticky fence
with ordinary HTTP/compatibility health. A later successful `/v1/models` probe
cannot re-admit the process; new traffic fails over to a healthy peer, and if
all peers are fenced the proxy returns 503 without dialing either engine.
Clean or idle metrics do not clear the fence. Rearming requires a different
schema-v3 compatibility-attested EngineCore commitment; frontend-only identity
changes and EngineCore list order cannot rearm a quarantined engine. Before the
router fence is published, quarantine is committed to a canonical, bounded,
mode-0600 state file under a lifetime-locked mode-0700 directory. The
same-directory fsynced replacement survives LB reconstruction and is removed
only after the changed EngineCore commitment is durably published. A store
failure remains fail-closed and is visible through fixed-cardinality health and
metrics. A runtime-dirty marker is committed before startup; after an unclean
exit or poisoned mutation, the next LB starts every unresolved replica fenced
and persists its currently attested EngineCore as quarantined before serving.
Only a clean, fully resolved shutdown clears that marker. The validated raw
incarnations, URLs, and paths are never logged,
labeled, or journaled; the state contains only opaque domain-separated SHA-256
commitments and replica ordinals. Configuration therefore refuses enforcing
mode unless compatibility admission and a normalized protected state path are
both explicit.

The default deployment and identity overlay remain `off`, so this change adds
no engine polling or request-path work to the current serving contract. Compose
validation now rejects accidental DSpark enforcement in the diagnostic
identity profile. After cooling repair the live order is one TP4 pair in
`observe`, exact r34 metric-shape and false-positive qualification, then
dual-pair observe. The committed quarantine overlay and host setup/validation
tools are admission artifacts only; enforcement remains a separate
compatibility-admission decision. BOS-repetition detection and a bounded
per-request completion policy remain independent follow-ups.

Local evidence: all 412 Rust unit tests and 38 integration tests passed. The
focused 32-test DSpark/store/config/proxy loop proved strict parsing,
probe-resistant quarantine, one-peer failover, two-peer 503/no-dial
containment, pre-commit disk/memory preservation, restart persistence, and
changed-EngineCore-only durable rearm. It also covers the worst ordering where
a compatibility probe succeeds after a guard poll reads no attestation: the
threshold immediately fences, later persists a different exact EngineCore, and
a second observation of that same core remains quarantined. Independent safety
review found no remaining release blocker. Warning-denied all-target Clippy passed.
The five-case agent corpus and all 311 Python tests passed in 10.61s wall; the
DSpark host/Compose tests, production validators, base render, and diff checks
passed in 0.46s. The final widened Rust lane, including the edited thin-LTO
release relink, passed in 48.21s (release build 39.96s). No GPU, remote host,
image, or live deployment was touched.

## 2026-08-14 — r117 Infernal Invocation r11 no-pull candidate admission

The upstream Infernal Invocation r11 artifact appeared after the earlier r4/r5
qualification. Its immutable image is
`voipmonitor/vllm:infernal-invocation-vllm908522a-b12x5d648d9-fi1ac6942-cu133-torch213-20260813-r11@sha256:01b973d1ae132882bcc1bf62ea232f6aabe649dd4a89b961d81f3c41cc53f971`;
the image-config digest is
`sha256:f226a6fd788bb4af345a17b768654f1e5a7487a812746ccb117aa9b040a82294`.
Registry reads report a 2026-08-13 amd64 image, vLLM package
`0.26.1rc0+infernal.invocation.cu133.r11.vllm908522a.b12x5d648d9`, vLLM
integration tree `908522a320ecc26582926228c9644af085f5a86c`, B12X tree
`5d648d944a047d4fac5c2035309c207b3faebd9c`, and LMCache integration tree
`5fdf59cfa184bc15dc5414df0bd633da9e49aaae`.

The immutable r4 comparison keeps the declared CUDA 13.3, Torch 2.13, FlashInfer
0.6.18+cu133, InstantTensor 0.1.9, NCCL 2.31.2, the vLLM base commit, and the
LMCache base commit/version constant. It changes the vLLM, B12X, and LMCache
integration trees. Deeper config-history inspection also found that the same
named Kimi-K3 base tag records base content ID `sha256:651f0d...` in r4 and
`sha256:55b42a...` in r11. Native binary equivalence is therefore unproven:
this is not a vLLM-only experiment, and no performance or correctness
conclusion follows from the labels.

r117 adds a direct engine-B-only Compose overlay with a separate r11 cache and
a machine-readable manifest containing both the candidate and baseline
contracts. `bench/infernal_registry_candidate.py` concurrently reads both
immutable r4/r11 registry manifests and configs, hashes the raw manifest bytes,
and verifies both image/config digests, entrypoints, platforms, created times,
and every selected contract label without downloading layers. Its first
warm run passed in 2.70s. Eleven new focused registry/semantic-Compose tests
pass; the complete 34-test Infernal suite took 0.12s. Drone now runs the semantic
overlay validator as part of the deployment
lane; it intentionally does not perform a network-dependent registry check.
Immediate/reviewer repeats passed in 2.63-7.82s, recording registry variance
rather than claiming a fixed three-second network budget.
The final widened Python lane passed all 322 tests in 6.73s and the five-case
agent corpus remained green; all five existing production Compose validators,
the r11 semantic validator, and the base render passed in parallel with it. Independent review found
that the first overlay bypassed the validated vendor wrapper and remained
dual-homed. The corrected semantic gate now proves engine A is unchanged, the
LB engine/KV endpoints contain only A, the vendor wrapper is effective, and B
changes only by image, entrypoint, and isolated caches while retaining GPUs
4-7 and port 8013.

The post-repair decision order is fixed before spending GPU time: repeat the
2.7s registry gate, pull once outside measurement, validate the exact image's
`EngineArgs` without assigning GPUs, single-home production to A, and start
only B while manually watching BMC/facility and driver slowdown evidence.
After immutable metadata capture, the eight-GPU thermal guard owns a
five-request deterministic smoke, then the resumable code/prose c8 scout, then
the full six-cell direct matrix only if green. A two-round TP4 crossover is
reserved for a candidate near the promotion boundary. Cache-locality,
exact-placement, and box-capacity work remains serial and later. node06 stayed
offline and untouched; no image layer was pulled locally or remotely and no
GPU work ran.

## 2026-08-14 — r118 Infernal r11 transfer-size preflight

The immutable r4 and r11 registry manifests were compared without downloading
layers. r4 contains 95 layer descriptors resolving to 78 unique blobs and
12.750GiB compressed; r11 contains 96 descriptors resolving to 79 unique blobs
and 12.791GiB compressed. They share 51 blobs totaling 9.849GiB. Relative to
a retained exact r4 cache, r11 therefore needs 28 non-shared blobs totaling
2.942GiB; without r4, the cold transfer remains the full 12.791GiB. The read
took 8.3s and did not touch node06, Docker's local layer store, or any GPU.

This turns the first post-repair pull into a cheap precondition: inspect the
exact r4 digest already used by the rejected canary, preserve it if present,
then pull r11 once before engine-start timing. Do not prune r4 until r11 is
resident. The incremental figure is not guaranteed if node06's old image was
already removed.

Config history also shows r11 declaring ExLlamaV3 paths and revision
`704aefd743b390af4bd0fb429d1906f9b964c7d8`; r4 does not expose the same
config labels. The planned DS4 trial selects B12X-A16, so this is recorded as
another image/config delta, not assumed to be an active performance path.

## 2026-08-14 — r119 Infernal r11 complete config-delta admission

The earlier no-pull gate selected important provenance labels but did not bind
the complete effective image environment. A complete registry comparison found
five r11-only ExLlamaV3 variables and 24 changed existing variables. Most of
the latter are versioned cache paths, but `PYTHONPATH` gains ExLlamaV3 and
`CUTLASS_DSL_VERSION` changes from 4.5.2 to 4.6.2. Both images' CUTLASS labels
claim 4.6.2, so this is a real metadata inconsistency but not yet proof that the
installed package bytes differ. The pulled-image runtime/package probe remains
mandatory before GPU assignment. The named Kimi base-ID and native blob changes
also remain explicit reasons not to describe r11 as a vLLM-only trial.

Manifest schema v2 now binds the exact full environment delta, all
`local-inference.*` label additions/changes/removals, all other image-config
fields, layer descriptor counts, unique blob counts, compressed byte totals,
and shared/candidate-only blob shape. The live Docker Hub gate passed in 2.615s
without downloading a layer. The focused Infernal suite passed 40/40 in 0.118s.

The candidate Compose overlay now pins all nine qualified r4 launcher inputs
that had been left to r11 defaults: model path and model/tokenizer revision,
probabilistic draft sampling, standard rejection sampling, graph 96,
InstantTensor buffered loading, and `LMCACHE_MODE=off`. Its semantic render
gate passed and has negative coverage for every required setting. Production A
remains unchanged, the LB remains single-homed on A, and candidate B remains on
GPUs 4-7 and port 8013. node06 was still unreachable, so no image pull, GPU,
container, or live deployment was touched.

## 2026-08-14 — r120 Infernal r11 exact no-GPU runtime receipt

The immutable r11 image was pulled once onto the development host, outside all
benchmark timing. The transfer plus unpack took roughly five minutes and the
local filesystem moved from 273GiB to 232GiB free; node06 remained offline and
untouched. This is the cold setup cost, not an iteration cost. The local image
ID exactly matches the admitted manifest digest and reports the vendor wrapper
plus DS4 launcher entrypoint with no image command.

The existing serving-image probe now renders an arbitrary reviewed Compose
overlay and follows its effective entrypoint rather than hard-coding r34's
direct launcher. For r11 this exercises `lmcache-mp-wrapper.sh` with
`LMCACHE_MODE=off`, then `serve-ds4-flash.sh`, while replacing only the terminal
vLLM executable. The final probe requires the local image (`--pull=never`),
forces the ordinary `runc` runtime, binds the collector over the image's actual
vLLM executable without changing production `PATH`, and keeps the container
read-only with no network, model mount, GPU, host environment, or secret-bearing
Compose values. Its template explicitly allowlists 216 reviewed stable
non-secret environment names; unknown names and the GPU-dependent
`_CUDA_COMPAT_STATUS` launcher diagnostic are never captured. Warm generation
took 0.76s and produced a manifest with the exact 65-argument vLLM command,
216 allowlisted environment values, eight package versions, and SHA-256s
for both launcher scripts and `/opt/local-inference/nccl/lib/libnccl.so.2.31.2`.

The captured contract is the intended node06 shape: model and tokenizer
revision `9e165c30...`, TP4/DCP1, K5 fixed depth with probabilistic draft and
standard rejection sampling, graph 96, max length 393216, MNS16, MBT4096,
GMU0.975, FP8 KV, InstantTensor buffered load, B12X attention/MoE/linear,
prefix caching, exact KV publisher/replay settings, and default top-p 0.95.
Packages resolve to vLLM 0.26.1rc0 Infernal r11, B12X 1.2.3, Torch 2.13.0,
FlashInfer 0.6.18+cu133, LMCache 0.5.2+glm52dcp.5, InstantTensor 0.1.9,
Triton 3.7.1, and XGrammar 0.2.5. This confirms the effective CUTLASS
environment is 4.6.2 and the new ExLlama online cache remains read-write even
though the selected serving backend is B12X.

A final exact receipt check took 0.73-1.05s. The same command then parsed the
captured argv through r11's native CLI and `AsyncEngineArgs`, including its
feature-support check, in 8.75-12.82s; combined time was 9.53-13.70s across
two hardened repeats. Parser construction uses
CPU defaults because the hermetic container has no GPU and does not create
model or engine configuration. This is a strong pre-start gate, not a claim
that CUDA kernels or model correctness passed. The next live step remains one
guarded B-only five-request smoke after cooling repair, followed by the c8
code/prose scout only if green.

## 2026-08-14 — r124 exact r11 live-admission boundary

A read-only audit found that the generic candidate gate could accept engine
metadata without an upstream receipt, did not bind the new r11 runtime receipt,
accepted any positive agent GPU count, and treated HTTP-successful matrix cells
as green even when native DSpark counters were missing, reset, disabled, or
contaminated. It also did not prove that the LB remained A-only or that B kept
its intended GPU assignment while measurements ran. These were false-green
risks, so downstream SLO/Pareto reporting was deferred until the measurement
authority was corrected.

The engine identity capture now adds a content-free hash of the exact live
argv beginning at `vllm serve`, aligned with the committed runtime receipt's
65-argument boundary and rejects sensitive serving options before hashing.
`candidate_gate.py --profile infernal-r11-b` pins the SHA-256 of both committed
r11 admission files, the candidate name, descriptor, config, and digest-pinned
image. It jointly verifies the captured engine identity plus the current live
`vllm serve` child start time, exact argv hash, allow-listed 216-variable
environment hash, and three launcher/NCCL artifact hashes before and after
every stage. Extra environment keys in the CUDA/NCCL/B12X/vLLM and related
performance namespaces also fail; only named credential variables and
non-performance runtime metadata remain outside the receipt hash. Artifacts
are streamed through a bounded no-follow descriptor rather than loaded into
RAM. An in-container child restart or environment/artifact drift now fails even
when the Docker container itself did not restart. Docker's manifest-valued and
traditional config-valued `.Image` representations both remain accepted
because the separately captured descriptor and config digests are the actual
admission authorities. It requires agent
metadata for exactly four GPUs, requires one Docker NVIDIA device request for
host devices 4-7, compares only the three bounded LB HTTP/KV endpoint fields
against the A-only contract, and probes A and B health. The canonical node06
deployment lock is plan-bound and held across the complete
inspect/request/verify interval. Full environments are read only in memory and
never journaled.

Admission and metadata are opened once with no-follow, owner, regular-file,
single-link, size, and write-permission checks. Journals and unique artifacts
are created without overwrite below an already-existing owner-only mode-0700
experiment directory; resume rejects unsafe or changed files. This removes the
previous `/tmp` symlink/permission window from the documented procedure.

Agent correctness now always requests native speculative reconciliation. Scout
and matrix cells set a separate fail-closed reconciliation switch in
`codebench.py`; an unreconciled interval returns nonzero with the bounded
`speculation_not_reconciled` class even when all HTTP requests completed. A
local synthetic SSE/Prometheus test proves both the exact interval and a
one-token contaminated interval. The latest focused candidate, identity,
codebench, and metric suite passed 41 tests in 1.11s. The final full 358-test
Python lane plus the five-case static agent corpus passed in 7.96s, while the
41-test semantic Compose lane passed in 8.49s. The earlier fresh no-layer
registry admission passed in 2.65s. The complete Rust lint/test/release gate
also passed (414 unit
tests plus integration suites), but took 169.85s because this disk-backed
worktree accidentally used a fresh target instead of the canonical warm target.
`AGENTS.md` now makes the shared-target check explicit so that cold dependency
rebuild is not repeated. No node06 connection, image pull, container mutation,
or GPU request occurred.

This still does not own candidate startup/model load/JIT or automatic rollback.
Those remain the next container-aware rollout-owner boundary. The first live
r11 request remains forbidden until cooling repair evidence, one-TP4 isolation,
exact metadata capture, and the guarded smoke are all current.

## 2026-08-19 — node06 host RAM recovered and vLLM sleep-mode preflight

The recurring "~8-9GiB available host memory" constraint in `AGENTS.md` was
never attributed. It is not the engines. Read-only inspection under the
current qwen38 4xTP2 stack found 125.5GiB total, 111GiB used, 864MiB free,
13GiB available, and swap 100% consumed (8.0GiB of 8.0GiB, 744KiB free) with
no OOM kill in the ring buffer at 5 days uptime.

`AnonPages` was 54GiB, which is the whole engine footprint: eight
`VLLM::Worker_TP` at roughly 6GB, four API servers at 1.7GB, four
`VLLM::EngineCore` at 1.3GB. `docker stats` agreed at 13.5-14.2GiB per engine
container. `Shmem` was only 1.2GiB, so the services' `shm_size: 32gb`/`16gb`
settings are inert under `ipc: host` and consume nothing; that suspect is
closed.

The unattributed remainder was **ZFS ARC at 38.78GiB**. `/prod` is a 2.52T ZFS
pool holding the model weights and engine cache, and `zfs_arc_max` was `0`,
i.e. the default ceiling of 50% of RAM (62.77GiB). ARC is kernel memory that
Linux reports as used and excludes from `MemAvailable`, so it is invisible to
`free -h` triage and to `docker stats`.

Capping `zfs_arc_max` at 16GiB (runtime write plus a persisted
`/etc/modprobe.d/zfs-ramjet.conf`) moved the target immediately but not the
resident size; ARC shrinks lazily. A `drop_caches` sync then reclaimed it to
13.45GiB. `swapoff -a`/`swapon -a` took 55.8s and returned the engines' paged
out anonymous memory. Neither step touched an engine, the LB, or a GPU.

| | before | after |
|---|---:|---:|
| ARC resident | 38.78GiB | 13.45GiB |
| MemAvailable | 13GiB | 30GiB |
| MemFree | 864MiB | 30GiB |
| Swap used | 8.0GiB (100%) | 0B |
| NUMA node 0 free | 689MB | 21,340MB |
| NUMA node 1 free | 178MB | 9,408MB |

The engines were untouched throughout: same four containers at 4 days uptime,
LB at 7 hours. `capture_node06.sh` records only `free -h` total, which is why
this went unattributed across four months of entries; it should also capture
`MemAvailable`, per-NUMA free, ARC size, and swap.

The pinned r34 image supports vLLM sleep mode, which makes host-RAM weight
offload a real option rather than a speculative one. `EngineArgs(
enable_sleep_mode=True)._check_feature_supported()` returned clean, and the
CLI exposes `--enable-sleep-mode`/`--no-enable-sleep-mode` defaulting to
`False`, so enabling it costs one engine restart. The routes live in
`vllm/entrypoints/serve/dev/sleep/api_router.py`, not `api_server.py`, and are
registered only when `VLLM_SERVER_DEV_MODE` is set: `POST /sleep?level=1&
mode=abort`, `POST /wake_up?tags=...`, and `GET /is_sleeping`. Modal's
Ministral 3 example uses the same two verbs around a platform checkpoint; the
checkpoint half does not transfer, because Modal documents GPU memory
snapshots as incompatible with multi-GPU code and unhelpful when startup is
weight-load bound, and Modal's own DeepSeek-V4-Flash example uses volume-cached
kernels instead.

Sizing follows from the recovered headroom, not from the feature. Level-1
sleep offloads weights to host RAM; Qwen3.8-27B-FP8 is roughly 27GB per
engine against 30GiB available, so **at most one engine may be slept at level
1 on this box**. Four concurrent level-1 sleeps are not possible at any ARC
setting. Level 2 discards weights instead and pays a reload that a
16GiB-capped ARC will no longer absorb. No sleep or wake call has been issued
against a live engine; that remains the first qualification step, and
`--enable-sleep-mode` is not yet in any committed Compose file.

## 2026-08-19 — r125 LB-side sleep actuator and observe-mode soak

`RJ_IDLE_DRAIN_ACTUATOR=sleep` lets the balancer carry out its own parking
decision with vLLM sleep mode instead of publishing intent for an actor that
does not exist on this box. The Docker-socket rule is unchanged; sleep mode is
not a socket, and `POST /sleep`/`POST /wake_up` authenticate with the same
`RJ_UPSTREAM_TOKEN` as the readiness probe.

Preflight against the pinned r34 image was GPU-free and took under a second:
`EngineArgs(enable_sleep_mode=True)._check_feature_supported()` returned clean,
the CLI exposes `--enable-sleep-mode`/`--no-enable-sleep-mode` defaulting to
`False`, and the routes are in `vllm/entrypoints/serve/dev/sleep/api_router.py`
behind `VLLM_SERVER_DEV_MODE`: `POST /sleep?level=&mode=`, `POST /wake_up?tags=`,
`GET /is_sleeping`.

The local gate passed 597 Rust tests, 479 Python tests, Clippy with warnings
denied, and a locked release build. `bench/build_transfer.sh` produced a
15,794,281-byte image in 59.8s and transferred it in 6.4s. The LB-only swap
under the common deployment lock took 12.0s to 4/4 healthy against the exact
three-file config list the running container was created from, with the
rendered diff limited to the image line and six `RJ_IDLE_DRAIN_*` variables.
All four engines retained their 2026-08-15T07:48Z start times and zero restart
counts.

One defect was found and fixed by deploying: the park-state gauge was published
only from the actuation path, so in observe mode it had no series at all, which
makes "every replica is awake" indistinguishable from "this build does not
export the series". It is now published every round.

**The soak proves the negative, and cannot currently prove the positive.**
Across 125 samples over 31 minutes under real Helix traffic,
`ramjet_idle_drain_fleet_idle` stayed 0, `ramjet_idle_drain_state` stayed
`[0,0,0,0]`, `ramjet_engine_park_state` stayed `[0,0,0,0]`,
`ramjet_idle_drain_safe_to_stop` stayed `[0,0,0,0]`, `ramjet_upstream_up`
stayed `[1,1,1,1]`, and no `ramjet_engine_park_actions_total` series was ever
created. The actuator gate held: observe mode called nothing.

The reason no park was observed is the traffic pattern, not the policy. A
10-minute measurement of the LB's own request counters recorded 228 requests
and a **longest quiet gap of 20 seconds** against the configured 900-second
idle window. At roughly 7.6 requests per minute with no gap beyond 20s, this
policy would never fire on node06 during working hours at any setting above
about 30 seconds, and a window that short would park engines between ordinary
requests. The value case for parking here is overnight and weekend windows,
not working-hours idleness. That is worth knowing before tuning
`RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS` down to manufacture a demonstration.

A live park additionally requires the engine half, which is not deployed:
`--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1` are startup-time, so
enabling them is a rolling restart of all four replicas with a model load each,
not an LB-only swap. Until that window exists, the sleep/wake path is qualified
only by unit and mock-engine tests, which assert the exact query string vLLM
receives but not a real device transfer. Do not describe it as
production-qualified.

## 2026-08-20 — r127 direct vLLM sleep-mode measurement on one engine

The simulation in `tests/engine_park_simulation.rs` deliberately does not claim
anything about engine behaviour. This measures it directly, with ramjet out of
the loop: `qwen38-e3` was recreated from the committed sleep topology (the
render differed from the running one by exactly `--enable-sleep-mode` and
`VLLM_SERVER_DEV_MODE: "1"`), the LB was single-homed to e0/e1 in the same
interval so no production request could reach the engine under test, and the
endpoints were driven with `curl`.

Model load after recreate took 540s. `/is_sleeping` answered before any sleep
call, confirming the dev route group registers as documented.

| Step | Result |
|---|---|
| `POST /sleep?level=1&mode=abort` | HTTP 200 in **23,179ms** |
| GPU 6/7 memory | 91,507MiB → **3,617MiB** each (87,890MiB freed per GPU, ~171.7GiB per TP2 pair) |
| Host MemAvailable | 42.6GiB → **4.5GiB** |
| Request while asleep | **hung**; curl aborted at its 10s budget with no response |
| `POST /wake_up` | HTTP 200 in **894ms** |
| GPU 6/7 after wake | 89,599MiB each |
| Inference after wake | HTTP 200 in **132ms** |

Two results matter more than the timings.

**A sleeping engine hangs rather than refusing.** The request issued while
asleep produced no response at all within ten seconds; it did not return an
error. A load balancer that routed into a sleeping replica would therefore
stall requests until their own timeouts, not fail them fast. This is direct
evidence for the fence-before-unfence invariant rather than a plausibility
argument for it.

**Level-1 sleep does not return host memory on wake.** Available memory stayed
at 4.5GiB after the engine was awake and serving again. The engine's container
was then measured at 60.06GiB against 12.32GiB for the untouched `qwen38-e0`,
its two `VLLM::Worker_TP` processes at 30.3GB RSS each against 5.5GB, and
system `shared` at 45GiB against the 1.1-1.2GiB seen all week. Stopping the
container returned MemAvailable from 4.4GiB to 65.4GiB immediately, so the
memory is held by the engine process rather than leaked system-wide.

The operational consequence is that a park/wake cycle **ratchets**: roughly
38GiB of host memory is taken on the first sleep and retained for the
container's lifetime, whether or not the replica is currently parked. Whether
that is a deliberate buffer reuse in the fork or an omission is not
established here, and this run does not attempt to diagnose it.

This invalidates the sizing that `RJ_IDLE_DRAIN_MAX_PARKED` documentation was
written against. The earlier figure of "roughly 27GB per engine against 30GiB
available" treated the cost as transient and per-currently-parked-replica. The
measured cost is about 38GiB, permanent for the container's lifetime, and
therefore cumulative across distinct replicas that have each parked once. A cap
of one remains correct on this box; raising it is not a matter of having enough
memory for one more concurrent park, but for one more engine ever parking.

Cleanup: the engine under test was stopped rather than restarted, which
returned both its host memory and GPUs 6/7 to the SGLang comparison occupying
GPUs 4/5. Swap was drained afterwards. Production served from e0/e1 throughout
and reported `ok 2/2` at the end; no request reached the engine under test.

## 2026-08-20 — node06 state after the parking work

Recorded because the box is deliberately not in its default shape, and the
next person to look at it should not read that as breakage.

**Load balancer.** `ds4-loadbalancer` runs
`ghcr.io/helixml/ramjet:rust-r126-utilization-c9b6c96`, a locally built
candidate from the branch that became #213, not a published `main` image. It
was created from four files — base, `machineview.override.yaml`,
`topology.8gpu-tp2.sleep.yaml`, and `docker-compose.idle-drain-observe.yaml` —
and any recreate must pass exactly that list. It is single-homed to e0/e1 with
`RJ_UPSTREAM`, `RJ_KV_EVENT_LIVE_ENDPOINTS`, and `RJ_KV_EVENT_REPLAY_ENDPOINTS`
all reduced to matching cardinality, which is why `/health` reports `ok 2/2`
rather than a degraded four. Idle drain is `observe` with
`RJ_IDLE_DRAIN_RELEASE=utilization`; observe actuates nothing, so no engine was
ever slept by the balancer.

**Engines.** e0 and e1 are up at five days with zero restarts and serve all
production traffic. e2 and e3 are stopped, and neither is a fault:

- e2's GPUs 4-5 are held by `sglang-baseline` and `sglang-dflash2`, an
  unrelated comparison started at 07:04Z and 07:12Z. e2 was restarted at 08:15Z
  in the mistaken belief that it had failed, looped fourteen times on
  `Free memory on device cuda:1 (13.87/94.97 GiB) ... less than desired`, and
  was stopped. Do not restart it until those GPUs are released.
- e3 was the engine used for the r127 sleep measurement. It was stopped rather
  than restarted so that its ~48GiB of retained host memory and GPUs 6-7 both
  returned; GPUs 6-7 now read 0MiB and are available.

**Host.** MemAvailable 57.2GiB, swap drained to zero, `zfs_arc_max` capped at
16GiB in `/etc/modprobe.d/zfs-ramjet.conf`.

**To restore the canonical four-engine deployment** the SGLang comparison must
release GPUs 4-5 first. Then recreate e2 and e3 from the base plus
`topology.8gpu-tp2.yaml` — the plain topology, not the `.sleep` one, unless
sleep mode is being deployed deliberately — and recreate the LB from the same
render with the full four-upstream `RJ_UPSTREAM` and matching KV endpoint
lists, on a published `main` image rather than the candidate. Bring engines up
one at a time: two simultaneous model loads on this box previously drove it
into swap.

The observe-mode sampler unit `ramjet-r125-observe` has been stopped; its
journal remains at `.experiments/r125-observe-soak.jsonl`. Its records are
evidence only for the fleet shape that existed while it ran, which changed
underneath it.

## 2026-08-22 — qwen3.8-27b reasoning-cap probe (direct engine, no deploy)

Claim under test: "qwen 3.8 27B overthinks; fix it by putting reasoning into
structured output plus dynamic logit bias to cap thinking tokens." Probed
directly against the idle SGLang engine `qwen38-sg-e5` (`127.0.0.1:8035`,
DFLASH, `--reasoning-parser=qwen3`, xgrammar backend), c1 sequential, temp
0.6/top_p 0.95, two synthetic state-action prompts. `<think>`/`</think>` token
ids in this vocab are 248068/248069. Fleet was fully idle (0 inflight, 8/8
up); no config, engine, or LB was touched.

Hard planning-step prompt (correct action objectively derivable), n=2-3 per
cell:

| cell | wall | completion tok | correct |
|---|---|---|---|
| baseline (default thinking) | 3.0-4.5s | 431-661 | yes |
| `logit_bias {248069: +3/+8/+15}` | 2.9-4.4s | 492-615 | yes |
| `chat_template_kwargs {enable_thinking:false}` | 0.10s | 5 | yes |
| nothink + json_schema, `reasoning` maxLength 300 + action enum | 1.0-1.4s | 112-133 | yes |
| two-pass budget: cap 128 tok, force-append `</think>`, `continue_final_message` | 0.84s total | 133 | yes |

Findings:

- The overthinking is real: ~450-660 thinking tokens for a one-token action
  decision, ~3-4.5s per step at c1.
- Static `logit_bias` on `</think>` is weak and non-monotonic here (even +15
  trimmed only ~25% on the hard prompt; +5 did nothing on the easy one). This
  build has no *dynamic* (position-conditioned) bias, and the probed
  `thinking_budget`/`max_reasoning_tokens` request fields are silently
  ignored — no native server-side thinking budget in
  `0.0.0.dev0+qwen38.27b.g561c8f3`. A strong static bias also risks emitting
  `</think>` inside the visible answer on longer outputs.
- Structured output alone (thinking left on) is counterproductive: xgrammar
  constrains only post-`</think>` text, so the model thinks in full *and then*
  re-reasons inside the JSON field — 3.68s / 200 tok vs 0.73s baseline on the
  easy prompt. Grammar decode also ran at roughly half the tok/s (DFLASH +
  xgrammar interplay, unquantified).
- The claim done right is nothink + schema: `enable_thinking:false` with a
  json_schema whose `reasoning` field is maxLength-bounded and whose `action`
  is an enum. The grammar *is* the dynamic logit masking — the cap is hard,
  the action is machine-parseable, and you keep a bounded audit trail.
  1.0-1.4s, correct on both prompts.
- Fastest correct configuration is plain `enable_thinking:false` (0.10s, 5
  tok). The two-pass client-side budget (first call `max_tokens=N`, on
  `finish_reason=length` re-send with the truncated thinking closed via
  assistant prefill and `continue_final_message:true`, which this build
  accepts) preserves genuine think-mode under a hard token cap at ~0.84s.

Caveats: tiny n, two prompts, single idle engine, behavioral not a benchmark;
per-step quality on genuinely hard steps under nothink was not measured. All
capping is per-request (Helix-side policy); the LB must not rewrite caller
settings. No promotion decision attached.

## 2026-08-23 — the 96-slot mamba ceiling: c128 was measuring queueing, and bf16 SSM state doubles it

Prompted by re-reading Mia's single-GPU recipe
(`MiaAI-Lab/Qwen3.8-27B-RTX-6000-PRO-SGLang-DSpark`, already decomposed in the
454-claim entry below). Nothing in that recipe transfers — its flags are
either swept and rejected here (fp8 KV, flashinfer backends), redundant
(`--sampling-defaults model` is already this pin's default, confirmed at
`server_args.py:1435`), or wrong for a fleet (`--max-running-requests 8`).
The useful finding came from reading our own boot logs to answer the
comparison.

**Every engine logs a cap we never configured:**
`max_running_requests is capped to 12 by the mamba state cache
(max_mamba_cache_size=62, 5 state slots per request)`. The fleet's real
concurrency ceiling is 8 x 12 = 96, not 256.

### Confirmed: c128 and c192 are measuring queueing (r129 slot cell)

Guarded (`.experiments/r129-c128-thermal.jsonl`, passed), fleet idle, fresh
salt, sampling LB dispatch against per-engine `sglang:num_running_reqs` /
`num_queue_reqs` at 0.5s (`.experiments/r129-c128-slots.csv`):

| cell | LB dispatched | engines running | engines queued | output tok/s |
|---|---|---|---|---|
| c64 | 64 | 64 | 0 | 1,658.7 (cold first cell, TTFT p50 4.46s) |
| c128 | 128 | **96** | **32** | 4,071.2 |
| c192 | 192 | **96** | **96** | 3,833.2 |

All eight engines pinned at exactly 12 running, never 13.
`ramjet_upstream_inflight` tracked full concurrency at every rung, so the LB
dispatches everything and the queue forms inside SGLang's scheduler. c192 is
*slower* than c128, so the published c256 4,256.3 figure is this same plateau
with more waiting, not more throughput.

### The cap is a memory trade, not a misconfiguration

Swept on e7, fenced out of `RJ_UPSTREAM` (LB recreated under the common lock;
render diff was exactly the `RJ_UPSTREAM` line):

| config | mamba slots | max_running | KV pool tokens |
|---|---|---|---|
| baseline | 62 | 12 | 349,284 |
| `--max-mamba-cache-size=128` | 128 | 25 | **45,033** |
| `--mamba-ssm-dtype=bfloat16` | 126 | 25 | 342,647 |

Raising the cache size alone is a trap: 66 extra slots consumed 24.38GB of KV
(27.98 -> 3.60GB), about **369MB per slot**, 5 slots/request = **~1.85GB of
linear-attention state per concurrent request**. At 12,483 KV tokens/GB one
extra running request costs ~23,000 KV tokens, while the baseline gives
349,284/12 = ~29,000 tokens per running request. An added slot costs about as
much KV as a slot can use, so the shipped 12/349K point sits near the natural
balance for ~29K-token requests. Our agent traffic (18.5K prompts, 200K
cached turns) wants more KV per request, not more slots. **Do not raise
`--max-mamba-cache-size`.**

### `--mamba-ssm-dtype=bfloat16` is the real lever (candidate, NOT promoted)

Halving the SSM state doubles slots for a 1.9% KV cost: 62 -> 126 slots,
12 -> 25 running, KV 349,284 -> 342,647. Matched direct cells, both engines
warm, concurrent on separate GPUs, guarded
(`.experiments/r129-ssm-throughput-thermal.jsonl`, passed), 256-token outputs:

| c | e7 bf16 SSM (25 slots) | e0 baseline (12 slots) | delta |
|---|---|---|---|
| 8 | 399.8 | 370.8 | +7.8% |
| 16 | 749.9 | 518.3 | +44.7% |
| 24 | **999.0** | 634.3 | **+57.5%** |
| 32 | 953.1 | 620.1 | +53.7% |

TTFT p95 at c24 was 0.344s against 4.808s — a 14x tail-latency improvement,
which is the more defensible half of this result.

**Blocking caveat: it changes outputs.** A greedy nothink A/B on 8 checkable
prompts (`bench/engine_greedy_ab.py`, guarded) returned 6/8 identical; of the two
divergences one was a benign open-ended completion and one was a counting
task the baseline got right and bf16 got wrong (6/8 vs 7/8 correct). That is
n=1 per prompt and nowhere near a gate, but it is not a clean pass. This is a
numerics change to the linear-attention state and must clear a real agent
correctness matrix before promotion; `agentbench.py` is not currently mirrored
to this stack's directory. Do not promote on the throughput table alone.
Other caveats: different GPUs (no crossover round), synthetic 256-token
outputs with no shared prefix, and the long-context case where KV pressure
actually bites was not measured.

### Refuted: persisting the torch.compile caches (reverted)

Hypothesis was that torch.compile's ~8 minute startup came from inductor
landing in `/tmp/torchinductor_root` inside the container's writable layer,
wiped on every recreate. Both `TORCHINDUCTOR_CACHE_DIR` and
`TRITON_CACHE_DIR` were indeed unset. Pointing them at the mounted
`/prod/engine-cache-sglang` volume populated 181MB inductor + 281MB triton
and **changed nothing measurable**: warm roll 218.0s against a baseline
boot->ready spread of 214/216/215/214/241/219s across e0-e6 (median ~215).
The first roll onto the empty ZFS-backed cache cost **795s**, 3.3x the
baseline. Change reverted locally and on node06.

Two corrections fall out of this. The compile overlay's real cost is **~215s
boot->ready, not "~8 minutes"** — that figure came from the sweep's
standalone containers, not a fleet roll, so compile costs ~125s over the ~90s
non-compile baseline. And startup is dominated by weight load, CUDA-graph
capture across 51 decode batch sizes, and flashinfer autotune; inductor
codegen is small enough that eliminating it entirely is invisible.

### Tooling committed with this run

`bench/slot_sampler.py` polls LB dispatch against per-engine
`sglang:num_running_reqs`/`num_queue_reqs` and is what makes the ceiling
finding reproducible: it distinguishes "the LB dispatched 128" from "the
engines are running 96". `bench/engine_greedy_ab.py` is the greedy
same-prompt comparator used for the bf16 state check; it prints only identity
and correctness booleans, never completion text, so it is safe against a
production-adjacent engine. Both are mirrored to
`/home/luke/inference/qwen38_27b/`. `bench/test_slot_sampler.py` covers the
metric parser, including that a longer metric sharing a prefix
(`num_grammar_queue_reqs`) is not folded into `num_queue_reqs` -- that bug
would manufacture exactly the queueing signal this entry reports.

### Incidental

The deployed LB is `ghcr.io/helixml/ramjet:v0.3.0@sha256:2489110a...` — the
v0.4.0 entry's *rollback* pin — while canonical Compose defaults to v0.4.0.
Every recreate here pinned the running digest explicitly so production was
not silently upgraded. Unexplained by the journal; needs reconciling.

## 2026-08-23 — r130: agentbench ported to the SGLang stack; bf16 SSM clears the correctness gate; the LB "rollback" was stale-mirror drift

Follow-up to r129. Three results: the LB version mystery is a config-drift bug
with a general lesson, `agentbench` had a real portability defect, and the
`--mamba-ssm-dtype=bfloat16` candidate now has a matched correctness gate that
it passes.

### The v0.3.0 LB was never a rollback

node06's `docker-compose.yaml` was a stale mirror of the canonical repo file:
its `LB_IMAGE` default was still
`v0.3.0@sha256:2489110a...`. The v0.4.0 promotion on 2026-08-20 updated the
repository copy and deployed by explicit digest, but nobody synced the file to
the box. Any later recreate that did not pass `LB_IMAGE` therefore re-rendered
v0.3.0 and silently downgraded the LB; the 2026-08-22 fleet compile rollout is
the likely occasion. Confirmed by the absent `ramjet_decode_tokens_per_second`
family, a v0.4.0 metric.

The `-f` file-list discipline in AGENTS.md has an exact analogue for image
defaults: **a recreate that does not pin `LB_IMAGE` inherits whatever the
on-box file says, which is not necessarily what the repository says.** Diffing
the rendered baseline against the rendered candidate catches this, because the
image line is exactly where the difference shows up.

Fixed by syncing the canonical file (render diff was the image line alone) and
recreating on `v0.4.0@sha256:467e7edf...` under the common lock. 8/8 upstreams,
chat smoke 200. `ramjet_decode_tokens_per_second` and
`ramjet_time_per_output_token_seconds` populate only when a streaming request
sets `stream_options.include_usage` — without usage the LB has no completion
count and cannot compute a decode rate. That is expected behaviour, not a
v0.4.0 defect, and it is why a bare streaming smoke leaves the family empty.

### `node06_agent_metadata.sh` aborted against any non-vLLM engine

The script runs under `set -euo pipefail`, and its revision probe was
`docker exec "$c" pgrep -af 'vllm serve' | awk ...`. On the SGLang stack pgrep
matches nothing and exits 1; pipefail propagates that and `set -e` killed the
script before it wrote any metadata. This was not a Qwen quirk — it would
abort against a stopped vLLM engine too. Replaced with a `probe_revision`
helper that tolerates no-match, tries the vLLM and SGLang launchers in turn,
and otherwise falls through to the model-root identity rather than inventing a
revision. `agentbench.py`, `engine_metrics.py`, and `agent_cases/` are now
mirrored to `/home/luke/inference/qwen38_27b/`.

### This stack does not emit parallel tool calls

The committed corpus case `parallel-required-stream` requires two calls to
`read_metric`. Baseline `qwen38-sg-e0` returns exactly one, 5/5 runs. Ruled
out three explanations: it is not streaming reassembly (non-streaming also
returns one), not prompt sensitivity (an explicit "emit exactly TWO tool
calls" system prompt still returns one, as does an enumerated variant), and
not a parser limit (SGLang's `Qwen3CoderDetector.detect_and_parse` uses
`findall` over multiple call blocks). The model does not generate the second
call. **If any Helix agent depends on parallel tool calls it is silently
receiving one**; that is worth checking independently of this experiment. For
gating purposes it is a baseline property affecting both arms, so the gate is
"no worse than baseline", not "100% valid".

### bf16 SSM state clears the matched gate

Candidate `--mamba-ssm-dtype=bfloat16` on fenced e7 (126 slots, 25 running,
342,647 KV — reproduced exactly), baseline e0 unmodified. All cells guarded.

| check | baseline e0 | candidate e7 |
|---|---|---|
| agentbench deterministic, 25 requests | 80.0% valid | 80.0%, identical per case |
| agentbench agentic, 25 requests | 80.0% valid | 80.0%, same finish-reason mix |
| greedy A/B, 3 passes | 7/8 correct | 7/8 correct |

Per-case deterministic pass rates were identical across all five cases
(4 cases 5/5, `parallel-required-stream` 0/5 on both).

**This corrects r129.** That entry recorded a single greedy A/B showing 6/8
identical with one counting task the baseline got right and bf16 got wrong.
Repeated three times against a fresh bf16 incarnation, the two engines score
equally (7/8 each) and the counting divergence does not reproduce. The r129
observation was one sample, and the disagreement between the two rounds is
itself the finding: temp-0 output on this stack is not stable across engine
incarnations, so a single greedy pass cannot resolve a small quality delta.

What the gate does establish: no protocol regression across 50 matched
requests in two sampling profiles, and no correctness delta on the checkable
corpus. What it does not establish: anything about long-context behaviour,
multi-turn agent sessions, or a quality shift too small for eight prompts to
see. The candidate remains unpromoted pending that judgement; promotion means
rolling all eight engines, and mixing SSM dtypes across a prefix-routed fleet
would make identical prompts answer differently depending on placement.

Candidate TTFT p95 read 978ms against baseline 77.4ms in the deterministic
cell. That is a cold-start artifact — e7 had just been recreated while e0 was
warm — not a candidate property; the agentic cells run later show 188.5 vs
194.0 output tok/s.

State restored: e7 recreated on the canonical render, LB back to eight
upstreams on the v0.4.0 pin, temporary overlays removed.

## 2026-08-23 — r131/r132: agentbench schema v2 (long-context recall, multi-turn sessions); bf16 SSM clears both to 199K tokens

r130's gate covered protocol shape and eight short prompts, which is not what a
linear-attention state-dtype change threatens. Schema v2 adds the two missing
axes and the `--mamba-ssm-dtype=bfloat16` candidate now passes both.

### What schema v2 adds

`v2_sessions.jsonl` and `v2_deep_context.jsonl` are separate corpora so `v1.jsonl`
and its goldens stay frozen. v1 cases load unchanged; a v1 case using a v2 field
is rejected.

* **`context`** builds a salt-namespaced filler document and plants `[RECORD]`
  facts at fractional depths, prepending it to the case's user turn. The
  required answer fragments are *derived* from the needles rather than restated
  in the corpus: a hand-maintained copy drifts from the planted values and turns
  a recall regression into a green run. Depth matters more than size on this
  hybrid model, whose linear attention carries long range in a fixed-size state.
* **`turns`** drives a real session. Each later turn replays the assistant
  message with its tool calls intact, appends one `tool` message per call
  quoting the **real `tool_call_id`**, optionally appends a `user` message, and
  applies a `request` patch (`tool_choice`, `max_tokens` — never `model`,
  `messages`, or `stream`). Binding results to call ids is the part of a session
  that actually breaks, so the ids come from the response rather than invented.
  Each turn emits its own record; a failing turn still runs its successors,
  because a session that recovers is a different outcome from one that derails.

### Two harness bugs found by building it, both of which would have faked a result

* **Exact substring matching scored a correct answer as a failure.** Asked to
  report two tool results, the model replied `Engine A: 27,604 / Engine B:
  83,521` — correct — and `content_contains_all: ["27604","83521"]` did not
  match. A gate that trips on digit grouping is worse than a missing gate: it
  blocks good candidates and buries real regressions in formatting noise.
  `content_contains` now strips digit-group separators (comma, underscore,
  NBSP, narrow NBSP, thin space) **only between digits**, so `27,604` matches
  `27604` while `a,b` still does not match `ab`, an ordinary space is not
  stripped, and a different number still fails. Eight semantics locked in tests.
* **Derived fragments attached to the wrong turn.** For a case carrying both
  `context` and `turns`, the recall answer lands in the final turn, but the
  fragments were attached to the case expectation — turn 0, a tool call with no
  content. Every correct run of the combined case would have failed. They now
  attach to the last turn, with tests asserting earlier expectations stay clean.

### Matched results, baseline e0 versus fenced e7 on bf16 SSM

Identical salt in both arms, so the long-context documents are byte-identical.
All cells guarded; e7 confirmed at 126 slots / 25 running / 342,647 KV.

| case | prompt tokens | baseline | candidate |
|---|---|---|---|
| longctx-recall-32k | 13,314 | 3/3 | 3/3 |
| longctx-recall-128k | 52,634 | 3/3 | 3/3 |
| session-tool-then-answer (2 turns) | 403 / 178 | 3/3 each | 3/3 each |
| session-multiturn-recall (3 turns) | 400 / 487 / 277 | 3/3 each | 3/3 each |
| longctx-depth-ladder-256k | 99,873 | 2/2 | 2/2 |
| longctx-depth-ladder-512k | **199,482** | 2/2 | 2/2 |
| longctx-session-under-load (2 turns) | 50,262 / 50,083 | 2/2 each | 2/2 each |

Both v2 corpora returned 100% protocol validity on both engines. The 512KiB
cell places five facts at 1/25/50/75/99% depth in 199,482 tokens — 76% of the
262,144 window — and both engines recalled all five, twice. Wall-time medians
were equivalent (512k: 52,414ms baseline vs 50,857ms candidate).

### Where the bf16 candidate now stands

Cumulative matched evidence: 79 agentbench requests across four corpora and two
sampling profiles, plus 24 greedy prompts, with no regression on any case, turn,
or depth. Combined with r129's +57.5% per-engine throughput at c24 and 14x
better TTFT p95, this is a substantially stronger position than r130's.

Still not promoted, and the remaining objection is no longer correctness
coverage but blast radius: promotion means rolling all eight engines, because
mixing SSM dtypes behind a prefix router makes identical prompts answer
differently depending on placement. What remains unmeasured is sustained
production traffic over hours rather than bounded cells, and quality on real
agent workloads rather than synthetic corpora.

State restored after each round: e7 recreated on the canonical render (62 slots,
12 running, no mamba flags), LB back to eight upstreams on the v0.4.0 pin, chat
smoke 200, temporary overlays removed.

## 2026-08-23 — r133: bf16 SSM promoted fleet-wide; aggregate ceiling doubles; deployment collapsed to one Compose file

Promotion of the candidate gated in r129/r131/r132, plus removal of the overlay
stack that caused two incidents in the same day.

### Result

The fleet's concurrency ceiling moved from 96 to 200 running requests and
aggregate throughput roughly doubled at the concurrency where it was previously
queueing.

| cell | before (96 slots) | after (200 slots) | change |
|---|---|---|---|
| c64 | 1,658.7 tok/s | 1,793.2 | +8% |
| c128 | 4,071.2 | 5,677.5 | +39% |
| c192 | 3,833.2 | **7,882.6** | **+106%** |
| c256 | 4,256.3 | 7,154.6 | +68% |

Slot sampling during the ladder (`.experiments/r133-post-promote-slots.csv`)
confirms the mechanism rather than inferring it: `run_total` peaked at exactly
**200** with 25 running on every engine, and queue depth at c256 was 56, which
is precisely 256 − 200. Before the change the same sampler showed a hard
plateau at 96 with 12 per engine.

TTFT collapsed where the queue used to be: c128 p95 went 3.99s → **0.221s**,
c192 p95 ~6s → 0.271s. All 640 requests across the ladder succeeded.

**The saturation gap to the vLLM stack is now closed.** RESULTS.md recorded
SGLang's ceiling at 4,256.3 tok/s against vLLM MTP-off's 7,890.9 — 54%. At
c192 this stack now measures 7,882.6, within 0.1% of that reference, while
keeping roughly 2x the per-stream decode. The trade that entry described no
longer exists in the aggregate direction.

### Rollout

`--mamba-ssm-dtype=bfloat16` added to the engine command; fleet rolled two
engines at a time under the common deployment lock, waiting for both to report
ready and for `ramjet_upstream_up` to return to 8 before the next pair. The LB
never dropped below 6/8. Every engine came up at 126 mamba slots, 25
`max_running_requests`, 342,647 KV tokens — identical to the fenced canary.
Four waves, about 20 minutes total.

Post-promotion acceptance through the LB, both sampling profiles, 64 requests:

| corpus | deterministic | agentic |
|---|---|---|
| v1.jsonl | 80.0% | 80.0% |
| v2_sessions.jsonl | 100% | 100% |
| v2_deep_context.jsonl | 100% | 100% |

Identical to the pre-promotion baseline, including the known v1
`parallel-required-stream` gap, which is a model property of this stack and not
a promotion effect.

### The deployment is now one Compose file

`deploy/qwen38_27b/docker-compose.yaml` is the whole stack: `docker compose
up -d`, no `-f` list. Removed: four active overlays (topology, machineview,
idle-drain-observe, torch-compile), nine inactive topology/variant files, the
`render_topology.py` generator that produced them, and its test.

Verified before switching. Rendered from the deployment directory so `.env` and
the project name matched, the consolidated file differed from the five-file
stack by exactly two things, both inert: three `RJ_KV_EVENT_*` tuning variables
that do nothing while `RJ_KV_EVENT_MODE=off`, and a duplicate `x-` anchor block
with no runtime effect. Every engine service and the LB's functional
configuration rendered identically. `docker compose up -d --dry-run` then
confirmed all eight engines stayed `Running` and only the LB recreated, so
consolidation cost one 4-second LB restart rather than a second fleet roll.
Engine restart counts stayed 0 across the switch.

This closes two failure modes observed earlier the same day, both structural to
overlays rather than mistakes to be more careful about:

* **A stale on-box default silently downgraded production.** node06's copy of
  the base file still defaulted `LB_IMAGE` to v0.3.0. Every recreate that did
  not pass `LB_IMAGE` explicitly re-rendered that default and ran the old LB.
* **A restated command list silently dropped a flag.** Compose cannot append to
  a `command:`, so the torch.compile overlay restated the engine command in
  full; a flag added to the topology file alone never reached an engine. The
  bf16 flag had to be written into both files for exactly this reason, which is
  what made the trap visible.

The rule is recorded in AGENTS.md under "One Compose file per deployment". A
configuration that lost belongs in this journal, not in a file someone can
accidentally render. `deploy/dspark_0731/` still carries an overlay stack; it
is not the live deployment and was left alone.

## 2026-08-26 — Qwen3.8-Flash-Next ramjet alpha crossover: retain alpha 4

The promoted two-TP4 Flash-Next stack was healthy and idle before this test:
both exact FP8 engine incarnations had restart count zero, ramjet admitted 2/2,
and intake air was 41C. The recent route journal was not useful for tuning: 38
paired records had zero overlap and zero selected load, so alpha values from
0.5 through 8 replayed identically. A live affinity-versus-load conflict was
required.

`bench/route_conflict.py` was strengthened before GPU work. Blockers now run to
completion, output useful-work throughput and TTFT, sample both engine metrics,
and reconcile request, prompt, prefill, queue, generation, and speculative
counters. Qwen's response `cached_tokens=0` remains explicitly untrusted; only
native prefix counters describe reuse. Eleven focused harness/metrics tests
passed.

The guarded LB-only crossover was alpha 4 -> 2 -> 2 -> 4. Each arm recreated
only the exact r133 LB, primed five fresh 4K-token shared prefixes, then ran
four completed 512-token blockers plus a 64-token returning probe per prefix:
30 requests and 133,670 prompt tokens per arm. Both vLLM containers and their
KV caches stayed resident. All four thermal journals passed with intake at
41C, zero preemptions, zero request failures, and exact native speculation and
token reconciliation.

| policy / arm | probe TTFT median | blocker TTFT p95 | blocker output | native prefix hit | effective spec tokens/step |
|---|---:|---:|---:|---:|---:|
| alpha 4 / A1 | 918.5 ms | 974.0 ms | 431.9 tok/s | 35.91% | 2.461 |
| alpha 2 / B1 | 1060.1 ms | 1316.3 ms | 398.8 tok/s | 47.88% | 2.473 |
| alpha 2 / B2 | 1054.1 ms | 1106.7 ms | 403.1 tok/s | 47.88% | 2.471 |
| alpha 4 / A2 | 918.9 ms | 972.0 ms | 433.2 tok/s | 35.91% | 2.485 |

Averaged across the crossover, alpha 2 increased prefix hits but regressed the
primary service metrics: probe TTFT +15.1%, blocker TTFT p95 +24.5%, and useful
output throughput -7.3%. Speculation efficiency was unchanged. The candidate
therefore fails both the >=20% TTFT-improvement promotion threshold and the 95%
throughput / 110% TTFT guardrails. Production remains at alpha 4 with the 32KiB
load quantum.

Run IDs were `d135e0c2beb3778dee8b4be443340d37`,
`3ca66b0840d35d6e820bdb3f6c484a8b`,
`9a87c4b65b3b168db0a7608bff7ca0ac`, and
`2ca1d7de2b0a23472fa8459e296cee2a`. Maximum GPU temperature was 74C; the
facility-authoritative intake maximum remained 41C.

After the negative result, the Qwen Compose file was hardened without changing
effective policy: chunk size 2,048 bytes, prefix window 2MiB, overlap cap 32,
load quantum 32KiB, load cap 8, and phase-aware accounting false are now
explicit and validator-pinned. The first rollout attempt timed out and rolled
back because the verification shell suppressed a malformed Python readiness
expression; the candidate ramjet process itself was healthy. The corrected
rollout passed at Compose SHA-256
`5dad80d0f778489d6c0221618eeaeff253477ce31f714583ef85d705280bbc12`.
Final state: exact r133 LB at alpha 4, 2/2 healthy; both engine start times and
restart counts unchanged.

### What is still unmeasured

Sustained production traffic over hours rather than bounded cells, and quality
on real agent workloads rather than synthetic corpora — `bench/agent_trace.py`
is the tool for the latter under its privacy contract. Watch Grafana
`minidynamo-rtx6000pro` for 5xx, TTFT p95, and upstream split. Rollback is a
one-line revert of `--mamba-ssm-dtype` in the single file plus a paired roll;
the pre-promotion configuration is in git history and in
`.superseded-overlays/` on the box.

## 2026-08-27 — GLM-5.3-Flash NVFP4 TP4 loader passes; inference thermally gated; node06 storage cleaned

The first node06 GLM canary used the community `LibertAIDAI/GLM-5.3-Flash-NVFP4`
checkpoint at `9e0d74e3cef17f634e84fb8e2223707e02616290` and an internal-only image built
from `0xSero/glm53-flash-nvfp4-sm120-exact-docker` commit
`8370bb04335bb07b6ee85907dd83cd1d300fa462`. The source repository has no
detected license and replaces six SGLang files, so this is feasibility evidence,
not a promotable or redistributable runtime. The six in-image patch hashes and
all launch flags matched the reviewed manifest. Local image identity:
`sha256:c3ded56b905cf9cc70b99ab75b3accabd591260ab373c7a3746de1cc715a748b`.

The Hugging Face Xet downloader stalled after 4.6 GiB while holding about
5.5 GiB RAM. Its resumable partials were preserved and the exact download was
restarted with `HF_HUB_DISABLE_XET=1` and four HTTP workers; it sustained about
80-110 MiB/s at roughly 200 MiB RAM. The fail-closed verifier then passed all
120 shards, exactly 194,660,206,040 tensor bytes, no partials, and the four
published metadata SHA-256 values.

Before GPU work, a disk alert identified node06 (`212.82.90.212`). Root/Docker
was 93% used with 27 GiB free; the ZFS `prod` pool was actually healthy at 39%
capacity. Under the deployment lock, 15 stopped legacy inference containers,
94 superseded image IDs, and all unused build cache were removed. Root became
56% used with 167 GiB free. The stale partial Qwen Flash-Next NVFP4 downloader
was stopped, and superseded DeepSeek/Qwen-27B models and caches were deleted.
Only the Compose-pinned Qwen3.8-Flash-Next FP8 tree and this GLM tree remain;
ZFS fell to 12% capacity with 2.19 TiB free. Both exact Compose image sets and
the unrelated active Helix runner were verified afterward. Deleted artifacts
require re-download/rebuild for recovery.

The canary was `glm53-b`, GPUs 4-7, NUMA-1 CPUs `12-23,36-47`, TP4/EP4,
262,144 context, four running requests, 90% static allocation, FP8 E4M3 KV,
FlashInfer sparse MLA, CUTLASS MoE, and MTP off. It became healthy in 434 seconds
with restart count zero, `OOMKilled=false`, and no CUDA/NCCL/Xid/runtime error.
Native startup metrics were:

| measurement | result |
|---|---:|
| weight load / scheduler / tokenizer readiness | 213.4s / 323.1s / 336.6s |
| weights per rank | 44.9707 GiB |
| KV per rank | 20.8026 GiB / 3,076,608 tokens |
| KDA/Mamba per rank | ~18.7 GiB / 543 slots |
| decode graph per rank | 0.4746 GiB |
| post-start GPU margin per rank | 8.1552 GiB |
| container memory / minimum host available | 48.88 GiB / 77.25 GiB |
| startup intake / GPU / TP4 power peaks | 42C / 61C / 502W |

Swap rose from 108 MiB to about 4 GiB during load, with negligible ongoing
swap-out and only small swap-ins at steady state; it returned to 178 MiB after
stop. This proves one TP4 fits 128 GB, not that two concurrent loaders are safe.
SGLang also warned that the checkpoint supplies no FP8 KV scaling factors and
used 1.0, making correctness a hard gate.

The current intake policy admits a request only at 40C or below. Intake stayed
42C for the full five-minute guard wait, which ended `failed / preflight_too_hot`
with 0% GPU utilization before the smoke child launched. Therefore there are
no GLM correctness, tool-call, cache-hit, MTP, c1, or c8 results in this entry.
The idle engine was stopped to avoid spending roughly 400 W while unusable.
It exceeded the explicit 60-second stop grace and exited 137 after Docker's
kill, with `OOMKilled=false`; all VRAM and host pressure were reclaimed.

Next gate: at a naturally cool intake, restart only B, run the bounded guarded
text/tool smoke, then one low-reasoning batch each at c1, c8, and c16. Admit
c24 only with the script's additional thermal headroom. Keep 90% allocation
unless a measured frontier needs more. Test MTP 5/1/6 as a separate restart
only after correctness; do not start A or Ramjet until B passes.

### 2026-08-27 guarded live-test admission attempt: no workload launched

The direct MTP-off test path was hardened before retrying: text and tool
responses now use low reasoning via chat-template kwargs, and the smoke plus
one-batch c1/c8/c16/c24 scouts reconcile client request/prompt/generation
counts against native SGLang counters. The c1 cell is capped at 128 completion
tokens; higher-concurrency cells are capped at 64 tokens. c24 additionally
requires at most 44C intake and 70C GPU temperature after c16. The complete
startup/test/stop process is one guarded tree; only `glm53-b` may start.

Run `20260827t080151z-glm53-live` waited the full 900-second cool-start window
and ended after 900.497 seconds with exit 75, `status=failed`, and
`reason=preflight_too_hot`. FP_TEMP was 42C at the final trigger and peaked at
43C. Across 657 telemetry samples all eight GPUs stayed at 0% utilization and
0 MiB allocation, so Compose, inference, and the measurement cells never
launched. The largest idle silicon reading was 52C and total idle GPU power
peaked at 315.51W; neither gates admission under the intake-air policy.

Post-attempt state was clean: `glm53-b` remained the prior stopped exit-137
container, all GPU allocations were zero, host memory available was 91 GiB,
swap use was 173 MiB, root had 166 GiB free, and `prod` had about 2.1 TiB free.
This is a thermal non-admission, not a GLM correctness or performance result.
The 40C admission requirement in this historical attempt was superseded later
on 2026-08-27 by the operator's reviewed 46C admission / 50C abort policy.

### 2026-08-27 GLM live baseline and adaptive-MTP scout

The revised guard (`DEFAULT_START_MAX_C=46`, abort 50C) passed all 35 focused
tests and was installed byte-for-byte on node06. The exact NVFP4 image/model,
single `glm53-b` TP4/EP4 placement, 262K context, four running requests, 90%
static allocation, FP8 KV, sparse-MLA, and CUTLASS MoE were unchanged. Both
live intervals were complete guard children and stopped the engine afterward.

MTP-off run `cd86d4e5071023bb2b43e7835fc5128e` passed deterministic text and the
typed add-tool call. Its one-batch results were:

| cell | requests / prompt / completion tokens | aggregate output | median per-stream decode | TTFT median / p95 |
|---|---:|---:|---:|---:|
| c1 max128 | 1 / 50 / 128 | 63.7 tok/s | 86.5 tok/s | 529.5 / 529.5 ms |
| c8 max64 | 8 / 400 / 512 | 183.8 tok/s | 76.6 tok/s | 1,390.2 / 1,955.2 ms |
| c16 max64 | 16 / 800 / 1,024 | 229.3 tok/s | 78.1 tok/s | 2,168.5 / 3,645.6 ms |
| c24 max64 | 24 / 1,200 / 1,536 | 239.2 tok/s | 76.3 tok/s | 3,101.9 / 5,572.4 ms |

Including smoke, all 51 requests, 2,657 prompt tokens, and 3,225 completion
tokens reconciled exactly with native SGLang counters. c8 and above queued
behind the intentional four-request limit, so this is a safe-profile scheduler
curve, not a final box-capacity claim. The 323.628-second interval peaked at
42C intake, 65C GPU, 1,174.1 W across all eight GPUs, and 89,819 MiB on the
hottest-memory rank. There were no runtime/CUDA/NCCL/OOM/Xid markers.

The first MTP attempt, run `2a5687c0c9d1e121215170d735049450`, failed before
Docker because the safe-baseline validator saw the inherited experimental
environment. The harness was corrected to validate MTP-off independently and
then render/retain the explicit candidate; no GPU work occurred in that failed
interval.

Adaptive NEXTN 5-step/top-k-1/6-draft run
`ceabfc898fadfaed556c6106a054cd78` then passed smoke, c1, and c8 only:

| cell | requests / prompt / completion tokens | aggregate output | median per-stream decode | TTFT median / p95 |
|---|---:|---:|---:|---:|
| c1 max128 | 1 / 50 / 128 | 82.8 tok/s | 92.0 tok/s | 154.3 / 154.3 ms |
| c8 max64 | 8 / 400 / 512 | 182.1 tok/s | 97.4 tok/s | 1,357.7 / 2,148.3 ms |

All 11 requests, 657 prompt tokens, and 665 completion tokens reconciled.
Native decode logs reported accept length/rate 2.65/0.55 at c1 and 2.88/0.63
at c8, with adaptive switches between 5/6 and 3/4 steps/draft tokens. Relative
to MTP-off, c1 aggregate improved 30.0% and c1 TTFT fell 70.9%; c8 aggregate
regressed 0.9%, median TTFT improved 2.3%, and p95 TTFT regressed 9.9%. This is
one short ordered comparison, so the c1 result may include run-order effects.

MTP increased scheduler/tokenizer readiness from 255.78/265.47 seconds to
347.25/356.95 seconds and peak rank allocation from 89,819 to 91,435 MiB.
Mamba capacity fell from 543 to 234 slots; the main KV pool rose from 3,076,608
to 3,911,104 tokens and the draft path allocated another 2.40 GiB KV per rank.
The 431.795-second guard interval peaked at 42C intake, 63C GPU, and 1,172.0 W
across all eight GPUs with no error markers. Both successful stops again ended
137 with `OOMKilled=false`; all VRAM was reclaimed.

Decision: retain MTP-off as the safe deployment default. MTP is promising for
single-session latency but did not improve c8 aggregate throughput under the
four-running-request cap. The next smallest experiment is MTP with only
max-running requests and graph batch raised together from 4 to 8, capturing
native speculation counters directly; do not run another full ladder first.

### 2026-08-27 GLM API recovery behind Ramjet and Caddy

The reported node06 outage was container state, not hardware failure. Docker
events showed the prior Qwen containers destroyed at 06:56:14 UTC and the last
GLM test stopped at 11:14:13 UTC. `glm53-b` had then been recreated at 11:17:18
UTC but left in `Created`; no engine, Ramjet, or API listener was running. All
eight GPUs, Docker, Caddy, disk, and host memory were healthy.

Recovery retained the qualified MTP-off TP4/EP4 configuration and immutable
identities. A fail-closed script starts only `glm53-b`, waits for direct health,
then publishes a single-upstream Ramjet and runs the installed authenticated
one-token Caddy probe. Two initial guard children failed before GPU work because
the wrapper polling interval and then the inherited single-upstream validator
environment were invalid; both correctly left the stack stopped. A subsequent
attempt reached serving, but live clients immediately submitted several large
requests. Those requests completed with HTTP 200, while the recovery script's
additional queued eight-token request exceeded its 60-second client timeout;
the failure trap stopped the stack rather than accepting ambiguous health.

Final guard run `b4717ae72ba4b5b7392c615eb9d0bf2e` removed that competing
request and reused the node's full-path synthetic probe. It passed in 279.879
seconds. Weight loading took 207.01 seconds; direct engine health, Ramjet
`status=ok`, `ramjet_upstream_up=1`, model listing for `glm-5.3-flash`, and the
authenticated Caddy inference probe all passed. The probe returned HTTP 200
with generated-token structure. The interval peaked at 41C intake, 63C GPU,
1,170.73 W across all eight GPUs, and 89,815 MiB on the largest active rank.
There were no restart, OOM, CUDA, NCCL, Xid, traceback, or fatal markers.

The stack remains running: exact SGLang image
`sha256:c3ded56b905cf9cc70b99ab75b3accabd591260ab373c7a3746de1cc715a748b`
on `glm53-b`, and Ramjet image
`sha256:78f13c87fcc928552593a8055293479dbbc2569d0b7a4b754d89e0d32a278385`
with a single healthy upstream. Caddy retained its legacy model-named
compatibility aliases; the pre-change on-node Caddyfile is preserved at
`/etc/caddy/Caddyfile.pre-glm53-20260827T1323Z`.

### 2026-08-27 GLM c1 API and agent-protocol correctness check

The live single-upstream Ramjet path was exercised sequentially at concurrency
one; no saturation cell was run. Every request-generating process was a child
of a fresh `node06_gpu_guard.py` journal with 46C admission and 50C abort.
`/v1/models` exposed exactly one expected `glm-5.3-flash` model. The existing
two-request smoke passed deterministic text and a simple auto-selected add-tool
call, with all 2 requests, 207 prompt tokens, and 25 completion tokens
reconciling exactly against native SGLang counters.

The five-case privacy-safe agent corpus then returned five structurally valid
HTTP/SSE responses. Four cases were protocol-valid: non-streamed text, two
parallel required streamed tool calls, one auto-selected streamed tool call,
and reasoning/tool-result history. The remaining required streamed typed-tool
case produced one tool call and the expected `tool_calls` finish reason, but
violated its JSON argument contract: the required nullable `note` property was
neither JSON null nor the requested value. One isolated deterministic replay
failed in exactly the same way. The corpus therefore scored 4/5 (80%) and is
not a complete tool-correctness pass for this pinned NVFP4/runtime/template.

The sequence stopped at that first model-protocol failure; multi-turn session
and 32/128 KiB recall cells were not run. Two earlier runner failures in this
same evidence directory occurred before corpus inference because the copied
harness initially lacked `engine_metrics.py` and then its required local token
environment; they do not describe model behavior. The successful five-case
cell lasted 2.792 seconds. Thermal evidence peaked at 40C intake, 62C GPU, and
1,008.68 W across all eight GPUs. Post-check Ramjet health remained `ok` with
one healthy replica and zero in-flight requests; engine and router logs had no
CUDA, NCCL, Xid, traceback, OOM, panic, or fatal markers. Evidence is retained
on node06 under
`/home/luke/inference/glm53_flash/.experiments/20260827T140152Z-correctness-c1`.

### 2026-08-27 canonical authenticated `/v1` ingress

Caddy now exposes Ramjet at the conventional authenticated OpenAI base
`http://100.89.187.17/v1`. It uses `handle /v1/*`, deliberately preserving the
`/v1` prefix passed to Ramjet. Existing model-named routes remain Caddy-only
compatibility aliases. No engine or Ramjet container was restarted.

The candidate was formatted and validated before a non-disruptive Caddy reload
under `/run/lock/ramjet-node06-deployment.lock`. Authenticated model listing
passed through both the canonical path and the GLM compatibility alias; the
canonical path returned 401 without a bearer token. Guarded run
`9f35901b6538fea501dae00d273f634b` then passed one c1 deterministic request
through the Tailscale address, Caddy, Ramjet, and `glm53-b`. It returned HTTP
200, the Ramjet route header, the expected model and exact response, one choice,
`finish_reason=stop`, and authoritative usage of 22 prompt plus 8 completion
tokens. The 1.156-second interval peaked at 39C intake and 61C GPU.

Ramjet remained healthy with one upstream and zero in-flight requests after the
reload. The live rollback file is
`/etc/caddy/Caddyfile.pre-canonical-v1-20260827T142817Z`; evidence is under
`/home/luke/inference/glm53_flash/.experiments/20260827T142817Z-canonical-v1`.

## 2026-09-14 — dealignai GLM-5.3-Flash abliterated NVFP4 canary: loader-compatible, constructor OOM on TP2; not deployable at the current topology

Goal: roll the community uncensored checkpoint
`dealignai/GLM-5.3-Flash-ABLITERATED-NVFP4` at
`a180a2fa56285c745fa322f3887dcdd994e18f62` onto one live GLM TP2 replica
(`glm53sm120-c`, GPUs 6-7), peer `glm53sm120-b` serving throughout, the shared
`ds4-loadbalancer` never touched.

### Offline qualification (GPU-free, before any mutation)

- The checkpoint is arch `glm5_next`, 321.3B nominal params, 121 safetensors
  plus `model-input-scales.safetensors`; `quantization_config.quant_algo`
  is `NVFP4` with `group_size` 16 and a 32-entry `ignore` list (attention,
  indexer, dense/shared MLP, embeddings, vision stay BF16). The official
  image's own `ModelOptMixedPrecisionConfig.from_config` rejects it
  ("only supports MIXED_PRECISION checkpoints"); `ModelOptFp4Config` accepts
  it with `is_w4a16=False` (FP4-activation path).
- Download: 194,665,046,744 bytes across 132 files via `hf download` in a
  detached 29-minute unit at roughly 90-150 MiB/s; Xet disabling was not
  required. Verification: 120/120 index shards present, per-file sizes
  byte-exact against the Hub file manifest, aggregate safetensors bytes equal
  the Hub total exactly, no partials, `eh_proj` present. Only
  `.gitattributes` was not fetched.
- The live one-file Compose
  (`/home/luke/inference/glm53_flash_sm120/docker-compose.yaml`) was
  parameterized in place — `${GLM53_QUANTIZATION:-modelopt_mixed}` plus
  model repository/revision label variables — with the untouched defaults
  proven render-identical (`validate-compose.py` green, no-env render
  byte-identical, pre-edit backup at `/root/glm53-compose.pre-abliterated.bak`,
  post-edit SHA-256 `27d639485967c24c2dba5e8e577decbf399b6f7d492fd872b35ade95dec3bdf9`).
  The candidate render delta is exactly the quant flag, two identity labels,
  and the model mount source. This parameterization is retained on the box.

### Attempted canary rolls (each: guard child + deployment lock + automatic baseline rollback)

- r1 aborted pre-mutation: the campaign authority pinned a 38-character
  baseline model revision (typo). Fail-closed; nothing was touched.
- r2 rolled: the candidate exited ~60 seconds into load. The rollback restored
  the baseline but the crashed container's log was lost during recreate.
  Baseline reload readiness: about 16 minutes.
- r3 rolled with log preservation added to the rollback trap. Reproduced
  exit 137 with the captured cause: `torch.OutOfMemoryError` inside
  `Glm5NextMoE` construction (`ModelOptNvFp4FusedMoEMethod.create_weights`):
  93.43 GiB PyTorch-allocated on a 94.97 GiB card before KV allocation had
  even begun. Crash 68 seconds after `up`. The SM12x patch that "prepares
  W4A16 weights without retaining a checkpoint-layout copy" is gated on the
  `is_w4a16` + E4M3-K32 contract, so the plain NVFP4/A4 checkpoint cannot use
  it, and its constructor footprint exceeds the card at TP2.

Thermals: intake 43C admission, GPU pair 50-57C during the short candidate
load windows; guard journals are under
`/home/luke/inference/glm53_flash_sm120/.experiments/abliterated-a180a2fa/`.
Final state after every attempt: LB 3/3 upstream, baseline direct probe on
`glm53sm120-c:8063` passed, LB and Qwen container identities unchanged,
deployment lock released.

### Verdict

The abliterated weights are architecture- and size-compatible with this
stack but **not servable at TP2 with this checkpoint's quantization recipe**.
Steady-state bytes fit (~82 GiB/rank) yet the unpatched A4 constructor peak
does not. Options, none executed: (a) a maintenance-window TP4 candidate
with an isolated throwaway project (both GLM replicas down during load);
(b) offline requant of the abliterated weights to the W4A16/E4M3-K32 recipe
the patched loader already handles; (c) wait for a K32-A16 abliterated
publication. The FP8 sibling (328 GB) fits neither TP2 nor TP4 and stays out.
Do not retry at TP2 by shrinking `--mem-fraction-static` or KV flags: the OOM
precedes KV sizing entirely.

## 2026-10-02 — qwen38flashnext-a paused, uncensored GLM-5.3-Flash FP8 (orcarouter) deployed on GPUs 0-3, LB re-wired for per-model pools

Requested operation: route qwen-next calls to the standing GLM TP2 replicas
while the uncensored FP8 fine-tune deployed, then give the uncensored replica
its own model name. Executed end-to-end on node06.

**Window phase.** Before any engine moved, the LB (ramjet
`ghcr.io/helixml/ramjet@sha256:53047a816c8a…`, the release/v0.6.2 multi-model
line) was recreated into a 2-upstream glm-only pool with `RJ_UPSTREAM_MODELS`
unset: the pool served every requested model name and SGLang echoes the
caller's model field, so `qwen3.8-flash-next` callers kept their model id and
`glm-5.3-flash` callers were unaffected (verified by live 200s for both names
with `x-ramjet-upstream` 0/1). kev-small dropped from the upstream list (one
request in six days; container still running on GPU 3).
SGLang accepts and echoes any model name — no engine aliasing was needed.

**FP8 deployment.** orcarouter/GLM-5.3-Flash-Uncensored-FP8 at revision
`0480f690f80e8f4c4ee63edd10dcbea8b7d9e31b` (328 GB, 72 files byte-verified
against the Hub manifest; repo is gated — auto-gate accepted, token staged
0600 and mounted read-only, never in argv). New single-file deployment
`/home/luke/inference/glm53-unc-fp8/`, campaign image
`ramjet/glm53-sm120@sha256:899fe8eb0f56…`, TP4 on GPUs 0-3
(`qwen38flashnext-a` stopped under the deployment lock after the cutover),
fresh cache dir `/prod/engine-cache-sglang-glm53-unc-fp8`,
`--mem-fraction-static=0.90` (kev-small holds 4.3 GiB on GPU 3),
`--hicache-size=2`, no speculative decoding, served as
`glm-5.3-flash-uncensored` on `127.0.0.1:8064`.

One fork bug surfaced: with a static `quant_method=fp8` checkpoint,
`--moe-runner-backend=flashinfer_cutlass` crashed all four TP ranks in the
flashinfer autotune warmup (`fp8.py:2622`, `self.runner.runner_backend` on
None — the W4A16/modelopt_mixed path never hits it). `auto` resolves to the
triton fused-MoE fp8_w8a8 path and works; there is no tuned kernel config for
E=288 on this GPU (default config, sub-optimal — tunable later via
sglang's fused_moe_triton tuning script). Cold start was ~25 min (fresh JIT
caches); the rename recreate with warm caches took ~20 min.

**Steady state.** LB v3: three upstreams with explicit per-name ownership —
`RJ_UPSTREAM_MODELS=glm-5.3-flash,glm-5.3-flash,glm-5.3-flash-uncensored`
(b, c stock W4A16; fp8 uncensored), `openai`×3, lane `--,lane,-` (inert,
BYTES=0). One compose mistake cost a no-downtime fix: the external network
was declared but not assigned to the service, so the container sat only on
its project default; `docker network connect` attached it live and the file
was corrected. Verified: 3/3 warm healthy, aggregated /v1/models lists both
names, `glm-5.3-flash` routes to upstream 0/1 and `glm-5.3-flash-uncensored`
to upstream 2 only, `qwen3.8-flash-next` returns clean 404
"model not found for API profile". FP8 smoke: 17×23→391 correct, reasoning
present, structured `tool_calls` with string args intact (glm47 parser).

**Rollback.** Stopped rollback containers:
`ds4-loadbalancer-rollback-20261002t223339z` (2-upstream window config),
`ds4-loadbalancer-rollback-20261002t194631z` (4-upstream release config);
`qwen38flashnext-a` stopped but intact (docker start + re-adding its
upstream/models lines restores the pre-window fleet). The 0.6.2 LB enforces
exactly one model ID per upstream entry and URL-keyed upstream metrics, so a
physical replica cannot carry two names.

### Verdict

Operational. Production serves `glm-5.3-flash` on the two TP2 replicas with
full prior capacity, the uncensored FP8 fine-tune is selectable as
`glm-5.3-flash-uncensored` on a dedicated TP4 replica, and nothing
cross-routes between the pools. Follow-ups: tuned triton MoE config for
E=288/fp8_w8a8 on SM120, optional EAGLE/MTP enablement for the FP8 replica,
and retiring the qwen-name alias wherever Helix callers still send it.

## 2026-10-03 — persistent Qwen-name alias to stock GLM-5.3-Flash

User requested restoring `qwen3.8-flash-next` routing to stock GLM-5.3-Flash,
leaving the uncensored pool separate. Deployed an LB-only patch based exactly
on the running 962b7b2 revision; source commit `3c08865` on
`fix/node06-qwen-model-alias` in `~/worktrees/ramjet-qwen-alias`.
`RJ_MODEL_ALIASES=qwen3.8-flash-next=glm-5.3-flash` resolves before request
preparation, fingerprinting, tokenization, and model eligibility. Both stock
TP2 replicas remain eligible; uncensored requests retain their dedicated TP4
pool. Responses report the canonical GLM model name. Model discovery exposes
all three request names. Alias targets must be configured canonical models;
chains, duplicate aliases, and canonical-name collisions fail startup.

The canonical on-box Compose file at
`/home/luke/inference/qwen38_glm53_kev/docker-compose.yaml` now persists the
alias and pins local immutable image
`sha256:8197c573270f33ed32e1a81947763e3a5fa8ec7b6ceddd269b5459c9ef205151`.
The adjacent validator enforces the alias. This is a locally built and
transferred image, not a published GHCR release; retain the image in node06's
image store. The live render changed only the image and alias environment
entry. The original Compose render/hash matched the original container before
mutation. The common deployment lock covered inspect, canary, cutover, and
verification; the detached owner completed successfully at 08:16:13 UTC.

Verification: 667 Rust unit tests plus all Rust integration tests passed;
fmt, all-target/all-feature Clippy, locked release build and agentbench
validation passed. Python: 732/733 passed; the unchanged archive maintenance
test uses September 2 with a 30-day retention window and now deletes its own
fixture (October 3). Focused regressions prove canonical wire/fingerprint/
tokenizer parity, both stock replica choices, unknown-model rejection, and no
fallback into the uncensored pool when stock replicas are drained.

A private canary, promoted loopback LB, and authenticated public Caddy endpoint
each passed nonstreaming and streaming Qwen-name requests plus both canonical
model names. Qwen-name requests selected a stock replica and returned canonical
`glm-5.3-flash`; uncensored requests selected the uncensored replica. All 3
replicas healthy, all engine IDs/start times unchanged. No sustained benchmark
was run; all smoke requests were capped at 8 output tokens, with intake at
40C before each. Bookworm image release compilation took 56.13s (cached
dependencies/UI); image transfer took 3.81s; LB stop-to-ready took 2.658s.
Helix session-level validation was unavailable because no Helix API key was
present; the authenticated endpoint used by clients was verified directly.

Rollback: stopped container
`ds4-loadbalancer-rollback-20261003t081601z` and protected baseline Compose,
validator, and rendered configuration under
`/home/luke/inference/qwen38_glm53_kev/evidence/qwen-alias-20261003T081601Z`.
Restore the baseline configuration and original container together under the
same deployment lock. Qwen engines remain stopped; this is a persistent
compatibility alias, not a Qwen engine restart.

## 2026-10-03 — uncensored FP8 replica: tuned Triton fused-MoE configs (E=288, fp8_w8a8, SM120) plus adaptive EAGLE MTP

Executed both performance follow-ups from the 2026-10-02 uncensored-FP8
deployment against the live `glm53-unc-fp8` TP4 replica (GPUs 0-3, port
8064). The LB and the stock W4A16 replicas were never touched; only the
engine container was recreated, twice, from its single canonical Compose
file under `/run/lock/ramjet-node06-deployment.lock`. The concurrent LB
qwen-alias deployment (above, 08:16) was already complete and unaffected.

### Method

- **Baseline** (guarded, fresh salt, native SGLang counter reconciliation
  via `sglang:{num_requests,prompt_tokens,generation_tokens}_total`):
  decode cells c1/c4/c8/c16 × 128 tokens plus ~7.5K-token prefill cells,
  scripts `scout_decode.py`/`scout_prefill.py`/`run_cells.sh` under
  `/home/luke/inference/glm53-unc-fp8/.experiments/moetune-r1/`.
- **Tuning**: the image's
  `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton_sep.py` was
  driven by a custom in-process runner (`tune_moe.py`, ray stubbed) with
  synthetic uniform topk ids, E=288, shard_intermediate_size=1024 (N=512 at
  TP4), hidden 4096, topk 8, fp8_w8a8 block [128,128], bf16 activations.
  Four long-lived lanes (one per GPU 0-3, CUDA_VISIBLE_DEVICES-reordered so
  each lane's ordinal 0 is its target GPU) tuned 13 batch sizes
  (1,2,4,8,16,32,64,128,256,512,1024,4096,6144) over a pruned space
  (M by size regime; N∈{32,64,128}; K∈{64,128}; warps 4/8; stages 3,4 plus
  hand-picked 2/5 corners; groups {1,16}), ~112-174 configs per size. All
  runs under `node06_gpu_guard.py` (intake 40C, all runs passed or
  completed with post-run telemetry-unavailable flags only).
- **Two blockers were found and worked around**; both matter for any future
  rerun:
  1. `tuning_fused_moe_triton_sep.benchmark_config` TMA variants leak one
     full expert-weight copy per call: sglang
     `sglang/kernels/ops/moe/fused_moe_triton_kernels._B_DESC_CACHE` is an
     LRU keyed by **data_ptr**, and every call allocates fresh w1/w2, so the
     cache pins 0.56-1.7 GiB per config and OOMs within ~15 configs. The
     runner clears the cache after every config. (Latent production hazard:
     the same LRU can pin up to 64 stale B tensors in any serving process
     whose MoE B tensors get reallocated; worth an upstream fix that keys
     by (shape, dtype, block) or holds weak refs.)
  2. Rapid container start/teardown (one process per size) starved the
     guard's NVML sampling (`termination_telemetry_unavailable`); long-lived
     per-GPU lanes fixed it. `expandable_segments:True` in the tuner also
     starved NVML and was removed.
- **Install**: tuned JSONs live in
  `/home/luke/inference/glm53-unc-fp8/moe-configs/configs/triton_3_7_1/`
  (both the up `E=288,N=512,...fp8_w8a8,block_shape=[128, 128].json` and the
  `_down.json` with per-batch `USE_TMA` decisions), mounted read-only at
  `/opt/moe-configs` with `SGLANG_MOE_CONFIG_DIR=/opt/moe-configs`. Render
  delta was exactly the env entry plus the bind mount. All four TP ranks
  logged "Using MoE kernel config from /opt/moe-configs/..." after the
  recreate. Warm restart-to-healthy: ~21 min both times.

### Results (all cells fully reconciled; variance-checked with repeats)

Tuned MoE only (vs baseline): decode c1 per-stream 89.1→94.0 tok/s (+5%),
c4 ~flat, c8 +3% aggregate with TTFT p95 −5..−11%, c16 +4%; prefill TTFT
flat-to-slightly-better (c4 5256→~5204 ms median over 3 runs; a single
5.7 s reading in the first A/B pass was an outlier). Modest, as expected —
MoE is only a fraction of a TP4 decode step.

Tuned MoE **plus adaptive EAGLE MTP** (5 steps, top-k 1, 6 draft tokens,
`/etc/glm53-adaptive/adaptive.json`, identical to the stock replicas; the
orcarouter FP8 checkpoint carries the layer-45 nextn/MTP weights including
its own FP8 MoE, so no draft model is needed):

| cell | baseline | final (MoE+MTP) | delta |
|---|---:|---:|---:|
| c1 per-stream decode tok/s | 89.1 | 170.5 | +91% |
| c4 per-stream | 62.7 | 103-118 | +65..88% |
| c8 per-stream | 64.7 | 94-101 | +45..56% |
| c16 per-stream | 60.0 | 83.7 | +40% |
| c4 aggregate tok/s | 226.8 | 346-383 | +52..68% |
| c8 aggregate | 230.5 | 276-335 | +20..45% |
| c8 TTFT p95 ms | 2386 | 1756-2629 | −10..−26% |
| prefill c1 TTFT ms (7.5K) | 1345 | 1862 | +38% (worse) |
| prefill c4 TTFT ms | 5256 | 6439 | +23% (worse) |

Native accept length 2.9-3.9 / rate 0.47-0.71 across the bench cells.
Post-prefill decode is much faster (332 vs 115 tok/s at c1), so total
prefill wall time degrades far less than TTFT. Correctness smoke passed:
deterministic bounded text, one typed `add` tool call with exact integer
arguments, reasoning intact, usage reconciled. Mamba state usage at
4 running requests is 12/28 slots.

### Verdict

**Promoted.** The canonical
`/home/luke/inference/glm53-unc-fp8/docker-compose.yaml` now carries
`SGLANG_MOE_CONFIG_DIR`, the read-only tuned-config mount, and the six
EAGLE speculative flags. Decode throughput on the uncensored pool roughly
improved 1.4-1.9x per stream at the qualified concurrencies; the long-prefill
TTFT cost is the same trade the stock GLM pool already accepts. Follow-ups:
the `_B_DESC_CACHE` data_ptr-keyed LRU should be fixed upstream; prefill TTFT
under MTP could be revisited with a smaller fixed-draft profile (3/1/4) if
long-prompt latency matters for uncensored callers; `max-running-requests=4`
remains the standing cap. Artifacts: configs, partials, tuner/merge/runner
scripts, thermal journals, cell JSONLs, and pre-mutation Compose backups under
`/home/luke/inference/glm53-unc-fp8/.experiments/moetune-r1/` (462 MiB shared
triton compile cache retained for future retunes). Rollback: restore
`compose.pre-mtp.bak` (MoE-tuned, MTP-off) or the original pre-MoE render and
recreate under the same lock.

## 2026-10-07 — kev-small removed from GPU 3; uncensored FP8 replica raised to the full 500k-token KV pool

Helix agent sessions pinned to `glm-5.3-flash-uncensored` began failing with
`Input length (252200 tokens) exceeds the maximum allowed length (249146
tokens)`. Diagnosis: SGLang sized the replica's KV pool to `max_total_num_tokens
= 249,152` (half the requested `--max-total-tokens=500000`) because
`mem-fraction-static=0.90` left no room after the FP8 weights, mamba state
cache, and kev-small's 4.3 GiB co-residency on GPU 3; `max_req_input_len` =
pool − 6 (EAGLE draft reserve) = 249,146. The stock `glm53sm120-b/c` replicas
(W4A16, `mem-fraction-static=0.99`) report `max_req_input_len=499,962`, so only
uncensored sessions hit the cap.

kev-small had been idle since it left the LB upstream list (2026-10-02): only
its own healthcheck requests in 48h of logs, and its only network peer was the
LB, which no longer routes `kev-latest`. It was stopped and removed, and the
service deleted from `/home/luke/inference/qwen38_glm53_kev/docker-compose.yaml`
(LB service definition byte-identical; the vestigial `kev-engine` attachment
stays on the running LB until its next deliberate recreate). Backups:
`docker-compose.yaml.bak-20261007` beside both files.

`glm53-unc-fp8` was then recreated with `--mem-fraction-static=0.93` under
`/run/lock/ramjet-node06-deployment.lock` (LB untouched, ~21 min model load).
Result: KV pool 499,968 tokens (3.38 GB + 0.31 GB per rank, hit the
`max-total-tokens` cap), `max_req_input_len = 499,962`, GPUs 0-3 uniform at
88.4/97.9 GiB used (~9.5 GiB free each). LB re-admitted all three upstreams
after warmup.

Verification: a 256,020-prompt-token completion through the LB
(`glm-5.3-flash-uncensored`, fresh salt, 37.5s) returned HTTP 200 — above the
old 249,146 cap that rejected the 252,200-token session. The uncensored pool
now has the same input ceiling as the stock pool. Follow-up: unc-model
requests 503 during any future unc recreate while warmup enforce gates the
sole uncensored upstream; the vestigial `kev-engine` LB attachment and
`ramjet_kev_systemone` network can be cleaned at the next LB recreate.
Rollback: restore the `.bak-20261007` files, `docker compose up -d` kev-small
needs its `KEV_IMAGE` re-supplied from the protected env.

## 2026-12-04 — Zero-Cool-Mini 2x TP1 deployed on GPUs 2-3; Qwen4 reduced to two replicas

Operator-directed topology change. `qwen4-sg-e2/e3` were stopped (containers
kept, not removed) so GPUs 2-3 could host two single-GPU SGLang replicas of
`Blackfrost-Research/Zero-Cool-Mini` (revision
`0cf85ede3361856865c7cdde3da89a01adb52970`; Inkling-2-Mini loop-transformer
derivative, native NVFP4/MXFP8 + BF16, 19.5 GiB shard + 0.6 GiB MTP — both
SHA-256-verified against the repo's `weights.sha256` after download).
GLM-5.3-Flash TP2 replicas on GPUs 4-7 were untouched; final topology is
4 GPUs GLM + 2 GPUs Qwen4 (e0/e1) + 2 GPUs Zero-Cool (a/b).

Image preflight (GPU-free, before any GPU assignment): the pinned
`lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`
compiles for `sm_120` (torch 2.14.1+cu130) and carries the inkling2 model
family including `inkling2_mtp`; flashinfer 0.7.4. The publisher validated the
DSPARK recipe only on B300, so SM120 compatibility was proven by boot, not
assumed.

Serving recipe follows the model card's single-GPU/local-Blackwell recipe:
`--tp=1 --ep=1 --attention-backend=fa4 --bf16-gemm-backend=torch
--page-size=128 --speculative-algorithm=DSPARK --speculative-num-draft-tokens=8
--mem-fraction-static=0.85 --max-running-requests=64 --context-length=262144
--reasoning-parser=inkling --tool-call-parser=inkling2` plus the five
`SGLANG_OPT_*` env flags. DSPARK + FA4 booted and captured graphs cleanly on
SM120; no fallback flags were needed.

Wall times: 19.6 GB weight download ~12 min; per-replica boot ~300-360 s to
ready (weights mmap + prefill/verify/draft graph capture, ~164 s prefill
capture). Per-replica KV pool: A `max_total_num_tokens=994,816`, B `994,944`
(~12.7 GB free after graphs). One operational note: the first replica-A boot
OOM'd because the qwen4 stop had failed (the already-pushed slimmed compose no
longer defined e2/e3, so `docker compose stop` could not name them); the
restart policy re-booted it once the GPUs were freed via plain `docker stop`,
which succeeded. Stop engines by name with plain `docker stop` when the
canonical file no longer lists them.

LB: `deploy/qwen38_glm53_kev/docker-compose.yaml` swapped upstreams
`qwen4-sg-e2/e3` → `zero-cool-mini-a/b` (model label `zero-cool-mini`),
added the external `zero_cool_mini_default` network, set the two
`RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS` slots to the measured pools
(994816, 994944), and bound the LB API on the Tailscale interface
(`100.89.187.17:8006`) alongside the existing metrics binding. Rendered diff
against the pre-change config showed exactly those deltas and nothing else.
Recreated under `/run/lock/ramjet-node06-deployment.lock` (~4 s, engines
untouched); all six upstreams report `ramjet_upstream_up 1` and warmup-ready.

Verification: direct smoke on both replicas and two authenticated
`zero-cool-mini` chat completions through the LB (reasoning channel separated
correctly by the inkling parser; routed to upstream index 4) and from the
development machine over Tailscale. Metrics: **no throughput/TTFT/cache cells
were run for this deployment** — it is a serving-topology change, and the
publisher's B300 benchmark numbers are not transferable to SM120; record
SM120 numbers here when the first cell is run.

Client wiring: the operator's OpenCode picks the model up as
`ramjet-node06/zero-cool-mini` through the existing provider
(`https://node06.lukemarsden.net/v1`), with low/high/max `reasoningEffort`
variants mapped to the card's effort knob. Helix-side advertising is
independent (pricing-controlled) and was not changed.

Rollback: stop both zero-cool replicas (`docker stop zero-cool-mini-a
zero-cool-mini-b`), restore
`docker-compose.yaml.bak-20261204T124000Z-pre-zero-cool` in
`/home/luke/inference/qwen38_glm53_kev/`, recreate the LB under the lock, and
restore `qwen4-sg-e2/e3` from the qwen4 compose git history
(`docker compose up -d qwen4-sg-e2 qwen4-sg-e3`). Note the policy caveat from
the model card: its operator release gates (`R1-FALSE-REFUSAL-443-v1`,
`R1-REDLINE-HOLDOUT-9-v1`) have not been run on this checkpoint.

## 2026-12-04 — Zero-Cool-Mini deployed on node06 (2x TP1 SGLang, GPUs 2-3); Qwen4 reduced to two replicas

Operator-directed topology change: `Blackfrost-Research/Zero-Cool-Mini`
(revision `0cf85ede3361856865c7cdde3da89a01adb52970`, Inkling-2-Mini
loop-transformer derivative, native NVFP4/MXFP8 + BF16, ~20.2 GiB) now serves
as two single-GPU SGLang TP1 replicas on GPUs 2-3 (`zero-cool-mini-a/b`,
loopback :8084/:8085). GLM-5.3-Flash TP2 replicas on GPUs 4-7 are untouched;
`qwen4-sg-e2/e3` were stopped (not removed) to free GPUs 2-3, leaving two
Qwen4 TP1 replicas on GPUs 0-1.

Image preflight (GPU-free): `lmsysorg/sglang:inkling-2-mini`
(`@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de`)
compiles for `sm_120` (torch 2.14.1+cu130, arch list includes sm_120), carries
the full inkling2 model family (`inkling2.py`, `inkling2_mtp.py`,
`inkling2_vision.py`) and flashinfer 0.7.4. The publisher validated the
recipe on B300 only; SM120 was proven by the boots below. Serving recipe
follows the model card's single-GPU/local-Blackwell DSPARK recipe (FA4 +
DSPARK, EP == TP == 1, draft-8, `SGLANG_OPT_*` flags). DSPARK MTP draft
weights are bundled in the checkpoint and the draft graphs captured cleanly.

Weights: 19 GB, 13 files, downloaded from HF at revision `0cf85ede3361` in
~11m49s to `/prod/models/Blackfrost-Research/Zero-Cool-Mini-0cf85ede3361`;
both shards verified against the repo's `weights.sha256` (OK).

Boot evidence (per replica, model load + CUDA graphs): replica A fired up
after ~300s of monitored wait, replica B after ~360s; graph capture breakdown
on A: prefill full 164.1s (+7.94 GB), target verify 89.3s, draft verify 17.3s;
steady per-replica footprint ~85 GiB VRAM with 12.66 GiB free. KV pools:
A `max_total_num_tokens=994,816`, B `994,944` (context_len 262,144,
`max_running_requests=64`). One incident: replica A's first boot OOM'd during
weight load because the qwen4 `docker compose stop e2/e3` failed ("no such
service" — the slimmed compose had already been synced to the box, so the
services were stopped with plain `docker stop` instead); the restart policy
brought the container back once GPU 2 freed and it loaded cleanly.

LB update (`qwen38_glm53_kev`): upstream list swaps `qwen4-sg-e2/e3` for the
two Zero-Cool replicas (`RJ_UPSTREAM_MODELS` gains `zero-cool-mini` twice),
long-session capacities gain 994816/994944, a `zero-cool-engine` external
network (`zero_cool_mini_default`) was attached, and the LB **API now also
binds `100.89.187.17:8006`** (Tailscale) so remote clients reach it directly;
Ramjet stays the token authority (`RJ_API_TOKENS_MODE=on`). Rendered-config
diff against the pre-change baseline contained exactly those deltas and
nothing else. Recreated under `/run/lock/ramjet-node06-deployment.lock`;
warmup-enforce admitted all 6 upstreams (`ramjet_upstream_up` = 1 x6,
`healthy_replicas: 6`).

Verification: direct smoke on each replica (reasoning parser `inkling`
separates `reasoning_content` correctly), an authenticated `zero-cool-mini`
chat completion through the LB routed to upstream index 4
(`x-ramjet-upstream: 4`), and the same through the Tailscale-bound API from
the development host returned 200. opencode now lists
`ramjet-node06/zero-cool-mini` (added to the existing provider, with
reasoningEffort variants low/high/max).

**Not measured**: throughput, TTFT, and cache-hit shares for the new
replicas — this was a bring-up, not a benchmark cell; run `cachebench.py` /
`engine_matrix.sh` against `127.0.0.1:8084/8085` before relying on the
replicas for anything latency- or capacity-sensitive. Caveat carried from the
model card: this is a private-preview checkpoint whose operator release gates
(`R1-FALSE-REFUSAL-443-v1`, `R1-REDLINE-HOLDOUT-9-v1`) have **not been run**,
and it is a red-team specialist — treat fitness-for-serving as a policy
decision, not settled by this deployment.

Rollback: stop both `zero-cool-mini` replicas, re-add `qwen4-sg-e2/e3` from
the qwen4 compose git history (`docker compose up -d qwen4-sg-e2 qwen4-sg-e3`),
restore `docker-compose.yaml.bak-20261204T124000Z-pre-zero-cool` in
`/home/luke/inference/qwen38_glm53_kev/`, and recreate the LB under the lock.
The stopped e2/e3 containers keep their full config and warm nothing.

### First performance cell (same day, guard runs `zc-perf-r1`)

Bounded guard-wrapped sweep (`zc_perf.py`, 512-token prompts, 512 output
tokens, temp 0, effort low, fresh salts, journal
`/home/luke/inference/zero_cool_mini/.experiments/zc-perf-r1/`,
run ids `5bbca694...` direct and `39888ede...` LB, zero errors):

| Shape | Aggregate decode | Per stream | TTFT p50 |
|---|---|---|---|
| 1 replica, c1 | 182 tok/s | 182 | 86 ms |
| 1 replica, c8 | 729 tok/s | 101 | 130 ms |
| 1 replica, c32 | 1,448 tok/s | 55 | 1.46 s |
| 2 replicas (LB), c8 | 929 tok/s | 137 | 232 ms |
| 2 replicas (LB), c32 | 2,027 tok/s | 78 | 215 ms |
| 2 replicas (LB), c64 | 2,732 tok/s | 54 | 1.41 s |

16k-token prefill: 1.59–1.6 s TTFT single stream (~10.2k prompt tok/s).
Cache-hit share: not applicable (fresh-salt cold prompts by design). The
single-stream rate is ~3× lower than the card's B300 TP1 decode
(519–570 tok/s single-stream at TP=4/EP=4; 5,611 aggregate), consistent with
RTX PRO 6000 GDDR7 bandwidth vs B300 HBM for a memory-bound 5.4B-active MoE;
the pair peaks at ~2.7k agg tok/s at c64 on this box.

## 2026-12-04 — Cyber-Frost-35B-NVFP4 2x TP1 deployed on GPUs 2-3 (replacing Zero-Cool-Mini)

Operator-directed topology change: replaced `Blackfrost-Research/Zero-Cool-Mini`
on GPUs 2-3 with two single-GPU SGLang TP1 replicas of
`Blackfrost-AI/Cyber-Frost-35B-NVFP4` (revision
`a7a2126a2034453f2ed5df620443c546ef0d7d55`; Qwen4-35B-A3B DWM + Zero-Gemini
`xhigh` Cyber-Heal derivative, ~46.9 GB across 11 shards). `zero-cool-mini-a/b`
were stopped (not removed) for fast rollback; `qwen4-sg-e0/e1` (GPUs 0-1) and
`glm53sm120-b/c` (GPUs 4-7) were untouched. Final topology: 4 GPUs GLM-5.3-Flash
+ 2 GPUs Qwen4-35B-A3B + 2 GPUs Cyber-Frost-35B.

Weights & SGLang compatibility:
- Downloaded 11 safetensors shards + tokenizer/config files to
  `/prod/models/Blackfrost-AI/Cyber-Frost-35B-NVFP4-a7a2126a2034` (excluding
  `ASSETS/`, `DWM_RECIPE/`, `evidence/`, `deployment-kit/`); all shards and
  metadata verified OK against `SHA256SUMS`.
- Two lossless SGLang `modelopt_mixed` compatibility repairs were required on
  the local checkpoint (0 tensor payload bytes altered):
  1. Generated `hf_quant_config.json` from `config.json`'s `quantization_config`
     (100% schema parity with `RadixArk/Qwen4-35B-A3B-NVFP4`: 248 `exclude_modules`,
     NVFP4 `gs=16` routed experts + FP8 PLE) because `sglang`'s `weight_utils.py`
     looks up `hf_quant_config.json` for `modelopt_mixed`.
  2. Patched `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale`
     shape in `model-00001-of-00011.safetensors` JSON header from `[]` to `[1]`
     (verified by full 124,267-tensor header diff against
     `RadixArk/Qwen4-35B-A3B-NVFP4` as the sole discrepancy).

Serving & boot evidence:
- Image & recipe mirror `deploy/qwen4_35b_a3b` (`Cell B`): pinned
  `lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`,
  NVFP4 + `flashinfer_cutlass` + GPU PLE (`--no-ple-offload-embedding`) +
  `RadixArk/Qwen4-35B-A3B-Dflash2` (`--speculative-draft-kv-cache-dtype=bf16`) +
  `--hybrid-cache-checkpoints-level=2`, dedicated caches seeded from `qwen4-e0`
  (`/prod/engine-cache-sglang-cyber-frost-{a,b}`), loopback `:8086/:8087`,
  served model name `cyber-frost-35b` (`deploy/cyber_frost_35b/docker-compose.yaml`).
- Canary-first rollout: stopped `zero-cool-mini-a` (GPU 2), booted
  `cyber-frost-35b-a` (~3 min; weight load 128.05 s / 42.51 GB, DFlash2 1.14 s /
  1.25 GB, `max_total_num_tokens=779,328`, `context_len=1,048,576`,
  `max_running_requests=42`, `available_gpu_mem=3.65 GB`, 94,347 / 97,887 MiB
  VRAM). Direct smoke passed for `reasoning_effort` `off`/`high`/`xhigh`
  (`232.3 tok/s` single-stream at `off`, `spec_accept_length=2.55`), `qwen4`
  reasoning separation, and typed tool calling.
- Then stopped `zero-cool-mini-b` (GPU 3) and booted `cyber-frost-35b-b` (227 s,
  identical `max_total_num_tokens=779,328`, 3.65 GB free VRAM, direct smoke ok).

LB & client wiring:
- Updated `deploy/qwen38_glm53_kev/docker-compose.yaml` (backed up to
  `docker-compose.yaml.bak-20261204T161600Z-pre-cyber-frost` on node06) to swap
  `zero-cool-mini-a/b` → `cyber-frost-35b-a/b`, model `cyber-frost-35b`,
  external network `cyber_frost_35b_default`, and measured capacities
  `779328,779328`. Rendered diff verified zero unintended drift; recreated only
  `ds4-loadbalancer` under `/run/lock/ramjet-node06-deployment.lock` with
  `-p qwen_alias_release_20261003t081601z`.
- All 6 upstreams report `ramjet_upstream_up 1` and `warmup_ready: true`;
  authenticated `cyber-frost-35b` completions succeeded via both
  `127.0.0.1:8006` and Tailscale `100.89.187.17:8006` (reasoning channel
  separated). Updated `~/.config/opencode/opencode.jsonc` (backup
  `opencode.jsonc.before-cyber-frost-20261204`) to expose
  `ramjet-node06/cyber-frost-35b` with `off`/`low`/`high`/`xhigh` variants and
  `779328` context limit.
- Note: **no full multi-concurrency throughput/cache sweep was run yet** — only
  bring-up and single-stream smoke verification.
- Rollback: stop `cyber-frost-35b-a/b`, `docker start zero-cool-mini-a zero-cool-mini-b`,
  restore `docker-compose.yaml.bak-20261204T161600Z-pre-cyber-frost` in
  `/home/luke/inference/qwen38_glm53_kev/`, and recreate `ds4-loadbalancer`
  under `/run/lock/ramjet-node06-deployment.lock`.



## 2026-12-30 — NemoChonk-Nano-95B-A7B-Preview SM120 optimization (isolated GPU 7 canary → 2× TP1 rollout)

### Setup and isolation
- **Hardware / Shape**: node06, 1× RTX PRO 6000 Blackwell 96 GiB (SM120, 350 W cap, GPU 7, NUMA node 1 `cpuset: 12-23,36-47`), TP1 `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`001e8a39c5a0559a4da5683056bcc5547f0a2a18`), `--max-model-len=1048576`.
- **Isolation**: single-homed production Nano traffic onto GPU 6 (`nemochonk-nano-95b-preview`, `:8072`) by temporarily removing upstream 3 from `ds4-loadbalancer` (`docker-compose.yaml.bak-pre-nano-opt-20261230`), verified `:8073` drained (`running=0, waiting=0`), and ran every benchmark cell directly against `http://127.0.0.1:8073` wrapped in `bench/node06_gpu_guard.py` (46°C start / 50°C intake abort).
- **Harness**: `bench/nemochonk_bench.py` with fresh cryptographic salts per cell and exact pre/post native vLLM `/metrics` counter deltas (100% request & generation-token reconciliation, 0 preemptions across all cells). Raw JSON results and thermal journals stored under `/home/luke/inference/nemochonk_nano_95b/.experiments/20261230-*` on node06.
- **Images**:
  - Baseline: `ramjet/nemochonk-vllm:sm120-961a335-pr22-fi` (`sha256:3f48d3d2509eef2fe2161c527f12770eb77270846172f862501e46c2746928c7`), CUTLASS MXFP8, Humming W4A16 MoE, unfused FLA GDP, BF16 draft `lm_head`, `--max-num-batched-tokens=2048`, `--max-num-seqs=32`.
  - Candidate (`deploy/nemochonk_nano_95b/Dockerfile.sm120`): `ramjet/nemochonk-vllm:sm120-07d5c5cc` (`sha256:92768bf60113b97f73eafba1ae995be7bf6a43e6e7d8a25f5d822051571ff109`), layering `shisa-ai/Mistral5-NemoChonk-Preview@07d5c5cc1216c6513425024a1da11646819e3a2d` (pure Python/Triton) + `humming-kernels==0.1.21.post1` (`--no-deps`, keeping `nvidia-cublas==13.8.2.12` and `nvidia-nccl-cu13==2.32.3` intact): Humming MXFP8/NVFP4/MXFP4 linears, SM120 Humming W4A8 MoE, fused Triton GDP decode, fused SM120 paged MQA+top-k prefill indexer (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1536`), NVFP4 MTP draft `lm_head` + `mistral5-mtp-draft-vocab-alpha128k.txt` + dynamic MTP depth, compact CUDA graphs, and Mistral plain-text grammar crash fix (PR `#37`, fixing 2 live HTTP 500 `grammar rejected tokens` errors seen on `:8072`).

### Before → after ladder (single RTX PRO 6000 GPU 7, 1M context)

| Metric | Stage 0: Baseline (`3f48d3d2`) | Stage 2: SM120 v2, 100% orig precision (`5888/32`) | Stage 3A: SM120 v2 + online NVFP4/MXFP4 (`5888/32`) | Stage 3B (promoted): + `batch=8192, seqs=64` | Delta (Baseline → 3B) |
|---|---:|---:|---:|---:|---:|
| Correctness smoke | 6/6 | 6/6 | 6/6 | **6/6** | parity (plus PR #37 fix) |
| Quality parity (10 greedy items) | 10/10* | 10/10* | 10/10 (100%) | **10/10 (100%)** | parity |
| Model VRAM / 1M KV pool | 59.74 GiB / 5,230,543 tok | 60.36 GiB / 4,930,363 tok | 56.56 GiB / 5,530,724 tok | **56.59 GiB / 5,186,681 tok** | −3.15 GiB VRAM, 4.95× 1M |
| Warm init/graph time | 142.4 s | 147.7 s (cold JIT) | 49.7 s | **57.2 s** | −60% startup |
| **c1 decode** (512 out, stream med) | 103.24 tok/s (`19.97 ms/step`) | 214.74 tok/s (`10.24 ms/step`) | 288.98 tok/s (`7.62 ms/step`) | **290.18 tok/s (`7.62 ms/step`)** | **+181.1% (2.81×)** |
| **c1 TTFT p50** | 354.6 ms | 61.0 ms | 57.5 ms | **60.1 ms** | **−83.1% (5.9×)** |
| **c4 agg / TTFT p50** (256 out) | 249.82 tok/s / 1,082.3 ms | 537.68 tok/s / 127.8 ms | 640.41 tok/s / 129.4 ms | **681.92 tok/s / 129.8 ms** | **+173.0% (2.73×) / 8.3× TTFT** |
| **c8 agg / TTFT p50** (256 out) | 383.32 tok/s / 2,017.6 ms | 915.26 tok/s / 222.0 ms | 1,112.44 tok/s / 209.8 ms | **1,086.84 tok/s / 219.9 ms** | **+183.5% (2.84×) / 9.2× TTFT** |
| **c16 agg / TTFT p50** (256 out) | 526.04 tok/s / 3,711.3 ms | 1,430.10 tok/s / 357.5 ms | 1,739.09 tok/s / 236.9 ms | **1,675.05 tok/s / 258.4 ms** | **+218.4% (3.18×) / 14.4× TTFT** |
| **Cold prefill ~3K** | 629.3 ms (4,642 tok/s) | 223.5 ms (13,116 tok/s) | 205.4 ms (14,238 tok/s) | **211.5 ms (14,858 tok/s)** | **+220.1% (3.20×)** |
| **Cold prefill ~29.5K** | 2,975.1 ms (9,959 tok/s) | 1,791.0 ms (16,555 tok/s) | 1,600.2 ms (18,403 tok/s) | **1,556.0 ms (18,926 tok/s)** | **+90.0% (1.90×)** |
| **Cold prefill ~114–123K** | 12,884.8 ms (9,536 tok/s) | 7,587.3 ms (16,254 tok/s) | 6,558.9 ms (18,802 tok/s) | **6,189.2 ms (18,457 tok/s)** | **+93.6% (1.94×)** |
| **Preemptions / Reconciliation** | 0 / 100% exact | 0 / 100% exact | 0 / 100% exact | **0 / 100% exact** | clean |

*\*Stage 0 and Stage 2 initially logged 9/10 because the `mod_1` fixture asserted `61` when `2^20 mod 97 = 6`; both engines returned the exact mathematical answer `6`, fixed in `bench/nemochonk_bench.py` before Stage 3A.*

### Additional Stage 3B stress & long-context gates (GPU 7)
- **Shared-prefix c32 (1.6K prefix, 256 out, 1 GPU)**: `32/32` OK, **3,323.93 tok/s** aggregate (**126.86 tok/s** per stream), TTFT p50 **297.1 ms** / p95 **309.8 ms**, **95.59%** native prefix cache hit, MTP **2.42**, `0` preemptions.
- **Shared-prefix c64 (1.6K prefix, 256 out, 1 GPU)**: `64/64` OK, **1,759.98 tok/s** aggregate, **47.98%** native prefix cache hit (all 64 cold prefills arrived simultaneously), MTP **2.43**, `0` preemptions.
- **247,450-token cold needle recall**: exact token retrieved in both reasoning and content (`finish_reason=stop`), TTFT **14.03 s** (**17,635 tok/s** cold prefill at 247K context), `prompt_tokens_details` populated (`created_cache_tokens=246400`).
- **Thermal & memory headroom (`20261230-stage3b-batch8192-seqs64-thermal.jsonl`, `status=passed`)**: max intake air **29.0°C** (ceiling 50°C), GPU 7 max temp **54.0°C**, max power **361.0 W** (transient peak around 350 W cap), max GPU memory-controller utilization rose from ~58–63% (baseline) to **82.0%**.

### Verdict & rollback
**Promoted Stage 3B** to both `nemochonk-nano-95b-preview` (GPU 6) and `nemochonk-nano-95b-preview-b` (GPU 7) via zero-downtime rolling cutover, updated `RJ_ROUTE_KV_CAPACITY_TOKENS` / `RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS` to `5186681` and `RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS` to `18500` for Nano in `deploy/qwen38_glm53_kev/docker-compose.yaml`, and synced `helixml/infra`.
Rollback: restore `deploy/nemochonk_nano_95b/docker-compose.yaml.bak-pre-2x-preview-20261230` (image `sha256:3f48d3d2...`, preserved v1 caches) and `deploy/qwen38_glm53_kev/docker-compose.yaml.bak-pre-nano-opt-20261230` under `/run/lock/ramjet-node06-deployment.lock`.

## 2026-12-30 — NemoChonk-Flash-422B SM120 v2 + online NVFP4/MXFP4 + PCIe P2P all-reduce (TP4 GPUs 0–3, promoted)

### Hypothesis & setup
- **Goal**: optimize `nemochonk-flash-422b` (`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`, rev `8ab2dd94`, TP4 on RTX PRO 6000 GPUs 0–3, `:8071`, 1M context) using the shared SM120 v2 image (`ramjet/nemochonk-vllm:sm120-07d5c5cc`, `sha256:92768bf6...`), online NVFP4/MXFP4 targets for Flash's BF16 dense linears, and direct PCIe Gen5 P2P NCCL all-reduce, while maintaining `6/6` correctness, `10/10` quality parity, and multi-depth 255K needle recall.
- **Harness**: `bench/nemochonk_bench.py` + `flash422b_stress.py` / `flash422b_250k.py` wrapped in `bench/node06_gpu_guard.py` (46°C cool-start / 50°C intake abort). Raw JSON results and thermal journals stored under `/home/luke/inference/nemochonk_flash_422b/.experiments/20261230-flash422b-*` on node06. Note: Flash-422B is the sole replica on node06; periodic LB health checks caused 0 generated-token drift (`reconciled_gen_tokens=True` on every cell).
- **TP4 engineering findings**:
  1. `draft_vocab_file` is TP1-only (`lm_head.tp_size == 1`), and `draft_lm_head_quantization="nvfp4"` hits an upstream TP>1 bug in `online/lm_head.py:429` (`AssertionError: attr['shape']=(65536, 704), tensor.shape=[262144, 704]`). Omitting both lets MTP share the NVFP4-quantized target `lm_head` directly with zero extra VRAM.
  2. SM120 Humming W4A8 MoE uses layerwise weight preparation: `runai_streamer` with `distributed: true` buffered out-of-order GPU tensors across all 13 shards and OOMed 96 GB cards at 72% load; `distributed: false` buffered ~18 GiB/rank on CPU and OOMed the 125 GiB host (other services stayed up cleanly); `--safetensors-load-strategy=eager` reads full 19 GB shards per rank (`4 × 38 GB`). Lazy `--load-format=mistral` loads all 13 shards in ~9.5 min with flat GPU and host memory.
  3. On `node06`, GPUs 0–3 meet at the PCIe host bridge (`nvidia-smi topo: NODE`), above NCCL's default P2P level, staging all ~104 TP4 all-reduces/pass through host `/dev/shm`. Adding `NCCL_P2P_LEVEL=SYS` + `NCCL_CUMEM_ENABLE=1` (bit-identical) nearly doubled cold prefill and jumped c8/c16 decode by +22–31%.

### Before → after ladder (4× RTX PRO 6000 GPUs 0–3 TP4, 1M context)

| Metric | Stage 0: Baseline (`3f48d3d2`, `2048/32`) | Stage 1: Lossless SM120 v2 (`5888/64`) | Stage 2: + Online NVFP4/MXFP4 (`8192/64`) | Stage 3 (promoted): + `NCCL_P2P_LEVEL=SYS`, `NCCL_CUMEM_ENABLE=1` | Delta (Stage 0 → 3) |
|---|---:|---:|---:|---:|---:|
| Correctness / Quality | 6/6 · 10/10 | 6/6 · 10/10 | 6/6 · 10/10 | **6/6 · 10/10 (100%)** | parity |
| Model VRAM / 1M KV pool | 63.70 GiB / 2,869,386 | 63.70 GiB / 2,713,215 | 59.96 GiB / 3,126,967 | **59.96 GiB / 3,109,727 (2.97× 1M)** | −3.74 GiB/GPU, +240K KV |
| CUDA graphs / warmup init | ~9.7 GiB / — | 2.30 GiB / 99.1 s | 2.30 GiB / 47.3 s | **2.30 GiB / 43.3 s (10 s capture)** | compact 17 graphs |
| **c1 decode** (512 out, stream med) | 136.78 tok/s (`20.52 ms`) | 153.85 (`16.69 ms`) | 198.07 (`13.02 ms`) | **205.99 tok/s (`11.92 ms/step`)** | **+50.6% (1.51×) / −41.9% step** |
| **c1 TTFT p50** | 357.1 ms | 75.1 ms | 73.5 ms | **67.3 ms** | **−81.2% (5.3×)** |
| **c4 agg / stream / TTFT** (256 out) | 279.0 / 114.7 / 1,097 ms | 424.5 / 120.6 / 201 ms | 484.8 / 147.4 / 204 ms | **534.6 / 158.6 / 164.6 ms** | **+91.6% (1.92×) / 6.7× TTFT** |
| **c8 agg / stream / TTFT** (256 out) | 377.0 / 83.6 / 2,059 ms | 674.7 / 91.9 / 245 ms | 663.2 / 97.8 / 296 ms | **866.2 / 124.4 / 238.4 ms** | **+129.8% (2.30×) / 8.6× TTFT** |
| **c16 agg / stream / TTFT** (256 out) | 484.4 / 65.2 / 3,896 ms | 995.3 / 70.6 / 397 ms | 999.6 / 71.3 / 382 ms | **1,216.5 / 89.2 / 237.1 ms** | **+151.1% (2.51×) / 16.4× TTFT** |
| **Cold prefill ~3K** | 959.3 ms (2,929 tok/s) | 697.6 ms (4,028 tok/s) | 661.6 ms (4,419 tok/s) | **386.5 ms (7,589 tok/s)** | **+159.1% (2.59×)** |
| **Cold prefill ~30K** | 7,006.4 ms (4,203 tok/s) | 6,528.0 ms (4,542 tok/s) | 6,384.9 ms (4,644 tok/s) | **3,516.6 ms (8,699 tok/s)** | **+107.0% (2.07×)** |
| **Cold prefill ~123K** | 28,751.8 ms (4,132 tok/s) | 28,244.5 ms (4,350 tok/s) | 25,781.2 ms (4,608 tok/s) | **14,279.6 ms (8,605 tok/s)** | **+108.2% (2.08×)** |
| **Preemptions / Thermal guard** | 0 / passed (29°C in) | 0 / passed (30°C in) | 0 / passed (29°C in) | **0 / passed (31°C in)** | clean |

### Additional Stage 3 stress & long-context gates (GPUs 0–3)
- **Shared-prefix c32 (256 out)**: `32/32` OK, **1,579.18 tok/s** aggregate (**66.22 tok/s** per stream), TTFT p50 **1,124.6 ms** / p95 **1,143.4 ms**, **77.58%** native prefix cache hit, MTP **2.412**, `0` preemptions.
- **105K 3-depth needle recall + warm turn-2**: **3/3** exact codes recalled (`finish_reason=stop`), cold prefill **12.09 s** (**8,700 tok/s**), warm turn-2 TTFT **153.5 ms** (**99.77%** cached, **78.8× faster**).
- **255K (`254,934` tok) 3-depth needle recall + warm turn-2**: **3/3** exact codes recalled (`finish_reason=stop`), cold prefill **30.52 s** (**8,352 tok/s**), warm turn-2 TTFT **318.7 ms** (**99.82%** cached, **95.8× faster**).

### Verdict & rollback
**Promoted Stage 3** on `node06` (`nemochonk-flash-422b`), updated `RJ_ROUTE_KV_CAPACITY_TOKENS` / `RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS` to `3109727` and `RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS` to `8600` for Flash in `deploy/qwen38_glm53_kev/docker-compose.yaml`, documented the combined Nano + Flash recipe in `docs/nemochonk_sm120_recipe.md`, and synced `helixml/infra`.
Rollback: restore `/home/luke/inference/nemochonk_flash_422b/docker-compose.yaml.bak-pre-sm120v2-20261230` (image `sha256:3f48d3d2...`, preserved v1 cache) under `/run/lock/ramjet-node06-deployment.lock`.
