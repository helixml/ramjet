# GLM-5.3-Flash SM120 TP2 replicas

> **Current state (2026-12-29):** only `glm53sm120-b` (GPUs 4-5,
> `127.0.0.1:8062`) is active behind Ramjet, as upstream 0 of the reshaped
> NemoChonk topology. `glm53sm120-c` (GPUs 6-7) and `d`/`e` (GPUs 0-3) are
> stopped, not removed, for rollback; their NemoChonk replacements are
> `deploy/nemochonk_nano_95b` (GPU 6/7) and `deploy/nemochonk_flash_422b`
> (GPUs 0-3). Start only `glm53sm120-b` for normal serving; the historical
> four-replica notes below describe the stopped candidates/rollback path.

This is the independently managed node06 deployment contract for two
community-qualified SGLang v0.4.3 TP2 replicas. It deliberately contains no
Ramjet service. Qwen A continues serving on GPUs 0-3, GLM B owns GPUs 4-5 at
`127.0.0.1:8062`, and GLM C owns GPUs 6-7 at `127.0.0.1:8063`. Start or recreate
only the explicitly named service being managed.

**All four replicas serve since 2026-11-28.** B, C, D and E cover all eight
GPUs; `glm53-unc-fp8` is stopped and `glm-5.3-flash-uncensored` is a Ramjet
alias of this pool. D and E now restart `unless-stopped` like B and C. Do not
start `glm53-unc-fp8` while D or E own GPUs 0-3.

From 2026-10-29 to 2026-11-28 D and E were stopped and GPUs 0-3 ran the
uncensored TP4 replica.

**Four replicas from 2026-10-26.** GLM D owns GPUs 0-1 at `127.0.0.1:8065`
and GLM E owns GPUs 2-3 at `127.0.0.1:8066`, NUMA-local on CPUs
`0-11,24-35`. They replaced the uncensored TP4 replica (`glm53-unc-fp8`),
which had served no request in the preceding six hours, while four or five
concurrent 300-440k-token agent conversations thrashed the two 500k-token KV
pools. Their caches were seeded from B's kernel cache with the PCIe IPC
autotune result removed, so each pair tunes its own all-reduce.

Immutable inputs:

- Runtime: `ghcr.io/ormandj/sglang-glm53-flash-sm120` at manifest digest
  `sha256:ec4243f940a179a27fea21895077efd47cd050501f99a1d2a5fecf7df2e7be71`.
- Model: `ormandj/GLM-5.3-Flash-W4A16-NVFP4-K32-Experts-FP8-WO` at revision
  `ee0989a944b0e213589191d7fca63af825a0741e`.
- Runtime source revision: `386684975edf3cbce15c4b12df37908366e2aa8b`.
- Nullable-parser image on node06:
  `sha256:024a988fd0c0e15d80e382073c05657b2d57f52611c324599508cdb62b9debb8`.
  Its patched GLM47 parser is
  `8ed76f9da2aa782b3e9374d00687186624fd383e98acf9ba0d6ac9759e1425d7`.
- SwiGLU-clamp image on node06 (`Dockerfile.swiglu-clamp` over the
  nullable-parser image): `sha256:899fe8eb0f563b6654125f7b1c3ac7ad497e5c2e02256b30dc8fd7059e957a64`.
- Chunked PCIe IPC image on node06 (`Dockerfile.pcie-ipc-chunked` over the
  SwiGLU-clamp image): `sha256:faec1edf65b6a614b38309d3894da102f2cb41cf06d0e939476c79c21ca88c97`.
- Serving image on node06 (`Dockerfile.hicache-file-mamba-tp` over the
  chunked PCIe IPC image): `sha256:f5a5229487e7d53e13c5164256e2c416a1bac086bf2c48b4bf2f57a227762c1b`
  (`patch-hicache-file-mamba-tp.py` SHA-256 `c8f7253ac236912f9f2c00c2812ac4afc0d6115c6e53d9a6d17f43f2771fc7ec`).

Both replicas use the release's qualified TP2/C4 settings plus the prefix-cache
settings below, with distinct writable compilation caches. TP4 is not admitted: the
upstream launcher and measurements cover only TP2. Run `validate-compose.py`, verify the downloaded checkpoint
with `hf cache verify --fail-on-missing-files`. The downloader's own
`.cache/huggingface` metadata is expected local-only state, so the generic
`--fail-on-extra-files` switch is intentionally not used. Run the rollout only
beneath `bench/node06_gpu_guard.py`. Do not recreate or single-home the shared
load balancer.

`Dockerfile.nullable-parser` derives a candidate from that exact runtime and
fails closed unless the upstream GLM47 parser has the reviewed SHA-256. It
fixes streaming schemas whose type is exactly `["string", "null"]`: the parser
buffers that value until the XML argument closes, then emits either JSON null
or a quoted JSON string. This is a parser correction, not a GLM renderer
profile. Model loading and graph capture remain intake-monitored deployment
work. The rollout uses the guard's runtime-start signal immediately before its
post-readiness request, so loading does not consume the 1,500-second inference
budget. The load remains bounded separately at 2,400 seconds. Each later
request-generating qualification cell gets a fresh budget.

Build the parser layer on a host that already has the exact 14.7 GB base
image. Record the resulting image ID and repin the Compose file before using
a rebuilt artifact; the committed pin identifies the live node06 canary build:

```bash
docker build --network=none -f Dockerfile.nullable-parser \
  -t ramjet/glm53-sm120:nullable-parser-r1 .
docker image inspect ramjet/glm53-sm120:nullable-parser-r1 \
  --format '{{.Id}}'
python3 validate-compose.py
```

The current pin is a node06-local derived image rather than a published
registry artifact. Both replicas must use that exact image ID until the same
derived image is published by immutable registry digest and the Compose pin is
updated.

For a first canary, stage the complete directory plus the current benchmark
guard under `/home/luke/inference/glm53_flash_sm120`, create a root-owned
mode-0700 experiment directory, copy `node06-canary.sh` into it, and run
`node06-guarded-rollout.sh`. For an already-running exact base candidate,
`node06-parser-rollout.sh` rolls only the isolated GLM service and stops that
candidate on failure; a thermal abort never initiates another model load.
`node06-restore-qwen-b.sh` stops GLM B and recreates the canonical Qwen B
service only while GLM C is absent. Once the second GLM replica owns GPUs 6-7,
the legacy Qwen-B restore fails closed instead of creating an overlapping GPU
assignment. It requires the exact Qwen Compose SHA-256 in
`EXPECTED_QWEN_COMPOSE_SHA256`.

The accepted node06 concurrency curve uses `bench/codebench.py` with
`METRICS_URL=http://127.0.0.1:8062/metrics` and
`BENCH_REQUIRE_RECONCILED_ENGINE_COUNTERS=1`. Every measured cell must run
under a fresh guard journal and must be rejected if SGLang request/generation
counters do not exactly match response usage or if a late JIT marker lands
inside the measured interval.

Cold-prefill experiments use the same one-file deployment. The admitted
defaults are 6,144 for both `GLM53_CHUNKED_PREFILL_SIZE` and
`GLM53_MAX_PREFILL_TOKENS`, with `GLM53_MAX_TOTAL_TOKENS=500000`; set all three
together when reproducing the measured memory/capacity trade.
An 8,192-token candidate failed serving warmup with the full pool (125MiB free
for a 256MiB sparse-attention output) and again at 500,000 tokens (244.94MiB
free). `node06-prefill-6144-rollout.sh` is the one-time guarded, B-only
transition owner from the former 4,096/524,288 recipe. It keeps the
500,000-token pool to leave about 53MiB of margin
above the proportional 192MiB output allocation. It requires the 600W inference
ceiling on GPUs 4-5, verifies Qwen A before and after, and starts the guard's
1,500-second inference budget only after model load, graph capture, and
readiness. It fails immediately if the engine exits; a failed candidate is
stopped instead of initiating another model load during a thermal abort.
The admitted measurements reconciled native prompt, cached-prompt, generation,
and request counters. Against 4,096, the 6,144 setting improved 8K cold prefill
by 7.4%, c4 aggregate output by 4.7%, and c4 per-stream decode by 2.9%; 32K and
64K cold prefill improved only about 1%. The 24,288-token (4.6%) pool reduction
is therefore part of the accepted performance/capacity contract, not free
headroom.

## Routed-expert SwiGLU clamp

GLM-5.3 declares `swiglu_limit = 10.0`. Shared experts and dense MLPs apply it in
`glm5_next.swiglu_clamped`, but on the SM120 W4A16 routed-expert path the limit
was dropped twice: SGLang's `_run_flashinfer_b12x_w4a16` never passed it to
`launch_sm120_moe`, and FlashInfer 0.7.0's `_launch_sm120_w4a16_moe` never
forwarded it to `run_w4a16_moe`. The kernel already implements GLM's clamp
(gate <= L, -L <= up <= L) behind `has_swiglu_limit`, so `patch-swiglu-clamp.py`
restores only the plumbing. It fails closed unless both files have their
reviewed SHA-256. Build it where the nullable-parser tag resolves to its pinned ID:

```bash
docker build --network=none -f Dockerfile.swiglu-clamp \
  -t ramjet/glm53-sm120:swiglu-clamp-r1 .
```

Full GSM8K (1,319, temperature 0, `reasoning_effort=low`, `bench/gsm8k_check.py`):
96.29% before, 96.44% after, 10 fixed and 8 broken questions, same wall time.
732 of 1,319 completions changed length, so the clamp is live. The agent
protocol corpus passes 5/5.

## Chunked PCIe IPC all-reduce

Each TP2 pair meets only at a PCIe host bridge (`nvidia-smi topo`: NODE), above
NCCL's default `NCCL_P2P_LEVEL`, so NCCL staged every all-reduce through host
memory (SHM): 24% of prefill GPU time, 2.47 ms per 6,144-token chunk
all-reduce. SGLang's FlashInfer PCIe IPC all-reduce is peer-to-peer but
admitted only tensors up to `SGLANG_PCIE_IPC_MAX_NUMEL` (192 tokens) and ran
untuned. `patch-pcie-ipc-chunked.py` adds `SGLANG_PCIE_IPC_CHUNKED`, which
serves larger tensors as contiguous 192-row chunks through the same workspace,
and the Compose file sets `SGLANG_PCIE_IPC_TUNE=1`. The patch fails closed
unless both files have their reviewed SHA-256. Build it where the SwiGLU-clamp
tag resolves to its pinned ID:

```bash
docker build --network=none -f Dockerfile.pcie-ipc-chunked \
  -t ramjet/glm53-sm120:pcie-ipc-chunked-r1 .
```

| 6,144 x 4,096 BF16 all-reduce, two ranks | µs |
| --- | ---: |
| NCCL default (SHM) | 2,297 |
| NCCL `P2P_LEVEL=SYS` | 1,837 |
| FlashInfer IPC, tuned, single call (needs +420 MiB workspace) | 1,580 |
| **FlashInfer IPC, tuned, 192-row chunks (existing workspace)** | **1,461** |

`NCCL_CUMEM_ENABLE=1` covers what still uses NCCL (the decode logits
all-gather, fallbacks). SGLang otherwise forces it to 0. NCCL's SHM buffers
then become `/dev/shm` pages placed at the first collective, after weight
loading has filled the node with page cache, and `vm.zone_reclaim_mode=0`
spills them to the remote socket. A 6,144-token all-reduce measured 5.7-6.7
ms remote against 2.4 ms local, so restarts were a ±27% prefill lottery
before chunked IPC.

Results are bit-identical to NCCL and need no extra device memory (NCCL P2P
with 32 channels needed ~1 GB and OOMed at `--mem-fraction-static=0.99`). On
an isolated replica, cold prefill went from 5,912/5,871/5,843 to
6,453/6,440/6,384 tok/s at 9k/37k/149k tokens (+9.1-9.7%); decode
time per iteration was unchanged. The agent protocol corpora pass 5/5, 7/7,
4/4. See EXPERIMENTS.md 2026-10-22.

The TP4 uncensored replica uses NCCL P2P instead: at four ranks it beats
chunked IPC (2.4 vs 4.3 ms). See `deploy/glm53_unc_fp8/README.md`.

## Prefix-cache capacity

GLM-5.3 is hybrid: resuming a cached prefix needs a saved linear-attention
state as well as its KV. SGLang's `UnifiedRadixCache` stores one state per
6,144-token prefill chunk in a 28-slot pool (`--max-mamba-cache-size`, about
38MB per slot per GPU) and evicts LRU. Running requests hold about four slots
each. Before this change one ~310k-token prompt (about 51 chunks) evicted every
other session's prefix while the 500k-token KV pool was far from full.

- `--mamba-max-states-per-path=2` keeps each path's tail and the state before
  it, plus every fork (for example a shared system prompt). Agent loops resume
  from the tail, so this costs them nothing and doubles session capacity.
- **L2 host + L3 NVMe HiCache (2026-12-07, two-replica `b`/`c` topology):**
  On the current two-replica GLM topology (GPUs 4-7 alongside Qwen4 on 0-1 and
  Cyber-Frost on 2-3), ZFS ARC is capped to `6 GiB` (`/etc/modprobe.d/zfs-ramjet.conf`),
  leaving ~54 GiB `MemAvailable` before HiCache. Each GLM replica runs
  `--enable-hierarchical-cache --hicache-size=7 --hicache-mem-layout=page_first
  --hicache-io-backend=kernel --hicache-write-policy=write_through
  --hicache-storage-backend=file --hicache-storage-prefetch-policy=wait_complete`
  with a private ZFS NVMe dataset directory `/prod/glm53-hicache/{b,c,d,e}`
  mounted at `/var/cache/sglang-hicache` (`recordsize=1M compression=off
  atime=off primarycache=metadata sync=disabled`, `max_size=150G`,
  `eviction_ratio=0.9`, `min_free_space=200G`).
  - L2 host pools allocate `539,456` KV tokens (`3.42 GB`), `2.75 GB` Mamba,
    and `0.85 GB` DSA indexer per rank (`+11.96 GiB` cgroup `anon+shmem` per
    replica, ~24 GiB total across `b`+`c`, leaving ~22+ GiB `MemAvailable` with
    zero swap growth). Sizing L2 above the 499,968-token GPU pool eliminates
    L2 truncation during full-context L3 prefetch.
  - `Dockerfile.hicache-file-mamba-tp` (`patch-hicache-file-mamba-tp.py`) fixes
    two upstream SGLang `v0.4.3` blockers on TP=2 Compressed-DSA + Mamba L3
    file storage: (1) aligns `UnifiedTreeCore` / `UnifiedRadixCache` storage
    hashes to the physical 64-token transfer page size while flooring L3
    prefetch hits to 256-token Compressed-DSA tree pages, and (2) namespaces
    Mamba state files per TP rank (`*.mamba_tp{rank}_{size}_*.bin`), allows
    non-rank-0 MLA ranks to persist their own Mamba shards, and evicts sibling
    TP Mamba shards in lockstep from `LRUFileEvictor`. Build it where the
    chunked PCIe IPC tag resolves to its pinned ID:

    ```bash
    docker build --network=none -f Dockerfile.hicache-file-mamba-tp \
      -t ramjet/glm53-sm120:hicache-file-mamba-tp-r2 .
    ```
  - Qualified on isolated `glm53sm120-c` (`run_id=ce773a22b1cdad26ab5b1056f48d2790`):
    a cold 72,343-token multi-needle prompt took `9.11s` TTFT and wrote
    `+1,128` KV + `+1,128` indexer + `+3` `mamba_tp0_2` + `+3` `mamba_tp1_2`
    files (`+807.4 MB`) to `/prod/glm53-hicache/c`. After `POST /flush_cache`
    evicted L1+L2 completely, the follow-up turn (72,416 tokens) restored
    `72,192 / 72,416` tokens (`99.69%`) directly from NVMe L3
    (`cache_source="storage"` on both TP0 and TP1) in `2.49s` TTFT (**3.66×
    faster**, `29,069 eff tok/s`) with exact reverse recall of all three
    needles and clean nullable `["string", "null"]` tool-call streaming.
  - Note: on a four-replica (`b`/`c`/`d`/`e`) rollback on 125 GiB `node06`,
    four replicas at `--hicache-size=7` would pin ~48 GiB of host memory; lower
    `GLM53_HICACHE_SIZE` or disable HiCache before starting all four replicas.
- `--enable-int8-mamba-checkpoint` remains rejected: this build wires it only
  into the older `MambaRadixCache` and carves from headroom that does not exist
  here.
- The KV token pool stays at 500,000: running requests alone reached 0.99 of it.
- All eight GPUs run under a persistent 350 W power cap
  (`node06-gpu-power-limit.service`, no SM clock cap, rollback `systemctl
  disable --now node06-gpu-power-limit.service`). Under 500-600 W caps,
  sustained prefill and 8-GPU live traffic pushed GPUs to 86-88 °C
  (`sw_thermal_slowdown`, −18% live decode); at 350 W peak sustained temp stays
  76-79 °C with 408 tok/s c4 decode and 7,741 tok/s sustained 64k prefill
  (+7.4% over thermally throttled 400 W).

Measured on an isolated C (`bench/prefix_eviction_probe.py`, 20k-token sessions,
historical two-replica probe):

| probe | before | cap 4 | cap 2 + HiCache |
|---|---|---|---|
| 6 sessions, then one 308k-token prompt | 0/6 cached, 3.35s each | 6/6 (99.6%), 0.15-0.30s | - |
| 12 sessions, cyclic re-query | - | 0/12 | 12/12 (99.2%), 0.15-0.30s |
| 14 sessions, cyclic recall | - | - | 11/14 from host, 0.43s; 14/14 recalled exactly |

c4 decode throughput was unchanged (300 GSM8K questions: 87.2s cap 4, 88.5s
with HiCache). The shared load balancer additionally places conversations over
48k tokens via `RJ_ROUTE_LONG_SESSION_*` (`src/long_session.rs`).

Roll one replica at a time with `node06-engine-rollout.sh` beneath the thermal
guard while the peer serves. For a candidate, pass a full experiment copy of
this file whose only difference is `networks.default.name`, so the shared load
balancer cannot reach it until it is qualified; then recreate it from this
canonical file.

## Multimodal client contract

Image input is part of this deployment: both replicas launch with
`--enable-multimodal` and the torchvision image processor, and the shared load
balancer passes image content parts through unchanged. Verified 2026-09-16
under a thermal guard (run `98cc4610d771ff28454ab61e3231f262`): a 32x32 PNG
`image_url` data-URI chat completion returned 200 with correct image content
and identical prompt-token counts on the direct engine `127.0.0.1:8062`, the
load balancer's `glm-5.3-flash` alias, and the public Caddy TLS ingress.

Agent harnesses that pre-check model capabilities before sending a request
(opencode/T3 Code) gate attachments on each model's declared modalities. A
client recipe for this deployment must declare the GLM entry multimodal, for
example in `~/.config/opencode/opencode.jsonc`:

```json
"glm-5.3-flash": {
  "modalities": {
    "input": ["text", "image"],
    "output": ["text"]
  }
}
```

A client that still declares `input: ["text"]` refuses image attachments
locally ("this model does not support image input") before any request reaches
node06; that error is a stale client recipe, not an engine capability. Keep
client-side modality declarations in sync with this section.

## Add the second replica

Stage this directory on node06 without changing the existing Compose project,
create a fresh root-owned mode-0700 evidence directory below `.experiments`,
copy `node06-second-replica-rollout.sh` into it, and run only that staged script
under the thermal guard:

```bash
sudo python3 /home/luke/inference/glm53_flash_sm120/node06_gpu_guard.py \
  --label glm53-sm120-second-tp2 \
  --expected-gpus 8 \
  --output /protected/evidence/thermal.jsonl \
  --runtime-start-signal \
  --runtime-start-timeout-seconds 2400 \
  --max-runtime-seconds 300 \
  -- /protected/evidence/node06-second-replica-rollout.sh /protected/evidence
```

The 2,400-second bound covers model loading, JIT, and graph capture. The
five-minute inference budget begins only after readiness and covers one direct
acceptance request; it is not a 25-minute load window. The script requires
GPUs 6-7 to be empty at the 600W inference ceiling, leaves Qwen A, GLM B, and
Ramjet byte-identical, and removes only the new candidate container on failure.
After direct qualification succeeds, add GLM C to Ramjet with the reviewed
`deploy/qwen38_glm53_multimodel` recipe.
