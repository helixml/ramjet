# NemoChonk-Flash-422B-A24B-Derisked TP4 on node06

Independent Compose project for the 4-GPU
`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked` replica on RTX PRO
6000 Blackwell (SM120) GPUs 0-3 (NUMA node 0), serving on `127.0.0.1:8071` as
`nemochonk-flash-422b-derisked`. The previous
`mistralai/NemoChonk-Flash-422B-A24B-Preview` checkpoint and its HW-FLASH-01
results are retained for comparison and rollback.

## node06 topology (2026-12-29)

| Project | Service | GPUs | Port | Served model ID |
|---|---|---|---|---|
| `glm53_flash_sm120` | `glm53sm120-b` | 4-5 | 8062 | `glm-5.3-flash` (alias `glm-5.3-flash-uncensored`) |
| `nemochonk_flash_422b` | `nemochonk-flash-422b` | 0-3 | 8071 | `nemochonk-flash-422b-derisked` |
| `nemochonk_nano_95b` | `nemochonk-nano-95b-preview` | 6 | 8072 | `nemochonk-nano-95b-preview` |
| `nemochonk_nano_95b` | `nemochonk-nano-95b-uncensored` | 7 | 8073 | `nemochonk-nano-95b-uncensored` |

`glm53sm120-c`, `qwen4-sg-e0`/`e1`, and `cyber-frost-35b-a`/`b` are stopped
(not removed) as the previous-topology rollback path. The Ramjet LB project
`qwen38_glm53_kev` owns the active upstream list.

## Checkpoint and runtime

- Model: `Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`, revision
  `8ab2dd9468352d043f3291d3dead4c53643c9bbc`, mounted read-only at
  `/prod/models/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked-8ab2dd94:ro`.
  The served checkpoint is 258,306,140,800 bytes across 13 consolidated shards,
  `params.json`, `tekken.json`, and the index. The repository also publishes an
  unserved `DWM_RECIPE/` direction bank (~7.98 GB), which is not required by
  vLLM and is intentionally not downloaded.
- Comparison baseline / rollback: the previous Preview checkpoint
  (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, revision
  `5941d164b2d55751022d52304750b9878eafac29`, 258,266,030,870 bytes) remains
  read-only at
  `/prod/models/mistralai/NemoChonk-Flash-422B-A24B-Preview-5941d164`.
- Engine: locally built `ramjet/nemochonk-vllm:sm120-961a335-pr22-fi`, pinned by
  local image ID
  `sha256:3f48d3d2509eef2fe2161c527f12770eb77270846172f862501e46c2746928c7`
  with `pull_policy: never`. It has to be pushed to a registry before the
  deployment can move off node06; on node06 the local image is immutable.
- Runtime source: `mistral/Mistral5-NemoChonk-Preview` at PR #7 head
  `961a33537c7d7a41c9e11303f4cc7f331a185ec7` ("Serve on SM12x through the
  Hopper paths") plus PR #22 (local-directory checkpoint scan without runai),
  applied to base commit
  `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. The combined patch is
  `vllm-sm120.patch` (SHA-256
  `bc902778029d0bd8058fb693f3b194b23e00c761c77d94f59601187f12142260`).
- Base image: `vllm/vllm-openai:nightly` resolved on 2026-12-29 to digest
  `sha256:375135fb0a923b3172e5a87f4d403cb5c15c3620a004426ab57b5807a4b6ccb0`
  (torch 2.14.0+cu132, CUDA 13.2, flashinfer 0.7.7, humming-kernels 0.1.22,
  Python 3.14). The node06 daemon rejected the bare digest in `FROM`, so
  `Dockerfile.sm120` uses the tag and the deployment labels pin the resolved
  digest. The fork installs the precompiled Mistral 5 wheel at commit
  `5443de9e975463966b139b7d0432f074b3f0cfc2` (vLLM
  `0.35.0rc1.dev1031+g5443de9e9`), with `mistral_common 2.0.0rc1`,
  `flashinfer-python 0.7.6.post1`, and `humming-kernels 0.1.20`; the base
  `nvidia-cublas 13.8.2.12` and `nvidia-nccl-cu13 2.32.3` are restored after
  the fork install. `flashinfer download-kernels --sm sm120f` then installs
  matching `flashinfer-cubin 0.7.6.post1` and `flashinfer-jit-cache-sm120f
  0.7.6.post1+cu130`, so SM120 does not JIT-compile CUTLASS kernels at first
  startup (the base's unrelated sm80/sm89/sm90a/sm100a/sm103a 0.7.7 providers
  are ignored with warnings).
- SM120 path: PR #7 routes capability family 12 to the Hopper kernel paths:
  Triton sparse-MQA (`MISTRAL_SPARSE_MQA`), Humming W4A16 MXFP4 routed
  experts (`Using indexed gemm for humming moe`), and FLA GDP. The fusion
  knob `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` keeps the portable
  all-reduce + Triton wide-residual path on PCIe RTX PRO GPUs.

Rebuild the image from this directory (the node06 image was built with the
equivalent `git checkout 961a335` + PR #22 tree; `Dockerfile.sm120` reproduces
it from the base tarball plus `vllm-sm120.patch`):

```bash
docker build -f deploy/nemochonk_flash_422b/Dockerfile.sm120 \
  -t ramjet/nemochonk-vllm:sm120-961a335-pr22 \
  deploy/nemochonk_flash_422b
```

`Dockerfile.sm120` pins the base source commit and the precompiled wheel commit
(`VLLM_PRECOMPILED_WHEEL_COMMIT`), and documents the resolved base-image digest.
A rebuild changes the image ID; update both NemoChonk Compose files and
validators together.

## Serving contract

- `vllm serve /models/model --tokenizer-mode mistral --config-format mistral
  --load-format runai_streamer --model-loader-extra-config '{"distributed": true}'`
- TP4 (`--tensor-parallel-size=4`), `--max-model-len=1048576`,
  `--max-num-batched-tokens=2048`, `--max-num-seqs=32`,
  `--enable-prefix-caching`, `--enable-chunked-prefill`.
  `--gpu-memory-utilization` is deliberately unset: vLLM's extensible KV
  cache defaults to 1.0 and sizes itself from measured post-warmup memory.
  At 1.0 with the default 8192-token / 256-sequence warmup each TP4 rank
  peaked at ~16.3 GiB activations and ~9.7 GiB CUDA graphs, leaving 17.6 GiB
  free versus ~28 GiB reserved (peak plus 75% margin) and 0 KV blocks; the
  batch/seq caps shrink both so the cache can hold the 1M context's 8.46 GiB
  KV requirement per rank.
- MTP speculative decoding: `{"method": "mtp", "num_speculative_tokens": 3}`.
- Parsers: `--reasoning-parser mistral --tool-call-parser mistral
  --enable-auto-tool-choice`.
- Default KV layout is the model's `fp8_ds_mla` (README documented); no
  override is set.
- Container cache/torchinductor/triton state is dedicated at
  `/prod/engine-cache-vllm-nemochonk-flash-422b-derisked`; the previous
  preview cache directory remains separate for rollback.
- Uses `ipc: host`, `restart: unless-stopped`, `stop_grace_period: 120s`,
  NUMA-local cpuset `0-11,24-35`, and only GPUs 0-3. No Docker socket.

Create the cache directory once and start only this engine:

```bash
ssh node06 'install -d -m 0755 /prod/engine-cache-vllm-nemochonk-flash-422b-derisked'
cd /home/luke/inference/nemochonk_flash_422b
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -f docker-compose.yaml up -d --no-deps nemochonk-flash-422b
docker logs -f nemochonk-flash-422b
curl -fsS http://127.0.0.1:8071/v1/models
```

The first boot loads 258 GB from `/prod` and compiles/captures CUDA graphs;
wait for `/v1/models` and `/health` before adding the model to the LB. The
deployment lock is mandatory for any mutate/verify interval.

## Validate

```bash
python3 deploy/nemochonk_flash_422b/validate-compose.py
```

The validator fails closed on the image ID, model repository/revision,
read-only checkpoint mount, GPU/port/cpuset reservation, cache mount, parser
flags, MTP config, TP4, 1M context, and no-Docker-socket rule.

## Rollback

To return to the previous Flash-422B Preview checkpoint, restore the prior
`deploy/nemochonk_flash_422b` Compose file/validator and the LB's
`RJ_UPSTREAM_MODELS` (`nemochonk-flash-422b-preview`), then recreate the Flash
container and LB from those files; the Preview weights remain on disk. The
Derisked checkpoint is lexically close to Preview (identical tokenizer and
`params.json`) but is a distinct model ID so its evaluation is not mixed with
HW-FLASH-01.

The previous engine images and stopped containers remain on node06. To return
to the 2026-12-04 four-upstream layout: stop this project's container
(`docker stop nemochonk-flash-422b`), start the stopped `glm53sm120-c`,
`qwen4-sg-e0`/`e1`, and `cyber-frost-35b-a`/`b` containers from their own
Compose files, and recreate the LB with the prior `qwen38_glm53_kev` Compose
file/image that lists the six old upstreams. Do not remove stopped containers
or prune images while this is the rollback path.
