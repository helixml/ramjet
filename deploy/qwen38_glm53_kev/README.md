# node06 multi-model load balancer (the `qwen38_glm53_kev` project)

This Compose project owns only Ramjet (`ds4-loadbalancer`), the API and
front-door router for node06. Since the 2026-12-29 NemoChonk reshaping it
fronts **four** engines, one per row:

| Order | Upstream | Project / service | GPUs | Loopback API | Served model ID |
|---|---|---|---|---|---|
| 0 | `glm53sm120-b` | `glm53_flash_sm120` | 4-5 | `:8062` | `glm-5.3-flash` (alias `glm-5.3-flash-uncensored`) |
| 1 | `dsv41-flash-nvme` | `dsv41_flash_node06` | 0-3 | `:8020` | `deepseek-v4.1-flash` (alias `deepseek-v4.1-flash-1214`) |
| 2 | `nemochonk-nano-95b-preview` | `nemochonk_nano_95b` | 6 | `:8072` | `nemochonk-nano-95b-preview` |
| 3 | `nemochonk-nano-95b-preview-b` | `nemochonk_nano_95b` | 7 | `:8073` | `nemochonk-nano-95b-preview` |

All four are `openai`-profile upstreams. `RJ_MODEL_ALIASES` keeps
`glm-5.3-flash-uncensored` as an alias of the stock GLM pool. The previous
topology's containers (`glm53sm120-c`/`d`/`e`, `qwen4-sg-e0`/`e1`,
`cyber-frost-35b-a`/`b`, `zero-cool-mini-a`/`b`) are **stopped, not removed**,
so a rollback needs only `docker start` of the old engines plus the previous LB
Compose render. Do not prune them while they remain the rollback path.

Long-conversation placement is on (`RJ_ROUTE_LONG_SESSION_TOKENS=48000`) with
the measured KV capacities below. A conversation of at least 48k tokens is
moved off a replica whose modelled long residents would overflow its KV pool.

| Upstream | GPU KV capacity tokens | L3 NVMe capacity tokens |
|---|---|---|
| `glm53sm120-b` | 500,000 | 4,000,000 (150G HiCache) |
| `dsv41-flash-nvme` | 17,591,808 | 16,000,000 (128G kvpark) |
| `nemochonk-nano-95b-preview` | 5,186,681 | none |
| `nemochonk-nano-95b-preview-b` | 5,186,681 | none |

Calibrated saturation prefill rates are `12000,20000,18500,18500` tok/s, using
`RJ_ROUTE_POLICY=sticky_until_saturated` (`max_ttft_penalty_ms=1000`,
`affinity_threshold=0.35`) and `RJ_ROUTE_ADAPTIVE_COST_MODE=enforce`.
`RJ_CACHE_ISOLATION=principal` with injected `cache_salt` isolates minted
`rjk_*` principals, and `RJ_ROUTE_AFFINITY_HORIZON_MODE=enforce` fills L1/L3
capacity before spilling. `RJ_MACHINEVIEW_UPSTREAM_GPUS` maps the four
upstreams to `4,5;0,1,2,3;6;7`.

The long-prompt lane is **off** by default (`RJ_ROUTE_LONG_PROMPT_BYTES=0`).
If a positive byte threshold (e.g. `600000`, roughly 150k tokens) is enabled,
`RJ_ROUTE_LONG_PROMPT_UPSTREAMS=--,lane,-,-` sends those requests only to
`nemochonk-flash-422b` while it is serving. `ramjet_route_long_prompt_total`
counts `lane` versus `fallback` decisions.

Inference routing upgrades are enabled (2026-12-14, qualified in
`EXPERIMENTS.md`), including `RJ_UPSTREAM_WARMUP_RAMP_SECONDS=60` and
`RJ_ROUTE_AFFINITY_HORIZON_MODE=enforce`. Rollbacks for each knob are the
corresponding `off`/`0` values in `docker-compose.yaml`.

## API authentication lives in Ramjet

`RJ_API_TOKENS_MODE=on`: Ramjet answers `401` itself unless a request carries
the master token (also `RJ_UPSTREAM_TOKEN`) or a minted `rjk_*` token, which it
exchanges for the master bearer before dispatch. Caddy no longer checks the
bearer; it only proxies `/v1/*`. The engines do not check keys, so Ramjet must
never run with tokens `off` while Caddy passes requests through. Token hashes
and the per-token usage store live in root-owned mode-0700 `/var/lib/ramjet-api`.
Manage tokens from the dashboard (`http://100.71.239.115:8007/ui/#tokens`) or
`POST /api/tokens` with the UI token; contract in `docs/api-tokens.md`.

## Recreate the load balancer

The running container belongs to Compose project
`qwen_alias_release_20261003t081601z`; node06's copy pins the immutable LB image
literally, while protected values come from the Qwen directory's `.env`. Read
the live config-file label first and render/diff before mutating:

```bash
ssh node06 'docker inspect ds4-loadbalancer \
  --format "{{index .Config.Labels \"com.docker.compose.project.config_files\"}}"'

cd /home/luke/inference/qwen38_glm53_kev
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -p qwen_alias_release_20261003t081601z \
    --env-file /home/luke/inference/qwen38_flash_next/.env \
    -f docker-compose.yaml up -d --no-deps ds4-loadbalancer
```

Never recreate with a partial `-f` list. Roll back by restoring the prior
`docker-compose.pre-nemochonk-20261229.yaml` render or the previously accepted
immutable `LB_IMAGE=repository:tag@sha256:digest`. The LB is stateless; swapping
it never touches engine KV caches.

## Validate

```bash
python3 deploy/qwen38_glm53_kev/validate-compose.py
python3 deploy/nemochonk_flash_422b/validate-compose.py
python3 deploy/nemochonk_nano_95b/validate-compose.py
```

The validators fail closed on the upstream/model/API maps, long-session and
long-prompt-lane invariants, external network set, API-token authority,
read-only host telemetry mount, utility-only GPU capability, and the new
engines' immutable image/checkpoint/GPU layout.

## History

Kev-small was removed on 2026-10-07. From 2026-12-04 until 2026-12-29 this LB
fronted six SGLang upstreams (2× GLM-5.3 TP2, 2× Qwen4-35B-A3B TP1, 2×
Cyber-Frost-35B TP1). The 2026-12-29 reshape keeps one GLM TP2 pair on GPUs 4-5
and puts NemoChonk Flash-422B TP4 on GPUs 0-3 plus both NemoChonk Nano-95B TP1
variants on GPUs 6 and 7. On 2026-12-29 the Flash TP4 slot was swapped from
`mistralai/NemoChonk-Flash-422B-A24B-Preview` (`nemochonk-flash-422b-preview`,
measured in HW-FLASH-01) to
`Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked`
(`nemochonk-flash-422b-derisked`); the preview checkpoint remains on disk for
rollback and comparison. On 2026-12-30 `nemochonk-nano-95b-uncensored` was
dropped and GPU 7 was reassigned to a second `nemochonk-nano-95b-preview` TP1
replica (`nemochonk-nano-95b-preview-b`), forming a 2× TP1 pool for Nano
Preview. Later on 2026-12-30, both Nano Preview replicas were upgraded to the
SM120-tuned vLLM image (`sha256:92768bf6...`, Humming W4A8 MoE/MXFP8/NVFP4,
fused Triton GDP decode, fused SM120 indexer, NVFP4 draft `lm_head` + alpha128k
draft vocab + dynamic MTP, `max-num-batched-tokens=8192`, `max-num-seqs=64`),
lifting single-GPU Nano decode from 103 to 290 tok/s c1 (1,675 tok/s c16; 3,324
tok/s c32 shared-prefix) and calibrating Nano KV capacity to 5,186,681 tokens
and saturation prefill rate to 18,500 tok/s. The old six-upstream render is
backed up on node06 as `docker-compose.pre-nemochonk-20261229.yaml`.
