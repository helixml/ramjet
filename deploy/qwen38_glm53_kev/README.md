# GLM-5.3 + Qwen4 on node06 (the `qwen38_glm53_kev` project)

**Current shape (2026-12-04).** This Compose project owns only Ramjet, in
front of two stock GLM-5.3-Flash TP2 replicas on GPUs 4-7 (`glm53sm120-b`/`-c`),
two Qwen4-35B-A3B TP1 replicas on GPUs 0-1 (`qwen4-sg-e0`/`e1`, managed by
`deploy/qwen4_35b_a3b/docker-compose.yaml`), and two Cyber-Frost-35B TP1
replicas on GPUs 2-3 (`cyber-frost-35b-a`/`b`, managed by
`deploy/cyber_frost_35b/docker-compose.yaml`; model name `cyber-frost-35b`).
`zero-cool-mini-a`/`b` and `qwen4-sg-e2`/`e3` are stopped (not removed) so
either prior GPU 2-3 topology is a quick rollback away; `glm53sm120-d`/`-e`
are likewise stopped for a 4× TP2 GLM-5.3 rollback. `RJ_MODEL_ALIASES` keeps
`glm-5.3-flash-uncensored` as an alias of the stock GLM pool.
The `qwen3.8-flash-next` alias was removed on 2026-11-10; requests for that
model get `404`.

Long-conversation placement is on (`RJ_ROUTE_LONG_SESSION_TOKENS=48000`,
capacities `500000` per GLM replica, `772480` per Qwen4 TP1 replica, and
`779328` per Cyber-Frost-35B TP1 replica).
A conversation of at least 48k tokens is moved off a replica whose modelled
long residents would overflow its KV pool, and the prefix-index blocks of a
conversation the model evicts stop attracting traffic. Watch
`ramjet_route_long_session_total{outcome}` and
`ramjet_route_long_session_resident_tokens`; roll back with
`RJ_ROUTE_LONG_SESSION_TOKENS=0`.

Inference routing upgrades are enabled (2026-12-14, qualified in
`EXPERIMENTS.md`):
- `RJ_ROUTE_POLICY=sticky_until_saturated` with calibrated per-replica peak
  prefill throughput (`12000,12000,16000,16000,16000,16000` tok/s),
  `max_ttft_penalty_ms=1000`, and `affinity_threshold=0.35`. Rollback:
  `RJ_ROUTE_POLICY=linear`.
- `RJ_CACHE_ISOLATION=principal` + `RJ_CACHE_ISOLATION_INJECT_SALT=true`
  isolating minted `rjk_*` principals in prefix routing and forwarding an
  opaque `cache_salt`. Rollback: `RJ_CACHE_ISOLATION=off`.
- `RJ_ROUTE_ADAPTIVE_COST_MODE=enforce` (GMSR/DLB marginal latency + probe RTT
  + time-decayed EWMA error cost) and `RJ_UPSTREAM_WARMUP_RAMP_SECONDS=60`
  (decaying post-recovery virtual load bias). Rollback:
  `RJ_ROUTE_ADAPTIVE_COST_MODE=off` / `RJ_UPSTREAM_WARMUP_RAMP_SECONDS=0`.
- Two-tier fill horizon (`RJ_ROUTE_AFFINITY_HORIZON_MODE=enforce`,
  `RJ_ROUTE_AFFINITY_HORIZON_SOURCE=fill`, L1 capacities matching each engine's
  GPU pool and `4000000`-token L3 NVMe HiCache horizon on `glm53sm120-b`/`-c`
  at `0.5×` credit). Rollback: `RJ_ROUTE_AFFINITY_HORIZON_MODE=off`.

Kev-small was removed on 2026-10-07; the history below describes the original four-upstream
rollout.

## API authentication lives in Ramjet

`RJ_API_TOKENS_MODE=on`: Ramjet answers `401` itself unless a request carries
the master token (the same bearer clients always sent; it is also
`RJ_UPSTREAM_TOKEN`) or a minted `rjk_*` token, which it exchanges for the
master bearer before dispatch. Caddy no longer checks the bearer; it only
proxies `/v1/*`. The GLM engines do not check keys, so Ramjet must never run
with tokens `off` while Caddy passes requests through. Token hashes and the
per-token usage store live in root-owned mode-0700 `/var/lib/ramjet-api`.
Manage tokens from the dashboard (`http://100.71.239.115:8007/ui/#tokens`) or
`POST /api/tokens` with the UI token; contract in `docs/api-tokens.md`.

Recreate the LB in place (hold the deployment lock; the container belongs to
the project created by the 2026-10-03 alias rollout, and the protected values
come from the Qwen directory's `.env`):

```bash
cd /home/luke/inference/qwen38_glm53_kev
flock --nonblock /run/lock/ramjet-node06-deployment.lock \
  docker compose -p qwen_alias_release_20261003t081601z \
    --env-file /home/luke/inference/qwen38_flash_next/.env \
    -f docker-compose.yaml up -d --no-deps ds4-loadbalancer
```

Without `-p` Compose derives project `qwen38_glm53_kev` and fails on the
existing container name instead of recreating it. Rollback evidence and the
2026-10-20 rollout are in `EXPERIMENTS.md`.

## Original rollout (2026-09)

This deployment kept one Ramjet instance in front of four upstreams:

- Qwen3.8-Flash-Next TP4 on GPUs 0-3 (`openai`).
- Two GLM-5.3-Flash TP2 replicas on GPUs 4-7 (`openai`).
- Kev-0.8B co-located on GPU 3 (`systemone`).

`RJ_UPSTREAM_MODELS` and `RJ_UPSTREAM_APIS` are intersected before dispatch.
OpenAI requests cannot reach Kev, and `/v1/systemone` requests cannot reach
Qwen or GLM. Public `GET /v1/models` stays OpenAI-compatible and lists only
Qwen and GLM; Kev's private readiness probe validates its native
`{"models": [...]}` response.

Kev is built from source commit
`5e94a28818cfd3d0ec9b8bca046dc8db0d79a704`, serves adapter revision
`54f4f8777356cd5bbbb6c6919c657f26e6f2f6d8`, and uses the base revision
recorded by that checkpoint. The derivative image changes only the bind host:
upstream's loopback default remains intact, while `KEV_HOST=0.0.0.0` binds
inside `ramjet_kev_systemone`, a fixed internal-only Docker network. No Kev
port is published. The runtime is non-root, read-only, and offline after the
pinned Hugging Face cache has been populated.

The long-prompt lane is off by default (`RJ_ROUTE_LONG_PROMPT_BYTES=0`).
Setting a positive threshold, for example 600,000 bytes (roughly 150k tokens),
routes larger request bodies only to `glm53sm120-c` while it is serving, and
`ramjet_route_long_prompt_total` counts `lane` versus `fallback` decisions.
It was on from 2026-09-25 to 2026-09-26 and was turned off after a replay:
two concurrent ~290k-token conversations do not fit `glm53sm120-c`'s
500k-token KV pool together, so both re-read about half their prompt on every
turn (23-30s instead of about 4s) and every other session on `c` lost its
cache. With the per-path snapshot cap on the GLM replicas, one long prompt no
longer evicts other sessions, so ordinary routing, which spreads concurrent
long conversations across both replicas, is better. The lane needs an LB
image that includes it; older images ignore both variables.

## Validate and build

```bash
python3 deploy/qwen38_glm53_kev/validate-compose.py
bash -n deploy/qwen38_glm53_kev/node06-rollout.sh
KEV_SOURCE_DIR=/path/to/kev deploy/qwen38_glm53_kev/build-kev-image.sh
```

The Kev builder requires a clean checkout at the exact source revision. Push
both candidate images, resolve their registry digests, and use only
`tag@sha256:digest` references for rollout.

## Rollout and rollback

Copy this directory to node06 and run `node06-rollout.sh` through the node's
thermal guard with `LB_IMAGE` and `KEV_IMAGE` set. The script holds the common
deployment lock, starts and directly warms Kev, proves a Ramjet canary on
alternate loopback ports, verifies both API families and cross-family 404s,
then replaces only the stateless LB. Qwen and GLM are never recreated.

The successful script prints the stopped, byte-identical rollback container.
To roll back, remove the new `ds4-loadbalancer`, rename that container back to
`ds4-loadbalancer`, start it, and bring down the
`qwen38_glm53_kev_runtime` Compose project. Keep the model cache; it contains
only public pinned model artifacts and makes a later retry fast.
