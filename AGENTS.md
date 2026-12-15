# AGENTS.md — working on ramjet

Guidance for coding agents (and humans) developing and testing ramjet.
The current **node06** production deployment is a multi-model stack behind
`deploy/qwen38_glm53_kev/docker-compose.yaml` (`GLM-5.3-Flash` 2× TP2 on
GPUs 4–7, `Qwen4-35B-A3B` 2× TP1 on GPUs 0–1, and `Cyber-Frost-35B-NVFP4`
2× TP1 on GPUs 2–3); full experiments require GPUs, so they run there, not
locally. Always inspect live container labels on node06 before assuming a
topology.

## Always keep `helixml/infra` in sync with the latest configured setup

**Every change to node06's live serving configuration, topology, models,
ports, LB routing, or monitoring MUST be mirrored into the sibling
`helixml/infra` repository (`../infra`) before the task is considered done.**
Do not leave `ramjet` and `infra` out of sync.

Whenever you deploy or change a serving stack on node06:

1. **Validate and sync the canonical Compose mirrors** from `ramjet` into
   `infra/node06/inference/` (never hand-edit mirrored Compose files, and
   never copy `.env` or secrets):
   ```bash
   deploy/sync-node06-infra.sh ../infra
   deploy/sync-node06-infra.sh --check ../infra
   ```
2. **Update `infra` operational docs and CI** to match the new live setup:
   - `infra/README.md` (`## Inference`: active topology, GPU assignments,
     ports, served model IDs, aliases, and directory table).
   - `infra/docs/node06-coding-clients.md` (current advertised model IDs,
     context limits, and OpenCode / Qwen Code examples).
   - `infra/.drone.yml` (validation steps for every active/retained
     `node06/inference/*` Compose mirror and the current `RJ_UPSTREAM_APIS`
     count).
   - `infra/node06/embedding-service/Caddyfile` if Caddy routing or listeners
     changed.
3. **Update `infra` monitoring** whenever upstream count or dashboards change:
   - `infra/clusters/bunker/monitoring/kube-prometheus-stack.yaml`: keep one
     `engine-native-*` scrape job per configured `RJ_UPSTREAM` index
     (`0..N-1`; `/metrics/upstream/N` returns `404` beyond the configured
     upstreams), and run `./scripts/test-prometheus-rules.sh`.
   - `infra/clusters/bunker/monitoring/grafana-dashboards.yaml`: if you edit
     `deploy/monitoring/rtx6000pro/`, run
     `python3 deploy/monitoring/rtx6000pro/sync-dashboards.py ../infra`
     (inspect the diff first so you never drop panels added independently in
     `infra`).
4. **Target `origin/main` in `infra`**, not a stale or unrelated feature
   branch checked out in `../infra` — if `../infra` is on another branch or
   dirty, use a clean git worktree from `origin/main`. Commit and push both
   `ramjet` and `infra` (or open paired PRs) together.


## Local (no GPUs needed)

### Fast iteration contract

Do not run the complete release gate after every edit. Use the narrowest test
that proves the code being changed, then widen once before publishing:

```bash
# inner loop (normally 2-5s when warm)
cargo fmt --check
cargo test --locked <module-or-test-name>
cargo check --locked

# pre-push gate (run once after focused tests are green)
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked
cargo build --release --locked
python3 bench/agentbench.py validate
python3 -m unittest discover -s bench -p 'test_*.py'
```

On the 2026-08-12 development checkout, a focused/warm test took about 2-3s,
all 104 Rust tests took about 3s including the crate rebuild, and the thin-LTO
release relink took about 19s. If a routine loop is materially slower, inspect
cache misses, downloads, disk pressure, or accidental all-target/release work
before waiting through repeated slow builds. Use `/usr/bin/time` or the timing
printed by repository scripts; record build/transfer/benchmark wall time in an
experiment entry whenever workflow speed itself changes.

The development host's `/tmp` is a shared 31GiB tmpfs and can be full even when
the main filesystem has hundreds of GiB free. Put Rust worktrees on the
disk-backed home filesystem. If an existing temporary worktree must be used,
reuse the canonical checkout's warm target and move compiler scratch to disk:

```bash
install -d -m 0700 "$HOME/.ctmp"
CARGO_TARGET_DIR=/path/to/canonical/ramjet/target \
TMPDIR="$HOME/.ctmp" cargo test --locked
```

Keep `TMPDIR` short: snapshot tests create Unix sockets below it and production
correctly rejects paths longer than 64 bytes. The scratch parent must also be
mode `0700`; a group/world-writable parent is rejected by authority tests.

Feature worktrees on disk should still reuse the canonical checkout's warm
target unless another Rust lane is active:

```bash
CARGO_TARGET_DIR=/path/to/canonical/ramjet/target \
  cargo test --locked <module-or-test-name>
```

A fresh per-worktree target turned the unchanged r124 Rust pre-push gate into a
169.85s cold rebuild; this is workflow noise, not a useful qualification step.
Check `CARGO_TARGET_DIR` before starting a full gate from any worktree.

Do not launch two Rust gates concurrently against that shared target; fan out
Python and Compose beside one Rust lane instead. Check both `df -h /tmp` and target
size before a cold build. Clean only build artifacts created by this project;
unrelated `/tmp` worktrees and caches belong to other active tasks.

### Worktree hygiene

Clear merged worktrees before creating a new one and after your PR merges:

```bash
bench/prune_merged_worktrees.sh           # dry run: what would go, and why the rest stays
bench/prune_merged_worktrees.sh --apply
```

It removes a worktree only when its branch is merged into `origin/main` (or GitHub has a
merged PR for it — squash merges leave no ancestor link), it has no uncommitted or untracked
changes, and none of its commits are missing from the remote. Detached HEADs and T3 Code
worktrees (`~/.t3/worktrees`) are never touched. Worktrees you keep: delete their `target/`
when idle (~10 GB each). Create worktrees as `~/worktrees/ramjet-<topic>` on the home disk —
not under `~/.cache` or `/tmp`, where they are forgotten.

On 2026-09-25 the shared disk reached 98% and Hydra refused to start any sandbox (it needs
2% free): ~85 abandoned worktrees under `~/.cache/mini-dynamo-worktrees` held 167 GB and
per-worktree targets another ~100 GB.

### Fast image build and transfer

Compile on the development machine in the pinned Bookworm builder, not on the
GPU host. node06 normally has little free host RAM while both vLLM engines are
resident. The persistent BuildKit target/registry caches make unchanged image
builds about 2-3s; a Rust source edit normally pays only the crate's release
relink. The resulting runtime image is about 14MB and transferred over
Tailscale in about 4s in the qualified r23 run.

```bash
# One-time builder creation if it is absent.
docker buildx create --name ramjet-publisher \
  --driver docker-container --use

# Build only, or build and stream into node06's Docker image store.
bench/build_transfer.sh rust-rNN-description-$(git rev-parse --short HEAD)
bench/build_transfer.sh rust-rNN-description-$(git rev-parse --short HEAD) --node06
```

The cold first build still downloads the Rust base and compiles dependencies;
judge the workflow by its warm edit/rebuild time. A dependency change is a
legitimate one-time cold build. Drone fetches dependencies once, then fans
Clippy and Rust tests into isolated target directories while Python and
Compose run beside them. Build #205 completed the full PR gate in 58s versus
69s for the prior serial Rust lane. If a no-dependency change regresses that
loop, inspect the step timings and cache/export path before accepting it.

Drone 2.12 silently drops unsupported `when.paths` fields. Do not use them.
After `cargo fetch`, the normal Rust step runs `bench/drone_publish_plan.sh`
while `.git` is usable. On pushes it validates exact 40-hex revisions, verifies
workspace HEAD equals `DRONE_COMMIT_SHA`, fetches a missing shallow predecessor
by exact object ID, and atomically replaces `.drone-publish-plan` with private
per-image markers. On pull requests it does no planning. Every GHCR step calls
`bench/drone_publish_guard.sh`, which requires only its revision-bound marker
and never Git, before starting Kaniko. A missing marker skips the step
successfully before registry login or image construction; a
missing/invalid/unfetchable revision, unsafe marker, or empty changeset fails
closed. Keep the path matrix and pipeline wrapper tests current whenever image
inputs change.

The expensive locked Cargo graph lives in the public, source-free image named
by `.docker/rust-deps-key`. The dependency guard admits only `Cargo.toml`,
`Cargo.lock`, `rust-toolchain.toml`, `Dockerfile.deps`, or its derived key. Both
application publishers wait for that guard step, so a dependency change seeds
the image before either app build. Source-only releases inherit the existing
content-keyed image and compile offline. `Dockerfile.deps` keeps the locked
registry fetch in a separate Kaniko-cacheable layer before compiling the seed,
so a recipe-only rebuild can reuse downloads. CI/docs/bench/deploy-only pushes still
instantiate three cheap guards on this server but must perform zero Docker or
registry work.

After changing a dependency input, update every content-keyed reference and
validate it before building:

```bash
python3 bench/rust_deps_image.py --update
python3 bench/rust_deps_image.py
```

For the first local build of a new key, seed the base explicitly; after Drone
publishes it on `main`, ordinary builds pull the same public default:

```bash
deps_ref=$(python3 bench/rust_deps_image.py --print-reference)
docker build -f Dockerfile.deps -t "$deps_ref" .
docker build --build-arg RUST_DEPS_IMAGE="$deps_ref" .
```

`Cargo.toml` deliberately includes Rust sources, examples, compatibility
fixtures, manifests, and the public README/CHANGELOG/RELEASE/LICENSE documents.
The release Dockerfiles still copy only manifests plus `src/` and, for the LB,
`compat/`, so benchmark and operational-document edits do not invalidate the
container's thin-LTO build layer. If an unrelated edit unexpectedly triggers an
18–20s relink, inspect both `cargo package --allow-dirty --list` and Docker
`COPY` inputs; do not paper over it with another target directory.

The router is the interesting surface — `src/router.rs` contains the active
Rust tests and frozen legacy fingerprint goldens. Add a Rust test for every
routing change and retain a golden wherever compatibility matters.

For the machine-view dashboard (`src/machineview.rs`,
`src/host_telemetry.rs`, `web/`), keep the loop GPU-free and local:

```bash
cargo test --locked machineview
cargo test --locked host_telemetry
cd web && npm run build           # tsc + vite; catches type and bundle breaks
UI_PROXY_TARGET=http://127.0.0.1:8007 npm run dev   # live LB via SSH tunnel
npm run dev                       # then /ui/?mock=1 for backend-free UI work
```

Machine view is observation-only: it must never influence routing, upstream
health, `/health`, or request handling, and it publishes on the loopback
metrics listener only. Engine scraping reuses `RJ_UPSTREAM`. The LB samples
host/GPU/energy telemetry itself and shows only what it can read: a plain
container sees CPU, memory, pressure, and block I/O; network, RAPL power, and
real filesystem usage need the host root mounted read-only at
`RJ_MACHINEVIEW_HOST_ROOT`; GPUs need the NVIDIA `utility` capability, which
injects `nvidia-smi` without reserving device memory. The UI bundle is built in the Dockerfile's `ui` stage
(`web/**` is an lb-image input in `bench/drone_publish_plan.sh`); a `web/`
edit re-runs npm but must not invalidate the Rust build layer. See
`web/README.md` for the full contract.

For minted API tokens and per-principal usage (`src/api_tokens.rs`,
`src/usage_ledger.rs`, `src/accounting.rs`, the dashboard Tokens/Usage tabs),
the loop is GPU-free:

```bash
cargo test --locked api_tokens
cargo test --locked usage_ledger
cargo test --locked accounting
cargo test --locked proxy::tests::minted_tokens
cd web && npm run build           # then /ui/?mock=1 for both tabs
```

Keep four invariants. Engines never see a minted token: the exchange removes
both `Authorization` and `x-api-key` before inserting the master bearer.
Shadow-soak capture authority is evaluated against the presented credential,
before the exchange, so a minted token can never acquire it. Accounting never
blocks serving: an unopenable `usage.sqlite3` degrades to an in-memory store
and a failed flush keeps its deltas for the next attempt, while a corrupt
`api-tokens.json` fails startup closed rather than silently dropping
credentials. The request path touches only the in-memory delta map; keep
SQLite I/O on the flush task and `spawn_blocking` readers, with lock order
`db` then `state`. Records are content-free and model labels stay capped at 32.
On node06 the live LB belongs to `deploy/qwen38_glm53_kev` (GLM-5.3), which
runs tokens `on` with `/var/lib/ramjet-api`: Ramjet, not Caddy, checks the
bearer, and the GLM engines check nothing, so never run that LB with tokens
`off` behind the pass-through Caddy. `deploy/qwen38_flash_next` does not mount
the state directory yet; adding it changes SHA-256-pinned Compose bytes, so do
it with a rollout that repins its README record and
`bench/qwen38_nvfp4_compose.py`. Contract in `docs/api-tokens.md`.

For compact-index work, keep the fast GPU-free correctness/performance loop
separate from node06:

```bash
cargo test --locked --test digest_exact_parity
cargo test --locked digest_index
cargo run --release --locked --example digest_index_bench
BENCH_MODE=exact-rss target/release/examples/digest_index_bench
BENCH_MODE=digest-rss target/release/examples/digest_index_bench
```

For the issue #15 in-process vLLM identity endpoint, keep each language in its
focused loop:

```bash
cargo test --locked compat::tests
python3 -m unittest bench.test_engine_identity_middleware \
  bench.test_serving_identity_compose \
  bench.test_serving_runtime_image_probe
python3 deploy/dspark_0731/validate-serving-identity-compose.py
```

The validator respects `EXTRA_VLLM_ARGS_{A,B}_IDENTITY` and the three rendered
bind-source overrides, hashes all three artifact types, and must keep base
Compose admission at `http`. The overlay is not permission to roll both
engines or enable LB compatibility admission. First preflight the pinned
image's `--middleware` import contract without GPUs, single-home production on
the peer, then recreate and qualify only one engine. Record the render,
preflight, restart, and first endpoint/request wall times separately.

When the immutable r34 image is already cached, run the full launcher probe
before paying for a model load:

    python3 bench/serving_runtime_image_probe.py
    python3 bench/serving_runtime_image_probe.py --service dspark-0731-b

This network-disabled, GPU-free check uses the real entrypoint and rendered
Compose, but replaces the terminal vllm executable with a read-only evidence
collector. It compares the complete normalized argv, selected non-secret
environment, package versions, launcher hash, and NCCL library hash. It took
0.6–0.9s warm in r112. Do not add the 12.5GB image pull to Drone.

Use that same command with `--output PATH` to generate canonical, image-derived
runtime-manifest bytes. The output parent must already exist and be neither a
symlink nor group/world writable; existing outputs require `--replace` and
must be one-link regular files. Generation retains only the reviewed template
shape and derives argv, selected non-secret environment, packages, artifact
hashes, their four domain digests, and the KV-event object from the real
launcher. The host-to-container launcher inputs are an exact reviewed allowlist;
an unfamiliar non-secret setting also fails instead of silently affecting the
capture. It must reproduce r34 byte-for-byte before use on a candidate. Review
the candidate diff and rerun the semantic validator plus both service probes;
never update a pin from the printed digest alone. This closes manual field/hash
editing inside ramjet, but it does not claim the external engine build
itself emits or signs the manifest.

For the default-off persistent JIT-cache overlay, keep the no-GPU loop to:

```bash
python3 deploy/dspark_0731/validate-persistent-jit-cache-compose.py
PYTHONPATH=bench python3 -m unittest \
  bench.test_jit_cache_image_probe bench.test_persistent_jit_cache_compose
bash -n deploy/dspark_0731/validate-persistent-jit-cache-host.sh
python3 bench/jit_cache_image_probe.py  # only when exact r34 is cached
```

The r34 image has 26 directories and one zero-byte log below `/cache/jit`, but
no non-empty payload. A future image must pass its own exact-image probe before
an empty host bind is admissible. Keep A and B on distinct root-owned mode-0700
disk-backed directories whose path contains the exact launcher fingerprint;
the Compose overlay pins the corresponding immutable image and may not create
host paths. Qualify persistence by rolling one engine while its peer serves,
then compare first and second restart readiness/JIT markers. Never add the
12.5GB pull to Drone or deploy this overlay merely because local validation
passes.

The identity middleware's nested probes must clone the original request scope
so vLLM routes retain the real FastAPI `app.state`. `/tokenize` owns child tasks
for work and disconnect detection. On an outer timeout, signal a synthetic
`http.disconnect`, wait for cooperative child cleanup, and only then use a
bounded emergency cancellation; directly cancelling the route wrapper leaks
both children in the pinned fork. Keep the exact-decorator-shaped regression
green. Successful renderer proof may be process-cached, but live `/health`
remains mandatory on every identity response.

Keep renderer/tokenizer and serving-runtime authority separate. The
compatibility manifest remains schema v1 with SHA-256
`4ae2503554fa7089bc455e2ee89af0677c5cabec523d6b08d91a93d9ec9259aa`;
the default-off serving-runtime manifest must be independently pinned and
must link back to that digest. Runtime-manifest schema v2 additionally carries
the complete normalized serving argv, an allow-listed non-secret environment,
runtime package versions, and exact launcher/NCCL artifact hashes. The
authenticated response is schema v3 and publishes only their four SHA-256
digests after matching live process state. Runtime proof must use the exact
pinned vLLM types, stable direct-child EngineCore incarnation, live typed
KV-event config, shared network namespace, and exact child-owned wildcard
listener for every configured event/replay port, with process state checked
before and after.
Never describe this binding as publisher-thread liveness, event progress,
retained sequence-zero, or replay readiness. Those remain node06 live
event/replay qualification gates, and LB admission remains `http` until they
and the rest of issue #15 are closed.

The digest index is a memory/recovery optimization, not a faster lookup path.
Its pre-shadow gates are: no overclaims in differential tests, matched 80K
lookup at most 250us and 5x raw exact, 524K at most 2ms, 36,612-record import
at most 100ms, and steady index RSS at most 60% of raw exact. Do not deploy a
companion merely because these local gates pass: authenticated UDS session,
incarnation/watermark freshness, gap fencing, and atomic tail catch-up remain
mandatory.

Never interpret vLLM's event sequence as a dense counter. It advances with
scheduler steps while only steps emitting KV events are retained. Snapshot
tail transport therefore needs its own contiguous authenticated delivery
sequence while preserving the last real-event sequence as the authoritative
watermark. A numeric gap in real vLLM event sequences is not data loss.

For snapshot transport work, keep the warm inner loop to the module under
change; these focused tests complete in a few seconds and do not need node06:

```bash
cargo test --locked snapshot_transport
cargo test --locked snapshot_tail_wire
cargo test --locked snapshot_tail
cargo test --locked snapshot_secret_file
cargo test --locked snapshot_socket_path
cargo test --locked snapshot_actor
cargo test --locked snapshot_supervisor
cargo test --locked snapshot_digest_delta
cargo test --locked snapshot_consumer
cargo test --locked --test snapshot_consumer_adversarial
cargo test --locked snapshot_producer
cargo test --locked snapshot_reconnect
cargo test --locked companion_runtime
cargo test --locked companion_index_source
cargo test --locked --test snapshot_stack_e2e
cargo test --locked --test snapshot_digest_lifecycle
```

The one-shot exchange intentionally owns one Unix stream and reads its response
to EOF. Do not bolt tail frames onto that stream: the long-lived companion actor
gets a separate authenticated tail connection, bounded queue, and deadline.
Socket path creation/removal belongs to the companion-owned listener lifecycle,
not the generic transport helper; never unlink a path supplied by an untrusted
or LB-writable directory.

Only `snapshot_bootstrap` may construct a prepared generation. Keep that token
opaque: the actor must not accept a separately asserted reset scope, watermark,
identity, lifecycle, or caller-built index. A same-identity replacement stays
private until authenticated caught-up and preserves the current publication;
an identity/key/generation change or owner-session failure revokes immediately.

Keep the two Unix roles separate. `snapshot_supervisor` is companion/server
admission for accepted streams. `snapshot_consumer` is the LB/client protocol
over an already-connected stream; a future outbound reconnect owner supplies a
fresh non-reused challenge and the single absolute deadline. Dropping that
consumer future must synchronously fence its actor epoch and signal any bounded
blocking snapshot build to cancel.

`snapshot_producer` is the engine-neutral companion/server half accepted by the
supervisor. Its source callback must subscribe live before building a snapshot,
return owned state, observe cancellation, and never retain engine/global locks
across serialization or socket writes. Tail delivery is bounded and applies
backpressure; a dropped LB client must cancel source work immediately. The
producer owns one absolute snapshot-phase timeout covering hello, source build,
authentication, and snapshot write. Once the snapshot is written, dequeuing a
tail event starts a fresh bounded write budget and each successful write starts
a fresh tail-wait budget. A progressing tail may therefore outlive the snapshot
timeout, but an idle source or blocked writer cannot retain a session forever.
Source revocation, disconnect, and supervisor shutdown stay higher priority
than either timer. Do not restore a single absolute supervisor lifetime for
handler-managed sessions: total resources remain bounded by two admitted
clients, entry/byte queue caps, frame limits, and the phase/idle budgets.

`companion_runtime` is library-only and off by default. It must validate and
load all state before binding, bind the public socket last, clear readiness and
inode-check-clean the socket on every exit, and bound supervisor drain on
shutdown. Until the authenticated hello carries an engine selector, fail closed
unless exactly one source is configured; never guess which engine a client
intended. Keep socket publication and exact-source authority separate in
telemetry: operational `ready` is their conjunction, while `listening` and
`source_ready` explain which side is missing. A bound socket alone must never
claim exact readiness, and stopping the listener must clear operational ready.

`companion_index_source` owns one long-lived per-engine digest index independently
of LB sessions. Register a session before cloning its snapshot boundary, do
traversal/encoding off the ingestion lock, retain only bounded qualified wire
payloads for active tails, and fence every session plus the generation when the
transport owner loses authority, the index fails, or attested incarnation
changes. vLLM event watermarks are sparse: accept strictly increasing forward
jumps here and let the process-level replay fence distinguish omitted scheduler
steps from lost event batches. A client disconnect removes only that subscriber;
it must never stop or clear the index. Tail queues are bounded by both entries
and bytes; payloads are shared `Bytes`, and overflow or a source fence must use
the out-of-band revocation signal rather than drain stale FIFO events.

`companion_index_owner` owns one subscribed ZMQ connection per engine. After
startup, disconnect, or incarnation loss it must stay fenced until a fresh live
batch supplies a current watermark; the last pre-disconnect watermark is never
an authoritative recovery boundary. Subscribe first, then stream a complete
replay from zero through that fresh watermark into private source state. Treat
an incremental gap the same way until the source has a transactional bounded
gap stage: do not retain `replay_limit * max_payload_bytes` decoded batches or
publish a partially validated gap. Generation-guard every blocking replay fold,
make repeated connect failures and already-created clean stages idempotent, and
keep observer events closed and content-free. If the current watermark or a
live gap exceeds the replay limit, or a completed full replay is structurally
invalid or cannot apply/commit privately, keep the installed SUB connection in
stable fenced observe-only mode. Preserve one closed phase reason for apply,
boundary, tail, or commit failure so the next attempt is diagnostically final.
Do not reconnect or repeat the same full-history request on each subsequent
event: only an authoritative all-blocks clear or an attested incarnation change
may restore trust without a complete valid replay from zero. A transport failure
remains retryable because it did not prove the replay content invalid.

`ramjet-snapshot-companion` is the standalone one-engine composition. It
must remain a separate binary and `Dockerfile.companion`; build the ordinary LB
with `--bin ramjet` so companion changes do not add a second release relink
to the serving-image loop. Serve mode must preflight the session secret, digest
secret, and authenticated incarnation file before any TCP bind, ZMQ connect, or
UDS publication. Invalid attestation refreshes immediately remove authority;
logs and metrics expose only closed reason labels. The container publishes no
metrics port: loopback inside a bridge container is not host-scrapable. For
production, select `RJ_SNAPSHOT_METRICS_SOCKET_PATH` and its dedicated
non-root `RJ_SNAPSHOT_METRICS_GROUP_GID`; setting that socket together with
`RJ_SNAPSHOT_METRICS_BIND` is an error. The metrics parent must be a distinct
companion-owned, symlink-free, non-writable setgid directory whose group is
different from the snapshot/session parent group. The publisher verifies that
both authority directories are setgid and group-traversable, that the mode-0660
metrics socket inherited the configured group, and removes only its own inode.
Put Caddy/Prometheus in only that metrics group, never in the
snapshot/session authority group. The production-shaped overlay, Caddy snippet,
and host/Compose validators now exist under `deploy/dspark_0731`; they remain
admission artifacts until an explicit rollout. Prepare their fixed host
authority only with `setup_snapshot_production_host.py`; its default mode must
never alter Caddy membership, and `--configure-caddy` may grant only metrics
GIDs 12004/12005, never session GID 12000. The helper must keep its production
paths and IDs fixed, create secrets only with exclusive creation, and reject
collisions, symlinks, non-tmpfs paths, unsafe existing material, or duplicate
authority. Unit-test its policy through the in-memory backend; never exercise
host identity or `/run` mutations in CI. Always render both profiles, run the
helper's read-only `--check`, and run both production validators
before touching node06, first start with snapshot routing off, and repin current
immutable images rather than treating the committed candidates as evergreen.

`ramjet-attestation-provisioner` is a host-side, one-shot control-plane
binary. It accepts no arguments and obtains only protected file paths, numeric
ownership, and a freshness bound from the environment. Its identity source is
schema-v1 output from `bench/node06_engine_metadata.sh`; never derive identity
inside the provisioner by granting it Docker access. Keep that input owner-only
mode `0600` and fresh (30s default), and keep the digest secret out of argv and
logs. Publication must remain a same-directory fsynced temporary file, exact
owner/group/mode `0440`, atomic rename, and directory fsync under the parent
lock. A corrupt existing output, older process start, or changed evidence for
the same process must fail closed without replacement. Do not turn transient
capture metadata such as capture time into incarnation identity.

`idle_drain` decides when one engine may be parked during a quiet window; it
never stops anything. The LB sits in the production request path and must not
hold a Docker socket, which is root-equivalent on the host: the policy publishes
`desired_running` and `safe_to_stop` per upstream and a separately privileged
actor converges the containers. Keep the asymmetry — draining is gated by a
cooldown and the warm floor, resuming is immediate and bypasses every rate
limit, because being short of capacity costs a five-minute cold start while
parking late costs watt-minutes. An unhealthy replica never counts toward the
warm floor, the floor is clamped to at least one, and `drain` mode is rejected
outright below two upstreams. Keep the drain flag separate from health in the
router: `upstream_up` must keep reporting reachability so a parked replica is
never confused with a failing one. Qualify with `RJ_IDLE_DRAIN_MODE=observe`
against real traffic before enforcing; observe advances the state machine and
publishes intent but fences nothing and never reports `safe_to_stop`. The drain
knobs are expressed in seconds (`RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS`,
`_COOLDOWN_SECONDS`, `_GRACE_SECONDS`, `_INTERVAL_SECONDS`) rather than the
`_MS` spelling used elsewhere; there is deliberately no millisecond alias, so a
stale `_MS` variable is inert rather than a thousand-fold misconfiguration.
Restoring the warm floor runs on every tick, not only on traffic: a park that
was safe when made becomes unsafe if the replica that stayed warm later fails,
and during an idle window no request would arrive to notice. Keep
`ramjet_idle_drain_state` labelled identically to `ramjet_upstream_up`; the
Grafana readiness panel joins them on `upstream` to render a parked engine as
grey PAUSED instead of green READY.

```bash
cargo test --locked idle_drain
cargo test --locked engine_park
cargo test --locked utilization_tests
cargo test --locked --test engine_park_simulation
cargo test --locked proxy::tests::a_parked
```

`RJ_IDLE_DRAIN_ACTUATOR=sleep` is the first configuration in which the LB
carries out its own decision, and it is the default. The Docker-socket rule is
unchanged — it is root-equivalent and the LB stays out of it — but vLLM sleep
mode is not a socket: `POST /sleep` and `POST /wake_up` use the same
`RJ_UPSTREAM_TOKEN` as the readiness probe. Actuation is still gated on
`drain`, so `observe` remains consequence-free and the default deployment is
unaffected while `RJ_IDLE_DRAIN_MODE` is `off`.

Keep two invariants when touching this path. A parked or waking replica stays
fenced from routing whatever the policy intends, because the policy unfences
the instant it wants a replica running and the weights may still be in host
memory; the fence expression must therefore stay a single conjunction applied
in both the publish and post-actuation paths. A sleeping engine was measured to
*hang* rather than refuse, so routing into one stalls requests until their own
timeouts instead of failing fast.

And `RJ_IDLE_DRAIN_MAX_PARKED` bounds host memory rather than replicas. The
2026-08-20 direct measurement recorded level-1 sleep freeing 87,890MiB of VRAM
per GPU in 23.2s with an 894ms wake, but taking about 38GiB of host memory and
**not returning it on wake** — available memory stayed at 4.5GiB with the
engine awake and serving, and only stopping the container recovered it. Read
the cap as how many replicas may ever park during a container's lifetime, not
how many are parked at once.

`RJ_IDLE_DRAIN_RELEASE` picks what makes a replica releasable, and the two
options are different products. `fleet-idle` is safe by construction and is the
default, but on 2026-08-19 node06 measured a longest quiet gap of 20 seconds
against a 900-second window while six of eight GPUs sat at 0% drawing about
620W, all traffic co-located on `qwen38-e3` by the prefix router. Fleet idleness
recovers none of that at any setting. `utilization` releases an individually
quiet replica while its peers serve, and keys resume on load pressure rather
than request arrival, which is meaningless when requests never stop.

Do not let `utilization` reuse fleet-idle target selection. That helper picks
the highest-indexed healthy replica, which is sound only because an idle
fleet's replicas are interchangeable; here the highest-indexed replica is the
one holding the entire workload. Utilization picks the longest-quiet replica
and requires zero inflight. Keep
`the_only_serving_replica_is_never_the_one_parked` green.

The anti-flap invariant is that a release is refused when it would push the
remaining replicas to or past `RJ_IDLE_DRAIN_RESUME_LOAD_PER_REPLICA`. Without
it the policy can park and wake on alternating ticks, paying a full weight
transfer each way.

Qualify this policy in CI, not on node06. `tests/engine_park_simulation.rs`
runs the closed loop — scripted arrivals with prefix affinity, a virtual clock,
injected sleep failures and slow wakes, and engines that refuse work while
asleep — deterministically in microseconds. It covers the cases production
cannot be asked to perform: a burst arriving at a parked replica, a sleep call
that fails, the last warm replica dying during a quiet window. A production
soak supplies one traffic pattern, only while you watch, and it changes
underneath the run; the 2026-08-19 soak lost its fleet shape partway through
and its result became unusable.

The simulation calls `engine_park::fenced`, the same function the proxy
applies, so a scenario cannot pass against a drifted copy of the fence rule.
Keep it that way: if a new routing-authority rule appears, put it in
`engine_park` and call it from both places rather than restating it.

What the simulation cannot prove stays a live question: that vLLM's `/sleep`
frees device memory on the pinned fork, how long a wake takes, whether the
offloaded weights fit in host RAM, and what parking costs in lost prefix-cache
residency. Those need one engine and a maintenance window, not a soak.

The engine half costs a restart: `--enable-sleep-mode` and
`VLLM_SERVER_DEV_MODE=1` are both startup-time, and the second registers vLLM's
whole dev route group. Render them with
the single Compose file, and keep those ports on the Compose network. The
qwen38 sleep-mode and topology overlays were removed on 2026-08-23 along with
their generator; see "One Compose file per deployment".

`snapshot_reconnect` is the LB-side owner around the consumer. Normal attempts
are serial; only an explicit bounded replacement may overlap a second session.
Validate the trusted socket parent on every connect, use a fresh OS-random
challenge under the bounded reuse ledger, and carry one absolute attempt
deadline through connect and consumption. Shutdown drops the consumer future
immediately; approximate serving is never owned by this path. Its hot
attestation channel carries a monotonic authority revision in addition to the
optional incarnation. Any unavailable, changed, closed, or skipped authority
revision must revoke actor state before dropping the active session; do not
replace it with a value-only watch that can coalesce an invalid interval.

LB consumption is separately gated by `RJ_SNAPSHOT_ROUTE_MODE=shadow`. Keep
its per-upstream socket, companion UID, session secret, digest secret,
attestation, and group lists at exact upstream cardinality and preflight all
authorities before spawning any reconnect task. Direct `RJ_KV_EVENT_MODE`
authority and snapshot authority must remain mutually exclusive. Snapshot
inventory is shadow-only until the recorded comparison gate is met: never let
this mode select placement, affect upstream health, or make `/health` fail.
The initial attestation is still preflighted before any task starts. Once
running, `RJ_SNAPSHOT_ROUTE_ATTESTATION_REFRESH_MS` reloads it through the
same hardened file/MAC policy. Same identity is a no-op; invalid authority
suppresses reconnects, and a valid atomic rotation reconnects with the fresh
expected identity without restarting the stateless LB.

Keep the true public-stack harness green: it composes safe socket publication,
supervisor, producer, reconnect owner, consumer, actor, and digest index. Use
`cargo run --release --locked --example snapshot_shape_bench` for the captured
36,612-block authenticated wire/rebuild measurement; timings are observational
and must not become flaky CI thresholds.

## node06 — the test/production box

node06 is a Tailscale host running two Qwen3.8-Flash-Next vLLM TP4 instances
behind this LB. Connect with the SSH alias (config already set up):

### Thermal policy: intake air, not silicon (2026-08-14)

The guard gates on **chassis intake-air temperature**, the same signal
Grafana's `bunker-temps` dashboard plots. It stops request-generating work at
**50C** and admits new work only after intake returns to **46C or below**
(raised from 40C on 2026-08-27: node06's `FP_TEMP` idles at 42-43C with every
GPU at 0%, so the 40C gate never admitted work). GPU
and CPU temperatures are still recorded in the journal but no longer gate
anything.

The reason is that a GPU already defends itself: these devices throttle at 85C
and the driver cuts power at 90C, so a silicon gate mostly re-implements the
hardware. Facility cooling has no such backstop, it is shared between hosts,
and it is the failure that takes out more than one run. Measurements bear this
out -- a guarded c64 shared-prefix run drove GPUs to 79C while intake air did
not move from 43C at all. The old GPU gate aborted that same workload at 85C,
which stopped useful work for no facility-level reason.

The metric is `node_ipmi_temperature_celsius{sensor=~"Inlet Temp|FP_TEMP"}`.
node06 exposes `FP_TEMP` (front panel) rather than `Inlet Temp`; both are
chassis intake. The guard reads it from the host's own node exporter on
`127.0.0.1:9100`, never from Prometheus or Grafana: a watchdog that depends on
a remote query fails open exactly when the network is the problem, so
`--air-metrics-url` is validated to be loopback. Losing the reading, or an
exporter that publishes no intake sensor, fails closed like any other telemetry
loss.

Only the dashboard's intake sensors are admitted. The same exporter publishes
`CPU0_TEMP`, `DIMMG*_TEMP`, and `SLOT*_GPU_TEMP` under the identical metric
name, and letting a 65C CPU reading onto a 50C room gate would abort every run
instantly.

Note that node06's `FP_TEMP` reads higher than other hosts' `Inlet Temp` --
43C against their 37C -- and the infra alert rules encode the same offset,
warning at 62C for `FP_TEMP` against 55C for `Inlet Temp`. The previous 55C
guard was already below infra's own warning level for this sensor; the current
50C stop / 46C resume band is deliberately more conservative. The guard stops
a benchmark, it does not page anyone. An active request workload is terminated
rather than process-stopped: pausing a client would not pause already admitted
GPU work and could strand in-flight requests. A subsequent run waits at
preflight until the lower threshold is reached.

Guarded runs remain capped at **25 minutes of continuous inference**
(`--max-runtime-seconds`, default and maximum 1500, exit code 79). The clock
starts with the workload, not the guard, so cool-start waiting does not consume
it. A deployment that performs model load and graph capture inside the guarded
child uses `--runtime-start-signal`; the child writes exactly `1` to the
inherited `RAMJET_GPU_GUARD_RUNTIME_START_FD` immediately before its first
request. Loading remains thermally watched but does not consume the inference
budget. `--runtime-start-timeout-seconds` independently bounds a child that
never reaches inference.

### Access policy (2026-08-19)

node06 is always reachable. SSH, read-only inventory, Compose rendering,
LB-only deploys, engine restarts, model loads, and bounded benchmark cells
need no separate per-run authorization. The earlier cooling/AC moratorium is
withdrawn.

The one standing limit is duration: **do not run a full-node performance
benchmark for longer than 30 minutes.** The guard's 25-minute
continuous-inference cap (`--max-runtime-seconds`, default and maximum 1500,
exit code 79) already sits inside that budget, so a guarded run satisfies it
by construction. A hand-rolled sustained load does not, and must bound itself
explicitly.

Access is not the only control, and lifting it does not lift the others. The
intake-air thermal guard, the common deployment lock, the exact `-f` file
list, single-homing during direct-engine measurement, and fail-closed
telemetry handling are engineering controls: they stop a run that is cooking
the box, racing another deploy, or producing a contaminated number. They still
apply to every run.

`bench/node06_operational_moratorium.py` remains as a compatibility stop but is
retired by default after the operator confirmed the AC repair on 2026-08-25.
Guarded runs no longer need `RAMJET_NODE06_AUTHORIZATION`. Re-arming its global
flag after a future cooling incident still blocks both `node06_gpu_guard.py`
and the P2P harness before telemetry or workload startup.

For DSpark reliability changes, keep the GPU-free loop focused and exercise
the real routing boundary with loopback upstreams:

```bash
cargo test --locked dspark_guard
cargo test --locked dspark_guard_store
cargo test --locked proxy::tests::dspark
cargo test --locked proxy::tests::all_dspark
cargo test --locked proxy::tests::observe_mode_polls
python3 -m unittest bench.test_dspark_guard_host bench.test_dspark_guard_compose
```

`RJ_DSPARK_GUARD_MODE` stays `off` in the canonical deployment until it is
qualified. Re-entry starts with one TP4 pair in `observe`; require the exact
r34 K5 series shape and a clean false-positive interval before dual-pair
observe. Never skip directly to `quarantine`: enforcement additionally requires
qualified `compatibility` admission and the dedicated durable-state overlay.
The mode-0600 file in its mode-0700 `/run` directory must be fsynced before a
fence is published; an LB restart must restore the same EngineCore quarantine,
and only a different canonical EngineCore-set commitment may durably rearm it.
The store precommits a runtime-dirty marker. A failed mutation or unclean LB
exit must leave it set; on restart, every unresolved replica stays fenced until
its current attested EngineCore is durably quarantined. Only a clean, fully
resolved shutdown may clear it. Frontend-only changes do not rearm. Run both the host and Compose validators
before any enforcement render. Missing or malformed telemetry must break
detection consecutiveness, not become an availability quarantine.

```bash
ssh node06            # root@100.71.239.115 via Tailscale
```

Layout on the box:

- `/home/luke/inference/qwen38_flash_next/` — the whole serving stack
  (`ds4-loadbalancer`, `qwen38flashnext-a`, and `qwen38flashnext-b`), plus the
  protected mode-0600 `.env` and experiment evidence.
- `deploy/qwen38_flash_next/docker-compose.yaml` in this repository is the
  canonical one-file Compose source. Edit and validate it here first; compare
  its SHA-256 with node06 before any mutation.
- Ports (loopback): LB API `:8006`, LB metrics `:8007`, engines `:8040`/`:8041`.
- The engine bearer and exact-route canary key live only in the protected
  `.env`. Source them only inside an owner-only operational shell; never print,
  hard-code, or copy them into evidence.

### Build + deploy a new LB image

Prefer the local cached build/transfer path above. It avoids CPU, RAM, disk, and
dependency-download pressure on the live GPU box. The old source-build path is
an emergency fallback only:

```bash
# ship source, build the image tag on node06
tar czf /tmp/md.tgz --exclude=.git --exclude=target . && scp /tmp/md.tgz node06:/tmp/
ssh node06 'rm -rf /tmp/md && mkdir /tmp/md && tar xzf /tmp/md.tgz -C /tmp/md \
  && cd /tmp/md && docker build -t ghcr.io/helixml/ramjet:<tag> .'

# swap the LB (engines untouched; ~4s, LB-only). The qwen38 deployment is a
# single Compose file, so there is no -f list to get wrong.
ssh node06 'cd /home/luke/inference/qwen38_flash_next \
  && flock --nonblock /run/lock/ramjet-node06-deployment.lock \
    env LB_IMAGE=ghcr.io/helixml/ramjet:<tag> \
    docker compose up -d --no-deps ds4-loadbalancer'

# verify
ssh node06 'docker logs ds4-loadbalancer --tail 1; curl -s :8007/metrics | grep ramjet_upstream_up'
```

**Never recreate with a partial `-f` list.** A Compose service is defined by
every file it was created from, and `docker compose up` with fewer files
silently renders a *different* service rather than failing. On 2026-08-18 an
LB recreate passed only the base file while the container had been created
from three; the base alone renders a two-replica topology naming hosts that do
not exist on this box, and Caddy returned 16 502s over 76 seconds. The
automatic rollback inherited the same defect — it restored the correct image
under the same wrong render — so the outage outlived the rollback.

Read the list from the container and use exactly it:

```bash
ssh node06 'docker inspect ds4-loadbalancer \
  --format "{{index .Config.Labels \"com.docker.compose.project.config_files\"}}"'
# e.g. .../docker-compose.yaml,.../topology.8gpu-tp2.yaml,.../machineview.override.yaml
```

Then diff the rendered baseline against the rendered candidate before mutating.
The only difference should be the image line:

```bash
diff <(LB_IMAGE=<current> docker compose config) \
     <(LB_IMAGE=<candidate> docker compose config)
```

Reading the label and then not building the command from it is not a control.
This check is what turns a wrong file list into a failed diff instead of an
outage.

Rollback is the same command with the previously accepted immutable
`LB_IMAGE=repository:tag@sha256:digest`, recorded in the experiment/deployment
journal. Never roll back through a mutable tag alone. The LB is stateless;
swapping it never touches the engines or their KV caches.

Every tool that recreates `ds4-loadbalancer` must hold the same exclusive
`/run/lock/ramjet-node06-deployment.lock` for its complete inspect/mutate/
verify interval. The Phase-B P2P harness also adds a unique ownership label and
service hash; it will not restore over a container it no longer owns. Do not
bypass either fence with a raw concurrent `docker compose up`.

node06's GPUs are shared with work that is not in this repository. Before
starting or restarting any engine, check who owns its devices with
`nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv` and map
each PID to its container through `/proc/<pid>/cgroup`. On 2026-08-20 two
qwen38 engines were found stopped and were restarted as if they had failed;
they had in fact been stopped deliberately to free GPUs 4-7 for an SGLang
comparison, and the restarted engine then looped fourteen times on
`ValueError: Free memory on device cuda:1 ... less than desired GPU memory
utilization`. A stopped engine on this box is not evidence of a fault.

Before attributing a running engine to the canonical Compose file, inspect its
`com.docker.compose.project.config_files` label and compare its rendered service
hash with the canonical render. A stale campaign override can survive in the
container even after the repository copy is corrected; r98's engine-B restart
loop came from an old Triton/FP8-GEMM campaign override, not from the canonical
base. Stop the loop first, preflight the base render, and recreate through the
common lock rather than debugging flags that are not in the active config.

For the snapshot critical path, use `bench/snapshot_recovery_gate.py` instead
of a hand-written sequence. Its default audit runs every production validator,
proves that the current base LB config is exactly reproducible for rollback,
samples both companion metrics sockets for stable source authority, and exits
`3` without mutation while either source is fenced. `--apply` is admitted only
after that audit passes; it holds the common deployment lock across five
LB-only shadow recreates and the mandatory baseline rollback, checks immutable
engine identity after each attempt, and requires nearest-rank recovery p95 at
or below three seconds. The mode-0600 output is reserved before mutation and is
never overwritten. Do not use `--apply` to manufacture authority by restarting
or clearing an engine.

Snapshot reconnect attempts are the long-lived consumer futures, not merely
socket setup calls. An authoritative steady session therefore has exactly one
active attempt and one active connection per engine until disconnect. The
recovery gate must reject zero or multiple owners, but must not wait for the
healthy attempt gauge to become zero; r101 proved that impossible invariant can
turn five valid publications into a 30-second timeout. Keep a focused metric-
shape regression whenever the reconnect lifecycle or gate changes.

Compose automatically reads the deployment's `.env`, which supplies the private
engine-probe token. Snapshot authority is additional environment, not a
replacement env file: the gate injects it directly. For a manual diagnostic,
source/export `.env.snapshot` while leaving Compose's default `.env` loading
intact; never pass `.env.snapshot` as the sole `--env-file`. That mistake makes
authoritative snapshot inventories look like a 0/2 serving failure because
probes fall back to the public default token. Every manual shadow recreate must
install an unconditional baseline rollback trap before the mutation.

Run the 104-source/100K exact-route shadow soak only through
`bench/node06_gpu_guard.py` wrapping `bench/node06_shadow_soak_gate.py`, not
through an SSH-attached `shadow_soak.py`. The thermal guard must observe all
eight GPUs even when a workload intentionally uses only one TP4 pair. Its
conservative defaults admit a workload only when chassis intake is at or below
46C, start a nominal one-second poll with each query bounded to two seconds,
and terminate the complete benchmark descendant tree if intake reaches 50C or
if intake, GPU, or process telemetry is lost. On an abort it gives
request-generating descendants at most five seconds to cancel, escalating
sooner if a subsequent intake sample remains at or above 50C or telemetry
disappears, while the deployment owner retains a separate bounded rollback
grace. Telemetry continues while available; if it is lost, request work is
killed and the rollback owner keeps only that bounded grace. These are
operational intake-air thresholds, not claims about the hardware's damage limit.
Never raise them merely to finish a benchmark. This is a request-generator kill
switch, not proof that passive cooling is healthy or that no thermal slowdown
occurred: the core sensor cannot see chassis airflow, inlet/exhaust temperature,
coolant state, unsupported board/memory sensors, or every throttle source. The
guard reserves a mode-0600 append-only JSONL journal and fsyncs a start record,
periodic checkpoints, and the final result. Records contain the stable GPU name
and hashed UUID identity plus bounded telemetry aggregates, but never argv or
the environment. Stdout/journald receives only run ID, status, reason, and exit
code; hardware identity and telemetry remain in the owner-only file. A
universal launch-gated exec owner arms race-closed parent
death handling before releasing any command and owns escaped sessions, so loss
of the outer sampler cancels direct scripts as well as guard-aware Python gates.
The inner gate verifies the explicitly named immutable
baseline and candidate renders, holds the common deployment
lock across the LB-only candidate recreate and measurement, checks that both
engines and companions keep their identities, and restores the exact admitted
snapshot-shadow/soak-off baseline on success, failure, timeout, or handled
signal. It reads the bearer from the protected deployment `.env` internally;
never put that token in argv or a systemd property. Copy the gate together with
`snapshot_recovery_gate.py`, `shadow_soak.py`, `cachebench.py`, and
`engine_metrics.py`, `node06_gpu_guard.py`, and
`node06_operational_moratorium.py`, then detach it from
Tailscale/SSH. Both journals live below a precreated owner-only directory; do
not put the thermal journal or bearer in argv-visible systemd properties:

```bash
install -d -o root -g root -m 0700 \
  /home/luke/inference/dspark_0731/.experiments
systemd-run --unit=ramjet-shadow-soak-rNN --no-block \
  --property=Type=exec --property=WorkingDirectory=/home/luke/inference/dspark_0731 \
  --property=UMask=0077 --property=Restart=no --property=RuntimeMaxSec=2400 \
  --property=TimeoutStopSec=900 --property=KillMode=mixed \
  /usr/bin/python3 ./node06_gpu_guard.py \
  --label rNN-shadow-soak \
  --output .experiments/rNN-thermal.jsonl \
  --workload-grace-seconds 5 \
  --termination-grace-seconds 780 \
  --preserve-rollback-owner -- \
  /usr/bin/python3 ./node06_shadow_soak_gate.py \
    --candidate-image sha256:<local-image-id> \
    --expected-baseline-image <repository:tag@sha256:digest> \
    --salt rNN-<fresh-nonce> \
    --output .experiments/rNN-shadow-soak.json
```

The runner retries only an authenticated proxy-marked pre-dispatch tokenizer or
attestation admission. Generic/upstream/no-healthy 503s are never retried. Each
logical request has a 20-retry cap and one 330-second absolute deadline, and a
passing result requires retry-reason totals to match the proxy's source-attempt
counters exactly. A host power loss cannot execute an in-memory rollback; after
any connectivity loss, verify boot ID, detached-unit result, LB config/image,
engine identities, and the journal before treating rollback as proved.

No sustained request-generating benchmark may start until a read-only
inventory/temperature/power preflight is recorded with
`bench/capture_node06.sh`. Inspect each device's reported target,
maximum-operating, slowdown, and shutdown thresholds; never infer the hardware
limit from the current 50C chassis-intake policy, and inspect BMC/facility and
driver slowdown evidence independently. Re-enter with one TP4 pair while
production is stopped or isolated, then a bounded dual-pair cell; do not jump
directly to the 52/64-app long-context boundary. Every sustained candidate
request gate, context sweep, capacity cell, or matrix must run under
`node06_gpu_guard.py` with a fresh mode-0600 JSONL journal. Candidate engine

**RED LINE (2026-09-09, two outages):** experiment windows NEVER recreate or
re-`up` the shared `ds4-loadbalancer`, and never single-home `RJ_UPSTREAM`.
Keep the LB on its full canonical upstream set (peer keeps serving) and
isolate the experiment engine instead: render the candidate compose with
`dir-steering/deployment/steering_compose.py --isolate` (cyber repo), hit it
directly on `127.0.0.1:8041`,
and restore by recreating the engine from the canonical file — the LB
recovers it without being touched. See EXPERIMENTS.md 2026-09-09 and cyber `dir-steering/`.
Steering science and node06 steering campaigns live in cyber
`dir-steering/deployment/`; this repo keeps only the generic runtime plugin
`bench/steering_plugin/` (image `qwen38-steering:*`, built from its Dockerfile).
container startup, model load, and JIT occur before `candidate_gate.py` and are
therefore outside this request-process wrapper: isolate one TP4 pair and watch
BMC/facility plus driver telemetry manually until a container-aware rollout
owner exists. Keep the wrapper outside the deployment lock owner so a thermal
signal cancels its request clients within the at-most-five-second workload grace while
allowing the inner owner up to its separate 780-second rollback grace. Telemetry
continues during that grace while available; telemetry loss kills request work
but does not strand the LB by preempting the bounded rollback owner. Keep
that grace below systemd's 900-second `TimeoutStopSec` so systemd does not race
the guard's baseline restoration. `--preserve-rollback-owner` is valid only
for this rollback-capable shadow owner. Never use it for candidate gates,
direct benchmark scripts, or any root process that generates requests; those
roots belong to the five-second workload grace.

### Preflight engine flags before a rolling restart

Do not discover an unsupported vLLM flag combination by restarting a resident
engine. First exercise the pinned image's argument validation on the healthy
peer (or in a disposable container for a new image). For example:

```bash
ssh node06 'docker exec dspark-0731 python -c "from vllm.engine.arg_utils import EngineArgs; EngineArgs(max_num_partial_prefills=2, max_long_partial_prefills=1)._check_feature_supported()"'
```

Translate the proposed CLI values into `EngineArgs` keyword arguments and
require exit zero before touching compose. Also check `vllm serve --help` when
adding a newly introduced flag. This private validation hook is deliberately
pinned-image-specific: it took 16.5s to reject r34 concurrent partial prefill,
versus entering a multi-minute engine restart/load cycle. If the candidate is
a different image, run the same import with `docker run --rm --entrypoint
python <engine-image> -c ...` before assigning GPUs. Record preflight wall time
and the result in `EXPERIMENTS.md`.

For Infernal r11, keep the first decision loop GPU-free and layer-free:

```bash
python3 bench/infernal_registry_candidate.py
python3 deploy/dspark_0731/infernal-r11-candidate/validate-compose.py
python3 bench/serving_runtime_image_probe.py \
  --compose-overlay deploy/dspark_0731/infernal-r11-candidate/docker-compose.overlay.yaml \
  --service dspark-0731-b \
  --manifest deploy/dspark_0731/infernal-r11-candidate/serving-runtime.json \
  --validate-engine-args
```

The registry check runs all r4/r11 manifest/config reads concurrently and took
2.6-7.9s across observed warm runs on 2026-08-14. It pins the image and config
digests, launcher entrypoints, platforms, complete effective image-environment
and `local-inference.*` label deltas, non-env config fields, and unique
compressed layer-blob shape. It downloads no image layers and must run before
the first pull and again
immediately before qualification. The direct image changes the vLLM, B12X,
and LMCache integration trees while keeping their declared base commits and
CUDA/Torch/FlashInfer/InstantTensor/NCCL versions fixed. Its named Kimi-K3 base
tag is unchanged but the recorded base content ID is different, so do not
claim native binary equivalence, describe it as a vLLM-only delta, or infer a
throughput result from metadata. r11 adds five ExLlamaV3 environment fields and
changes 24 existing environment values, mostly versioned cache paths. One
material mismatch is `CUTLASS_DSL_VERSION=4.5.2` in r4 versus `4.6.2` in r11,
while both provenance labels say 4.6.2. Treat this as an effective-environment
and provenance inconsistency requiring the pulled-image package probe, not as a
proven package upgrade.

The third command requires the immutable image to be present, but performs no
network access, model mount, vLLM startup, or GPU allocation. It follows the
effective vendor wrapper plus launcher, replaces only the terminal `vllm`
executable, checks exact argv/reviewed non-secret environment/package/artifact
receipt hashes, and
then parses the captured argv through the image-native CLI and
`AsyncEngineArgs._check_feature_supported()`. Final hardened warm repeats took
0.73-1.05s for the runtime receipt and 8.75-12.82s for argument parsing,
9.53-13.70s combined. Both commands require the local digest (`--pull=never`),
force `runc`, and bind over the actual image vLLM path without changing `PATH`.
The environment keys come only from the explicit committed allowlist; exclude
hardware-derived diagnostics such as `_CUDA_COMPAT_STATUS` so the GPU-less
receipt cannot pin a false node06 value. It uses a CPU
platform only to satisfy parser default construction on a GPU-less container;
it never constructs an engine or model config, so the live smoke remains
mandatory. Keep this image-heavy probe out of Drone; its committed receipt has
GPU-free unit coverage there.

Registry manifests contain 95/96 layer descriptors and 78/79 unique layer blobs
for r4/r11. r11 has 12.79GiB of unique compressed blobs; the two images share
51 blobs/9.85GiB and r11 has 28 candidate-only blobs totaling 2.94GiB. Before the
first post-repair pull, inspect the exact r4 digest in node06's local image
store. Preserve it until r11 is present so Docker can reuse those layers, and
pull r11 outside engine startup and benchmark timing. If r4 is absent, budget
the full cold transfer. Do not pull both images merely to reproduce this
metadata calculation; registry manifests are sufficient.

Pull r11 once outside benchmark timing, then validate the
pinned image's `EngineArgs` before GPU assignment. Under the common deployment
lock, use the committed base+overlay render to recreate only the LB first,
verify all engine/KV endpoint lists contain only A, and then recreate exactly
`--no-deps dspark-0731-b` from the same render. The semantic validator proves
the overlay leaves A unchanged, restores r11's vendor wrapper entrypoint, and
keeps B on GPUs 4-7 and port 8013. It also makes the qualified r4 launcher
contract explicit: model/tokenizer revision, probabilistic draft and standard
rejection sampling, graph 96, InstantTensor buffered loading, and LMCache off.
Never start B before single-homing or use an
unscoped Compose up. Model load/JIT is outside `candidate_gate.py`; isolate the TP4 pair and watch
facility/BMC plus driver slowdown telemetry. Once healthy, capture immutable
engine/agent metadata and run `candidate_gate.py` under a fresh eight-GPU
thermal guard through `smoke`, then resume through `scout`, then `matrix` only
when the previous stage is green. Do not start with an aggregate box or cache
test. A two-round r34/r11 crossover is justified only after the c8 scout is
close enough to promotion; use fresh inputs and per-engine metrics in every
cell.

## Benchmarks (run on node06)

All benches are in `bench/` and mirrored to
`/home/luke/inference/dspark_0731/`. Export the token first:

```bash
ssh node06
export BENCH_TOKEN=$(cat /root/.ramjet-bench-token)
```

The live LB runs `RJ_API_TOKENS_MODE=on`, so ramjet checks every bearer and
accepts only the master token or a minted `rjk_*` token. Caddy's
`BUNKER_API_KEY` (`/etc/caddy/node06.env`) is rejected with `401` on both the
public route and `127.0.0.1:8006`; do not use it. `/root/.ramjet-bench-token`
holds the mode-0600 `node06-bench` minted token, so bench traffic is
attributed to its own row in the dashboard's Usage tab. If the file is
missing, mint a replacement (the secret is shown only once, so it goes
straight into the file):

```bash
ui=$(docker inspect ds4-loadbalancer --format '{{range .Config.Env}}{{println .}}{{end}}' \
  | sed -n 's/^RJ_UI_AUTH_TOKEN=//p')
(umask 077; curl -s -X POST -H "Authorization: Bearer $ui" \
  -H 'content-type: application/json' \
  -d '{"name":"node06-bench","expires_at_ms":null}' \
  http://127.0.0.1:8007/api/tokens \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["secret"])' \
  > /root/.ramjet-bench-token)
```

The LB image has no `printenv`, so read container environment with
`docker inspect`, not `docker exec`. Scripts that need capture authority
(the shadow-soak and recovery gates) read the master token from the
deployment `.env` themselves; a minted token can never acquire it.

## Fast iteration rules

- Keep exactly one Rust lane against the shared `target/`: do not overlap
  Clippy, tests, or release builds. Run Python protocol/benchmark tests and
  Compose validation beside that one Rust lane because they do not consume its
  artifacts. Keep Cargo's shared target and Docker BuildKit cache warm; do not
  clean either between runs.
- Drone runs one pipeline for each PR revision and once after merge on `main`,
  not again for the corresponding feature-branch push. The quality pipeline's
  concurrency limit serializes superseded revisions: #260/#261 proved that two
  simultaneous cold Rust lanes can starve deadline-sensitive transport tests.
  Cancel a superseded running build when safe instead of letting the queue grow.
  Its Rust lane omits a redundant release
  build: the local pre-push gate builds release, and Drone's post-merge main
  pipeline builds and publishes the release container to GHCR. The
  `publish-image` step reads `ghcr_username`/`ghcr_token` only on a main push;
  pull-request containers never receive those secrets. GitHub Actions is not a
  second CI system for this repository. Drone's PR quality budget is currently
  about 58s; inspect and record regressions instead of adding duplicate gates.
  The release Dockerfiles inherit the content-keyed `rust-deps-sha256-*` image
  and compile the repository crate with Cargo offline. This is an explicit
  build input supported by the runner's Docker 20.10 daemon, not inline-cache
  metadata. The dependency guard is shared by the LB and companion; both app
  publishers start only after it reports success. On a nonmatching push, each
  step exits successfully before Docker startup or registry login. Do not rely
  on `when.paths`: build #245 proved this Drone version discards that field and
  consequently ran all three publishers for a deployment/CI-only diff. Treat
  any Docker activity on an equivalent diff as a guard regression. Source-only
  builds should pay the base pull plus one crate relink, never dependency
  compilation. Build #233's 135s/129s publishers remain the dependency-cache
  regression control. #256/#258 proved guarded `plugins/docker` steps lose
  automatic plugin privilege, while this Drone repo is untrusted and cannot
  request explicit privilege. Main publishing therefore uses a digest-pinned,
  unprivileged Kaniko executor after the same shell guard, with a GHCR remote
  layer cache. Keep credentials scoped to publisher steps and never add
  privilege to PR, main, or tag-copy steps.
  Node06 deploys should keep using the warm local `bench/build_transfer.sh`
  path because it reuses the development BuildKit cache.
- Drone credentials can be found in .env (DRONE_SERVER and DRONE_TOKEN) to view the logs
- Release tags use the separate `release-tags` Drone pipeline. It triggers only
  for `refs/tags/v*`, repeats the full Rust/Python/Compose quality gate, and
  promotes only the already-qualified `rust-$shortsha` and
  `companion-rust-$shortsha` manifests to `v<crate-version>` and
  `companion-v<crate-version>`. It never rebuilds or publishes edge aliases.
  `bench/drone_release_plan.sh` requires the tag, ref, checked
  out commit, and Cargo package version to agree before producing private
  revision-bound markers; each publisher rechecks its marker and tag event
  without Git. The registry publisher verifies exact source/version/revision
  OCI labels, copies with `crane`, and requires destination digest equality.
  An already-present destination is accepted only when its digest is identical;
  a different digest is an immutable-tag conflict, and an ambiguous lookup
  failure is never treated as absence.
  Cargo build metadata (`+...`) is rejected because it is not a valid Docker
  tag. Merge, build, deploy, and qualify the SHA-tagged images before creating
  the release tag. Confirm the qualified refs are
  `rust-$shortsha@sha256:<digest>` and
  `companion-rust-$shortsha@sha256:<digest>`, then create the exact
  `v<crate-version>` tag. The pipeline must report the same source and
  destination digest for each manifest. Never create a tag merely to test the
  pipeline; unit/static tests and Drone PR quality are
  the non-publishing acceptance path.
- Crane's published image has `/busybox/sh` but no `/bin/sh`, and Drone 2.12
  silently discarded an attempted step-level entrypoint override. Failed tag
  build #266 and recovery #269 therefore exited both publishers before commands;
  neither performed a registry operation. Release publishers run instead in the
  content-keyed `Dockerfile.release-tools` image: digest-pinned Alpine supplies
  `/bin/sh`, and the Crane binary is copied from its digest-pinned upstream image
  and smoke-tested during the build. `bench/release_tools_image.py` binds all
  consumers and the sole guarded Kaniko publisher to the Dockerfile hash. Never
  point release steps directly at an unknown third-party shell layout. After
  main publishes a new tools content tag, independently verify `/bin/sh`, Crane,
  and CA roots, then pin both normal tag consumers as `tag@sha256:digest`; the
  publisher destination itself remains tag-only. A digest-pin-only follow-up
  must select zero image publishers.
  The one-purpose `release-v0.1.0-recovery` promote pipeline was removed after
  successful build #274. Do not restore a promote trigger or version-specific
  recovery script; future releases use only the normal immutable tag pipeline.
- Build the LB locally and stream it to node06 when the local amd64 Docker
  cache is warm. A typical warm LB transfer is seconds and avoids consuming
  node06's scarce 8-9GiB available host memory:

  ```bash
  docker build -t ghcr.io/helixml/ramjet:<tag> .
  docker save ghcr.io/helixml/ramjet:<tag> | gzip -1 | \
    ssh node06 'gunzip | docker load'
  ```

- Recreate only `ds4-loadbalancer` for router work. The engines retain their
  KV caches and the interruption is about four seconds. Trigger one direct
  allocation containing at least one complete canonical KV block on each
  engine after the roll so a late subscriber receives a live watermark; on
  the current r34 stack that means more than 256 actual prompt tokens. A tiny
  completion-only request may emit no KV event and cannot start replay. Wait
  for both exact inventories to become trusted before an exact test.
- Do not trigger another full-history replay on long-lived A merely to profile
  the receiver. r33 already measured a 177.52s publisher gap while Rust spent
  only 2.12s decoding and 0.16s folding 5,500 batches. Use the exported replay
  phase/progress metrics, mock captured-shape tests, or the snapshot companion;
  a production no-op-fold replay adds publisher pressure without new evidence.
- Run the issue #41 captured-shape gate locally; it is GPU-free and should take
  well under a second once the release example is built:

  ```bash
  cargo run --release --locked --example snapshot_shape_bench
  cargo run --release --locked --example digest_index_prototype
  ```

  Keep compiler RSS out of runtime measurements by timing the built binaries
  directly under `target/release/examples/`. The 2026-08-13 foundation measured
  10.8ms validated snapshot decode and 27MiB standalone peak RSS at 36,612
  records; a large regression should fail before any node06 rollout.
- For an engine candidate, stop at the first failed gate: source/fixture checks,
  five-case correctness smoke, c8 scout, then the full matrix. A cached valid
  candidate should reach the first decision in roughly 15-18 minutes, dominated
  by engine startup.
- Once a candidate passes correctness, run matched direct matrices on A and B
  concurrently so two TP4 pairs finish in the slower engine's time. Production
  must remain single-homed; discard a control interval if live traffic reaches
  its engine-native counters. Pay for a two-round GPU crossover only when the
  scout is close enough to a promotion threshold to justify both warm starts.
- Long scripts must emit bounded progress and support resume. Capture identity,
  restart count, JIT markers, and client/native token reconciliation per cell so
  a failed late gate does not invalidate earlier clean cells.
- Treat the remote benchmark process as the client, not the local `ssh`
  process. A lost local terminal can leave `ssh node06 '... | tee ...'` orphaned
  with live HTTP sockets, which looks like failed proxy cancellation while it
  continues consuming both TP4 pairs. Give every long remote cell a unique
  salt/output path, record its PID/process group, and on interruption resolve
  and terminate only that exact command before interpreting LB/vLLM inflight
  gauges. Never use a broad `pkill` on the shared development box.

### Cache locality — `locality_bench.sh BASE APPS SESSIONS TURNS`

Simulates APPS apps (each a distinct ~18.5k-token system prompt) × SESSIONS
sessions × TURNS turns, sequential. Reports per-request `prompt cached wall`
and the total cache-hit %. **Use a fresh `SALT`** each run so prompts are
unseen (otherwise prior runs left them warm on both engines and you measure
nothing):

```bash
SALT=$(date +%s) ./locality_bench.sh http://127.0.0.1:8006 3 4 2
# cold prefills = rows with cached==0; count them:
#   awk 'NF==6 && $5==0' <output>
```

### Cache scorecard — `cachebench.py BASE MODEL`

Prefer the Python scorecard when changing cache metrics or measuring a working
set. It streams synthetic requests, round-robins apps before reuse, and
requires response usage, LB counters, and summed native engine counters to
reconcile. A zero-spread run is evidence that unrelated production traffic did
not contaminate the cell:

```bash
python3 cachebench.py http://127.0.0.1:8006 deepseek-v4-flash \
  --apps 1,4,8 --sessions 2 --turns 2 --prefix-kib 32 \
  --metrics-url http://127.0.0.1:8007/metrics \
  --engine-metrics http://127.0.0.1:8012/metrics \
  --engine-metrics http://127.0.0.1:8013/metrics \
  --salt "$(date +%s%N)" --require-reconciled
```

Always use a fresh salt. With one app and one session, 2/4/10/20/100 turns
produce controlled request-reuse targets of 50/75/90/95/99%; do not call that
the token hit ratio—the runner reports both separately. Increase app count and
prefix size to grow the working set. Keep these cells sequential because
reuse distance, cache residency, and counter deltas are the experiment.
Keep raw exact residency and projected pressure as separate counterfactuals.
Projected pressure converts bounded active load into current-request-equivalent
tokens only to observe reservations whose KV events have not arrived. It is
not future cache truth and stays observation-only until repeated capacity-
boundary evidence proves otherwise.

### Coding-agent fleet — `agent_swarm_bench.py BASE MODEL`

The routing A/B for agent traffic. It is open-loop and time-bounded: many
developers share a few harness system prompts and repository contexts, grow
private histories to ~110k tokens, compact, pause for tools and humans, and fan
out sub-agents. Structure follows `--seed` and text follows `--salt`, so keep
the seed fixed across a comparison and use a fresh salt for every run. It
reports TTFT/e2e by context bucket, TTFT SLO goodput, cache ratio, and session
stickiness from `x-ramjet-upstream`; it never writes completion text.

```bash
python3 bench/agent_swarm_bench.py http://127.0.0.1:8006 MODEL \
  --developers 64 --duration 900 --warmup 180 --seed swarm-v1 \
  --requests-jsonl /tmp/swarm-requests.jsonl
```

Size it so the working set sits between one replica's KV pool and the fleet's:
that is where placement decides cache residency. Point it at a single engine
for a direct control; stickiness is then trivially 1.0.

### Concurrent same-app load — `concurrent_sameapp.sh BASE N SALT TOK`

The test that separates the routers: N concurrent sessions sharing one system
prompt. Prints the upstream A/B split + aggregate tok/s. A load-blind router
sends all N to one instance; a good one spreads them.

```bash
./concurrent_sameapp.sh http://127.0.0.1:8006 12 $(date +%s) 256
```

### Aggregate throughput regression — `bench_serving.sh N TOK`

Standard N-way mixed sweep. Run after any change to confirm no throughput
regression. The current rc7 box code gate is in the 1,820–1,844 tok/s class at
c24/max256; the box is shared with live traffic, so expect run-to-run noise.

### Agent protocol regression — `agentbench.py` / `agent_matrix.sh`

Run the committed synthetic corpus locally before using GPUs. It catches split
DSML marker leakage, malformed or wrongly typed tool arguments, parallel-call
assembly, and missing reasoning/tool history:

```bash
python3 bench/agentbench.py validate
python3 -m unittest discover -s bench -p 'test_*.py'
```

On node06, generate provenance and run a focused smoke first. The runner never
prints completion content, reasoning, or arguments:

```bash
bench/node06_agent_metadata.sh /tmp/agent-metadata.json
python3 bench/agentbench.py run http://127.0.0.1:8006 deepseek-v4-flash \
  --metadata-json /tmp/agent-metadata.json --profile deterministic \
  --concurrency 1 --repetitions 1
```

Use `agent_matrix.sh BASE MODEL LABEL` for the qualification matrix. Defaults
cover deterministic and official agentic sampling, 0/256KiB shared prefixes,
c1/c8/c16, and cold/warm passes. Narrow `AGENT_PROFILES`,
`AGENT_PREFIX_KIBS`, or `AGENT_CONCURRENCIES` in the development loop; set
`AGENT_RUNS=3` only for a final variance-qualified candidate. Run direct-engine
A/B cells with the two-round crossover below to use both TP4 pairs at once.
For a speculative-decoding comparison, set `AGENT_ENGINE_METRICS` to that
direct engine's `/metrics` endpoint and
`AGENT_REQUIRE_RECONCILED_SPECULATION=1`. Each cell then fails unless native
generation/request counters exactly reconcile with its response usage and
reports draft acceptance plus proposed, accepted, and effective tokens per
target step. Never enable the requirement for an LB cell that can reach more
than the one measured engine.

For issue #14, `reasoning_matrix.sh BASE MODEL LABEL` compares the same
correctness oracle across low/high/max reasoning and 96/192/256 output caps.
It reports completion tokens per successful task, bounded finish outcomes,
latency, throughput, and protocol validity. Use `REASONING_START_CELL` to
resume; never promote a lower-token cell with any correctness loss. The matrix
is evidence for an explicit Helix-side policy, not authorization for the LB to
classify prompts or silently rewrite caller settings.

Optional sovereign workload replay uses `bench/agent_trace.py`, never raw API
requests or logs. Validate the strict numeric/enumerated JSONL locally before
any GPU call. The source must be mode `0600` beneath a mode `0700` parent;
arrival offsets are relative 100ms buckets, and prefix groups must be densely
renumbered. Unknown fields fail closed, including anything that could carry
prompt text, IDs, credentials, tool payloads, URLs, or fingerprints. Follow the
schema/export/retention contract in `bench/agent_cases/README.md`. Never commit
the input or output, publish it as a CI artifact, print its lines, or move it
outside the sovereign boundary. A replay is admissible only when every request
passes both protocol validation and the response-usage prompt-token density
gate; keep target/actual variance visible rather than widening tolerance to
manufacture a pass. The preflight `/tokenize` calibration is synthetic and
bounded; it may adjust filler for the active chat template, but it never
replaces the authoritative post-response usage gate.

### Long-prefill interference — `mixed_bench.py`

For direct-engine scheduler trials, point `METRICS_URL` at the same engine.
The runner then snapshots mean engine queue/prefill time and preemptions, while
a 20ms sampler records peak running/waiting/KV usage:

```bash
METRICS_URL=http://127.0.0.1:8013/metrics \
  MIXED_ORDER=prefill-first SALT=$(date +%s) \
  python3 bench/mixed_bench.py http://127.0.0.1:8013 \
    deepseek-v4-flash 52000 8 256 3
```

Single-home production on the other engine before interpreting metric deltas;
otherwise unrelated traffic contaminates engine-global counters. Run both
prefill-first and decode-first orders with fresh salts. Queue/prefill means
come from engine histogram deltas; request TTFT p95 remains the latency gate.

### Direct engine matrix — `engine_matrix.sh BASE MODEL LABEL`

For a rolling engine/image A/B, keep production single-homed on the other
engine and run the matched code+prose c1/c8/c16 matrix directly. The output is
six JSONL records with usage-token throughput, TTFT, and DSpark acceptance.
Point `METRICS_URL` at the same engine so production-wide counters do not
contaminate the speculative deltas:

```bash
METRICS_URL=http://127.0.0.1:8013/metrics \
  ./engine_matrix.sh http://127.0.0.1:8013 deepseek-v4-flash candidate \
  | tee /tmp/candidate-matrix.jsonl
```

Do not interpret draft acceptance alone when comparing capacity policies: a
pruned policy can raise the percentage by reducing its denominator. Compare
effective tokens/step and end-to-end throughput as well.

### Fail-fast engine qualification — `candidate_gate.py`

Every new engine image must pass the five-request deterministic agent gate
before a performance scout or full matrix. Capture candidate and direct-engine
metadata once, then keep the same files for resume:

```bash
experiment_root=/home/luke/inference/dspark_0731/.experiments/r11-b
install -d -o root -g root -m 0700 "$experiment_root" \
  "$experiment_root/admission"
install -o root -g root -m 0600 \
  deploy/dspark_0731/infernal-r11-candidate/manifest.json \
  "$experiment_root/admission/manifest.json"
install -o root -g root -m 0600 \
  deploy/dspark_0731/infernal-r11-candidate/serving-runtime.json \
  "$experiment_root/admission/serving-runtime.json"
bench/node06_engine_metadata.sh "$experiment_root/engine.json" dspark-0731-b
BENCH_GPU_COUNT=4 bench/node06_agent_metadata.sh \
  "$experiment_root/agent.json" dspark-0731-b

python3 bench/node06_gpu_guard.py \
  --label candidate-smoke \
  --output "$experiment_root/candidate-smoke-thermal.jsonl" \
  -- python3 bench/candidate_gate.py \
    --profile infernal-r11-b \
    --base http://127.0.0.1:8013 --model deepseek-v4-flash \
    --container dspark-0731-b \
    --candidate-manifest "$experiment_root/admission/manifest.json" \
    --runtime-manifest "$experiment_root/admission/serving-runtime.json" \
    --expected-gpu-count 4 \
    --engine-metrics http://127.0.0.1:8013/metrics \
    --engine-metadata "$experiment_root/engine.json" \
    --agent-metadata "$experiment_root/agent.json" \
    --output "$experiment_root/gate.jsonl" --through smoke
```

Only a green smoke may continue to `--through scout --resume` (one code and
one prose c8 cell), then `--through matrix --resume`. Resume requires the same
immutable candidate, process lifetime, metadata, and hashed plan/scripts.
Every resumed invocation needs a fresh thermal-journal path; the candidate
plan binds the same stable eight-GPU ceiling while each candidate record links
its fresh guard run ID; resume therefore never reuses a thermal journal or
invalidates otherwise identical plan policy. The gate refuses to run outside
the guard. It holds the common deployment lock for the complete
inspect/request/verify interval, jointly binds the live image descriptor,
config, exact live `vllm serve` child lifetime/argv/environment, launcher/NCCL
artifact hashes, package set, and model revisions to the exact committed r11
admission bytes. It requires exactly four GPUs on B, checks the sole Docker
device request, proves every live LB HTTP/KV endpoint remains A-only,
and probes both A and B health at every stage boundary. Copy the two committed
manifests into the owner-only `.experiments/r11-b/admission` directory and verify
their SHA-256 values before the first invocation; never assert an invented
upstream receipt. Agent and matrix stages require exact native
request/generation-token reconciliation, so disabled, reset, missing, or
production-contaminated DSpark counters fail the stage even when HTTP requests
succeeded. The wrapper covers request generation only; use the separate
one-TP4 isolation and manual BMC/driver watch above for engine startup and model
load.
Every boundary rechecks image/start/restart identity and scans only that
stage's container-log interval for late JIT, CUDA, NCCL, OOM, Xid, traceback,
or fatal-runtime markers. A correctness/runtime failure stops before the next
GPU stage. The mode-0600 journal contains only identity/plan hashes, bounded
result classes, artifact hashes/sizes, and timing; privacy-safe child JSONL
lives in a mode-0700 artifact directory. Container logs, commands, environment
variables, prompts, responses, and credentials are not written.

`engine_matrix.sh` retains its six-cell default. Narrow a scout with
`ENGINE_WORKLOADS`, `ENGINE_CONCURRENCIES`, and `ENGINE_RUNS`; each cell and
the full matrix emit wall-clock timing records.

Before an engine image A/B, capture each engine separately with
`bench/node06_engine_metadata.sh OUTPUT CONTAINER [RECEIPT]`. A supplied receipt
must verify before its benchmark cells are admissible. Never combine two
engines into one provenance string: their image, lifetime, runtime packages,
effective argv, JIT interval, and metrics must remain independently
attributable. Run matched direct cells on A and B concurrently only after both
are warm; keep cache/LB capacity cells serial because cross-traffic
contaminates their residency result.

When single-homing the LB, reduce `RJ_KV_EVENT_LIVE_ENDPOINTS` and
`RJ_KV_EVENT_REPLAY_ENDPOINTS` to the same cardinality as `RJ_UPSTREAM` in
the same recreate. Render candidate engine argv with `DRY_RUN=1` before a GPU
roll, persist a runtime-versioned JIT cache, and discard every performance
interval containing an inference-time JIT marker. Correctness gates precede
parameter sweeps: a deterministic agent-protocol failure ends that image's
experiment before paying another engine warm-start cost.

### A/B protocol

To compare two LB images cleanly: deploy image X, run a bench with a fresh
salt, capture; deploy image Y, run the SAME bench with ANOTHER fresh salt,
capture; compare. Never reuse a salt across the two — warm state leaks.
Read the router's own decisions with
`curl -s :8007/metrics | grep ramjet_route_decisions_total`.

### Record throughput, latency, and cache hits for every cell

The README's "Measured on real hardware" and "Models with a validated stack"
tables are built from EXPERIMENTS.md, with one column each for throughput,
latency, and cache hits. When they were filled on 2026-10-07, many cells had
to stay empty or be recovered from a PR description: the run had measured the
value, but its entry kept only the headline metric. The Qwen3.8-Flash-Next
proxy-overhead TTFT survives only as "slightly better", because its result
files were never saved and only the thermal journals remain on node06.

For every qualification or A/B cell (model bring-up, engine candidate,
routing change), write all of these into the EXPERIMENTS.md entry for both
baseline and candidate, even when they are not the point of the experiment:

- **Throughput:** aggregate output tok/s, or turns/min for agent fleets, with
  concurrency and max output tokens.
- **Latency:** TTFT p50 and p90, or p95 if that is what the tool reports.
  For a new model or engine, also single-stream decode tok/s at c1 and the
  best qualified full-box throughput with its shape.
- **Cache hits:** the cached prompt-token share, and whether it comes from
  response usage or engine-native counters.
- **Shape:** model, engine and version, topology, GPU type and count.

Put them in a before → after table and keep the regressions in it. A routing
win that costs TTFT p95 or long-request throughput is still a result, and the
README shows it in red. If a metric genuinely was not recorded, say so in the
entry rather than leaving it out. Keep the raw per-cell result files (the
bench's JSON/JSONL output) beside the thermal journal under `.experiments/`,
never only on stdout or in an SSH scrollback.


### Using both TP4 pairs without invalidating the result

Parallelize direct-engine work when the two jobs are independent. For a
baseline/candidate engine comparison, use a two-round crossover with fresh
inputs in every cell:

| round | engine A (`:8012`) | engine B (`:8013`) |
|---|---|---|
| 1 | baseline | candidate |
| 2 | candidate | baseline |

Launch the two cells in a round together and point each collector at that
engine's metrics endpoint. This removes much of the time drift and engine bias
while using all eight GPUs. It is appropriate for code/prose/agent matrices,
context sweeps, tokenizer/protocol checks, and one-variable engine settings.

Keep these tests serial because concurrent runs change the state being
measured or contend on the same replicas:

- cache locality, eviction, and cold/warm comparisons;
- LB policies that choose between both engines;
- aggregate box-capacity gates;
- exact-placement tests whose answer depends on both inventories.

Use offline route replay, unit tests, mock upstreams, and direct-engine probes
to eliminate candidates before a serial GPU A/B. Do not run two nominally
parallel jobs merely to make the clock shorter if their GPU load, KV warming,
or event streams contaminate one another.


### Decision journal + offline replay (rc5+)

Answer "would a different alpha/cap have routed better?" without touching
production: enable the journal, capture real traffic, replay counterfactuals.

```bash
# enable (LB env; stdout JSONL, privacy-bounded: no prompts/fingerprints/hosts)
ssh node06 'cd /home/luke/inference/dspark_0731 &&   RJ_ROUTE_JOURNAL=true LB_IMAGE=<current tag> docker compose up -d ds4-loadbalancer'

# capture + replay a policy sweep locally
ssh node06 'docker logs ds4-loadbalancer 2>&1' > /tmp/trace.log
python3 bench/route_replay.py /tmp/trace.log --alphas 1,2,4,8 --caps 8,16,32,64
```

Replay holds each observed cache/load snapshot fixed (the journal keeps no
prefix identity), so it compares single-decision policies — it cannot
simulate cache drift caused by earlier counterfactual choices. Findings and
caveats: EXPERIMENTS.md "rc5 privacy-bounded decision journal and replay".

## Full experiment checklist

The repeatable end-to-end loop (each past run is written up in
EXPERIMENTS.md — add yours there too):

1. **Local**: run the Rust gate plus `python3 bench/agentbench.py validate`
   and `python3 -m unittest discover -s bench -p 'test_*.py'`; add/extend a
   router test for any routing change.
2. **Build + deploy candidate** on node06 (section above) with a fresh
   `<tag>`; confirm `ramjet_upstream_up` shows both engines and the boot
   log line has the config you meant to ship.
3. **Correctness before capacity**: for an engine candidate, run
   `candidate_gate.py --through smoke` inside `node06_gpu_guard.py`; continue
   through its c8 scout and full direct matrix only while every prior stage is
   green, below the thermal ceiling, and free of runtime/JIT markers.
4. **Bench matrix** (fresh SALT per run, per the A/B protocol):
   locality (`locality_bench.sh`), concurrent same-app
   (`concurrent_sameapp.sh`), aggregate regression (`bench_serving.sh 16 512`),
   and the focused agent protocol smoke. Run the full agent matrix only for
   engine/parser/router candidates that can affect the protocol or headline
   performance.
5. **Route telemetry**: `curl -s :8007/metrics | grep -E
   "route_decisions|route_overlap|upstream_inflight|upstream_load_units"` —
   confirm the decision mix moved the way the change predicts.
6. **Helix end-to-end**: one real session via `POST $HELIX_URL/api/v1/
   sessions/chat` against the org test app (ids + creds: infra repo,
   `node06/inference/dspark_0731/README.md`). This catches harness-shim
   regressions that synthetic benches miss.
7. **Record**: append the run to EXPERIMENTS.md (config, numbers, verdict)
   with the throughput, latency, and cache-hit values listed in "Record
   throughput, latency, and cache hits for every cell". Update RESULTS.md and
   the README result tables if it changes a headline, and either promote the
   tag in the canonical ramjet Compose (`LB_IMAGE` default) or note why not.
8. **Mirror a promoted config into `helixml/infra`**: validate the canonical
   Compose files, run `deploy/sync-node06-infra.sh ../infra` (and `--check`),
   update `infra`'s `README.md`, `docs/node06-coding-clients.md`, `.drone.yml`,
   and `kube-prometheus-stack.yaml` scrapes as needed (see "Always keep
   `helixml/infra` in sync with the latest configured setup" above), and commit
   and push both repos. Never hand-edit the mirrored Compose copies in `infra`.
9. **Watch after promote**: Grafana `minidynamo-rtx6000pro` for 10-15 min
   (5xx, TTFT p95, upstream split) — rollback is one `LB_IMAGE` flip.

## Watchlist — what other people ship

`watchlist/sources.toml` tracks the checkpoints, engines, kernels and recipes
whose next release could change how we serve. Each entry records what it has
already given us and, more importantly, `watch_for`: what a new artefact would
have to be to matter.

```bash
python3 bench/watchlist_scan.py          # only what moved since the last scan
python3 bench/watchlist_scan.py --all    # current state of every source
```

The scan prints `watch_for` beside each change so a result is triageable
without opening anything. It authenticates to GitHub with `GITHUB_TOKEN` if set
and otherwise with `gh auth token`, so the 60-requests/hour anonymous cap is
not normally reached; never pass a token in argv. Add an `ignore` regex to any
source that publishes nightlies, or the signal drowns.

Adding a source is cheap; adding one without a concrete `watch_for` is worse
than not adding it, and the test enforces that. Findings go in EXPERIMENTS.md
like any other result — the watchlist answers "what is new", the journal
answers "did it work".

## One Compose file per deployment — no overlays

`deploy/qwen38_27b/docker-compose.yaml` is the entire deployment. Deploying it
is `docker compose up -d`, with no `-f` list. It carries the best known
configuration and there is deliberately no second file holding a worse one.

**Do not add overlay files.** Not `topology.*.yaml`, not `*.override.yaml`, not
a `docker-compose.<variant>.yaml`. Two production incidents on 2026-08-23 came
from the overlay stack this replaced, and both are structural to overlays
rather than mistakes to be more careful about:

* **A stale on-box default silently downgraded production.** The v0.4.0
  promotion updated the repository's `LB_IMAGE` default and deployed by
  explicit digest, but nobody synced the file to node06. Every later recreate
  that did not pass `LB_IMAGE` re-rendered the box's older default and ran
  v0.3.0. It went unnoticed until the missing `stream_tps` metric family was
  spotted. A `-f` list makes "which file am I actually rendering" a question
  with a wrong answer available.
* **A restated command list silently dropped a flag.** Compose cannot append to
  a `command:`, so the torch.compile overlay restated the engine command in
  full. A flag added to the topology file alone never reached the engine,
  because that overlay was always applied and always won.

To try an alternative configuration, change the single file on a branch, or use
an environment variable — every tunable has a `${VAR:-default}` form. To keep a
result, change the default in the file and record the measurement in
EXPERIMENTS.md. A configuration that lost is recorded in the journal, not
retained as a file someone can accidentally render.

If you are about to write a second Compose file, the answer is a branch, an
env var, or a journal entry.

`deploy/dspark_0731/` still carries an overlay stack. It is not the live
deployment and has not been consolidated; do not treat it as the pattern to
copy.

## Guardrails

- The LB sits in the **production inference path** (Helix agent fleet). Bench
  traffic shares the box with real users — keep concurrency modest and
  prefer short `max_tokens`. Never stop the engines to test the LB.
- Secrets (Caddy bearer, Helix API key) are fetched on-box, never committed.
- node06's host RAM is dominated by ZFS ARC, not by the engines. `/prod` is a
  ZFS pool holding the weights and engine cache, and an uncapped
  `zfs_arc_max` defaults to half of RAM. ARC is kernel memory that Linux
  reports as used and excludes from `MemAvailable`, so it is invisible to both
  `free -h` triage and `docker stats`. It is capped at 16GiB in
  `/etc/modprobe.d/zfs-ramjet.conf`; if available memory looks wrong again,
  read `/proc/spl/kstat/zfs/arcstats` before suspecting a leak.
- Metric names use the `ramjet_` prefix. They carried `ds4proxy_` until
  2026-08-18, two renames after the name stopped being accurate; the prefix was
  held back for dashboard continuity and then moved deliberately. Prometheus
  has no history under the new names before that date, so a panel querying a
  window that spans the switch shows a gap rather than a join. Renaming again
  means updating `src/metrics.rs`, `deploy/monitoring/rtx6000pro/`, and every
  bench script that greps a metric, then re-running the dashboard sync into
  infra. `bench/test_monitoring_dashboards.py` fails if the dashboard queries a
  metric the code does not export, so it catches a half-finished rename.
- The serving dashboard is canonical in `deploy/monitoring/rtx6000pro/`
  (`Ramjet rtx6000pro`, uid `minidynamo-rtx6000pro`); infra's
  `clusters/bunker/monitoring/grafana-dashboards.yaml` is a mirror. Edit the
  JSON here, then `python3 deploy/monitoring/rtx6000pro/sync-dashboards.py
  ../infra` and commit both repositories. Never hand-edit the infra copy, and
  never paste a Grafana UI export straight into the ConfigMap: the exports
  carry an `"id"` and have already silently dropped the idle-drain panels
  once. `bench/test_monitoring_dashboards.py` is the regression gate.
- Verify end-to-end through Helix after a deploy, not just the LB:
  a chat via `POST $HELIX_URL/api/v1/sessions/chat` with the org's app id
  (connection details in the infra repo's `node06/inference/dspark_0731/
  README.md`, not here).
