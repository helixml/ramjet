use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::Context;
use axum::{
    body::{Body, Bytes, to_bytes},
    extract::{Path, State},
    http::{HeaderMap, HeaderName, Method, Request, Response, StatusCode, Uri},
};
use futures_util::StreamExt;
use parking_lot::{Mutex, RwLock};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::{
    sync::mpsc,
    time::{Instant, Interval, MissedTickBehavior},
};
use tokio_stream::wrappers::ReceiverStream;
use url::Url;

use crate::{
    accounting::{Accounting, Admission, Outcome, RequestAccount},
    capture::{CaptureCollector, TrafficCapture},
    config::{
        ApiProfile, CacheIsolationMode, Config, DsparkGuardMode, RankProbeScope,
        UpstreamAdmissionMode, UpstreamApiProfile, WarmupAdmissionMode,
    },
    decision_state::{DecisionStateAffinity, StateRequest},
    dspark_guard::{
        AttestedEngineCoreIncarnation, DsparkCounters, DsparkGuard, IncarnationOutcome,
        MAX_PROMETHEUS_BYTES, Observation, ParseFailure, WindowOutcome, parse_prometheus,
    },
    dspark_guard_store::{DsparkGuardStore, DsparkGuardStorePolicy},
    engine_park::{ParkAction, ParkState, plan_with_slots as plan_parking},
    exact_route_inventory::ExactRouteInventory,
    exact_shadow::ExactRouteSnapshot,
    idle_drain::{
        IdleDrainDecision, IdleDrainPolicy, UpstreamDrainState, UpstreamIntent, UpstreamObservation,
    },
    journal::{RouteAnnotations, RouteJournal},
    kv_consumer::SharedFencedInventory,
    latency_model::{AdaptiveCostMode, LatencyModel},
    long_prompt_lane::{self, LongPromptLaneOutcome},
    long_session::{LongSessionGuard, LongSessionObservation, LongSessions},
    metrics::Metrics,
    model_aliases::{
        ActiveRedirectView, ModelAliasStore, ModelUpstreamView, ModelsBackend,
        ModelsOverviewResponse, ServedModelView,
    },
    prefix_single_flight::{
        FlightScope, PrefixSingleFlight, PrefixSingleFlightConfig, PrefixSingleFlightGuard,
    },
    prepare::{PreparedRequest, RequestedModel, rewrite_model_in_body},
    router::{Decision, LoadGuard, Router},
    session::OpaqueSession,
    session_affinity::SessionAffinity,
    shims::{self, Endpoint},
    tokenizer::{CompatibilityAdmission, ExactTokens, TokenizerObserver},
    usage::{Accumulator, feed_sse_chunk},
    warmup_admission::{WarmupAdmission, WarmupAdmissionConfig, WarmupAdmissionOutcome},
};

const MAX_REQUEST_BODY: usize = 64 << 20;
/// Budget for one sleep, wake, or reconcile call.
///
/// A level-1 wake copies the whole model from host memory back onto the
/// device, so this is sized for a transfer rather than for a control call. It
/// is deliberately far longer than the readiness probe budget: a wake that is
/// merely slow must not be recorded as a failure, because the recovery for an
/// unknown state is another round trip against an engine that is already busy
/// moving weights.
const ENGINE_PARK_TIMEOUT_MS: u64 = 120_000;
const MAX_PROBE_BODY: usize = 64 << 10;
const MAX_CONCURRENT_UPSTREAM_PROBES: usize = 8;
/// How recently a real request must have completed on an upstream for a failed
/// readiness probe to be treated as evidence about the probe rather than about
/// the engine.
///
/// The probe competes with request traffic for the same engine capacity, so a
/// saturated engine stops answering `/v1/models` inside the five-second probe
/// budget long before it stops serving. Because a fleet saturates together,
/// believing those probes fences every replica at once. Thirty seconds is two
/// probe intervals plus one probe budget: long enough that a single starved
/// round cannot fence a replica that is demonstrably serving, short enough that
/// an engine which actually died stops being credited after two probe rounds.
/// The request path is unaffected — a failed *request* still fences its
/// upstream immediately, so this only delays fencing an engine that no longer
/// answers anything by at most this window.
const RECENT_SERVING_SUCCESS_WINDOW_MS: u64 = 30_000;
/// Upstreams a request may try while failing open. With every replica marked
/// down there is no evidence about which one is best, and retrying all of them
/// multiplies the latency of a genuinely dead fleet by the replica count. One
/// alternate keeps the "a busy engine still answers" property while bounding
/// the cost of the case where nothing answers.
const FAIL_OPEN_MAX_ATTEMPTS: usize = 2;
const STREAM_BUFFER_CHUNKS: usize = 8;
const DSPARK_METRICS_TIMEOUT: Duration = Duration::from_secs(2);
const DSPARK_RELIABILITY_STATES: &[&str] = &[
    "disabled",
    "baseline",
    "healthy",
    "idle",
    "suspect",
    "would_quarantine",
    "quarantined",
    "persistence_failure",
    "unavailable",
];
const DSPARK_WINDOW_OUTCOMES: &[&str] = &[
    "baseline",
    "clean",
    "zero_acceptance",
    "idle",
    "counter_reset",
    "inconsistent",
    "oversized",
    "invalid_utf8",
    "too_many_lines",
    "line_too_long",
    "invalid_expected_positions",
    "malformed",
    "missing",
    "partial",
    "non_finite",
    "duplicate",
    "multiple_series",
    "mismatched_labels",
    "unexpected_position",
    "capacity",
    "overflow",
];

fn dspark_poll_interval(period: Duration) -> Interval {
    let mut interval = tokio::time::interval(period);
    interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
    interval
}

fn dspark_upstream_commitment(upstream: &Url) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"mini-dynamo-dspark-upstream-v1\0");
    digest.update(upstream.as_str().trim_end_matches('/').as_bytes());
    digest.finalize().into()
}

#[derive(Clone)]
pub struct Proxy {
    inner: Arc<Inner>,
}

struct Inner {
    upstream_labels: Vec<String>,
    config: Config,
    client: reqwest::Client,
    metrics: Arc<Metrics>,
    router: Arc<Router>,
    exact_inventories: Arc<[ExactRouteInventory]>,
    journal: RouteJournal,
    session_affinity: SessionAffinity,
    decision_state_affinity: DecisionStateAffinity,
    prefix_single_flight: PrefixSingleFlight,
    long_sessions: LongSessions,
    tokenizer: TokenizerObserver,
    warmup_admission: Option<WarmupAdmission>,
    dspark_guards: Arc<[DsparkGuardReplica]>,
    dspark_guard_store: Option<Arc<DsparkGuardStore>>,
    /// Idle-drain policy and the monotonic origin its millisecond clock is
    /// measured from. Absent unless the policy is enabled, so the default build
    /// carries no extra per-request work.
    idle_drain: Option<IdleDrainState>,
    /// Membership authority owned by the embedded adaptive controller.
    ///
    /// This is deliberately separate from reachability and idle-drain state:
    /// an inactive topology can remain healthy while it is withheld, and an
    /// idle-drain tick must never accidentally admit it.
    topology_active: RwLock<Vec<bool>>,
    /// Serializes the two control-plane owners that publish the router's one
    /// combined drain bit. It is never acquired on a request path.
    routing_authority: Mutex<()>,
    /// Monotonic origin for the serving-liveness clock below. Separate from the
    /// idle-drain origin because that state is absent in the default build.
    origin: Instant,
    /// Per-upstream evidence that real serving traffic completed recently.
    upstream_liveness: Arc<[UpstreamLiveness]>,
    /// Whether the last routing decision had to fail open. Only used to publish
    /// and log the transition once instead of once per request.
    failing_open: AtomicBool,
    /// Ingress authentication and per-principal usage accounting.
    accounting: Arc<Accounting>,
    /// Automated, non-blocking, secret-redacted traffic capture.
    traffic_capture: Arc<TrafficCapture>,
    /// Static + runtime-managed model aliases and outage fallbacks.
    model_aliases: Arc<ModelAliasStore>,
    /// Online per-upstream latency-gradient (GMSR/DLB) and error-folded cost model.
    latency_model: LatencyModel,
    /// Stable secret key used to derive opaque per-principal cache salts.
    cache_salt_secret: [u8; 32],
    /// Bounded concurrency permit pool for dark-launch shadow evaluations.
    shadow_eval_sem: Arc<tokio::sync::Semaphore>,
    /// Monotonic counter used for deterministic shadow-eval sampling.
    shadow_eval_counter: AtomicU64,
}

/// Timestamp of the most recent completed response from one upstream, on the
/// `Inner::origin` monotonic clock and offset by one so that the zero slot can
/// mean "nothing has completed since this process started".
struct UpstreamLiveness {
    last_success_ms: AtomicU64,
}

impl UpstreamLiveness {
    fn record(&self, now_ms: u64) {
        self.last_success_ms
            .store(now_ms.saturating_add(1), AtomicOrdering::Relaxed);
    }

    fn served_within(&self, now_ms: u64, window_ms: u64) -> bool {
        match self.last_success_ms.load(AtomicOrdering::Relaxed) {
            0 => false,
            stamp => now_ms.saturating_sub(stamp - 1) <= window_ms,
        }
    }
}

impl Inner {
    fn now_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

struct IdleDrainState {
    policy: Mutex<IdleDrainPolicy>,
    origin: Instant,
    /// Last fence published by idle-drain, kept separate from the router's
    /// combined fence so topology changes can never confuse the two owners.
    fenced: Mutex<Vec<bool>>,
    /// This balancer's belief about each replica's sleep state.
    ///
    /// Held separately from the policy because it survives policy decisions:
    /// a replica the policy wants running is still parked until its wake call
    /// returns, and routing must respect the engine's real state rather than
    /// the intent.
    park: Mutex<Vec<ParkState>>,
    /// Replicas that have ever offloaded weights to host RAM in their
    /// container lifetime (vLLM level-1 sleep retains host memory on wake).
    allocated_slots: Mutex<Vec<bool>>,
    /// Replicas whose engine returned 404/405/501 for sleep endpoints.
    sleep_unsupported: Mutex<Vec<bool>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ParkActuationOutcome {
    State(ParkState),
    Unsupported,
}

impl ParkActuationOutcome {
    const fn label(self) -> &'static str {
        match self {
            Self::State(state) => state.label(),
            Self::Unsupported => "unsupported",
        }
    }
}

impl IdleDrainState {
    fn now_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    admission_mode: &'static str,
    healthy_replicas: usize,
    active_replicas: usize,
    total_replicas: usize,
    replicas: Vec<ReplicaHealth>,
}

#[derive(Serialize)]
struct ModelListResponse {
    object: &'static str,
    data: Vec<Value>,
}

#[derive(Serialize)]
struct ReplicaHealth {
    index: usize,
    /// Only a topology-declared name; `/health` never publishes upstream hosts.
    #[serde(skip_serializing_if = "Option::is_none")]
    node: Option<String>,
    active: bool,
    healthy: bool,
    reliability_state: &'static str,
    quarantined: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    compatibility_attested: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    warmup_ready: Option<bool>,
    inflight: usize,
    load_units: usize,
    approximate_index_entries: usize,
    /// Idle-drain state. Reported alongside, never folded into, `healthy`: a
    /// parked replica is reachable and healthy, it is simply not being routed
    /// to, and an operator has to be able to tell those apart.
    #[serde(skip_serializing_if = "Option::is_none")]
    idle_drain: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exact_inventory: Option<ExactInventoryHealth>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReliabilityState {
    Disabled,
    Baseline,
    Healthy,
    Idle,
    Suspect,
    WouldQuarantine,
    Quarantined,
    PersistenceFailure,
    Unavailable,
}

impl ReliabilityState {
    const fn label(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Baseline => "baseline",
            Self::Healthy => "healthy",
            Self::Idle => "idle",
            Self::Suspect => "suspect",
            Self::WouldQuarantine => "would_quarantine",
            Self::Quarantined => "quarantined",
            Self::PersistenceFailure => "persistence_failure",
            Self::Unavailable => "unavailable",
        }
    }
}

struct DsparkGuardReplica {
    mode: DsparkGuardMode,
    inner: Mutex<DsparkGuardReplicaInner>,
}

struct DsparkGuardReplicaInner {
    guard: DsparkGuard,
    probe_healthy: bool,
    state: ReliabilityState,
    durable_fence: DurableFenceState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DurableFenceState {
    Ready,
    StartupUncertain,
    AwaitingAttestation,
    PendingQuarantine([u8; 32]),
    RearmPersistenceFailure,
}

impl DurableFenceState {
    const fn blocks_serving(self) -> bool {
        !matches!(self, Self::Ready)
    }

    const fn persistence_failed(self) -> bool {
        matches!(
            self,
            Self::StartupUncertain | Self::PendingQuarantine(_) | Self::RearmPersistenceFailure
        )
    }
}

struct GuardApplication {
    observation: Observation,
    state: ReliabilityState,
    quarantine_reason: Option<&'static str>,
    persistence_failure: Option<&'static str>,
}

#[derive(Clone, Copy)]
struct GuardPublication<'a> {
    router: &'a Router,
    metrics: &'a Metrics,
    warmup: Option<&'a WarmupAdmission>,
    upstream: usize,
    upstream_label: &'a str,
    store: Option<&'a DsparkGuardStore>,
}

impl GuardPublication<'_> {
    /// Passive warmup admission for this replica. Every router health
    /// publication is gated on it, so no path can un-fence a warming replica.
    fn warmup_routing_ready(&self) -> bool {
        self.warmup
            .is_none_or(|warmup| warmup.routing_ready(self.upstream))
    }
}

#[derive(Clone, Copy, Default)]
struct GuardTransition {
    rearmed: bool,
    quarantine_reason: Option<&'static str>,
    persistence_failure: Option<&'static str>,
}

impl GuardTransition {
    fn merge(&mut self, next: Self) {
        self.rearmed |= next.rearmed;
        if next.quarantine_reason.is_some() {
            self.quarantine_reason = next.quarantine_reason;
        }
        if next.persistence_failure.is_some() {
            self.persistence_failure = next.persistence_failure;
        }
    }
}

#[derive(Clone, Copy)]
struct ReliabilitySnapshot {
    state: ReliabilityState,
    quarantined: bool,
    effective_healthy: bool,
}

impl DsparkGuardReplica {
    fn new(
        config: &Config,
        probe_healthy: bool,
        restored_quarantine: Option<[u8; 32]>,
        startup_uncertain: bool,
    ) -> anyhow::Result<Self> {
        let minimum_proposed_tokens = u64::try_from(config.dspark_guard_min_proposed_tokens)
            .context("DSpark proposed-token threshold exceeds u64")?;
        let mut guard = DsparkGuard::new(
            config.dspark_guard_expected_positions,
            config.dspark_guard_consecutive_windows,
            minimum_proposed_tokens,
        )
        .map_err(|error| anyhow::anyhow!("invalid DSpark guard configuration: {error:?}"))?;
        if let Some(commitment) = restored_quarantine {
            guard.restore_quarantine(AttestedEngineCoreIncarnation::from_commitment(commitment));
        }
        Ok(Self {
            mode: config.dspark_guard_mode,
            inner: Mutex::new(DsparkGuardReplicaInner {
                guard,
                probe_healthy,
                state: if startup_uncertain {
                    ReliabilityState::PersistenceFailure
                } else if restored_quarantine.is_some() {
                    ReliabilityState::Quarantined
                } else if config.dspark_guard_mode == DsparkGuardMode::Off {
                    ReliabilityState::Disabled
                } else {
                    ReliabilityState::Baseline
                },
                durable_fence: if startup_uncertain {
                    DurableFenceState::StartupUncertain
                } else {
                    DurableFenceState::Ready
                },
            }),
        })
    }

    fn status(&self) -> ReliabilitySnapshot {
        let inner = self.inner.lock();
        inner.snapshot()
    }

    /// Records a probe result and publishes the resulting health. `observe`
    /// runs under the replica lock with the underlying (guard-effective) health
    /// before anything is published, so warmup admission is always updated
    /// first and a warming replica is never briefly routable.
    fn publish_probe_health(
        &self,
        publication: GuardPublication<'_>,
        healthy: bool,
        observe: impl FnOnce(bool),
    ) -> bool {
        let mut inner = self.inner.lock();
        inner.probe_healthy = healthy;
        observe(inner.underlying_healthy());
        inner.publish_effective_health(publication)
    }

    fn apply(
        &self,
        publication: GuardPublication<'_>,
        sample: Result<DsparkCounters, ParseFailure>,
        attested_engine_core: Option<[u8; 32]>,
    ) -> GuardApplication {
        let mut inner = self.inner.lock();
        let mut transition = inner.reconcile_engine_core(
            publication.upstream,
            attested_engine_core,
            publication.store,
        );
        let observation = inner.guard.observe(sample);
        if self.mode == DsparkGuardMode::Quarantine
            && observation.threshold_met
            && !inner.guard.quarantined()
            && inner.durable_fence == DurableFenceState::Ready
        {
            transition.merge(inner.enforce_quarantine(
                publication.upstream,
                attested_engine_core,
                publication.store,
            ));
        }
        inner.state = if inner.durable_fence.persistence_failed() {
            ReliabilityState::PersistenceFailure
        } else if inner.guard.quarantined() {
            ReliabilityState::Quarantined
        } else if transition.rearmed || observation.outcome == WindowOutcome::Baseline {
            ReliabilityState::Baseline
        } else {
            match observation.outcome {
                WindowOutcome::Clean => ReliabilityState::Healthy,
                WindowOutcome::Idle => ReliabilityState::Idle,
                WindowOutcome::ZeroAcceptance if observation.threshold_met => {
                    ReliabilityState::WouldQuarantine
                }
                WindowOutcome::ZeroAcceptance => ReliabilityState::Suspect,
                WindowOutcome::Baseline => ReliabilityState::Baseline,
                WindowOutcome::CounterReset
                | WindowOutcome::Inconsistent
                | WindowOutcome::Parse(_) => ReliabilityState::Unavailable,
            }
        };
        inner.publish_effective_health(publication);
        GuardApplication {
            observation,
            state: inner.state,
            quarantine_reason: transition.quarantine_reason,
            persistence_failure: transition.persistence_failure,
        }
    }
}

impl DsparkGuardReplicaInner {
    fn reconcile_engine_core(
        &mut self,
        upstream: usize,
        commitment: Option<[u8; 32]>,
        store: Option<&DsparkGuardStore>,
    ) -> GuardTransition {
        let Some(commitment) = commitment else {
            return GuardTransition::default();
        };
        let incarnation = AttestedEngineCoreIncarnation::from_commitment(commitment);
        if self.durable_fence == DurableFenceState::StartupUncertain {
            if store
                .is_some_and(|store| store.persist_uncertain_fence(upstream, commitment).is_ok())
            {
                self.guard.restore_quarantine(incarnation);
                self.durable_fence = DurableFenceState::Ready;
                return GuardTransition {
                    quarantine_reason: Some("unclean_restart"),
                    ..GuardTransition::default()
                };
            }
            return GuardTransition {
                persistence_failure: Some("quarantine"),
                ..GuardTransition::default()
            };
        }
        if self.durable_fence == DurableFenceState::AwaitingAttestation {
            self.durable_fence = DurableFenceState::Ready;
            return self.enforce_quarantine(upstream, Some(commitment), store);
        }
        if let DurableFenceState::PendingQuarantine(pending) = self.durable_fence {
            if pending != commitment {
                self.durable_fence = DurableFenceState::Ready;
                return GuardTransition {
                    rearmed: self.guard.attest_incarnation(incarnation)
                        == IncarnationOutcome::Rearmed,
                    ..GuardTransition::default()
                };
            }
            if store.is_some_and(|store| store.persist_quarantine(upstream, commitment).is_ok()) {
                self.guard.restore_quarantine(incarnation);
                self.durable_fence = DurableFenceState::Ready;
                return GuardTransition {
                    quarantine_reason: Some("zero_acceptance"),
                    ..GuardTransition::default()
                };
            }
            return GuardTransition {
                persistence_failure: Some("quarantine"),
                ..GuardTransition::default()
            };
        }
        if !self.guard.quarantined() {
            return GuardTransition {
                rearmed: self.guard.attest_incarnation(incarnation) == IncarnationOutcome::Rearmed,
                ..GuardTransition::default()
            };
        }
        let Some((store, quarantined)) = store.and_then(|store| {
            store
                .quarantined_engine_core(upstream)
                .map(|quarantined| (store, quarantined))
        }) else {
            self.durable_fence = DurableFenceState::RearmPersistenceFailure;
            return GuardTransition {
                persistence_failure: Some("rearm"),
                ..GuardTransition::default()
            };
        };
        if quarantined == commitment {
            let _ = self.guard.attest_incarnation(incarnation);
            self.durable_fence = DurableFenceState::Ready;
            return GuardTransition::default();
        }
        if store
            .persist_rearm(upstream, quarantined, commitment)
            .is_err()
        {
            self.durable_fence = DurableFenceState::RearmPersistenceFailure;
            return GuardTransition {
                persistence_failure: Some("rearm"),
                ..GuardTransition::default()
            };
        }
        self.durable_fence = DurableFenceState::Ready;
        GuardTransition {
            rearmed: self.guard.attest_incarnation(incarnation) == IncarnationOutcome::Rearmed,
            ..GuardTransition::default()
        }
    }

    fn enforce_quarantine(
        &mut self,
        upstream: usize,
        commitment: Option<[u8; 32]>,
        store: Option<&DsparkGuardStore>,
    ) -> GuardTransition {
        let Some(commitment) = commitment else {
            self.durable_fence = DurableFenceState::AwaitingAttestation;
            if let Some(store) = store {
                let _ = store.poison_runtime(upstream);
            }
            return GuardTransition {
                quarantine_reason: Some("unattested_threshold"),
                ..GuardTransition::default()
            };
        };
        let Some(store) = store else {
            self.durable_fence = DurableFenceState::PendingQuarantine(commitment);
            return GuardTransition {
                persistence_failure: Some("quarantine"),
                ..GuardTransition::default()
            };
        };
        if store.persist_quarantine(upstream, commitment).is_ok() {
            self.durable_fence = DurableFenceState::Ready;
            self.guard
                .restore_quarantine(AttestedEngineCoreIncarnation::from_commitment(commitment));
            return GuardTransition {
                quarantine_reason: Some("zero_acceptance"),
                ..GuardTransition::default()
            };
        }
        self.durable_fence = DurableFenceState::PendingQuarantine(commitment);
        GuardTransition {
            persistence_failure: Some("quarantine"),
            ..GuardTransition::default()
        }
    }

    fn snapshot(&self) -> ReliabilitySnapshot {
        let quarantined = self.guard.quarantined() || self.durable_fence.blocks_serving();
        ReliabilitySnapshot {
            state: self.state,
            quarantined,
            effective_healthy: self.probe_healthy && !quarantined,
        }
    }

    /// Probe health after the guard's quarantine and durable fence, before
    /// passive warmup admission.
    fn underlying_healthy(&self) -> bool {
        self.probe_healthy && !self.guard.quarantined() && !self.durable_fence.blocks_serving()
    }

    /// Publish both serving authority and its public gauge while the owning
    /// per-replica lock is held. This prevents an older guard/probe result from
    /// overwriting a newer health decision after it releases the lock.
    ///
    /// This is the only place router health is derived from: the gauge keeps
    /// reporting reachability, while routing additionally requires warmup
    /// admission. Returns the underlying (reachability) health.
    fn publish_effective_health(&self, publication: GuardPublication<'_>) -> bool {
        let underlying = self.underlying_healthy();
        publication.router.set_healthy(
            publication.upstream,
            underlying && publication.warmup_routing_ready(),
        );
        publication
            .metrics
            .upstream_up
            .with_label_values(&[publication.upstream_label])
            .set(f64::from(underlying));
        underlying
    }
}

#[derive(Serialize)]
struct ExactInventoryHealth {
    trusted: bool,
    resident_blocks: usize,
    resident_tokens: usize,
    placement_ready: bool,
    main_groups: usize,
    non_main_groups: usize,
    unknown_groups: usize,
    unlearned_groups: usize,
}

struct InflightGuard(GaugeHandle);

#[derive(Clone)]
struct GaugeHandle(prometheus::Gauge);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.0.dec();
    }
}

struct RoutedLoad {
    guard: LoadGuard,
    inner: Arc<Inner>,
    upstream: usize,
    inflight_at_dispatch: usize,
}

impl RoutedLoad {
    fn publish(&self, (inflight, load, prefill_tokens): (usize, usize, usize)) {
        let labels = [self.inner.upstream_labels[self.upstream].as_str()];
        self.inner
            .metrics
            .upstream_inflight
            .with_label_values(&labels)
            .set(usize_to_f64(inflight));
        self.inner
            .metrics
            .upstream_load_units
            .with_label_values(&labels)
            .set(usize_to_f64(load));
        self.inner
            .metrics
            .upstream_prefill_tokens_inflight
            .with_label_values(&labels)
            .set(usize_to_f64(prefill_tokens));
    }

    fn reduce_to(&mut self, units: usize) {
        if let Some(counts) = self.guard.reduce_counts_with_prefill(units) {
            self.publish(counts);
        }
    }

    fn release_prefill_tokens(&mut self) {
        if let Some(counts) = self.guard.release_prefill_tokens() {
            self.publish(counts);
        }
    }
}
impl Drop for RoutedLoad {
    fn drop(&mut self) {
        if let Some(counts) = self.guard.do_release_with_prefill() {
            self.publish(counts);
        }
    }
}

fn initialize_dspark_guard_metrics(
    metrics: &Metrics,
    replica: &str,
    state: ReliabilityState,
    expected_positions: usize,
) {
    for label in DSPARK_RELIABILITY_STATES {
        metrics
            .dspark_guard_state
            .with_label_values(&[replica, label])
            .set(f64::from(*label == state.label()));
    }
    for outcome in DSPARK_WINDOW_OUTCOMES {
        metrics
            .dspark_guard_windows
            .with_label_values(&[replica, outcome])
            .inc_by(0.0);
    }
    for reason in ["zero_acceptance", "unclean_restart", "unattested_threshold"] {
        metrics
            .dspark_guard_quarantines
            .with_label_values(&[replica, reason])
            .inc_by(0.0);
    }
    for operation in ["quarantine", "rearm"] {
        metrics
            .dspark_guard_persistence_failures
            .with_label_values(&[replica, operation])
            .inc_by(0.0);
    }
    metrics
        .dspark_guard_measurement_available
        .with_label_values(&[replica])
        .set(0.0);
    metrics
        .dspark_guard_strict_acceptance
        .with_label_values(&[replica])
        .set(0.0);
    metrics
        .dspark_guard_effective_tokens_per_step
        .with_label_values(&[replica])
        .set(0.0);
    for position in 0..expected_positions {
        metrics
            .dspark_guard_position_acceptance
            .with_label_values(&[replica, &position.to_string()])
            .set(0.0);
    }
}

/// Publishes every replica's startup reliability and admission state. In
/// compatibility mode the replicas are fenced after their guards publish, so a
/// scrape taken during construction can never see an admitted replica that has
/// not yet attested.
fn publish_initial_replica_state(
    config: &Config,
    metrics: &Metrics,
    router: &Router,
    guards: &[DsparkGuardReplica],
    initial_probe_health: bool,
) {
    for (index, guard) in guards.iter().enumerate() {
        let replica = index.to_string();
        initialize_dspark_guard_metrics(
            metrics,
            &replica,
            guard.status().state,
            config.dspark_guard_expected_positions,
        );
        let upstream_label = config.upstream_label(index);
        metrics
            .upstream_info
            .with_label_values(&[&upstream_label, config.upstream_node(index)])
            .set(1.0);
        guard.publish_probe_health(
            GuardPublication {
                router,
                metrics,
                warmup: None,
                upstream: index,
                upstream_label: &upstream_label,
                store: None,
            },
            initial_probe_health,
            |_| {},
        );
    }
    if config.upstream_admission_mode != UpstreamAdmissionMode::Compatibility {
        return;
    }
    for index in 0..config.upstreams.len() {
        router.set_healthy(index, false);
        let label = config.upstream_label(index);
        metrics.upstream_up.with_label_values(&[&label]).set(0.0);
        metrics
            .upstream_compatibility_admitted
            .with_label_values(&[&label])
            .set(0.0);
    }
}

/// The idle-drain warm floor holds per served model: replicas of different
/// models cannot cover for one another. A homogeneous fleet is one group.
fn warm_floor_groups(config: &Config) -> Vec<usize> {
    let mut models: Vec<&str> = Vec::new();
    config
        .upstream_models
        .iter()
        .map(|model| {
            models
                .iter()
                .position(|known| *known == model.as_str())
                .unwrap_or_else(|| {
                    models.push(model);
                    models.len() - 1
                })
        })
        .collect()
}

fn initialize_warmup_admission(config: &Config, metrics: &Metrics) -> Option<WarmupAdmission> {
    for index in 0..config.upstreams.len() {
        let label = config.upstream_label(index);
        let label = label.as_str();
        metrics
            .upstream_warmup_ready
            .with_label_values(&[label])
            .set(1.0);
        for mode in ["off", "shadow", "enforce"] {
            for outcome in WarmupAdmissionOutcome::ALL {
                metrics.upstream_warmup_admission.with_label_values(&[
                    label,
                    mode,
                    outcome.label(),
                ]);
            }
        }
    }
    (config.upstream_warmup_mode != WarmupAdmissionMode::Off).then(|| {
        WarmupAdmission::new(WarmupAdmissionConfig {
            mode: config.upstream_warmup_mode,
            consecutive_successes: config.upstream_warmup_consecutive_successes,
            stable_for: Duration::from_secs(
                u64::try_from(config.upstream_warmup_stable_seconds).unwrap_or(u64::MAX),
            ),
            ramp_for: Duration::from_secs(
                u64::try_from(config.upstream_warmup_ramp_seconds).unwrap_or(u64::MAX),
            ),
            replicas: config.upstreams.len(),
        })
    })
}

impl Proxy {
    /// Builds the proxy and its optional tokenizer workers.
    ///
    /// # Errors
    ///
    /// Returns an error when explicit local tokenizer initialization or the
    /// `DSpark` reliability configuration fails.
    #[allow(clippy::needless_pass_by_value)]
    pub fn new(
        config: Config,
        client: reqwest::Client,
        metrics: Arc<Metrics>,
        router: Arc<Router>,
        inventories: Arc<[SharedFencedInventory]>,
    ) -> anyhow::Result<Self> {
        Self::new_with_exact_inventories(
            config,
            client,
            metrics,
            router,
            inventories
                .iter()
                .cloned()
                .map(ExactRouteInventory::direct)
                .collect(),
        )
    }

    /// Builds the proxy with an independent exact-route inventory backend.
    /// Health and routing report the same selected direct or snapshot authority.
    ///
    /// # Errors
    ///
    /// Returns an error when explicit local tokenizer initialization or the
    /// `DSpark` reliability configuration fails.
    pub fn new_with_exact_inventories(
        config: Config,
        client: reqwest::Client,
        metrics: Arc<Metrics>,
        router: Arc<Router>,
        exact_inventories: Arc<[ExactRouteInventory]>,
    ) -> anyhow::Result<Self> {
        let journal = RouteJournal::new(config.route_journal);
        let session_affinity = SessionAffinity::new(&config, Arc::clone(&metrics));
        let decision_state_affinity = DecisionStateAffinity::new(
            config.api_profile == ApiProfile::Solomon,
            config.decision_state_affinity_capacity,
        );
        let tokenizer = TokenizerObserver::with_exact_inventories(
            &config,
            client.clone(),
            Arc::clone(&metrics),
            Arc::clone(&exact_inventories),
        )?;
        Self::from_parts(
            config,
            client,
            metrics,
            router,
            exact_inventories,
            journal,
            session_affinity,
            decision_state_affinity,
            tokenizer,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn from_parts(
        config: Config,
        client: reqwest::Client,
        metrics: Arc<Metrics>,
        router: Arc<Router>,
        exact_inventories: Arc<[ExactRouteInventory]>,
        journal: RouteJournal,
        session_affinity: SessionAffinity,
        decision_state_affinity: DecisionStateAffinity,
        tokenizer: TokenizerObserver,
    ) -> anyhow::Result<Self> {
        let prefix_single_flight = PrefixSingleFlight::new(PrefixSingleFlightConfig {
            mode: config.route_prefix_single_flight_mode,
            min_blocks: config.route_prefix_single_flight_min_blocks,
            capacity: config.route_prefix_single_flight_capacity,
            max_load_delta: config.route_prefix_single_flight_max_load_delta,
        });
        let long_sessions = LongSessions::new(
            config.route_long_session.clone(),
            config.upstreams.len(),
            config
                .route_max_prefix_bytes
                .div_ceil(config.route_chunk_bytes.max(1)),
        );
        let initial_probe_health =
            config.upstream_admission_mode != UpstreamAdmissionMode::Compatibility;
        let upstream_commitments = config
            .upstreams
            .iter()
            .map(dspark_upstream_commitment)
            .collect::<Vec<_>>();
        let dspark_guard_store = if config.dspark_guard_mode == DsparkGuardMode::Quarantine {
            let path = config
                .dspark_guard_state_path
                .as_deref()
                .context("DSpark quarantine state path is missing")?;
            Some(Arc::new(
                DsparkGuardStore::open(
                    path,
                    DsparkGuardStorePolicy {
                        owner_uid: config.dspark_guard_state_owner_uid,
                        group_gid: config.dspark_guard_state_group_gid,
                    },
                    &upstream_commitments,
                )
                .context("open durable DSpark quarantine state")?,
            ))
        } else {
            None
        };
        let dspark_guards: Arc<[DsparkGuardReplica]> = (0..config.upstreams.len())
            .map(|index| {
                DsparkGuardReplica::new(
                    &config,
                    initial_probe_health,
                    dspark_guard_store
                        .as_ref()
                        .and_then(|store| store.quarantined_engine_core(index)),
                    dspark_guard_store
                        .as_ref()
                        .is_some_and(|store| store.requires_uncertain_fence(index)),
                )
            })
            .collect::<anyhow::Result<Vec<_>>>()?
            .into();
        metrics.initialize_model_usage(config.upstream_models.iter().map(String::as_str));
        publish_initial_replica_state(
            &config,
            metrics.as_ref(),
            &router,
            &dspark_guards,
            initial_probe_health,
        );
        let warmup_admission = initialize_warmup_admission(&config, metrics.as_ref());
        let idle_drain = config.idle_drain.mode.enabled().then(|| {
            let origin = Instant::now();
            IdleDrainState {
                policy: Mutex::new(
                    IdleDrainPolicy::new(config.idle_drain, config.upstreams.len(), 0)
                        .with_groups(&warm_floor_groups(&config)),
                ),
                origin,
                fenced: Mutex::new(vec![false; config.upstreams.len()]),
                park: Mutex::new(vec![ParkState::Awake; config.upstreams.len()]),
                allocated_slots: Mutex::new(vec![false; config.upstreams.len()]),
                sleep_unsupported: Mutex::new(vec![false; config.upstreams.len()]),
            }
        });
        let upstream_liveness = (0..config.upstreams.len())
            .map(|_| UpstreamLiveness {
                last_success_ms: AtomicU64::new(0),
            })
            .collect::<Vec<_>>()
            .into();
        let upstream_count = config.upstreams.len();
        let accounting = Arc::new(Accounting::passive(
            config.upstream_token.as_deref(),
            config
                .upstreams
                .iter()
                .map(|upstream| upstream.as_str().trim_end_matches('/').to_owned())
                .collect(),
        ));
        let model_aliases = Arc::new(ModelAliasStore::in_memory(
            config.upstream_models.iter().cloned(),
            config.model_aliases.clone(),
        ));
        let latency_model = LatencyModel::new(upstream_count, config.route_latency_model);
        let cache_salt_secret = derive_cache_salt_secret(config.upstream_token.as_deref());
        let shadow_eval_sem =
            Arc::new(tokio::sync::Semaphore::new(config.shadow_eval.max_inflight));
        Ok(Self {
            inner: Arc::new(Inner {
                upstream_labels: (0..upstream_count)
                    .map(|i| config.upstream_label(i))
                    .collect(),
                config,
                client,
                metrics,
                router,
                exact_inventories,
                journal,
                session_affinity,
                decision_state_affinity,
                prefix_single_flight,
                long_sessions,
                tokenizer,
                warmup_admission,
                dspark_guards,
                dspark_guard_store,
                idle_drain,
                topology_active: RwLock::new(vec![true; upstream_count]),
                routing_authority: Mutex::new(()),
                origin: Instant::now(),
                upstream_liveness,
                failing_open: AtomicBool::new(false),
                accounting,
                traffic_capture: Arc::new(TrafficCapture::disabled()),
                model_aliases,
                latency_model,
                cache_salt_secret,
                shadow_eval_sem,
                shadow_eval_counter: AtomicU64::new(0),
            }),
        })
    }

    /// Replaces the default attribution-only accounting. Must be called
    /// before the proxy is cloned into any server or background task.
    ///
    /// # Errors
    ///
    /// Returns an error when the proxy has already been shared.
    pub fn install_accounting(&mut self, accounting: Arc<Accounting>) -> anyhow::Result<()> {
        Arc::get_mut(&mut self.inner)
            .context("accounting must be installed before the proxy is shared")?
            .accounting = accounting;
        Ok(())
    }

    /// Replaces the default disabled traffic capture with an active instance.
    /// Must be called before the proxy is cloned into any server or task.
    ///
    /// # Errors
    ///
    /// Returns an error when the proxy has already been shared.
    pub fn install_traffic_capture(
        &mut self,
        traffic_capture: Arc<TrafficCapture>,
    ) -> anyhow::Result<()> {
        Arc::get_mut(&mut self.inner)
            .context("traffic capture must be installed before the proxy is shared")?
            .traffic_capture = traffic_capture;
        Ok(())
    }

    /// Replaces the default in-memory model alias store with a persisted one.
    /// Must be called before the proxy is cloned into any server or task.
    ///
    /// # Errors
    ///
    /// Returns an error when the proxy has already been shared.
    pub fn install_model_aliases(&mut self, store: Arc<ModelAliasStore>) -> anyhow::Result<()> {
        Arc::get_mut(&mut self.inner)
            .context("model aliases must be installed before the proxy is shared")?
            .model_aliases = store;
        Ok(())
    }

    #[must_use]
    pub fn model_aliases(&self) -> &Arc<ModelAliasStore> {
        &self.inner.model_aliases
    }

    #[must_use]
    pub fn is_model_healthy(&self, model: &str) -> bool {
        self.inner
            .config
            .upstream_models
            .iter()
            .enumerate()
            .any(|(index, configured)| {
                configured == model
                    && self
                        .inner
                        .router
                        .state(index)
                        .is_some_and(|(_, _, _, healthy)| healthy)
                    && !self.inner.router.drained(index)
            })
    }

    /// Snapshot of configured served models, their live replica health, and
    /// all static + managed aliases for the management API.
    #[must_use]
    pub fn models_overview(&self, can_manage: bool) -> ModelsOverviewResponse {
        let multi_model = !self.inner.config.upstream_models.is_empty();
        let mut order: Vec<&str> = Vec::new();
        for model in &self.inner.config.upstream_models {
            if !order.contains(&model.as_str()) {
                order.push(model.as_str());
            }
        }
        let models = order
            .into_iter()
            .map(|model_id| {
                let mut upstreams = Vec::new();
                let mut healthy_replicas = 0_usize;
                let mut drained_replicas = 0_usize;
                let mut inflight_total = 0_usize;
                for (index, configured) in self.inner.config.upstream_models.iter().enumerate() {
                    if configured != model_id {
                        continue;
                    }
                    let (inflight, healthy) = self
                        .inner
                        .router
                        .state(index)
                        .map_or((0, false), |(inflight, _, _, healthy)| (inflight, healthy));
                    let drained = self.inner.router.drained(index);
                    if drained {
                        drained_replicas += 1;
                    }
                    if healthy && !drained {
                        healthy_replicas += 1;
                    }
                    inflight_total = inflight_total.saturating_add(inflight);
                    upstreams.push(ModelUpstreamView {
                        index,
                        endpoint: self.inner.config.upstreams[index]
                            .as_str()
                            .trim_end_matches('/')
                            .to_owned(),
                        healthy,
                        drained,
                        inflight,
                    });
                }
                let replicas = upstreams.len();
                let status = if healthy_replicas == 0 {
                    "unavailable"
                } else if healthy_replicas < replicas {
                    "degraded"
                } else {
                    "serving"
                };
                let active_redirect = self
                    .inner
                    .model_aliases
                    .active_redirect_for(model_id, |m| self.is_model_healthy(m))
                    .map(|(target, mode)| ActiveRedirectView { target, mode });
                ServedModelView {
                    id: model_id.to_owned(),
                    replicas,
                    healthy_replicas,
                    drained_replicas,
                    inflight: inflight_total,
                    status,
                    upstreams,
                    active_redirect,
                }
            })
            .collect();
        ModelsOverviewResponse {
            multi_model,
            persisted: self.inner.model_aliases.persisted(),
            can_manage,
            models,
            aliases: self.inner.model_aliases.list(|m| self.is_model_healthy(m)),
        }
    }
}

impl ModelsBackend for Proxy {
    fn store(&self) -> &Arc<ModelAliasStore> {
        &self.inner.model_aliases
    }

    fn overview(&self, can_manage: bool) -> ModelsOverviewResponse {
        self.models_overview(can_manage)
    }

    fn is_model_healthy(&self, model: &str) -> bool {
        Self::is_model_healthy(self, model)
    }
}

impl Proxy {
    #[must_use]
    pub fn router(&self) -> &Arc<Router> {
        &self.inner.router
    }

    #[must_use]
    pub fn upstream_count(&self) -> usize {
        self.inner.config.upstreams.len()
    }

    /// Atomically publishes the set of upstreams belonging to the serving
    /// topology. Empty membership is valid during a drain/reconfiguration and
    /// makes new requests fail fast while already-dispatched work completes.
    ///
    /// # Errors
    ///
    /// Returns an error when an upstream index is out of range or duplicated.
    pub fn set_topology_active(&self, active: &[usize]) -> anyhow::Result<()> {
        let _authority = self.inner.routing_authority.lock();
        let mut next = vec![false; self.inner.config.upstreams.len()];
        for &upstream in active {
            let slot = next
                .get_mut(upstream)
                .with_context(|| format!("adaptive upstream index {upstream} is out of range"))?;
            if *slot {
                anyhow::bail!("adaptive upstream index {upstream} is duplicated");
            }
            *slot = true;
        }
        let drained = next
            .iter()
            .copied()
            .enumerate()
            .map(|(upstream, active)| {
                let idle_fenced = self.inner.idle_drain.as_ref().is_some_and(|state| {
                    state.fenced.lock().get(upstream).copied().unwrap_or(false)
                });
                let park_fenced = self.park_state(upstream).must_fence();
                !active || idle_fenced || park_fenced
            })
            .collect::<Vec<_>>();
        // Exact-route attestation has a separate authority from the router.
        // Fence it before changing membership so neither an activation nor a
        // deactivation can observe a marker for the previous topology.
        self.inner
            .tokenizer
            .set_topology_active(&vec![false; next.len()]);
        anyhow::ensure!(
            self.inner.router.set_drained_mask(&drained),
            "adaptive topology cardinality no longer matches router"
        );
        self.inner.tokenizer.set_topology_active(&next);
        self.inner.topology_active.write().clone_from(&next);
        Ok(())
    }

    #[must_use]
    pub fn topology_active(&self, upstream: usize) -> bool {
        self.inner
            .topology_active
            .read()
            .get(upstream)
            .copied()
            .unwrap_or(false)
    }

    #[must_use]
    pub fn total_inflight(&self) -> usize {
        (0..self.inner.config.upstreams.len())
            .map(|upstream| self.inner.router.inflight(upstream))
            .sum()
    }

    #[must_use]
    pub fn total_load_units(&self) -> usize {
        (0..self.inner.config.upstreams.len())
            .filter_map(|upstream| self.inner.router.state(upstream))
            .map(|(_, load, _, _)| load)
            .sum()
    }

    /// Serving readiness for one configured upstream, independent of adaptive
    /// topology membership. The controller uses this while a target remains
    /// fenced during its cold start.
    #[must_use]
    pub fn upstream_ready(&self, upstream: usize) -> bool {
        let Some(reliability) = self.inner.dspark_guards.get(upstream) else {
            return false;
        };
        self.inner
            .router
            .state(upstream)
            .is_some_and(|(_, _, _, healthy)| healthy)
            && reliability.status().effective_healthy
            && (self.inner.config.upstream_admission_mode != UpstreamAdmissionMode::Compatibility
                || self
                    .inner
                    .tokenizer
                    .compatibility_attested(upstream)
                    .unwrap_or(false))
            && self
                .inner
                .warmup_admission
                .as_ref()
                .is_none_or(|warmup| warmup.routing_ready(upstream))
    }

    /// Invalidates stale readiness before an engine process is stopped or
    /// restarted. A later ordinary probe is the only path that restores it.
    ///
    /// Every input to readiness is reset, not only router health: the guard's
    /// probe health (else the next guard poll republishes it), warmup admission
    /// (else a restarted engine skips its warmup) and compatibility
    /// attestation (else a stale attestation outlives the engine process).
    pub fn mark_upstream_unavailable(&self, upstream: usize) {
        self.publish_upstream_health(upstream, false);
        self.inner.tokenizer.invalidate_attestation(upstream);
        self.inner.tokenizer.invalidate_admission(upstream);
    }

    /// Start the bounded comparison phase after all marked serving requests
    /// have completed and their KV events have had the normal settle window.
    #[must_use]
    pub fn start_shadow_soak(&self, headers: &HeaderMap) -> Response<Body> {
        let Some(token) = self.inner.config.upstream_token.as_deref() else {
            return text_error(StatusCode::NOT_FOUND, "not found");
        };
        if !bearer_matches(headers, token) {
            return text_error(StatusCode::UNAUTHORIZED, "unauthorized");
        }
        let result = self.inner.tokenizer.start_shadow_soak();
        let status = match result {
            crate::shadow_soak::StartResult::Started => StatusCode::ACCEPTED,
            crate::shadow_soak::StartResult::Disabled => StatusCode::NOT_FOUND,
            crate::shadow_soak::StartResult::NotReady => StatusCode::CONFLICT,
            crate::shadow_soak::StartResult::QueueClosed => StatusCode::SERVICE_UNAVAILABLE,
        };
        text_error(status, result.label())
    }

    pub async fn handle(State(proxy): State<Self>, request: Request<Body>) -> Response<Body> {
        proxy.serve(request).await
    }

    /// Reports aggregate readiness and every replica's serving state without
    /// exposing upstream hostnames. One healthy replica is sufficient to
    /// serve, but the response is marked degraded until all are healthy.
    #[allow(clippy::too_many_lines, clippy::unused_async)] // Axum handlers return futures.
    pub async fn health(State(proxy): State<Self>) -> Response<Body> {
        let replicas = (0..proxy.inner.config.upstreams.len())
            .filter_map(|index| {
                proxy.inner.router.state(index).map(
                    |(inflight, load_units, approximate_index_entries, _router_healthy)| {
                        let exact_inventory =
                            proxy.inner.exact_inventories.get(index).map(|inventory| {
                                let status = inventory.status();
                                ExactInventoryHealth {
                                    trusted: status.trusted,
                                    resident_blocks: status.resident_blocks,
                                    resident_tokens: status.resident_tokens,
                                    placement_ready: status.placement_ready,
                                    main_groups: status.group_coverage.main_groups,
                                    non_main_groups: status.group_coverage.non_main_groups,
                                    unknown_groups: status.group_coverage.unknown_groups,
                                    unlearned_groups: status.group_coverage.unlearned_groups,
                                }
                            });
                        let compatibility_attested = (proxy.inner.config.upstream_admission_mode
                            == UpstreamAdmissionMode::Compatibility)
                            .then(|| {
                                proxy
                                    .inner
                                    .tokenizer
                                    .compatibility_attested(index)
                                    .unwrap_or(false)
                            });
                        let reliability = proxy.inner.dspark_guards.get(index).map_or(
                            ReliabilitySnapshot {
                                state: ReliabilityState::Unavailable,
                                quarantined: false,
                                effective_healthy: false,
                            },
                            DsparkGuardReplica::status,
                        );
                        let warmup_ready = proxy
                            .inner
                            .warmup_admission
                            .as_ref()
                            .map(|warmup| warmup.ready(index));
                        let warmup_admitted = proxy
                            .inner
                            .warmup_admission
                            .as_ref()
                            .is_none_or(|warmup| warmup.routing_ready(index));
                        let healthy = reliability.effective_healthy
                            && compatibility_attested.unwrap_or(true)
                            && warmup_admitted;
                        let idle_drain = proxy.inner.idle_drain.as_ref().and_then(|state| {
                            state
                                .policy
                                .lock()
                                .state(index)
                                .map(UpstreamDrainState::label)
                        });
                        ReplicaHealth {
                            index,
                            node: proxy
                                .inner
                                .config
                                .upstream_nodes
                                .as_ref()
                                .and_then(|nodes| nodes.get(index).cloned()),
                            active: proxy.topology_active(index),
                            healthy,
                            reliability_state: reliability.state.label(),
                            quarantined: reliability.quarantined,
                            compatibility_attested,
                            warmup_ready,
                            inflight,
                            load_units,
                            approximate_index_entries,
                            idle_drain,
                            exact_inventory,
                        }
                    },
                )
            })
            .collect::<Vec<_>>();
        let active_replicas = replicas.iter().filter(|replica| replica.active).count();
        let healthy_replicas = replicas
            .iter()
            .filter(|replica| replica.active && replica.healthy)
            .count();
        let status = match healthy_replicas {
            0 => "unhealthy",
            healthy if healthy == active_replicas => "ok",
            _ => "degraded",
        };
        let response = HealthResponse {
            status,
            admission_mode: upstream_admission_label(proxy.inner.config.upstream_admission_mode),
            healthy_replicas,
            active_replicas,
            total_replicas: replicas.len(),
            replicas,
        };
        let code = if healthy_replicas == 0 {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::OK
        };
        let body = serde_json::to_vec(&response).unwrap_or_else(|_| {
            br#"{"status":"unhealthy","admission_mode":"unknown","healthy_replicas":0,"active_replicas":0,"total_replicas":0,"replicas":[]}"#.to_vec()
        });
        Response::builder()
            .status(code)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap_or_else(|_| Response::new(Body::from("health response unavailable")))
    }

    #[allow(clippy::too_many_lines)]
    async fn serve(&self, request: Request<Body>) -> Response<Body> {
        let started = Instant::now();
        let (mut parts, inbound_body) = request.into_parts();
        if parts.uri.path() == "/v1/mini-dynamo/identity"
            || parts.uri.path().starts_with("/v1/mini-dynamo/identity/")
        {
            return text_error(StatusCode::NOT_FOUND, "not found");
        }
        let endpoint = shims::endpoint(parts.uri.path());
        let endpoint_label = endpoint.label();
        let accounting = Arc::clone(&self.inner.accounting);
        let (principal, exchange) = match accounting.authenticate(&parts.headers) {
            Admission::Allow {
                principal,
                exchange,
            } => (principal, exchange),
            Admission::Reject { reason } => {
                accounting.finish(
                    &RequestAccount::new(
                        Arc::from(crate::accounting::PRINCIPAL_REJECTED),
                        endpoint_label,
                    ),
                    &Outcome::local(StatusCode::UNAUTHORIZED, "auth_rejected", started.elapsed()),
                );
                return Accounting::rejection(reason);
            }
        };
        // Evaluated against the presented credential, before any exchange:
        // a minted token must never acquire the master's capture authority.
        let capture_shadow_soak = match shadow_soak_capture_requested(
            &parts.headers,
            self.inner.config.upstream_token.as_deref(),
        ) {
            Ok(capture) => capture,
            Err(status) => return text_error(status, "shadow soak capture unauthorized"),
        };
        if capture_shadow_soak && !self.inner.tokenizer.shadow_soak_status().enabled {
            return text_error(StatusCode::NOT_FOUND, "not found");
        }
        if exchange {
            accounting.exchange_credentials(&mut parts.headers);
        }
        let mut account = RequestAccount::new(principal, endpoint_label);
        let request_id = journal_request_id(&parts.headers);
        let opaque_session = opaque_session_id(&parts.headers);
        if !self.inner.config.upstream_models.is_empty()
            && is_models_request(&parts.method, &parts.uri)
        {
            let response = self.serve_models_aggregated(endpoint_label, started).await;
            accounting.finish(
                &account,
                &Outcome::local(response.status(), "complete", started.elapsed()),
            );
            return response;
        }
        let Ok(raw_body) = to_bytes(inbound_body, MAX_REQUEST_BODY).await else {
            accounting.finish(
                &account,
                &Outcome::local(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request_too_large",
                    started.elapsed(),
                ),
            );
            return json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large or unreadable",
            );
        };
        let state_request =
            self.inner
                .decision_state_affinity
                .request(&parts.method, parts.uri.path(), &raw_body);
        let prepare_tokenizer_body = self.inner.tokenizer.wants_payload(endpoint, raw_body.len());
        if capture_shadow_soak && (!prepare_tokenizer_body || endpoint != Endpoint::Chat) {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "request is outside the exact-token capture window",
            );
        }
        let canary_assignment =
            self.inner
                .tokenizer
                .assign_canary(endpoint, prepare_tokenizer_body, opaque_session);
        let cache_salt = match self.inner.config.cache_isolation_mode {
            CacheIsolationMode::Off => {
                self.inner
                    .metrics
                    .cache_isolation_requests
                    .with_label_values(&["off"])
                    .inc();
                None
            }
            CacheIsolationMode::Principal
                if account.principal.as_ref() == crate::accounting::PRINCIPAL_ANONYMOUS =>
            {
                self.inner
                    .metrics
                    .cache_isolation_requests
                    .with_label_values(&["anonymous"])
                    .inc();
                None
            }
            CacheIsolationMode::Principal => {
                let outcome = if self.inner.config.cache_isolation_inject_salt {
                    "salted"
                } else {
                    "isolated"
                };
                self.inner
                    .metrics
                    .cache_isolation_requests
                    .with_label_values(&[outcome])
                    .inc();
                Some(derive_principal_cache_salt(
                    &self.inner.cache_salt_secret,
                    &account.principal,
                ))
            }
        };
        let mut prepared = PreparedRequest::with_options(
            endpoint,
            raw_body,
            self.inner.config.max_tokens_strip,
            &self.inner.router,
            prepare_tokenizer_body,
            |model| {
                self.inner
                    .model_aliases
                    .resolve_model(model, |m| self.is_model_healthy(m))
            },
            cache_salt.as_deref(),
            self.inner.config.cache_isolation_inject_salt,
        );
        if let RequestedModel::Named(model) = &prepared.requested_model {
            account.model = Some(model.clone());
        }
        let output_limit = prepared.output_limit;
        let decode_load_units = output_limit.decode_load_units(
            endpoint,
            self.inner.config.route_decode_load_unit_tokens,
            self.inner.config.route_decode_max_load_units,
        );
        let tokenizer_body = prepared.tokenizer_body.clone();
        let requested_profile = if endpoint == Endpoint::SystemOne {
            UpstreamApiProfile::SystemOne
        } else {
            UpstreamApiProfile::OpenAi
        };
        let mut eligible = self
            .inner
            .config
            .upstream_api_profiles
            .iter()
            .map(|profile| *profile == requested_profile)
            .collect::<Vec<_>>();
        let configured_model = if self.inner.config.upstream_models.is_empty() {
            None
        } else {
            let model = match &prepared.requested_model {
                RequestedModel::Named(model) => model,
                RequestedModel::Missing | RequestedModel::Invalid => {
                    self.record_error(
                        endpoint_label,
                        "model_required",
                        StatusCode::BAD_REQUEST,
                        started.elapsed(),
                    );
                    accounting.finish(
                        &account,
                        &Outcome::local(
                            StatusCode::BAD_REQUEST,
                            "model_required",
                            started.elapsed(),
                        ),
                    );
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "a valid model is required for this deployment",
                    );
                }
            };
            for (eligible, configured) in
                eligible.iter_mut().zip(&self.inner.config.upstream_models)
            {
                *eligible &= configured == model;
            }
            self.inner
                .config
                .upstream_models
                .iter()
                .find(|configured| *configured == model)
                .map(String::as_str)
        };
        let pre_route_tokens = if prepare_tokenizer_body && eligible.iter().any(|&allowed| allowed)
        {
            self.inner
                .tokenizer
                .prepare_pre_route(endpoint, tokenizer_body.as_ref())
                .await
        } else {
            None
        };
        // Score only the model's own replicas: the speculation baseline, the
        // horizon observation and the outcome must not come from a replica
        // this request can never be dispatched to. A mask with no eligible
        // upstream scores them all; `restrict_to` then rejects the request.
        let ramp_fractions = self
            .inner
            .warmup_admission
            .as_ref()
            .map(|warmup| warmup.ramp_fractions(self.inner.origin.elapsed()))
            .unwrap_or_default();
        for (index, &frac) in ramp_fractions.iter().enumerate() {
            self.inner
                .metrics
                .upstream_warmup_ramp_fraction
                .with_label_values(&[self.upstream_label(index)])
                .set(frac);
        }
        let adaptive_penalties =
            if self.inner.config.route_latency_model.mode == AdaptiveCostMode::Off {
                None
            } else {
                let inflight = self.inner.router.inflight_snapshot();
                let snapshot = self.inner.latency_model.snapshot(&inflight, &eligible);
                for (index, &err_rate) in snapshot.error_rate.iter().enumerate() {
                    let label = self.upstream_label(index);
                    self.inner
                        .metrics
                        .upstream_ewma_error_rate
                        .with_label_values(&[label])
                        .set(err_rate);
                    if let Some(cost_s) = snapshot.marginal_cost_s[index] {
                        self.inner
                            .metrics
                            .upstream_marginal_cost_seconds
                            .with_label_values(&[label])
                            .set(cost_s);
                    }
                }
                Some(snapshot)
            };
        let (
            mut approximate_decision,
            mut speculation_profile,
            mut affinity_horizon,
            mut route_extras,
        ) = prepared.route_profiled_with_runtime(
            &self.inner.router,
            endpoint,
            decode_load_units,
            &eligible,
            &ramp_fractions,
            adaptive_penalties.as_ref(),
        );
        // Cold-prefix / compaction-boundary model switch (Devin Fusion KV-economics
        // pattern): only switch models when the source model holds zero cached prefix
        // (`overlap_blocks == 0` — turn 1, context compaction resets, or cold eviction,
        // where a full prefill would already be paid anyway), keeping warm mid-session
        // turns pinned to their cached source model.
        let mut configured_model = configured_model;
        if let Some(src_model) = configured_model
            && let Some(target_model) = self.inner.config.model_compaction_routes.get(src_model)
        {
            if approximate_decision.overlap_blocks == 0 {
                if let Some(rewritten) = rewrite_model_in_body(&prepared.body, target_model) {
                    prepared.body = rewritten;
                    account.model = Some(target_model.clone());
                    configured_model = Some(target_model.as_str());
                    eligible = self
                        .inner
                        .config
                        .upstream_api_profiles
                        .iter()
                        .zip(&self.inner.config.upstream_models)
                        .map(|(profile, m)| *profile == requested_profile && m == target_model)
                        .collect();
                    let rerouted = prepared.route_profiled_with_runtime(
                        &self.inner.router,
                        endpoint,
                        decode_load_units,
                        &eligible,
                        &ramp_fractions,
                        adaptive_penalties.as_ref(),
                    );
                    approximate_decision = rerouted.0;
                    speculation_profile = rerouted.1;
                    affinity_horizon = rerouted.2;
                    route_extras = rerouted.3;
                    self.inner
                        .metrics
                        .model_compaction_routes
                        .with_label_values(&["switched"])
                        .inc();
                }
            } else {
                self.inner
                    .metrics
                    .model_compaction_routes
                    .with_label_values(&["kept_warm"])
                    .inc();
            }
        }
        if !approximate_decision.restrict_to(&eligible) {
            self.record_error(
                endpoint_label,
                "model_not_found",
                StatusCode::NOT_FOUND,
                started.elapsed(),
            );
            accounting.finish(
                &account,
                &Outcome::local(StatusCode::NOT_FOUND, "model_not_found", started.elapsed()),
            );
            return json_error(StatusCode::NOT_FOUND, "model not found for API profile");
        }
        // Confine a very long prompt to its model's lane, or under an
        // exclusive lane keep a short one off it, before any later stage
        // (session affinity, exact placement, single-flight) reads the
        // decision, so none of them can undo the split. An excluded short
        // prompt keeps the lane as a failover tail for the retry loop.
        let (long_prompt_lane, lane_failover) = long_prompt_lane::confine_with_failover(
            &mut approximate_decision,
            prepared.body.len(),
            self.inner.config.route_long_prompt_bytes,
            &self.inner.config.route_long_prompt_upstreams,
            self.inner.config.route_long_prompt_sharing,
        );
        self.inner
            .metrics
            .route_speculation_profile
            .with_label_values(&[
                self.inner.config.route_speculation_mode.label(),
                speculation_profile.preference.label(),
                speculation_profile.outcome.label(),
            ])
            .inc();
        self.record_affinity_horizon(affinity_horizon, &approximate_decision);
        let session_affinity =
            self.inner
                .session_affinity
                .observe(endpoint, opaque_session, &approximate_decision);
        let pending_shadow_source = if capture_shadow_soak {
            let Some(tokens) = &pre_route_tokens else {
                self.inner
                    .tokenizer
                    .record_shadow_soak_tokenizer_unavailable();
                return shadow_soak_retryable_error("tokenizer_unavailable");
            };
            match self
                .inner
                .tokenizer
                .prepare_shadow_soak_source(tokens, &approximate_decision)
            {
                Ok(source) => Some(source),
                Err(crate::shadow_soak::CaptureResult::AttestationChanged) => {
                    return shadow_soak_retryable_error("attestation_changed");
                }
                Err(result) => {
                    return json_error(StatusCode::SERVICE_UNAVAILABLE, result.label());
                }
            }
        } else {
            None
        };
        let mut decision = approximate_decision.clone();
        if let Some(tokens) = &pre_route_tokens {
            self.inner.tokenizer.route_pre_route(
                endpoint,
                tokens,
                prepared.body.len(),
                canary_assignment,
                &mut decision,
            );
        }
        decision.apply_request_load_floor(decode_load_units);
        let exact_route_snapshot =
            prepare_tokenizer_body.then(|| self.inner.tokenizer.capture_route(&decision));
        let fingerprints = if endpoint == Endpoint::Other {
            Vec::new()
        } else {
            prepared.fingerprints
        };
        // Keep conversations that each fill most of a replica's KV pool apart.
        // Run after exact pre-routing (so exact placement cannot pull a long
        // conversation onto a crowded replica) and hold an in-flight guard so
        // concurrent cold launches spread across replicas; PrefixSingleFlight
        // filters against this guard so it cannot undo anti-crowding.
        let (long_session, mut long_session_guard) = if endpoint == Endpoint::Other {
            (LongSessionObservation::off(), None)
        } else {
            self.inner.long_sessions.place_guarded(
                &mut decision,
                &fingerprints,
                std::time::Instant::now(),
            )
        };
        let (prefix_single_flight, mut prefix_single_flight_guard) =
            self.inner.prefix_single_flight.route_filtered(
                FlightScope::new(
                    configured_model,
                    requested_profile.label(),
                    long_prompt_lane.label(),
                ),
                &fingerprints,
                &mut decision,
                |target| {
                    self.inner.long_sessions.fits_candidate(
                        target,
                        &fingerprints,
                        long_session_guard.as_ref(),
                    )
                },
            );
        // State ownership is stronger than speculative-profile, exact-prefix,
        // long-session, and concurrent-prefix preferences. Apply it last so
        // none of those optional routing layers can move a saved-state request
        // away from the only replica known to own it.
        self.inner
            .decision_state_affinity
            .route(state_request, &mut decision);
        if let Some(guard) = long_session_guard.as_mut()
            && let Some(&chosen) = decision.candidates.first()
        {
            guard.retarget(chosen);
        }
        self.inner
            .metrics
            .route_prefix_single_flight
            .with_label_values(&[prefix_single_flight.mode, prefix_single_flight.outcome])
            .inc();
        let body = prepared.body;
        account.request_bytes = body.len();
        account.route_outcome = Some(decision.outcome.label());
        self.inner
            .metrics
            .request_bytes
            .with_label_values(&[endpoint_label])
            .observe(usize_to_f64(body.len()));
        self.inner.metrics.inflight.inc();
        let inflight_guard = InflightGuard(GaugeHandle(self.inner.metrics.inflight.clone()));
        // Recorded before dispatch so a parked replica resumes on the request
        // that arrives during an idle window, not one round trip later.
        self.observe_idle_drain_activity();

        self.record_decision(&decision);
        if route_extras.saturation != crate::router::SaturationOutcome::Off
            && let Some(&chosen) = decision.candidates.first()
        {
            self.inner
                .metrics
                .route_saturation
                .with_label_values(&[self.upstream_label(chosen), route_extras.saturation.label()])
                .inc();
        }
        if route_extras.p2c != crate::router::P2cOutcome::Off {
            self.inner
                .metrics
                .route_p2c
                .with_label_values(&[route_extras.p2c.label()])
                .inc();
        }
        if route_extras.adaptive_cost != crate::router::AdaptiveCostOutcome::Off {
            self.inner
                .metrics
                .route_adaptive_cost
                .with_label_values(&[
                    self.inner.config.route_latency_model.mode.label(),
                    route_extras.adaptive_cost.label(),
                ])
                .inc();
        }
        self.maybe_spawn_shadow_eval(
            endpoint,
            configured_model,
            &parts.method,
            &parts.uri,
            &parts.headers,
            &body,
        );
        self.record_long_prompt_lane(long_prompt_lane, &decision);
        self.record_long_session(long_session, &decision);
        let journal_sequence = self.inner.journal.start(
            request_id.as_deref(),
            endpoint_label,
            body.len(),
            &approximate_decision,
            &self.inner.config,
            RouteAnnotations {
                served_chosen: decision.candidate_state.first().map(|state| state.index),
                exact_canary: canary_assignment,
                session_affinity,
                output_limit,
                decode_load_units,
                prefix_single_flight,
                affinity_horizon,
                long_prompt_lane: long_prompt_lane.into(),
                long_session,
            },
        );

        // Carry each candidate's own reservation rather than re-deriving it in
        // the retry loop: a failover target must acquire and journal its own
        // units, never the originally selected candidate's.
        let mut serving_candidates = decision
            .candidates
            .iter()
            .filter_map(|candidate| {
                decision
                    .candidate_state
                    .iter()
                    .find(|state| state.index == *candidate)
                    .filter(|state| state.healthy)
                    .map(|state| (*candidate, state.request_load_units))
            })
            .collect::<Vec<_>>();
        // Exclusion protects latency, not availability: once every protected
        // replica has failed, an excluded short prompt may still reach the
        // lane. The tail follows the routed candidates and failover keeps it
        // there, so it is only tried after them. Its members were serving when
        // it was built; the restriction has since marked them non-serving in
        // the decision.
        let routed = serving_candidates.len();
        for upstream in lane_failover {
            if serving_candidates
                .iter()
                .all(|(candidate, _)| *candidate != upstream)
                && let Some(state) = decision
                    .candidate_state
                    .iter()
                    .find(|state| state.index == upstream)
            {
                serving_candidates.push((upstream, state.request_load_units));
            }
        }
        // Nothing is healthy. Shedding here converts a fleet that is merely
        // saturated — the state in which its readiness probes starve first —
        // into a total outage, so dispatch anyway: a busy engine still answers,
        // and a genuinely dead one fails this one request, which is no worse
        // than the 503 the caller would otherwise already have received.
        let failing_open = serving_candidates.is_empty();
        if failing_open {
            serving_candidates = self.fail_open_candidates(&decision);
        }
        let failover_tail = if failing_open {
            0
        } else {
            serving_candidates.len() - routed
        };
        // Across many nodes, trying every replica in turn can hold a request
        // through dozens of connect timeouts; the last attempt returns its
        // failure instead. The list is not truncated up front because a failure
        // reorders what remains.
        let attempt_limit = if failing_open {
            serving_candidates.len()
        } else {
            self.inner
                .config
                .route_max_attempts
                .unwrap_or(usize::MAX)
                .min(serving_candidates.len())
        };
        self.publish_fail_open(failing_open && !serving_candidates.is_empty());
        let mut last_error = None;
        let mut failover_reason = None;
        let mut selected = None;
        // `attempt_limit` bounds network dispatches, not list positions: a
        // candidate fenced between routing and dispatch (a concurrent probe or
        // park, or a DP sibling going down) is skipped without spending the
        // budget, so it can never turn healthy later candidates into a 503.
        let mut position = 0;
        let mut dispatches = 0;
        while position < serving_candidates.len() && dispatches < attempt_limit {
            let (candidate, units) = serving_candidates[position];
            let another_dispatch_allowed =
                dispatches + 1 < attempt_limit && position + 1 < serving_candidates.len();
            let url = upstream_url(&self.inner.config.upstreams[candidate], &parts.uri);
            let mut outbound =
                self.inner
                    .client
                    .request(parts.method.clone(), url)
                    .body(pin_dp_rank(
                        &body,
                        self.inner.config.upstream_dp_rank(candidate),
                    ));
            outbound = outbound.headers(filtered_headers(&parts.headers));
            let candidate_prefill_tokens = decision
                .candidate_state
                .iter()
                .find(|state| state.index == candidate)
                .map_or(route_extras.estimated_prefill_tokens, |state| {
                    self.inner
                        .router
                        .estimate_uncached_prefill_tokens(body.len(), state.overlap_blocks)
                });
            let Some(load) = self.acquire_for_dispatch_with_prefill(
                candidate,
                units,
                candidate_prefill_tokens,
                failing_open,
            ) else {
                failover_reason = failover_reason.or(Some("not_admitted"));
                position += 1;
                continue;
            };
            dispatches += 1;
            // Point the flight at this replica before the prefill starts, not
            // after the response arrives: state affinity or failover may have
            // moved the leader, and followers arriving during its prefill must
            // join the replica that is actually warming the prefix.
            if let Some(guard) = prefix_single_flight_guard.as_mut() {
                guard.retarget(candidate);
            }
            if let Some(guard) = long_session_guard.as_mut() {
                guard.retarget(candidate);
            }
            if failing_open {
                self.inner
                    .metrics
                    .route_fail_open_dispatches
                    .with_label_values(&[self.upstream_label(candidate)])
                    .inc();
            }
            match outbound.send().await {
                Ok(response)
                    if matches!(
                        response.status(),
                        StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE
                    ) && another_dispatch_allowed =>
                {
                    failover_reason = Some(if response.status() == StatusCode::BAD_GATEWAY {
                        "status_502"
                    } else {
                        "status_503"
                    });
                    self.inner.latency_model.record_error(candidate);
                    self.publish_upstream_health(candidate, false);
                    self.record_upstream_request(candidate, response.status());
                    drop(load);
                    self.fail_over_from(&mut serving_candidates, failover_tail, position, false);
                }
                // On the last allowed dispatch the 404 is the answer and is
                // forwarded; dropping it would surface as a spurious 503.
                Ok(response)
                    if response.status() == StatusCode::NOT_FOUND
                        && state_request.is_some_and(StateRequest::is_reuse)
                        && another_dispatch_allowed =>
                {
                    failover_reason = Some("state_not_found");
                    self.inner
                        .decision_state_affinity
                        .forget_not_found(state_request, candidate);
                    self.record_upstream_request(candidate, response.status());
                    drop(load);
                }
                Ok(response) => {
                    if position > 0 {
                        let from = serving_candidates[0].0;
                        let reason = failover_reason.unwrap_or("unknown");
                        tracing::warn!(from, to = candidate, reason, "upstream failover");
                        self.inner
                            .metrics
                            .upstream_failovers
                            .with_label_values(&[
                                self.upstream_label(from),
                                self.upstream_label(candidate),
                                reason,
                            ])
                            .inc();
                    }
                    selected = Some((candidate, response, load, units));
                    break;
                }
                Err(error) => {
                    let reason = upstream_error_reason(&error);
                    last_error = Some(reason);
                    failover_reason = Some(reason);
                    self.inner.latency_model.record_error(candidate);
                    self.publish_upstream_health(candidate, false);
                    drop(load);
                    self.fail_over_from(
                        &mut serving_candidates,
                        failover_tail,
                        position,
                        reason == "connect",
                    );
                }
            }
            position += 1;
        }

        let Some((upstream, response, load_guard, request_load_units)) = selected else {
            let reason = last_error.unwrap_or("no_healthy_upstream");
            let status = match reason {
                "timeout" => StatusCode::GATEWAY_TIMEOUT,
                "no_healthy_upstream" => StatusCode::SERVICE_UNAVAILABLE,
                _ => StatusCode::BAD_GATEWAY,
            };
            self.record_model_request_outcome(configured_model, "upstream_error");
            self.record_error(endpoint_label, reason, status, started.elapsed());
            accounting.finish(
                &account,
                &Outcome::local(status, "upstream_error", started.elapsed()),
            );
            self.inner.journal.finish(
                journal_sequence,
                request_id.as_deref(),
                started.elapsed(),
                None,
                None,
                "upstream_error",
                None,
                None,
                status.as_u16(),
                0,
                &Accumulator::default(),
            );
            drop(inflight_guard);
            return json_error(status, "upstream unavailable");
        };

        let status = response.status();
        if capture_shadow_soak
            && (upstream != approximate_decision.candidates[0] || !status.is_success())
        {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "capture source did not complete on its primary route",
            );
        }
        let pre_route_tokens = pre_route_tokens.map(|tokens| tokens.tokens);
        let is_models = is_models_request(&parts.method, &parts.uri) && status == StatusCode::OK;
        if is_models {
            let response = self
                .serve_models(
                    endpoint_label,
                    upstream,
                    response,
                    request_load_units,
                    load_guard,
                    inflight_guard,
                    prefix_single_flight_guard,
                    journal_sequence,
                    request_id,
                    started,
                )
                .await;
            accounting.finish(
                &account,
                &Outcome {
                    upstream: Some(upstream),
                    ..Outcome::local(response.status(), "complete", started.elapsed())
                },
            );
            return response;
        }

        let streaming = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.contains("text/event-stream"));
        let mut builder = Response::builder().status(status);
        copy_response_headers(
            builder.headers_mut().expect("response headers"),
            response.headers(),
        );
        builder
            .headers_mut()
            .expect("response headers")
            .insert("x-ramjet-upstream", upstream.into());

        let capture_collector = if status == StatusCode::OK {
            let model_name = account.model.as_deref().or_else(|| {
                self.inner
                    .config
                    .upstream_models
                    .get(upstream)
                    .map(String::as_str)
            });
            self.inner.traffic_capture.begin_request(
                endpoint,
                model_name,
                account.principal.as_ref(),
                &body,
                streaming,
            )
        } else {
            None
        };

        let (sender, receiver) = mpsc::channel(STREAM_BUFFER_CHUNKS);
        let proxy = self.clone();
        tokio::spawn(async move {
            proxy
                .relay(
                    sender,
                    response,
                    endpoint,
                    upstream,
                    status,
                    streaming,
                    fingerprints,
                    tokenizer_body,
                    pre_route_tokens,
                    prepare_tokenizer_body,
                    exact_route_snapshot,
                    decision,
                    pending_shadow_source,
                    state_request,
                    request_load_units,
                    decode_load_units,
                    load_guard,
                    inflight_guard,
                    prefix_single_flight_guard,
                    long_session_guard,
                    journal_sequence,
                    request_id,
                    started,
                    account,
                    capture_collector,
                )
                .await;
        });
        builder
            .body(Body::from_stream(ReceiverStream::new(receiver)))
            .expect("valid upstream response")
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn relay(
        &self,
        sender: mpsc::Sender<Result<Bytes, io::Error>>,
        response: reqwest::Response,
        endpoint: Endpoint,
        upstream: usize,
        status: StatusCode,
        streaming: bool,
        fingerprints: Vec<u64>,
        tokenizer_body: Option<Bytes>,
        pre_route_tokens: Option<ExactTokens>,
        tokenizer_selected: bool,
        exact_route_snapshot: Option<ExactRouteSnapshot>,
        decision: Decision,
        pending_shadow_source: Option<crate::shadow_soak::ShadowSoakSource>,
        state_request: Option<StateRequest>,
        request_load_units: usize,
        decode_load_units: usize,
        mut load_guard: RoutedLoad,
        _inflight_guard: InflightGuard,
        mut prefix_single_flight_guard: Option<PrefixSingleFlightGuard>,
        mut long_session_guard: Option<LongSessionGuard>,
        journal_sequence: Option<u64>,
        request_id: Option<String>,
        started: Instant,
        account: RequestAccount,
        mut capture_collector: Option<CaptureCollector>,
    ) {
        let endpoint_label = endpoint.label();
        let mut usage = Accumulator::default();
        let mut parse_buffer = Vec::new();
        let inspect = endpoint.is_generation() || state_request.is_some();
        let mut bytes_out = 0_usize;
        let mut first_byte = None;
        let mut first_token = None;
        let mut result = "complete";
        let mut stream = response.bytes_stream();
        loop {
            let item = tokio::select! {
                biased;
                () = sender.closed() => {
                    result = "client_disconnect";
                    self.inner
                        .metrics
                        .client_disconnects
                        .with_label_values(&[endpoint_label])
                        .inc();
                    break;
                }
                item = stream.next() => item,
            };
            let Some(item) = item else {
                break;
            };
            match item {
                Ok(chunk) => {
                    let received = started.elapsed();
                    first_byte.get_or_insert(received);
                    bytes_out += chunk.len();
                    if let Some(collector) = capture_collector.as_mut() {
                        collector.feed_chunk(&chunk);
                    }
                    let check_first = streaming && first_token.is_none();
                    if check_first {
                        feed_sse_chunk(&mut usage, &mut parse_buffer, &chunk);
                        if usage.generated {
                            first_token = Some(received);
                            if status == StatusCode::OK
                                && endpoint.is_generation()
                                && let Some(guard) = prefix_single_flight_guard.as_mut()
                            {
                                guard.mark_warm();
                            }
                            if self.inner.config.route_phase_aware_load {
                                // A generated token is the local, protocol-visible proof that
                                // prompt prefill has completed. Retain the bounded decode
                                // reservation while releasing only the size-weighted prefill
                                // reservation. This is
                                // a colocated accounting analogue of the phase separation studied
                                // by DistServe: https://arxiv.org/abs/2401.09670
                                load_guard.reduce_to(decode_load_units);
                            } else {
                                // Even without legacy phase-aware load units, release the
                                // uncapped prefill token reservation on the first streamed token
                                // so `sticky_until_saturated` reflects true prefill queue depth.
                                load_guard.release_prefill_tokens();
                            }
                        }
                    }
                    if sender.send(Ok(chunk.clone())).await.is_err() {
                        result = "client_disconnect";
                        self.inner
                            .metrics
                            .client_disconnects
                            .with_label_values(&[endpoint_label])
                            .inc();
                        break;
                    }
                    if streaming && !check_first {
                        feed_sse_chunk(&mut usage, &mut parse_buffer, &chunk);
                    } else if !streaming && inspect {
                        if bytes_out <= crate::usage::INSPECTION_LIMIT {
                            parse_buffer.extend_from_slice(&chunk);
                        } else {
                            parse_buffer.clear();
                        }
                    }
                }
                Err(error) => {
                    result = "upstream_read_error";
                    self.inner.latency_model.record_error(upstream);
                    let reason = upstream_error_reason(&error);
                    self.inner
                        .metrics
                        .upstream_errors
                        .with_label_values(&[endpoint_label, reason])
                        .inc();
                    let _ = sender.send(Err(io::Error::other(error))).await;
                    break;
                }
            }
        }
        if result == "complete" {
            if streaming {
                usage.feed_sse_line(&parse_buffer);
            } else if !parse_buffer.is_empty() {
                usage.feed_json(&parse_buffer);
            }
            if status.is_success() && !streaming {
                self.inner.decision_state_affinity.learn_response(
                    state_request,
                    upstream,
                    &parse_buffer,
                );
            }
            self.record_request(endpoint_label, status, streaming, started.elapsed());
            self.inner
                .metrics
                .response_bytes
                .with_label_values(&[endpoint_label])
                .observe(usize_to_f64(bytes_out));
            if let Some(ttft) = first_token.filter(|_| streaming) {
                self.inner
                    .metrics
                    .ttft
                    .with_label_values(&[endpoint_label])
                    .observe(ttft.as_secs_f64());
            }
            if status == StatusCode::OK && endpoint.is_generation() {
                if let Some(collector) = capture_collector.take() {
                    self.inner.traffic_capture.finish_request(
                        collector,
                        request_id.clone(),
                        upstream,
                        &usage,
                    );
                }
                if let Some(guard) = prefix_single_flight_guard.as_mut() {
                    guard.mark_warm();
                }
                self.record_usage(
                    endpoint_label,
                    upstream,
                    &usage,
                    started.elapsed(),
                    first_token,
                );
                self.inner
                    .router
                    .observe_served(upstream, &fingerprints, new_kv_tokens(&usage));
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let total_tokens = usage.prompt.unwrap_or(0.0).max(0.0) as u64
                    + usage.completion.unwrap_or(0.0).max(0.0) as u64;
                self.inner.latency_model.record_completion(
                    upstream,
                    load_guard.inflight_at_dispatch,
                    first_token,
                    started.elapsed(),
                    total_tokens,
                );
                self.observe_long_session(
                    upstream,
                    &fingerprints,
                    &usage,
                    long_session_guard.take(),
                );
                if tokenizer_selected && let Some(route_snapshot) = exact_route_snapshot {
                    self.inner.tokenizer.submit(
                        endpoint,
                        upstream,
                        tokenizer_body,
                        usage.cached.and_then(f64_to_usize),
                        route_snapshot,
                        pre_route_tokens,
                    );
                }
                if let Some(source) = pending_shadow_source {
                    let capture = self.inner.tokenizer.commit_shadow_soak(source);
                    if capture != crate::shadow_soak::CaptureResult::Accepted {
                        tracing::warn!(outcome = capture.label(), "shadow soak source rejected");
                    }
                }
            }
        }
        // Only a fully relayed inference response is serving evidence. Headers
        // followed by a dead stream, or a model listing, prove nothing about
        // the engine's ability to complete work.
        if result == "complete" && endpoint != Endpoint::Other {
            self.record_upstream_request(upstream, status);
        } else {
            self.count_upstream_request(upstream, status);
        }
        self.inner.accounting.finish(
            &account,
            &Outcome {
                status,
                result,
                upstream: Some(upstream),
                stream: streaming,
                usage: Some(&usage),
                first_token,
                elapsed: started.elapsed(),
                response_bytes: bytes_out,
            },
        );
        let outcome = match result {
            "client_disconnect" => "client_disconnect",
            "upstream_read_error" => "upstream_error",
            _ if status.is_server_error() => "upstream_error",
            _ => "complete",
        };
        self.record_model_request_outcome(
            self.inner
                .config
                .upstream_models
                .get(upstream)
                .map(String::as_str),
            outcome,
        );
        self.inner.journal.finish(
            journal_sequence,
            request_id.as_deref(),
            started.elapsed(),
            first_byte,
            first_token,
            result,
            Some(upstream),
            Some(request_load_units),
            status.as_u16(),
            bytes_out,
            &usage,
        );
        tracing::debug!(
            endpoint = endpoint_label,
            status = status.as_u16(),
            upstream,
            outcome = decision.outcome.label(),
            overlap = decision.overlap_blocks,
            total_blocks = decision.total_blocks,
            affinity = decision.affinity_blocks,
            load_units = decision.load_units,
            content_chars = usage.content_chars,
            reasoning_chars = usage.reasoning_chars,
            tool_call_deltas = usage.tool_call_deltas,
            result,
            "request complete"
        );
    }

    /// Fan out model discovery only when explicit per-upstream ownership is
    /// configured. Each engine's advertised record must match its configured
    /// ID; unexpected aliases are not exposed and cannot become routing
    /// authority. Replica duplicates collapse to one stable model entry.
    async fn serve_models_aggregated(&self, endpoint: &str, started: Instant) -> Response<Body> {
        let openai_upstreams = self
            .inner
            .config
            .upstream_api_profiles
            .iter()
            .enumerate()
            .filter_map(|(upstream, profile)| {
                (*profile == UpstreamApiProfile::OpenAi).then_some(upstream)
            })
            .collect::<Vec<_>>();
        let results = futures_util::stream::iter(openai_upstreams)
            .map(|upstream| async move {
                let result = self.fetch_configured_model(upstream).await;
                (upstream, result)
            })
            .buffer_unordered(MAX_CONCURRENT_UPSTREAM_PROBES)
            .collect::<Vec<_>>()
            .await;
        let mut models = BTreeMap::new();
        for (upstream, result) in results {
            match result {
                Ok(model) => {
                    let id = self.inner.config.upstream_models[upstream].clone();
                    models.entry(id).or_insert(model);
                    self.count_upstream_request(upstream, StatusCode::OK);
                }
                Err(reason) => {
                    self.inner
                        .metrics
                        .upstream_errors
                        .with_label_values(&[endpoint, reason])
                        .inc();
                    tracing::warn!(upstream, reason, "model discovery source unavailable");
                }
            }
        }
        if models.is_empty() {
            self.record_error(
                endpoint,
                "models_unavailable",
                StatusCode::BAD_GATEWAY,
                started.elapsed(),
            );
            return json_error(StatusCode::BAD_GATEWAY, "model discovery unavailable");
        }
        let discovered: BTreeSet<String> = models.keys().cloned().collect();
        for (alias, target) in self
            .inner
            .model_aliases
            .effective_aliases_for_discovery(&discovered)
        {
            if let Some(mut model) = models.get(&target).cloned() {
                model["id"] = Value::String(alias.clone());
                models.insert(alias, model);
            }
        }
        let encoded = serde_json::to_vec(&ModelListResponse {
            object: "list",
            data: models.into_values().collect(),
        })
        .unwrap_or_else(|_| br#"{"object":"list","data":[]}"#.to_vec());
        let body =
            shims::shrink_advertised_context(&encoded, self.inner.config.advertise_ctx_margin);
        self.record_request(endpoint, StatusCode::OK, false, started.elapsed());
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("valid combined model response")
    }

    async fn fetch_configured_model(&self, upstream: usize) -> Result<Value, &'static str> {
        let expected = self
            .inner
            .config
            .upstream_models
            .get(upstream)
            .ok_or("configuration")?;
        let uri = Uri::from_static("/v1/models");
        let url = upstream_url(&self.inner.config.upstreams[upstream], &uri);
        let mut request = self.inner.client.get(url).timeout(Duration::from_secs(5));
        if let Some(token) = &self.inner.config.upstream_token {
            request = request.bearer_auth(token);
        }
        let response = request
            .send()
            .await
            .map_err(|error| upstream_error_reason(&error))?;
        if response.status() != StatusCode::OK {
            self.inner
                .metrics
                .upstream_requests
                .with_label_values(&[self.upstream_label(upstream), response.status().as_str()])
                .inc();
            return Err("http");
        }
        if response
            .content_length()
            .is_some_and(|size| size > MAX_PROBE_BODY as u64)
        {
            return Err("response_too_large");
        }
        let body = response
            .bytes()
            .await
            .map_err(|error| upstream_error_reason(&error))?;
        if body.len() > MAX_PROBE_BODY {
            return Err("response_too_large");
        }
        advertised_model(&body, expected).ok_or("model_mismatch")
    }

    #[allow(clippy::too_many_arguments)]
    async fn serve_models(
        &self,
        endpoint: &str,
        upstream: usize,
        response: reqwest::Response,
        request_load_units: usize,
        _load_guard: RoutedLoad,
        _inflight_guard: InflightGuard,
        _prefix_single_flight_guard: Option<PrefixSingleFlightGuard>,
        journal_sequence: Option<u64>,
        request_id: Option<String>,
        started: Instant,
    ) -> Response<Body> {
        match response.bytes().await {
            Ok(bytes) => {
                let result = shims::shrink_advertised_context(
                    &bytes,
                    self.inner.config.advertise_ctx_margin,
                );
                self.record_request(endpoint, StatusCode::OK, false, started.elapsed());
                self.count_upstream_request(upstream, StatusCode::OK);
                self.inner.journal.finish(
                    journal_sequence,
                    request_id.as_deref(),
                    started.elapsed(),
                    Some(started.elapsed()),
                    None,
                    "complete",
                    Some(upstream),
                    Some(request_load_units),
                    200,
                    result.len(),
                    &Accumulator::default(),
                );
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .header("x-ramjet-upstream", upstream)
                    .body(Body::from(result))
                    .expect("valid model response")
            }
            Err(error) => {
                let reason = upstream_error_reason(&error);
                self.record_error(endpoint, reason, StatusCode::BAD_GATEWAY, started.elapsed());
                json_error(StatusCode::BAD_GATEWAY, "upstream unavailable")
            }
        }
    }

    /// Candidates a request may still be dispatched to once every upstream is
    /// marked down, in the router's own preference order and bounded by
    /// [`FAIL_OPEN_MAX_ATTEMPTS`].
    fn fail_open_candidates(&self, decision: &Decision) -> Vec<(usize, usize)> {
        decision
            .candidates
            .iter()
            .filter_map(|candidate| {
                decision
                    .candidate_state
                    .iter()
                    .find(|state| state.index == *candidate)
                    .filter(|state| self.may_fail_open(state.index))
                    .map(|state| (*candidate, state.request_load_units))
            })
            .take(FAIL_OPEN_MAX_ATTEMPTS)
            .collect()
    }

    /// Whether a replica that is currently marked down may nevertheless be
    /// dispatched to when nothing is healthy.
    ///
    /// Only probe-derived health may be overridden. A `DSpark` quarantine, an
    /// unmet compatibility admission, and an idle-drain park are deliberate
    /// fences backed by their own evidence: failing open past them would serve
    /// from a replica this process has already decided must not serve, which is
    /// a correctness or safety regression rather than an availability trade.
    fn may_fail_open(&self, upstream: usize) -> bool {
        if self.inner.router.drained(upstream) {
            return false;
        }
        if self
            .inner
            .dspark_guards
            .get(upstream)
            .is_none_or(|guard| guard.status().quarantined)
        {
            return false;
        }
        if self.inner.config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility
            && self.inner.tokenizer.compatibility_attested(upstream) != Some(true)
        {
            return false;
        }
        true
    }

    /// Publishes the fail-open gauge and logs only the transitions, so a
    /// saturated fleet cannot turn one incident into a request-rate log flood.
    ///
    /// This is deliberately a separate series from `ramjet_upstream_up`:
    /// dashboards must keep reading that gauge as "this upstream passed its
    /// admission probe", and a fail-open interval is exactly the case where it
    /// reads zero while traffic is still being served.
    fn publish_fail_open(&self, failing_open: bool) {
        if self
            .inner
            .failing_open
            .swap(failing_open, AtomicOrdering::Relaxed)
            == failing_open
        {
            return;
        }
        self.inner
            .metrics
            .route_fail_open
            .set(f64::from(failing_open));
        if failing_open {
            tracing::warn!(
                upstreams = self.inner.config.upstreams.len(),
                "no upstream is healthy; failing open and dispatching anyway"
            );
        } else {
            tracing::info!("a healthy upstream is available again; fail-open routing ended");
        }
    }

    fn acquire_for_dispatch_with_prefill(
        &self,
        upstream: usize,
        units: usize,
        prefill_tokens: usize,
        failing_open: bool,
    ) -> Option<RoutedLoad> {
        let (guard, counts) = self.inner.router.acquire_gated_with_prefill(
            upstream,
            units,
            prefill_tokens,
            !failing_open,
        )?;
        let load = RoutedLoad {
            guard,
            inner: Arc::clone(&self.inner),
            upstream,
            inflight_at_dispatch: counts.0,
        };
        load.publish(counts);
        Some(load)
    }

    #[allow(clippy::too_many_lines)]
    fn maybe_spawn_shadow_eval(
        &self,
        endpoint: Endpoint,
        source_model: Option<&str>,
        method: &Method,
        uri: &Uri,
        headers: &HeaderMap,
        body: &Bytes,
    ) {
        let cfg = &self.inner.config.shadow_eval;
        if !cfg.enabled() || !endpoint.is_generation() {
            return;
        }
        let Some(target_model) = cfg.target_model.as_deref() else {
            return;
        };
        let Some(src) = source_model else {
            return;
        };
        if src == target_model {
            return;
        }
        // Deterministic fractional sampling using a golden-ratio Weyl sequence.
        let seq = self
            .inner
            .shadow_eval_counter
            .fetch_add(1, AtomicOrdering::Relaxed);
        #[allow(clippy::cast_precision_loss)]
        let u = ((seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)) as f64) / (u64::MAX as f64);
        if u >= cfg.sample_rate {
            return;
        }
        let Ok(permit) = Arc::clone(&self.inner.shadow_eval_sem).try_acquire_owned() else {
            self.inner
                .metrics
                .shadow_eval
                .with_label_values(&[src, target_model, "shed_concurrency"])
                .inc();
            return;
        };
        let Some(shadow_body) = rewrite_model_in_body(body, target_model) else {
            return;
        };
        let target_upstream = self
            .inner
            .config
            .upstream_models
            .iter()
            .enumerate()
            .find(|(idx, model)| {
                model.as_str() == target_model
                    && self.inner.router.state(*idx).is_some_and(|s| s.3)
                    && !self.inner.router.drained(*idx)
            })
            .map(|(idx, _)| idx);
        let Some(target_idx) = target_upstream else {
            self.inner
                .metrics
                .shadow_eval
                .with_label_values(&[src, target_model, "no_healthy_target"])
                .inc();
            return;
        };
        let url = upstream_url(&self.inner.config.upstreams[target_idx], uri);
        let req_headers = filtered_headers(headers);
        let method = method.clone();
        let client = self.inner.client.clone();
        let metrics = Arc::clone(&self.inner.metrics);
        let src_owned = src.to_owned();
        let target_owned = target_model.to_owned();
        let dp_rank = self.inner.config.upstream_dp_rank(target_idx);
        let est_prefill = self
            .inner
            .router
            .estimate_uncached_prefill_tokens(shadow_body.len(), 0);
        let Some(mut load_guard) =
            self.acquire_for_dispatch_with_prefill(target_idx, 1, est_prefill, false)
        else {
            metrics
                .shadow_eval
                .with_label_values(&[&src_owned, &target_owned, "not_admitted"])
                .inc();
            return;
        };
        tokio::spawn(async move {
            let _permit = permit;
            let started = Instant::now();
            let outbound = client
                .request(method, url)
                .headers(req_headers)
                .body(pin_dp_rank(&shadow_body, dp_rank));
            match tokio::time::timeout(Duration::from_mins(1), outbound.send()).await {
                Ok(Ok(mut resp)) => {
                    let status = resp.status();
                    let first = resp.chunk().await;
                    load_guard.release_prefill_tokens();
                    let ttft = started.elapsed().as_secs_f64();
                    if status.is_success() && first.is_ok() {
                        metrics
                            .shadow_eval
                            .with_label_values(&[&src_owned, &target_owned, "ok"])
                            .inc();
                        metrics
                            .shadow_eval_ttft
                            .with_label_values(&[&target_owned])
                            .observe(ttft);
                    } else {
                        metrics
                            .shadow_eval
                            .with_label_values(&[&src_owned, &target_owned, "http_error"])
                            .inc();
                    }
                }
                Ok(Err(_)) => {
                    metrics
                        .shadow_eval
                        .with_label_values(&[&src_owned, &target_owned, "transport_error"])
                        .inc();
                }
                Err(_) => {
                    metrics
                        .shadow_eval
                        .with_label_values(&[&src_owned, &target_owned, "timeout"])
                        .inc();
                }
            }
            drop(load_guard);
        });
    }

    /// Publishes the horizon effect of one approximate decision. Observation
    /// only: nothing here feeds back into placement.
    fn record_affinity_horizon(
        &self,
        observation: crate::affinity_horizon::AffinityHorizonObservation,
        decision: &Decision,
    ) {
        self.inner
            .metrics
            .route_affinity_horizon
            .with_label_values(&[observation.mode, observation.outcome])
            .inc();
        for candidate in &decision.candidate_state {
            let horizon = candidate.horizon_ms.map_or(f64::INFINITY, |horizon_ms| {
                #[allow(clippy::cast_precision_loss)]
                let seconds = horizon_ms as f64 / 1_000.0;
                seconds
            });
            // Same label value as `ramjet_upstream_up` and the load gauges so
            // dashboards can join the horizon to a replica's other series.
            self.inner
                .metrics
                .route_affinity_horizon_seconds
                .with_label_values(&[self.upstream_label(candidate.index)])
                .set(horizon);
        }
        if decision.total_blocks > 0
            && let Some(chosen) = decision.candidate_state.first()
        {
            self.inner
                .metrics
                .route_stale_overlap
                .observe(usize_to_f64(chosen.stale_blocks));
        }
    }

    fn record_decision(&self, decision: &Decision) {
        self.inner
            .metrics
            .route_decisions
            .with_label_values(&[decision.outcome.label()])
            .inc();
        if decision.total_blocks > 0 {
            self.inner
                .metrics
                .route_overlap
                .observe(usize_to_f64(decision.overlap_blocks));
            self.inner
                .metrics
                .route_affinity
                .observe(usize_to_f64(decision.affinity_blocks));
        }
    }

    fn record_request(&self, endpoint: &str, status: StatusCode, stream: bool, elapsed: Duration) {
        self.inner
            .metrics
            .requests
            .with_label_values(&[
                endpoint,
                status.as_str(),
                if stream { "true" } else { "false" },
            ])
            .inc();
        self.inner
            .metrics
            .duration
            .with_label_values(&[endpoint])
            .observe(elapsed.as_secs_f64());
    }

    fn record_error(&self, endpoint: &str, reason: &str, status: StatusCode, elapsed: Duration) {
        self.inner
            .metrics
            .upstream_errors
            .with_label_values(&[endpoint, reason])
            .inc();
        self.inner
            .metrics
            .requests
            .with_label_values(&[endpoint, status.as_str(), "unknown"])
            .inc();
        self.inner
            .metrics
            .duration
            .with_label_values(&[endpoint])
            .observe(elapsed.as_secs_f64());
    }

    fn record_model_usage(&self, model: &str, usage: &Accumulator) {
        self.inner
            .metrics
            .model_requests
            .with_label_values(&[model])
            .inc();
        if let Some(value) = usage.prompt {
            self.inner
                .metrics
                .model_prompt_tokens
                .with_label_values(&[model])
                .inc_by(value);
        }
        if let Some(value) = usage.cached {
            self.inner
                .metrics
                .model_cached_tokens
                .with_label_values(&[model])
                .inc_by(value);
        }
        if let Some(value) = usage.completion {
            self.inner
                .metrics
                .model_completion_tokens
                .with_label_values(&[model])
                .inc_by(value);
        }
    }

    fn record_model_request_outcome(&self, model: Option<&str>, outcome: &str) {
        if let Some(model) = model {
            self.inner
                .metrics
                .model_request_outcomes
                .with_label_values(&[model, outcome])
                .inc();
        }
    }

    fn record_usage(
        &self,
        endpoint: &str,
        upstream: usize,
        usage: &Accumulator,
        elapsed: Duration,
        first_token: Option<Duration>,
    ) {
        if let Some(model) = self.inner.config.upstream_models.get(upstream) {
            self.record_model_usage(model, usage);
        }
        let cache_outcome = usage.cache_outcome();
        self.inner
            .metrics
            .cache_requests
            .with_label_values(&[endpoint, cache_outcome])
            .inc();
        if let Some(first_token) = first_token {
            self.inner
                .metrics
                .cache_ttft
                .with_label_values(&[endpoint, cache_outcome])
                .observe(first_token.as_secs_f64());
        }
        if usage.prompt.is_none() && usage.completion.is_none() {
            self.inner
                .metrics
                .parse_failures
                .with_label_values(&[endpoint])
                .inc();
        }
        if let Some(value) = usage.prompt {
            self.inner
                .metrics
                .prompt_tokens
                .with_label_values(&[endpoint])
                .inc_by(value);
            self.inner
                .metrics
                .context_size
                .with_label_values(&[endpoint])
                .observe(value);
        }
        if let Some(value) = usage.cached {
            self.inner
                .metrics
                .cached_tokens
                .with_label_values(&[endpoint])
                .inc_by(value);
        }
        if let Some(value) = usage.completion {
            self.inner
                .metrics
                .completion_tokens
                .with_label_values(&[endpoint])
                .inc_by(value);
            self.inner
                .metrics
                .output_size
                .with_label_values(&[endpoint])
                .observe(value);
            if let Some(first) = first_token {
                let decode = elapsed.saturating_sub(first);
                if decode > Duration::from_millis(500) && value > 8.0 {
                    self.inner
                        .metrics
                        .decode_tps
                        .with_label_values(&[endpoint])
                        .observe(value / decode.as_secs_f64());
                    self.inner
                        .metrics
                        .tpot
                        .with_label_values(&[endpoint])
                        .observe(decode.as_secs_f64() / (value - 1.0).max(1.0));
                }
            }
        }
        self.inner
            .metrics
            .finish_reasons
            .with_label_values(&[endpoint, shims::finish_reason(&usage.finish_reason)])
            .inc();
    }

    fn record_upstream_request(&self, upstream: usize, status: StatusCode) {
        self.count_upstream_request(upstream, status);
        // Only a 2xx response is serving-success evidence: 5xx indicates a
        // shedding or failing engine, and 4xx (e.g. 400/401/404/429 or a
        // model-mismatch 404) does not prove the engine can serve valid
        // inference traffic and must not restore an unhealthy replica or
        // bypass warmup admission.
        if status.is_success() {
            self.note_upstream_serving_success(upstream);
        }
    }

    /// Counts an upstream answer without admitting it as serving evidence:
    /// model discovery and incomplete responses prove the HTTP frontend is up,
    /// not that the engine can complete inference.
    fn count_upstream_request(&self, upstream: usize, status: StatusCode) {
        let label = self.upstream_label(upstream);
        self.inner
            .metrics
            .upstream_requests
            .with_label_values(&[label, status.as_str()])
            .inc();
    }

    /// Counts requests governed by a long-prompt lane against the upstream
    /// the router selected for them. Below-threshold and lane-less requests
    /// are not recorded, so the series stays proportional to long prompts.
    ///
    /// Short prompts kept off an `exclusive` lane are counted separately, so
    /// neither series changes meaning when exclusion is switched on.
    fn record_long_session(&self, observation: LongSessionObservation, decision: &Decision) {
        if !observation.counted() {
            return;
        }
        let Some(&upstream) = decision.candidates.first() else {
            return;
        };
        self.inner
            .metrics
            .route_long_session
            .with_label_values(&[self.upstream_label(upstream), observation.outcome])
            .inc();
    }

    /// Records a completed long conversation and drops the prefix-index blocks
    /// of conversations the KV capacity model now considers evicted.
    fn observe_long_session(
        &self,
        upstream: usize,
        fingerprints: &[u64],
        usage: &Accumulator,
        guard: Option<LongSessionGuard>,
    ) {
        let tokens = |value: Option<f64>| {
            value
                .filter(|value| value.is_finite() && *value >= 0.0)
                .map(|value| {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let tokens = value.round() as u64;
                    tokens
                })
        };
        let evicted = self.inner.long_sessions.finish_served(
            upstream,
            fingerprints,
            tokens(usage.prompt),
            tokens(usage.cached),
            std::time::Instant::now(),
            guard,
        );
        for evicted in &evicted {
            self.inner.router.forget(
                evicted.upstream,
                &evicted.fingerprints,
                evicted.served_before,
            );
        }
        if !self.inner.config.route_long_session.enabled() {
            return;
        }
        for (index, resident) in self
            .inner
            .long_sessions
            .resident_tokens()
            .iter()
            .enumerate()
        {
            #[allow(clippy::cast_precision_loss)]
            self.inner
                .metrics
                .route_long_session_resident_tokens
                .with_label_values(&[self.upstream_label(index)])
                .set(*resident as f64);
        }
    }

    fn record_long_prompt_lane(&self, outcome: LongPromptLaneOutcome, decision: &Decision) {
        let counter = if outcome.counted() {
            &self.inner.metrics.route_long_prompt
        } else if outcome.short_counted() {
            &self.inner.metrics.route_long_prompt_short
        } else {
            return;
        };
        let Some(&upstream) = decision.candidates.first() else {
            return;
        };
        counter
            .with_label_values(&[self.upstream_label(upstream), outcome.label()])
            .inc();
    }

    /// After the candidate at `failed` fails, tries replicas on other nodes
    /// before any sharing the failed one's node: a machine that has dropped
    /// off the network takes every replica and DP rank on it down together,
    /// and a bounded attempt budget must not be spent on them. When the
    /// engine refused the connection outright, every upstream sharing its URL
    /// (its other DP ranks) is marked down as well.
    ///
    /// The last `tail` candidates are a failover tail (an exclusive lane's
    /// members) and stay behind every routed candidate whatever their node.
    fn fail_over_from(
        &self,
        candidates: &mut [(usize, usize)],
        tail: usize,
        failed: usize,
        engine_unreachable: bool,
    ) {
        let config = &self.inner.config;
        let upstream = candidates[failed].0;
        if engine_unreachable {
            for (sibling, url) in config.upstreams.iter().enumerate() {
                if sibling != upstream && *url == config.upstreams[upstream] {
                    self.publish_upstream_health(sibling, false);
                }
            }
        }
        let node = config.upstream_node(upstream);
        let same_node = |(candidate, _): &(usize, usize)| config.upstream_node(*candidate) == node;
        let tail_start = (candidates.len() - tail).max(failed + 1);
        candidates[failed + 1..tail_start].sort_by_key(same_node);
        candidates[tail_start..].sort_by_key(same_node);
    }

    fn upstream_label(&self, upstream: usize) -> &str {
        &self.inner.upstream_labels[upstream]
    }

    pub async fn probe_loop(self) {
        let mut interval = tokio::time::interval(Duration::from_secs(15));
        loop {
            interval.tick().await;
            self.probe_round().await;
        }
    }

    /// Periodically re-evaluates the idle-drain policy and publishes its
    /// conclusions. Returns immediately when the policy is disabled.
    pub async fn idle_drain_loop(self) {
        if self.inner.idle_drain.is_none() {
            return;
        }
        let mut interval = dspark_poll_interval(Duration::from_secs(
            u64::try_from(self.inner.config.idle_drain_interval_seconds).unwrap_or(u64::MAX),
        ));
        loop {
            interval.tick().await;
            self.idle_drain_round().await;
        }
    }

    /// Records that the fleet served a request, resuming any parked replica on
    /// the next evaluation.
    fn observe_idle_drain_activity(&self) {
        if let Some(state) = self.inner.idle_drain.as_ref() {
            let mut policy = state.policy.lock();
            let now_ms = state.now_ms().max(policy.last_tick_ms());
            policy.observe_activity(now_ms);
        }
    }

    /// One evaluation: sample every upstream, tick the policy, then apply the
    /// result to routing and telemetry.
    async fn idle_drain_round(&self) {
        let Some(state) = self.inner.idle_drain.as_ref() else {
            return;
        };
        let observations = self.idle_drain_observations();
        let now_ms = state.now_ms();
        let decision = state.policy.lock().tick(now_ms, &observations);
        self.publish_idle_drain(&decision);
        // Published every round, including in observe mode where nothing is
        // actuated. A gauge that only appears once the actuator has run would
        // make "every replica is awake" indistinguishable from "this build
        // does not export the series", which is exactly the question an
        // observe-mode soak is asking.
        self.publish_park_state();
        self.converge_engine_parking(&decision).await;
    }

    /// Samples every upstream for the idle-drain policy. A replica whose
    /// engine is not awake is fenced from routing whatever the policy intends,
    /// so it is reported as intended capacity, not serving capacity.
    fn idle_drain_observations(&self) -> Vec<UpstreamObservation> {
        (0..self.inner.config.upstreams.len())
            .map(|upstream| {
                let (inflight, _, _, healthy) = self
                    .inner
                    .router
                    .state(upstream)
                    .unwrap_or((0, 0, 0, false));
                UpstreamObservation {
                    healthy,
                    inflight,
                    awake: self.park_state(upstream) == ParkState::Awake,
                }
            })
            .collect()
    }

    /// Forgets the cache-locality model of a replica whose engine discarded
    /// its KV cache. vLLM sleep drops the KV cache at every level, so on wake
    /// the replica is cold; keeping its prefix index, fill horizon, and long-
    /// session residents would steer warm sessions into a cold engine.
    fn invalidate_engine_cache(&self, upstream: usize) {
        self.inner.router.invalidate_cache(upstream);
        self.inner.long_sessions.invalidate(upstream);
    }

    /// Applies completed park actuation results to local park state, lifetime
    /// slot tracking, unsupported-endpoint tracking, cache invalidation, and
    /// telemetry.
    fn apply_park_results(
        &self,
        state: &IdleDrainState,
        results: Vec<(usize, ParkAction, ParkActuationOutcome)>,
    ) {
        let mut cache_invalidations = Vec::new();
        let mut unsupported_upstreams = Vec::new();
        let mut records = Vec::with_capacity(results.len());
        {
            let mut park = state.park.lock();
            let mut allocated = state.allocated_slots.lock();
            let mut unsupported = state.sleep_unsupported.lock();
            for (upstream, action, outcome) in results {
                match outcome {
                    ParkActuationOutcome::State(next_state) => {
                        park[upstream] = next_state;
                        if next_state == ParkState::Parked {
                            allocated[upstream] = true;
                        }
                        // Any issued sleep may have taken effect even if its
                        // response was lost, and a reconciliation that finds
                        // the engine asleep proves its KV cache is gone.
                        if action == ParkAction::Sleep || next_state == ParkState::Parked {
                            cache_invalidations.push(upstream);
                        }
                    }
                    ParkActuationOutcome::Unsupported => {
                        park[upstream] = ParkState::Awake;
                        unsupported[upstream] = true;
                        unsupported_upstreams.push(upstream);
                    }
                }
                records.push((upstream, action, outcome));
            }
        }
        for upstream in cache_invalidations {
            self.invalidate_engine_cache(upstream);
        }
        if !unsupported_upstreams.is_empty() {
            let mut policy = state.policy.lock();
            for upstream in unsupported_upstreams {
                policy.set_parkable(upstream, false);
            }
        }
        for (upstream, action, outcome) in records {
            let label = self.upstream_label(upstream);
            self.inner
                .metrics
                .engine_park_actions
                .with_label_values(&[label, action.label(), outcome.label()])
                .inc();
            if outcome == ParkActuationOutcome::Unsupported {
                tracing::warn!(
                    upstream,
                    action = action.label(),
                    "engine sleep endpoint unsupported; leaving replica awake and non-parkable"
                );
            } else {
                tracing::info!(
                    upstream,
                    action = action.label(),
                    state = outcome.label(),
                    level = self.inner.config.engine_park.level.label(),
                    "engine park actuation"
                );
            }
        }
    }

    /// Re-evaluates the idle-drain policy with fresh observations and a
    /// monotonic clock after an async actuation pass, and publishes both the
    /// fresh decision and park state.
    fn refresh_idle_drain_after_actuation(&self, state: &IdleDrainState) -> IdleDrainDecision {
        let observations = self.idle_drain_observations();
        let decision = {
            let mut policy = state.policy.lock();
            let now_ms = state
                .now_ms()
                .max(policy.last_tick_ms())
                .max(policy.last_activity_ms());
            policy.tick(now_ms, &observations)
        };
        self.publish_idle_drain(&decision);
        self.publish_park_state();
        decision
    }

    /// Converges each engine onto the policy's intent with vLLM sleep mode.
    ///
    /// Actuations run concurrently because a wake is a host-to-device copy of
    /// the whole model and a sleep is not instant either; serialising them
    /// would make a fleet-wide resume take the sum of its transfers. They are
    /// still bounded: one action per upstream per round, and the plan itself
    /// caps how many distinct replicas may ever allocate host-RAM offload slots.
    async fn converge_engine_parking(&self, decision: &IdleDrainDecision) {
        let config = self.inner.config.engine_park;
        // Observe advances the state machine and publishes intent, but must
        // never mutate an engine: its whole purpose is to be consequence-free.
        if !config.actuator.actuates() || !self.inner.config.idle_drain.mode.fences_routing() {
            return;
        }
        let Some(state) = self.inner.idle_drain.as_ref() else {
            return;
        };
        let actions = {
            let mut park = state.park.lock();
            let allocated = state.allocated_slots.lock();
            let unsupported = state.sleep_unsupported.lock();
            let actions = plan_parking(
                &decision.upstreams,
                &park,
                &allocated,
                &unsupported,
                &config,
            );
            // Publish the in-flight state before issuing anything. A sleep that
            // is about to be sent must already fence its replica, because the
            // engine may act on it before this process learns the call succeeded.
            for (upstream, action) in actions.iter().enumerate() {
                match action {
                    Some(ParkAction::Sleep) => park[upstream] = ParkState::Parking,
                    Some(ParkAction::Wake) => park[upstream] = ParkState::Waking,
                    Some(ParkAction::Reconcile) | None => {}
                }
            }
            actions
        };
        self.apply_park_fences(decision);
        self.publish_park_state();

        let pending = actions
            .iter()
            .enumerate()
            .filter_map(|(upstream, action)| action.map(|action| (upstream, action)))
            .map(|(upstream, action)| async move {
                (upstream, action, self.actuate_park(upstream, action).await)
            })
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return;
        }
        let results = futures::future::join_all(pending).await;
        self.apply_park_results(state, results);

        // Re-evaluate idle-drain with fresh observations rather than re-applying
        // the stale pre-await `decision`: activity or health changes may have
        // arrived while sleep/wake calls were in flight.
        let fresh_decision = self.refresh_idle_drain_after_actuation(state);

        // If traffic arrived while a replica was going to sleep, issue one
        // bounded follow-up wake pass immediately rather than leaving the
        // replica parked until the next idle-drain interval.
        let wakes = {
            let mut park = state.park.lock();
            let allocated = state.allocated_slots.lock();
            let unsupported = state.sleep_unsupported.lock();
            let planned = plan_parking(
                &fresh_decision.upstreams,
                &park,
                &allocated,
                &unsupported,
                &config,
            );
            let mut wakes = Vec::new();
            for (upstream, action) in planned.into_iter().enumerate() {
                if action == Some(ParkAction::Wake) {
                    park[upstream] = ParkState::Waking;
                    wakes.push(upstream);
                }
            }
            wakes
        };
        if wakes.is_empty() {
            return;
        }
        self.apply_park_fences(&fresh_decision);
        self.publish_park_state();

        let wake_results =
            futures::future::join_all(wakes.into_iter().map(|upstream| async move {
                (
                    upstream,
                    ParkAction::Wake,
                    self.actuate_park(upstream, ParkAction::Wake).await,
                )
            }))
            .await;
        self.apply_park_results(state, wake_results);
        let _ = self.refresh_idle_drain_after_actuation(state);
    }

    /// Issues one actuation and reports the resulting believed state.
    ///
    /// A failure never propagates: the engine is still serving, and losing the
    /// ability to park an idle replica is an optimisation regression, not a
    /// serving one. HTTP 404/405/501 signals an engine without sleep mode
    /// support ([`ParkActuationOutcome::Unsupported`]); ambiguous or transient
    /// errors leave the replica [`ParkState::Unknown`] until reconciled.
    async fn actuate_park(&self, upstream: usize, action: ParkAction) -> ParkActuationOutcome {
        let Some(base) = self.inner.config.upstreams.get(upstream) else {
            return ParkActuationOutcome::State(ParkState::Unknown);
        };
        let level = self.inner.config.engine_park.level.wire();
        let (path, success) = match action {
            ParkAction::Sleep => (format!("sleep?level={level}&mode=abort"), ParkState::Parked),
            ParkAction::Wake => ("wake_up".to_owned(), ParkState::Awake),
            ParkAction::Reconcile => ("is_sleeping".to_owned(), ParkState::Awake),
        };
        let Ok(url) = base.join(&path) else {
            return ParkActuationOutcome::State(ParkState::Unknown);
        };
        let started = Instant::now();
        let mut request = match action {
            ParkAction::Reconcile => self.inner.client.get(url),
            ParkAction::Sleep | ParkAction::Wake => self.inner.client.post(url),
        };
        if let Some(token) = self.inner.config.upstream_token.as_deref() {
            request = request.bearer_auth(token);
        }
        let response = request
            .timeout(Duration::from_millis(ENGINE_PARK_TIMEOUT_MS))
            .send()
            .await;
        self.inner
            .metrics
            .engine_park_action_seconds
            .with_label_values(&[action.label()])
            .observe(started.elapsed().as_secs_f64());

        let Ok(response) = response else {
            return ParkActuationOutcome::State(ParkState::Unknown);
        };
        if matches!(
            response.status(),
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED
        ) {
            return ParkActuationOutcome::Unsupported;
        }
        if !response.status().is_success() {
            return ParkActuationOutcome::State(ParkState::Unknown);
        }
        if action != ParkAction::Reconcile {
            return ParkActuationOutcome::State(success);
        }
        // `/is_sleeping` is the only call that reports rather than commands,
        // so it is the only one whose body decides the state. The body is a
        // single boolean field; anything larger than the probe bound is not
        // that response and is not worth buffering from the request path.
        let Ok(bytes) = response.bytes().await else {
            return ParkActuationOutcome::State(ParkState::Unknown);
        };
        if bytes.len() > MAX_PROBE_BODY {
            return ParkActuationOutcome::State(ParkState::Unknown);
        }
        match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(body) => match body.get("is_sleeping").and_then(serde_json::Value::as_bool) {
                Some(true) => ParkActuationOutcome::State(ParkState::Parked),
                Some(false) => ParkActuationOutcome::State(ParkState::Awake),
                None => ParkActuationOutcome::State(ParkState::Unknown),
            },
            Err(_) => ParkActuationOutcome::State(ParkState::Unknown),
        }
    }

    /// The single routing-authority expression, shared with the simulation
    /// harness so a test cannot pass against a re-implementation of the rule.
    fn routing_fenced(&self, upstream: usize, intent: UpstreamIntent) -> bool {
        !self.topology_active(upstream)
            || crate::engine_park::fenced(intent, self.park_state(upstream))
    }

    /// This balancer's belief about one replica's sleep state.
    fn park_state(&self, upstream: usize) -> ParkState {
        if !self.inner.config.engine_park.actuator.actuates()
            || !self.inner.config.idle_drain.mode.fences_routing()
        {
            return ParkState::Awake;
        }
        self.inner
            .idle_drain
            .as_ref()
            .map_or(ParkState::Awake, |state| {
                state
                    .park
                    .lock()
                    .get(upstream)
                    .copied()
                    .unwrap_or(ParkState::Awake)
            })
    }

    /// Re-applies routing authority after the sleep state has moved.
    ///
    /// This recomputes the same conjunction as [`Self::publish_idle_drain`]
    /// rather than only adding fences. A wake that has just returned must be
    /// able to *clear* the fence it imposed, and the policy's own intent was
    /// published earlier in this round, so nothing else will notice that the
    /// replica became routable again.
    ///
    /// It is deliberately a second, later authority than the policy's fence.
    /// The policy unfences a replica the instant it wants it running, which is
    /// correct for its purpose but would dispatch traffic into an engine whose
    /// weights are still in host memory.
    fn apply_park_fences(&self, decision: &IdleDrainDecision) {
        if !self.inner.config.engine_park.actuator.actuates()
            || !self.inner.config.idle_drain.mode.fences_routing()
        {
            return;
        }
        let _authority = self.inner.routing_authority.lock();
        for (upstream, intent) in decision.upstreams.iter().enumerate() {
            self.inner
                .router
                .set_drained(upstream, self.routing_fenced(upstream, *intent));
        }
    }

    fn publish_park_state(&self) {
        let Some(state) = self.inner.idle_drain.as_ref() else {
            return;
        };
        let park = state.park.lock();
        for (upstream, park_state) in park.iter().enumerate() {
            let label = self.upstream_label(upstream);
            self.inner
                .metrics
                .engine_park_state
                .with_label_values(&[label])
                .set(park_state.code());
        }
    }

    fn publish_idle_drain(&self, decision: &IdleDrainDecision) {
        let _authority = self.inner.routing_authority.lock();
        let metrics = &self.inner.metrics;
        if let Some(state) = self.inner.idle_drain.as_ref() {
            let mut fenced = state.fenced.lock();
            for (upstream, intent) in decision.upstreams.iter().enumerate() {
                if let Some(slot) = fenced.get_mut(upstream) {
                    *slot = intent.fenced;
                }
            }
        }
        metrics.idle_drain_fleet_idle.set(f64::from(decision.idle));
        metrics
            .idle_drain_load_per_replica
            .set(usize_to_f64(decision.load_per_serving_replica));
        for (upstream, intent) in decision.upstreams.iter().enumerate() {
            let label = self.upstream_label(upstream);
            // Routing authority is applied before telemetry so a scrape can
            // never advertise a replica as parked while it is still routable.
            if self.inner.config.idle_drain.mode.fences_routing() {
                self.inner
                    .router
                    .set_drained(upstream, self.routing_fenced(upstream, *intent));
            }
            metrics
                .idle_drain_state
                .with_label_values(&[label])
                .set(intent.state.code());
            metrics
                .idle_drain_desired_running
                .with_label_values(&[label])
                .set(f64::from(intent.desired_running));
            metrics
                .idle_drain_safe_to_stop
                .with_label_values(&[label])
                .set(f64::from(intent.safe_to_stop));
        }
        for (upstream, state) in &decision.transitions {
            let label = self.upstream_label(*upstream);
            metrics
                .idle_drain_transitions
                .with_label_values(&[label, state.label()])
                .inc();
            tracing::info!(
                upstream = *upstream,
                state = state.label(),
                mode = self.inner.config.idle_drain.mode.label(),
                "idle drain transition"
            );
        }
    }

    pub async fn dspark_guard_loop(self) {
        if self.inner.config.dspark_guard_mode == DsparkGuardMode::Off {
            return;
        }
        let mut interval = dspark_poll_interval(Duration::from_millis(
            u64::try_from(self.inner.config.dspark_guard_interval_ms).unwrap_or(u64::MAX),
        ));
        loop {
            interval.tick().await;
            self.dspark_guard_round().await;
        }
    }

    async fn dspark_guard_round(&self) {
        futures_util::stream::iter(0..self.inner.config.upstreams.len())
            .for_each_concurrent(Some(MAX_CONCURRENT_UPSTREAM_PROBES), |upstream| {
                self.poll_dspark_guard(upstream)
            })
            .await;
    }

    async fn poll_dspark_guard(&self, upstream: usize) {
        let sample = match self.fetch_dspark_metrics(upstream).await {
            Ok(body) => parse_prometheus(&body, self.inner.config.dspark_guard_expected_positions),
            Err(failure) => Err(failure),
        };
        let attested_engine_core = self
            .inner
            .tokenizer
            .compatibility_attested(upstream)
            .is_some_and(|ready| ready)
            .then(|| {
                self.inner
                    .tokenizer
                    .compatibility_engine_core_incarnation_commitment(upstream)
            })
            .flatten();
        let inner = Arc::clone(&self.inner);
        let application = tokio::task::spawn_blocking(move || {
            let guard = &inner.dspark_guards[upstream];
            guard.apply(
                GuardPublication {
                    router: &inner.router,
                    metrics: inner.metrics.as_ref(),
                    warmup: inner.warmup_admission.as_ref(),
                    upstream,
                    upstream_label: &inner.upstream_labels[upstream],
                    store: inner.dspark_guard_store.as_deref(),
                },
                sample,
                attested_engine_core,
            )
        })
        .await;
        let Ok(application) = application else {
            tracing::error!(upstream, "DSpark guard task failed");
            return;
        };
        self.record_dspark_guard(upstream, &application);
        if let Some(reason) = application.quarantine_reason {
            tracing::error!(
                replica = upstream,
                reason,
                "DSpark reliability guard quarantined replica"
            );
        }
        if let Some(operation) = application.persistence_failure {
            tracing::error!(
                replica = upstream,
                operation,
                "DSpark reliability guard persistence failed closed"
            );
        }
    }

    async fn fetch_dspark_metrics(&self, upstream: usize) -> Result<Vec<u8>, ParseFailure> {
        let uri = Uri::from_static("/metrics");
        let url = upstream_url(&self.inner.config.upstreams[upstream], &uri);
        let mut request = self.inner.client.get(url).timeout(DSPARK_METRICS_TIMEOUT);
        if let Some(token) = &self.inner.config.upstream_token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(|_| ParseFailure::Missing)?;
        if response.status() != StatusCode::OK {
            return Err(ParseFailure::Missing);
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_PROMETHEUS_BYTES as u64)
        {
            return Err(ParseFailure::Oversized);
        }
        let mut body = Vec::with_capacity(
            response
                .content_length()
                .and_then(|length| usize::try_from(length).ok())
                .unwrap_or(64 << 10)
                .min(MAX_PROMETHEUS_BYTES),
        );
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| ParseFailure::Missing)?;
            if body.len().saturating_add(chunk.len()) > MAX_PROMETHEUS_BYTES {
                return Err(ParseFailure::Oversized);
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }

    fn record_dspark_guard(&self, upstream: usize, application: &GuardApplication) {
        let replica = upstream.to_string();
        self.inner
            .metrics
            .dspark_guard_windows
            .with_label_values(&[replica.as_str(), application.observation.outcome.label()])
            .inc();
        for state in DSPARK_RELIABILITY_STATES {
            self.inner
                .metrics
                .dspark_guard_state
                .with_label_values(&[replica.as_str(), state])
                .set(f64::from(*state == application.state.label()));
        }
        if let Some(reason) = application.quarantine_reason {
            self.inner
                .metrics
                .dspark_guard_quarantines
                .with_label_values(&[replica.as_str(), reason])
                .inc();
        }
        if let Some(operation) = application.persistence_failure {
            self.inner
                .metrics
                .dspark_guard_persistence_failures
                .with_label_values(&[replica.as_str(), operation])
                .inc();
        }
        let measurement_available = application.observation.measurement.is_some();
        self.inner
            .metrics
            .dspark_guard_measurement_available
            .with_label_values(&[replica.as_str()])
            .set(f64::from(measurement_available));
        if let Some(measurement) = &application.observation.measurement {
            self.inner
                .metrics
                .dspark_guard_strict_acceptance
                .with_label_values(&[replica.as_str()])
                .set(counter_ratio(
                    measurement.accepted_tokens,
                    measurement.proposed_tokens,
                ));
            self.inner
                .metrics
                .dspark_guard_effective_tokens_per_step
                .with_label_values(&[replica.as_str()])
                .set(if measurement.draft_steps == 0 {
                    0.0
                } else {
                    1.0 + counter_ratio(measurement.accepted_tokens, measurement.draft_steps)
                });
            for (position, accepted) in measurement.accepted_per_position.iter().enumerate() {
                self.inner
                    .metrics
                    .dspark_guard_position_acceptance
                    .with_label_values(&[replica.as_str(), &position.to_string()])
                    .set(counter_ratio(*accepted, measurement.draft_steps));
            }
        }
    }

    async fn probe_round(&self) {
        let mut unhealthy = Vec::new();
        let mut healthy = Vec::new();
        for upstream in 0..self.inner.config.upstreams.len() {
            if self
                .inner
                .router
                .state(upstream)
                .is_some_and(|state| state.3)
            {
                healthy.push(upstream);
            } else {
                unhealthy.push(upstream);
            }
        }
        let initially_all_fenced = self.inner.config.upstream_admission_mode
            == UpstreamAdmissionMode::Compatibility
            && healthy.is_empty();
        futures_util::stream::iter(unhealthy)
            .for_each_concurrent(Some(MAX_CONCURRENT_UPSTREAM_PROBES), |upstream| {
                self.probe(upstream)
            })
            .await;
        if initially_all_fenced {
            return;
        }
        if self.inner.config.upstream_admission_mode != UpstreamAdmissionMode::Compatibility {
            // Nothing below depends on probe order without compatibility
            // admission. Probing one at a time would let a 5s timeout per
            // replica stretch a 40-upstream round far past the probe interval.
            futures_util::stream::iter(healthy)
                .for_each_concurrent(Some(MAX_CONCURRENT_UPSTREAM_PROBES), |upstream| {
                    self.probe(upstream)
                })
                .await;
            return;
        }
        // Compatibility admission never fences the last admitted replica, so
        // each check must see the outcome of the one before it.
        for upstream in healthy {
            let healthy_count = (0..self.inner.config.upstreams.len())
                .filter(|index| self.inner.router.state(*index).is_some_and(|state| state.3))
                .count();
            let target_healthy = self
                .inner
                .router
                .state(upstream)
                .is_some_and(|state| state.3);
            if self.inner.config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility
                && healthy_count <= 1
                && target_healthy
            {
                self.probe_with_admission(upstream, false).await;
            } else {
                self.probe(upstream).await;
            }
        }
    }

    async fn probe(&self, upstream: usize) {
        self.probe_with_admission(upstream, true).await;
    }

    async fn probe_with_admission(&self, upstream: usize, fence_before_check: bool) {
        let started = Instant::now();
        let label = self.upstream_label(upstream);
        if self.inner.config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility
            && fence_before_check
        {
            self.publish_upstream_health(upstream, false);
            self.inner
                .metrics
                .upstream_up
                .with_label_values(&[label])
                .set(0.0);
            self.inner.tokenizer.publish_admission(upstream, false);
        }
        let uri = Uri::from_static(self.inner.config.api_profile.health_path());
        let url = upstream_url(&self.inner.config.upstreams[upstream], &uri);
        let mut request = self.inner.client.get(url).timeout(Duration::from_secs(5));
        if let Some(token) = &self.inner.config.upstream_token {
            request = request.bearer_auth(token);
        }
        let result = request.send().await;
        let (mut healthy, mut reason, models_body) = match result {
            Ok(response) if response.status() == StatusCode::OK => {
                if response
                    .content_length()
                    .is_some_and(|size| size > MAX_PROBE_BODY as u64)
                {
                    (false, "response_too_large", None)
                } else {
                    match response.bytes().await {
                        Ok(body) if body.len() <= MAX_PROBE_BODY => (true, "", Some(body)),
                        Ok(_) => (false, "response_too_large", None),
                        Err(error) => (false, upstream_error_reason(&error), None),
                    }
                }
            }
            Ok(_) => (false, "http", None),
            Err(error) => (false, upstream_error_reason(&error), None),
        };
        if healthy
            && let Some(body) = models_body
            && let Some(failure) = self.validate_probe_response(upstream, &body).await
        {
            healthy = false;
            reason = failure;
        }
        if self.mark_probe(upstream, healthy, reason) {
            self.inner.tokenizer.invalidate_attestation(upstream);
            if self.inner.config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility {
                self.inner.tokenizer.invalidate_admission(upstream);
            }
        }
        let probe_rtt = started.elapsed();
        if healthy {
            self.inner
                .latency_model
                .record_probe_rtt(upstream, probe_rtt);
            if let Some(rtt_s) = self.inner.latency_model.probe_rtt_seconds(upstream) {
                self.inner
                    .metrics
                    .upstream_probe_rtt_seconds
                    .with_label_values(&[label])
                    .set(rtt_s);
            }
        } else {
            self.inner.latency_model.record_error(upstream);
        }
        self.inner
            .metrics
            .upstream_probe_time
            .with_label_values(&[label])
            .set(probe_rtt.as_secs_f64());
    }

    async fn validate_probe_response(&self, upstream: usize, body: &Bytes) -> Option<&'static str> {
        let config = &self.inner.config;
        if config.api_profile == ApiProfile::Solomon {
            return (!solomon_health_contract_matches(body)).then_some("contract_mismatch");
        }
        if let Some(reason) = self.rank_probe(upstream, body).await {
            return Some(reason);
        }
        if let Some(expected) = config.upstream_models.get(upstream) {
            let advertised = match config.upstream_api_profiles[upstream] {
                UpstreamApiProfile::OpenAi => advertised_model(body, expected),
                UpstreamApiProfile::SystemOne => advertised_systemone_model(body, expected),
            };
            if advertised.is_none() {
                return Some("model_mismatch");
            }
        }
        if config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility {
            match self
                .inner
                .tokenizer
                .evaluate_upstream_admission(upstream)
                .await
            {
                CompatibilityAdmission::Match => {
                    self.inner.tokenizer.publish_admission(upstream, true);
                }
                CompatibilityAdmission::Mismatch => return Some("compatibility_mismatch"),
                CompatibilityAdmission::NotConfigured | CompatibilityAdmission::Unavailable => {
                    return Some("compatibility_unavailable");
                }
            }
        }
        self.inner.tokenizer.attest_upstream(upstream, body).await;
        None
    }

    /// One-token generation, pinned to this upstream's DP rank when it has
    /// one, or `None` when it answered (or the probe does not apply). The
    /// `SGLang` front end serves `/health` and `/v1/models` and keeps answering
    /// while a scheduler is wedged or no longer receives requests, so only a
    /// generation can tell. A timeout is reported as `rank_timeout`, which
    /// recent real completions on the upstream override, so a busy one is
    /// never fenced.
    ///
    /// No generation is sent where one cannot answer: a System One upstream
    /// serves only `/v1/systemone`, and a parked engine hangs on generation
    /// while it still lists its models.
    async fn rank_probe(&self, upstream: usize, models_body: &Bytes) -> Option<&'static str> {
        let config = &self.inner.config;
        let rank = config.upstream_dp_rank(upstream);
        if rank.is_none() && config.upstream_rank_probe_scope != RankProbeScope::All {
            return None;
        }
        if config.upstream_api_profiles.get(upstream) != Some(&UpstreamApiProfile::OpenAi)
            || self.park_state(upstream) != ParkState::Awake
        {
            return None;
        }
        let timeout_ms = config.upstream_rank_probe_timeout_ms?;
        if config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility {
            return None;
        }
        let model = config
            .upstream_models
            .get(upstream)
            .cloned()
            .or_else(|| {
                serde_json::from_slice::<Value>(models_body)
                    .ok()?
                    .get("data")?
                    .get(0)?
                    .get("id")?
                    .as_str()
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| "default".to_owned());
        let mut body = serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 1,
            "temperature": 0,
        });
        if let Some(rank) = rank {
            body["routed_dp_rank"] = rank.into();
        }
        let uri = Uri::from_static("/v1/chat/completions");
        let mut request = self
            .inner
            .client
            .post(upstream_url(&config.upstreams[upstream], &uri))
            .timeout(Duration::from_millis(
                u64::try_from(timeout_ms).unwrap_or(u64::MAX),
            ))
            .header("content-type", "application/json")
            .body(body.to_string());
        if let Some(token) = &config.upstream_token {
            request = request.bearer_auth(token);
        }
        match request.send().await {
            Ok(response) if response.status() == StatusCode::OK => None,
            Ok(_) => Some("rank_http"),
            Err(error) if error.is_timeout() => Some("rank_timeout"),
            Err(error) => Some(upstream_error_reason(&error)),
        }
    }

    /// Returns true when this probe applied a failure to upstream health.
    fn mark_probe(&self, upstream: usize, healthy: bool, reason: &str) -> bool {
        let suppressed = !healthy && self.probe_failure_is_starvation(upstream, reason);
        let effective_healthy = if suppressed {
            // The probe still failed and is still counted below; what it may not
            // do is fence a replica that has just finished serving a real
            // request, because that request is the stronger liveness evidence.
            self.inner
                .metrics
                .upstream_probe_suppressed
                .with_label_values(&[self.upstream_label(upstream), reason])
                .inc();
            tracing::debug!(
                upstream,
                reason,
                "readiness probe failed but recent serving traffic proves liveness"
            );
            self.inner
                .router
                .state(upstream)
                .is_some_and(|state| state.3)
        } else {
            self.publish_probed_upstream_health(upstream, healthy)
        };
        let label = self.upstream_label(upstream);
        let warmup_pending = healthy
            && !effective_healthy
            && self
                .inner
                .warmup_admission
                .as_ref()
                .is_some_and(|warmup| !warmup.routing_ready(upstream));
        if healthy && (effective_healthy || warmup_pending) {
            self.inner
                .metrics
                .last_upstream_success
                .with_label_values(&[label])
                .set(unix_seconds());
        } else {
            self.inner
                .metrics
                .upstream_probe_errors
                .with_label_values(&[
                    label,
                    if healthy && !effective_healthy {
                        "dspark_quarantined"
                    } else {
                        reason
                    },
                ])
                .inc();
        }
        !healthy && !suppressed
    }

    /// Whether a failed probe says more about the probe than about the engine.
    ///
    /// Only a transport-level failure qualifies: a timeout or a refused/queued
    /// connection is exactly what a saturated engine produces while it is still
    /// draining its request queue. An answered probe that reported the wrong
    /// thing — a non-200 status, an oversized body, a compatibility mismatch —
    /// is a real statement by a live engine and always fences it. Compatibility
    /// admission never suppresses anything: that mode requires positive, fresh
    /// attestation to serve, so an unreachable engine must fail closed.
    fn probe_failure_is_starvation(&self, upstream: usize, reason: &str) -> bool {
        if self.inner.config.upstream_admission_mode == UpstreamAdmissionMode::Compatibility
            || !matches!(reason, "timeout" | "connect" | "rank_timeout")
        {
            return false;
        }
        self.inner
            .upstream_liveness
            .get(upstream)
            .is_some_and(|liveness| {
                liveness.served_within(self.inner.now_ms(), RECENT_SERVING_SUCCESS_WINDOW_MS)
            })
    }

    /// Records that a real request completed on this upstream.
    ///
    /// A completed response is the same class of liveness evidence as a passing
    /// probe and is strictly fresher, so it both feeds the starvation window
    /// above and restores probe health directly. Compatibility admission is
    /// excluded because there serving authority additionally requires a
    /// positive attestation that only the probe can renew.
    fn note_upstream_serving_success(&self, upstream: usize) {
        let Some(liveness) = self.inner.upstream_liveness.get(upstream) else {
            return;
        };
        liveness.record(self.inner.now_ms());
        if self.inner.config.upstream_admission_mode != UpstreamAdmissionMode::Compatibility
            && !self
                .inner
                .router
                .state(upstream)
                .is_some_and(|state| state.3)
        {
            self.publish_upstream_health(upstream, true);
        }
    }

    /// Publishes serving-path evidence: a completed inference request
    /// (`true`, which also admits warmup) or a dispatch failure (`false`).
    fn publish_upstream_health(&self, upstream: usize, probe_healthy: bool) -> bool {
        let origin = self.inner.origin;
        self.publish_health(upstream, probe_healthy, |warmup, _| {
            if probe_healthy {
                warmup.observe_serving(upstream)
            } else {
                warmup.observe_probe(upstream, false, origin.elapsed())
            }
        })
    }

    /// Publishes a readiness probe result. Warmup observes the probe before
    /// router health is published, so admission and routing never disagree.
    fn publish_probed_upstream_health(&self, upstream: usize, probe_healthy: bool) -> bool {
        let origin = self.inner.origin;
        self.publish_health(upstream, probe_healthy, |warmup, underlying| {
            warmup.observe_probe(upstream, underlying, origin.elapsed())
        })
    }

    /// The single funnel for probe- and serving-driven health. Returns whether
    /// the replica is routable: reachable and admitted by passive warmup.
    fn publish_health(
        &self,
        upstream: usize,
        probe_healthy: bool,
        observe_warmup: impl FnOnce(&WarmupAdmission, bool) -> WarmupAdmissionOutcome,
    ) -> bool {
        let upstream_label = self.upstream_label(upstream);
        let warmup = self.inner.warmup_admission.as_ref();
        let mut warmup_outcome = None;
        let underlying = self.inner.dspark_guards.get(upstream).is_some_and(|guard| {
            guard.publish_probe_health(
                GuardPublication {
                    router: &self.inner.router,
                    metrics: self.inner.metrics.as_ref(),
                    warmup,
                    upstream,
                    upstream_label,
                    store: None,
                },
                probe_healthy,
                |underlying| {
                    warmup_outcome = warmup.map(|warmup| observe_warmup(warmup, underlying));
                },
            )
        });
        self.record_warmup(upstream, warmup_outcome);
        underlying && warmup.is_none_or(|warmup| warmup.routing_ready(upstream))
    }

    fn record_warmup(&self, upstream: usize, outcome: Option<WarmupAdmissionOutcome>) {
        let Some(warmup) = self.inner.warmup_admission.as_ref() else {
            return;
        };
        let label = self.upstream_label(upstream);
        self.inner
            .metrics
            .upstream_warmup_ready
            .with_label_values(&[label])
            .set(f64::from(warmup.ready(upstream)));
        if let Some(outcome) = outcome {
            self.inner
                .metrics
                .upstream_warmup_admission
                .with_label_values(&[
                    label,
                    self.inner.config.upstream_warmup_mode.label(),
                    outcome.label(),
                ])
                .inc();
        }
    }

    /// Proxies a native Prometheus endpoint selected by opaque upstream ordinal.
    ///
    /// # Panics
    ///
    /// Panics only if constructing a response from constant headers fails.
    pub async fn upstream_metrics(
        State(proxy): State<Self>,
        Path(index): Path<usize>,
    ) -> Response<Body> {
        let Some(base) = proxy.inner.config.upstreams.get(index) else {
            return text_error(StatusCode::NOT_FOUND, "no such upstream");
        };
        let uri = Uri::from_static("/metrics");
        let url = upstream_url(base, &uri);
        match proxy
            .inner
            .client
            .get(url)
            .header("accept-encoding", "identity")
            .timeout(Duration::from_secs(10))
            .send()
            .await
        {
            Ok(response) => {
                let status = response.status();
                match response.bytes().await {
                    Ok(body) => Response::builder()
                        .status(status)
                        .header("content-type", "text/plain")
                        .body(Body::from(body))
                        .expect("valid metrics response"),
                    Err(_) => text_error(StatusCode::BAD_GATEWAY, "upstream metrics unavailable"),
                }
            }
            Err(_) => text_error(StatusCode::BAD_GATEWAY, "upstream metrics unavailable"),
        }
    }
}

const fn upstream_admission_label(mode: UpstreamAdmissionMode) -> &'static str {
    match mode {
        UpstreamAdmissionMode::Http => "http",
        UpstreamAdmissionMode::Compatibility => "compatibility",
    }
}

/// Pins a JSON-object request body to an `SGLang` data-parallel attention
/// rank by appending `"routed_dp_rank"`. Appending rather than parsing keeps a
/// multi-megabyte prompt to one copy, and because the engine keeps the last
/// duplicate key, a caller cannot override the rank the router chose. A body
/// that is not a JSON object is sent unchanged.
fn pin_dp_rank(body: &Bytes, rank: Option<u32>) -> Bytes {
    let Some(rank) = rank else {
        return body.clone();
    };
    let content = body.trim_ascii();
    let (Some(b'{'), Some(b'}')) = (content.first(), content.last()) else {
        return body.clone();
    };
    let inner = content[1..content.len() - 1].trim_ascii();
    let field = format!("\"routed_dp_rank\":{rank}}}");
    let mut pinned = Vec::with_capacity(content.len() + field.len() + 1);
    pinned.extend_from_slice(&content[..content.len() - 1]);
    if !inner.is_empty() {
        pinned.push(b',');
    }
    pinned.extend_from_slice(field.as_bytes());
    Bytes::from(pinned)
}

fn upstream_url(base: &Url, uri: &Uri) -> Url {
    let mut url = base.clone();
    let base_path = base.path().trim_end_matches('/');
    url.set_path(&format!("{base_path}{}", uri.path()));
    url.set_query(uri.query());
    url
}

fn solomon_health_contract_matches(body: &[u8]) -> bool {
    serde_json::from_slice::<serde_json::Value>(body)
        .ok()
        .and_then(|value| {
            value
                .get("contract")
                .and_then(serde_json::Value::as_str)
                .map(|contract| contract == "solomon-v1")
        })
        .unwrap_or(false)
}

fn filtered_headers(source: &HeaderMap) -> HeaderMap {
    let mut destination = HeaderMap::with_capacity(source.len());
    for (name, value) in source {
        if !hop_header(name) && !matches!(name.as_str(), "x-session-id" | "x-ramjet-shadow-soak") {
            destination.append(name, value.clone());
        }
    }
    destination
}

fn journal_request_id(headers: &HeaderMap) -> Option<String> {
    let mut values = headers.get_all("x-request-id").iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    let value = value.to_str().ok()?;
    if !(1..=128).contains(&value.len())
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
    {
        return None;
    }
    Some(value.to_owned())
}

fn opaque_session_id(headers: &HeaderMap) -> OpaqueSession<'_> {
    let mut values = headers.get_all("x-session-id").iter();
    let Some(session_id) = values.next().map(axum::http::HeaderValue::as_bytes) else {
        return OpaqueSession::Missing;
    };
    if values.next().is_some() || !(1..=256).contains(&session_id.len()) {
        return OpaqueSession::Invalid;
    }
    OpaqueSession::Valid(session_id)
}

fn copy_response_headers(destination: &mut HeaderMap, source: &HeaderMap) {
    for (name, value) in source {
        if !hop_header(name) {
            destination.append(name, value.clone());
        }
    }
}

fn hop_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
            | "content-length"
            | "host"
            | "x-ramjet-upstream"
    )
}

/// Builds the HTTP client used for every proxied upstream request.
///
/// Idle pooled connections expire before the engines' keep-alive does. `vLLM`
/// and `SGLang` both serve through uvicorn with a 5s idle keep-alive; reqwest's
/// own default keeps idle connections for 90s, so a request could be written
/// onto a socket the server was closing. That surfaced as a `protocol` error,
/// a failover, and the healthy replica marked down until its next probe.
///
/// # Errors
///
/// Returns the builder error if the TLS backend cannot be initialized.
pub fn upstream_client(config: &Config) -> reqwest::Result<reqwest::Client> {
    reqwest::Client::builder()
        .pool_max_idle_per_host(256)
        .pool_idle_timeout(Duration::from_millis(
            u64::try_from(config.upstream_pool_idle_timeout_ms).unwrap_or(u64::MAX),
        ))
        .connect_timeout(Duration::from_millis(
            u64::try_from(config.upstream_connect_timeout_ms).unwrap_or(u64::MAX),
        ))
        .tcp_keepalive(Duration::from_secs(30))
        .build()
}

fn upstream_error_reason(error: &reqwest::Error) -> &'static str {
    if error.is_timeout() {
        "timeout"
    } else if error.is_connect() {
        "connect"
    } else {
        "protocol"
    }
}

fn is_models_request(method: &Method, uri: &Uri) -> bool {
    method == Method::GET && uri.path().trim_end_matches('/').ends_with("/v1/models")
}

fn advertised_model(body: &[u8], expected: &str) -> Option<Value> {
    let root = serde_json::from_slice::<Value>(body).ok()?;
    root.get("data")?
        .as_array()?
        .iter()
        .find(|model| model.get("id").and_then(Value::as_str) == Some(expected))
        .cloned()
}

fn advertised_systemone_model(body: &[u8], expected: &str) -> Option<Value> {
    let root = serde_json::from_slice::<Value>(body).ok()?;
    root.get("models")?
        .as_array()?
        .iter()
        .find(|model| model.get("id").and_then(Value::as_str) == Some(expected))
        .cloned()
}

fn json_error(status: StatusCode, message: &str) -> Response<Body> {
    let body = serde_json::json!({"error": {"message": message, "type": status.as_str()}});
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("valid error response")
}

fn shadow_soak_retryable_error(reason: &'static str) -> Response<Body> {
    let body = serde_json::json!({"error": {
        "message": "exact-token capture temporarily unavailable",
        "type": StatusCode::SERVICE_UNAVAILABLE.as_str(),
    }});
    Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .header("content-type", "application/json")
        .header("x-ramjet-shadow-soak-retry", reason)
        .body(Body::from(body.to_string()))
        .expect("valid shadow soak retry response")
}

fn bearer_matches(headers: &HeaderMap, expected: &str) -> bool {
    let mut values = headers.get_all("authorization").iter();
    let matches = values
        .next()
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        == Some(expected);
    matches && values.next().is_none()
}

fn shadow_soak_capture_requested(
    headers: &HeaderMap,
    expected_token: Option<&str>,
) -> Result<bool, StatusCode> {
    let mut values = headers.get_all("x-ramjet-shadow-soak").iter();
    let Some(value) = values.next() else {
        return Ok(false);
    };
    if values.next().is_some() || value.as_bytes() != b"capture" {
        return Err(StatusCode::BAD_REQUEST);
    }
    let Some(expected_token) = expected_token else {
        return Err(StatusCode::UNAUTHORIZED);
    };
    if !bearer_matches(headers, expected_token) {
        return Err(StatusCode::UNAUTHORIZED);
    }
    Ok(true)
}

fn text_error(status: StatusCode, message: &str) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "text/plain")
        .body(Body::from(message.to_owned()))
        .expect("valid error response")
}

/// KV tokens a completed response newly wrote on its engine: the uncached
/// prompt plus the completion. `None` when the response carried no usable
/// prompt usage, in which case the fill model records nothing rather than a
/// guess.
fn new_kv_tokens(usage: &Accumulator) -> Option<u64> {
    let prompt = usage
        .prompt
        .filter(|value| value.is_finite() && *value >= 0.0)?;
    let cached = usage
        .cached
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(0.0);
    let completion = usage
        .completion
        .filter(|value| value.is_finite() && *value >= 0.0)
        .unwrap_or(0.0);
    let fresh = (prompt - cached).max(0.0) + completion;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(fresh.round() as u64)
}

#[allow(clippy::cast_precision_loss)]
fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

fn f64_to_usize(value: f64) -> Option<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > f64::from(u32::MAX) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Some(value as usize)
}

#[allow(clippy::cast_precision_loss)]
fn counter_ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn derive_cache_salt_secret(upstream_token: Option<&str>) -> [u8; 32] {
    if let Some(token) = upstream_token {
        let mut hasher = Sha256::new();
        hasher.update(b"ramjet-cache-salt-key-v1\0");
        hasher.update(token.as_bytes());
        return hasher.finalize().into();
    }
    let mut secret = [0_u8; 32];
    if getrandom::fill(&mut secret).is_err() {
        let mut hasher = Sha256::new();
        hasher.update(b"ramjet-cache-salt-fallback-v1\0");
        hasher.update(std::process::id().to_le_bytes());
        secret = hasher.finalize().into();
    }
    secret
}

fn derive_principal_cache_salt(secret: &[u8; 32], principal: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"ramjet-principal-cache-salt-v1\0");
    hasher.update(secret);
    hasher.update(b"\0");
    hasher.update(principal.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(32);
    for byte in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        fmt::Write as _,
        fs,
        os::unix::fs::{MetadataExt, PermissionsExt},
        path::PathBuf,
        sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    };

    use axum::{
        Router as AxumRouter,
        routing::{any, get},
    };
    use prometheus::Registry;

    use super::*;
    use crate::{
        compat::{
            CompatibilityManifest, EngineIdentity, ModelIdentity, RendererIdentity,
            ServingRuntimeManifest, TokenizerIdentity,
        },
        exact_index::{ExactIndexLimits, FencedExactKvInventory},
        kv_wire::{BlockStored, ExternalBlockHash, KvEvent, KvEventBatch},
    };

    struct DropSignal {
        dropped: Arc<AtomicBool>,
        notify: Arc<tokio::sync::Notify>,
    }

    static NEXT_DSPARK_STATE_DIRECTORY: AtomicU64 = AtomicU64::new(0);

    struct TestDsparkState {
        root: PathBuf,
    }

    impl TestDsparkState {
        fn configure(config: &mut Config) -> Self {
            let root = std::env::temp_dir().join(format!(
                "md-proxy-dspark-state-{}-{}",
                std::process::id(),
                NEXT_DSPARK_STATE_DIRECTORY.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
            let state = root.join("state.json");
            fs::write(
                &state,
                b"{\"schema_version\":1,\"runtime_dirty\":false,\"quarantines\":[]}",
            )
            .unwrap();
            fs::set_permissions(&state, fs::Permissions::from_mode(0o600)).unwrap();
            let metadata = fs::symlink_metadata(&root).unwrap();
            config.dspark_guard_state_path = Some(state);
            config.dspark_guard_state_owner_uid = metadata.uid();
            config.dspark_guard_state_group_gid = metadata.gid();
            Self { root }
        }
    }

    impl Drop for TestDsparkState {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    impl Drop for DropSignal {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
            self.notify.notify_waiters();
        }
    }

    async fn start_upstream(app: AxumRouter) -> (Url, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (Url::parse(&format!("http://{address}")).unwrap(), task)
    }

    fn proxy_for(upstreams: &[Url]) -> Proxy {
        proxy_for_with_inventories(upstreams, Arc::from([]))
    }

    fn proxy_for_with_inventories(
        upstreams: &[Url],
        inventories: Arc<[SharedFencedInventory]>,
    ) -> Proxy {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| joined.clone())).unwrap();
        proxy_for_config(config, inventories)
    }

    fn proxy_for_with_token(upstreams: &[Url], token: &str) -> Proxy {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_TOKEN" => Some(token.to_owned()),
            _ => None,
        })
        .unwrap();
        proxy_for_config(config, Arc::from([]))
    }

    fn proxy_for_models(upstreams: &[Url], models: &[&str]) -> Proxy {
        proxy_for_models_and_profiles(upstreams, models, None)
    }

    fn proxy_for_models_and_profiles(
        upstreams: &[Url],
        models: &[&str],
        profiles: Option<&[&str]>,
    ) -> Proxy {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let models = models.join(",");
        let profiles = profiles.map(|profiles| profiles.join(","));
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => Some(models.clone()),
            "RJ_UPSTREAM_APIS" => profiles.clone(),
            _ => None,
        })
        .unwrap();
        proxy_for_config(config, Arc::from([]))
    }

    fn solomon_proxy(upstreams: &[Url]) -> Proxy {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_API_PROFILE" => Some("solomon".to_owned()),
            _ => None,
        })
        .unwrap();
        proxy_for_config(config, Arc::from([]))
    }

    fn assert_model_outcome(proxy: &Proxy, model: &str, outcome: &str) {
        let value = proxy
            .inner
            .metrics
            .model_request_outcomes
            .with_label_values(&[model, outcome])
            .get();
        assert!((value - 1.0).abs() < f64::EPSILON);
    }

    fn solomon_upstream(
        state_id: &'static str,
        state_exists: Arc<AtomicBool>,
        health_calls: Arc<AtomicUsize>,
        model_calls: Arc<AtomicUsize>,
        decide_calls: Arc<AtomicUsize>,
    ) -> AxumRouter {
        AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let state_exists = Arc::clone(&state_exists);
            let health_calls = Arc::clone(&health_calls);
            let model_calls = Arc::clone(&model_calls);
            let decide_calls = Arc::clone(&decide_calls);
            async move {
                let path = request.uri().path().to_owned();
                if request.method() == Method::GET && path == "/health" {
                    health_calls.fetch_add(1, Ordering::Relaxed);
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"contract":"solomon-v1"}"#))
                        .unwrap();
                }
                if request.method() == Method::GET && path == "/v1/models" {
                    model_calls.fetch_add(1, Ordering::Relaxed);
                    return Response::builder()
                        .status(StatusCode::NOT_FOUND)
                        .body(Body::empty())
                        .unwrap();
                }
                if request.method() == Method::POST && path == "/states" {
                    state_exists.store(true, Ordering::Relaxed);
                    return Response::builder()
                        .status(StatusCode::CREATED)
                        .header("content-type", "application/json")
                        .body(Body::from(format!(r#"{{"state_id":"{state_id}"}}"#)))
                        .unwrap();
                }
                if request.method() == Method::POST && path == "/v1/decide" {
                    decide_calls.fetch_add(1, Ordering::Relaxed);
                    let body = to_bytes(request.into_body(), 1 << 20).await.unwrap();
                    let requested = serde_json::from_slice::<serde_json::Value>(&body)
                        .ok()
                        .and_then(|value| {
                            value
                                .get("state_id")
                                .and_then(serde_json::Value::as_str)
                                .map(str::to_owned)
                        });
                    if state_exists.load(Ordering::Relaxed)
                        && requested.as_deref() == Some(state_id)
                    {
                        return Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "application/json")
                            .body(Body::from(format!(
                                r#"{{"state_id":"{state_id}","answers":{{}}}}"#
                            )))
                            .unwrap();
                    }
                    return Response::builder()
                        .status(StatusCode::NOT_FOUND)
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"error":"state not found"}"#))
                        .unwrap();
                }
                Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .body(Body::empty())
                    .unwrap()
            }
        }))
    }

    fn proxy_for_config(config: Config, inventories: Arc<[SharedFencedInventory]>) -> Proxy {
        let registry = Registry::new();
        let metrics = Arc::new(Metrics::new(&registry).unwrap());
        let router = Arc::new(Router::new(crate::router::RouterConfig {
            upstreams: config.upstreams.clone(),
            alpha: config.route_alpha,
            chunk_bytes: config.route_chunk_bytes,
            max_prefix_bytes: config.route_max_prefix_bytes,
            max_overlap_blocks: config.route_max_overlap_blocks,
            index_capacity: config.route_index_capacity,
            load_unit_bytes: config.route_load_unit_bytes,
            max_load_units: config.route_max_load_units,
            projected_load: config.route_projected_load,
            speculation_mode: config.route_speculation_mode,
            speculation_profiles: config.route_speculation_profiles.clone(),
            affinity: config.affinity,
            affinity_horizon: config.route_affinity_horizon.clone(),
            affinity_basis: crate::config::AffinityBasis::Absolute,
            affinity_groups: Vec::new(),
        }));
        let client = upstream_client(&config).unwrap();
        Proxy::new(config, client, metrics, router, inventories).unwrap()
    }

    /// An HTTP/1.1 upstream that keeps connections alive but, like a server
    /// whose keep-alive expired a moment ago, drops a request that arrives on a
    /// connection idle for longer than `idle_close` without answering it. It
    /// never sends FIN on its own, so the client cannot see the close coming:
    /// this is the reuse race, made deterministic.
    async fn start_expiring_keep_alive_upstream(
        idle_close: Duration,
    ) -> (Url, tokio::task::JoinHandle<()>, Arc<AtomicUsize>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let dropped = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&dropped);
        let task = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.unwrap();
                let counter = Arc::clone(&counter);
                tokio::spawn(async move {
                    let mut last_response: Option<Instant> = None;
                    let mut buffer = Vec::new();
                    loop {
                        let mut chunk = [0_u8; 4096];
                        let header_end = loop {
                            if let Some(end) = buffer.windows(4).position(|w| w == b"\r\n\r\n") {
                                break end + 4;
                            }
                            match stream.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                            }
                        };
                        let headers =
                            String::from_utf8_lossy(&buffer[..header_end]).to_ascii_lowercase();
                        let length = headers
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .map_or(0, |value| value.trim().parse::<usize>().unwrap());
                        while buffer.len() < header_end + length {
                            match stream.read(&mut chunk).await {
                                Ok(0) | Err(_) => return,
                                Ok(read) => buffer.extend_from_slice(&chunk[..read]),
                            }
                        }
                        buffer.drain(..header_end + length);
                        if last_response.is_some_and(|at| at.elapsed() > idle_close) {
                            counter.fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        let body = r#"{"ok":true}"#;
                        let response = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                            body.len()
                        );
                        if stream.write_all(response.as_bytes()).await.is_err() {
                            return;
                        }
                        last_response = Some(Instant::now());
                    }
                });
            }
        });
        (
            Url::parse(&format!("http://{address}")).unwrap(),
            task,
            dropped,
        )
    }

    fn pool_idle_config(upstreams: &[Url], pool_idle_ms: &str) -> Config {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_POOL_IDLE_TIMEOUT_MS" => Some(pool_idle_ms.to_owned()),
            _ => None,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn pooled_connections_expire_before_the_engine_keep_alive() {
        let idle_close = Duration::from_millis(200);
        for (pool_idle_ms, reused) in [("10000", true), ("50", false)] {
            let (url, task, dropped) = start_expiring_keep_alive_upstream(idle_close).await;
            let client =
                upstream_client(&pool_idle_config(std::slice::from_ref(&url), pool_idle_ms))
                    .unwrap();
            let send = || client.post(url.clone()).body("{}").send();
            assert!(send().await.unwrap().status().is_success());
            tokio::time::sleep(idle_close * 2).await;
            let second = send().await;
            // A pool that outlives the keep-alive writes onto the expired
            // connection and fails; one that expires first dials afresh.
            assert_eq!(second.is_err(), reused, "pool idle {pool_idle_ms}ms");
            assert_eq!(dropped.load(Ordering::Relaxed), usize::from(reused));
            task.abort();
        }
    }

    fn counter_sum(vec: &prometheus::CounterVec, label: &str, value: &str) -> f64 {
        use prometheus::core::Collector;
        vec.collect()
            .iter()
            .flat_map(prometheus::proto::MetricFamily::get_metric)
            .filter(|metric| {
                metric
                    .get_label()
                    .iter()
                    .any(|pair| pair.name() == label && pair.value() == value)
            })
            .map(|metric| metric.get_counter().get_value())
            .sum()
    }

    #[tokio::test]
    async fn expired_keep_alive_connections_no_longer_fail_requests() {
        // Both replicas expire idle connections, as uvicorn does after 5s.
        let idle_close = Duration::from_millis(200);
        for (pool_idle_ms, expected) in [("10000", StatusCode::BAD_GATEWAY), ("50", StatusCode::OK)]
        {
            let (first, first_task, _) = start_expiring_keep_alive_upstream(idle_close).await;
            let (second, second_task, _) = start_expiring_keep_alive_upstream(idle_close).await;
            let proxy = proxy_for_config(
                pool_idle_config(&[first, second], pool_idle_ms),
                Arc::from([]),
            );
            let chat = || {
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap()
            };
            // Leave one pooled connection to each replica, then idle past
            // the engine keep-alive.
            for _ in 0..2 {
                assert_eq!(proxy.serve(chat()).await.status(), StatusCode::OK);
            }
            tokio::time::sleep(idle_close * 2).await;
            let status = proxy.serve(chat()).await.status();
            assert_eq!(status, expected, "pool idle {pool_idle_ms}ms");
            let protocol_errors =
                counter_sum(&proxy.inner.metrics.upstream_errors, "reason", "protocol");
            let expected_errors = if expected == StatusCode::OK { 0.0 } else { 1.0 };
            assert!((protocol_errors - expected_errors).abs() < f64::EPSILON);
            first_task.abort();
            second_task.abort();
        }
    }

    /// Builds a proxy with the idle-drain policy configured, using the
    /// shortest windows the config validator permits so tests stay fast.
    fn idle_drain_proxy(upstreams: &[Url], mode: &str) -> Proxy {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_IDLE_DRAIN_MODE" => Some(mode.to_owned()),
            // Shortest window the validator permits, so the injected clock
            // only has to step a little past it.
            "RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS" | "RJ_IDLE_DRAIN_COOLDOWN_SECONDS" => {
                Some("60".to_owned())
            }
            "RJ_IDLE_DRAIN_GRACE_SECONDS" => Some("1".to_owned()),
            _ => None,
        })
        .unwrap();
        proxy_for_config(config, Arc::from([]))
    }

    fn upstreams_pair() -> Vec<Url> {
        vec![
            Url::parse("http://a:8000").unwrap(),
            Url::parse("http://b:8000").unwrap(),
        ]
    }

    /// Advances the policy's own clock without waiting in real time.
    fn advance_idle_drain(proxy: &Proxy, ms: u64) {
        let state = proxy.inner.idle_drain.as_ref().expect("policy enabled");
        let observations = proxy.idle_drain_observations();
        let decision = state.policy.lock().tick(ms, &observations);
        proxy.publish_idle_drain(&decision);
    }

    /// A mock engine exposing vLLM's dev sleep API, recording what it was
    /// asked to do so a test can assert the exact wire contract.
    #[derive(Clone, Default)]
    struct SleepyEngine {
        sleeping: Arc<AtomicBool>,
        sleep_calls: Arc<AtomicU64>,
        wake_calls: Arc<AtomicU64>,
        levels: Arc<Mutex<Vec<String>>>,
        fail: Arc<AtomicBool>,
    }

    impl SleepyEngine {
        fn router(&self) -> AxumRouter {
            let sleep_state = self.clone();
            let wake_state = self.clone();
            let query_state = self.clone();
            AxumRouter::new()
                .route(
                    "/sleep",
                    axum::routing::post(
                        move |axum::extract::RawQuery(query): axum::extract::RawQuery| {
                            let state = sleep_state.clone();
                            async move {
                                if state.fail.load(Ordering::Acquire) {
                                    return StatusCode::INTERNAL_SERVER_ERROR;
                                }
                                state.sleep_calls.fetch_add(1, Ordering::AcqRel);
                                state.levels.lock().push(query.unwrap_or_default());
                                state.sleeping.store(true, Ordering::Release);
                                StatusCode::OK
                            }
                        },
                    ),
                )
                .route(
                    "/wake_up",
                    axum::routing::post(move || {
                        let state = wake_state.clone();
                        async move {
                            state.wake_calls.fetch_add(1, Ordering::AcqRel);
                            state.sleeping.store(false, Ordering::Release);
                            StatusCode::OK
                        }
                    }),
                )
                .route(
                    "/is_sleeping",
                    axum::routing::get(move || {
                        let state = query_state.clone();
                        async move {
                            axum::Json(serde_json::json!({
                                "is_sleeping": state.sleeping.load(Ordering::Acquire),
                            }))
                        }
                    }),
                )
        }
    }

    /// Builds an idle-drain proxy whose upstreams are real mock engines.
    async fn sleepy_fleet(mode: &str) -> (Proxy, SleepyEngine, SleepyEngine) {
        let first = SleepyEngine::default();
        let second = SleepyEngine::default();
        let (a, engine_a) = start_upstream(first.router()).await;
        let (b, engine_b) = start_upstream(second.router()).await;
        // The mock engines must outlive the test body: dropping the join
        // handles would abort them mid-actuation.
        std::mem::forget((engine_a, engine_b));
        (idle_drain_proxy(&[a, b], mode), first, second)
    }

    /// Drives the policy clock and then converges parking, which is what the
    /// production loop does each round.
    async fn advance_and_converge(proxy: &Proxy, ms: u64) {
        let state = proxy.inner.idle_drain.as_ref().expect("policy enabled");
        let observations = proxy.idle_drain_observations();
        let decision = state.policy.lock().tick(ms, &observations);
        proxy.publish_idle_drain(&decision);
        proxy.converge_engine_parking(&decision).await;
    }

    fn park_states(proxy: &Proxy) -> Vec<ParkState> {
        proxy
            .inner
            .idle_drain
            .as_ref()
            .expect("policy enabled")
            .park
            .lock()
            .clone()
    }

    #[tokio::test]
    async fn an_idle_replica_is_slept_with_the_documented_vllm_query_string() {
        let (proxy, first, second) = sleepy_fleet("drain").await;
        // Past the idle window, then past the drain grace.
        advance_and_converge(&proxy, 61_000).await;
        advance_and_converge(&proxy, 63_000).await;

        let slept =
            first.sleep_calls.load(Ordering::Acquire) + second.sleep_calls.load(Ordering::Acquire);
        assert_eq!(
            slept, 1,
            "exactly one replica parks; the warm floor keeps one"
        );
        let levels = first
            .levels
            .lock()
            .iter()
            .chain(second.levels.lock().iter())
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(levels, vec!["level=1&mode=abort".to_owned()]);
        assert!(park_states(&proxy).contains(&ParkState::Parked));
    }

    #[tokio::test]
    async fn sleeping_a_replica_forgets_its_cache_locality() {
        let (proxy, _first, _second) = sleepy_fleet("drain").await;
        let body = long_chat(8);
        let fingerprints = proxy.inner.router.fingerprints(body.as_bytes());
        assert!(!fingerprints.is_empty());
        proxy.inner.router.observe(0, &fingerprints);
        proxy.inner.router.observe(1, &fingerprints);
        advance_and_converge(&proxy, 61_000).await;
        advance_and_converge(&proxy, 63_000).await;
        let parked = park_states(&proxy)
            .iter()
            .position(|state| *state == ParkState::Parked)
            .expect("one replica parked");

        // vLLM sleep discards the KV cache, so a woken replica is cold: its
        // prefix index must not keep attracting the sessions it used to hold.
        let decision = proxy.inner.router.route_prepared(body.len(), &fingerprints);
        let overlap = |upstream: usize| {
            decision
                .candidate_state
                .iter()
                .find(|state| state.index == upstream)
                .unwrap()
                .overlap_blocks
        };
        assert_eq!(overlap(parked), 0);
        assert!(
            overlap(1 - parked) > 0,
            "the warm replica keeps its prefixes"
        );
    }

    #[tokio::test]
    async fn a_parked_replica_stays_fenced_from_routing_until_its_wake_returns() {
        let (proxy, _first, _second) = sleepy_fleet("drain").await;
        advance_and_converge(&proxy, 61_000).await;
        advance_and_converge(&proxy, 63_000).await;
        let parked = park_states(&proxy)
            .iter()
            .position(|state| *state == ParkState::Parked)
            .expect("one replica parked");
        assert!(proxy.inner.router.drained(parked));

        // Traffic arrives. The policy wants the replica running immediately,
        // but its weights are still in host memory, so routing must keep
        // withholding it until the wake call has actually returned.
        observe_idle_drain_activity_at(&proxy, 63_500);
        advance_and_converge(&proxy, 64_000).await;
        assert_eq!(park_states(&proxy)[parked], ParkState::Awake);
        assert!(!proxy.inner.router.drained(parked));
    }

    #[tokio::test]
    async fn a_failed_sleep_leaves_the_replica_fenced_rather_than_assumed_awake() {
        let first = SleepyEngine::default();
        let second = SleepyEngine::default();
        first.fail.store(true, Ordering::Release);
        second.fail.store(true, Ordering::Release);
        let (a, engine_a) = start_upstream(first.router()).await;
        let (b, engine_b) = start_upstream(second.router()).await;
        // The mock engines must outlive the test body: dropping the join
        // handles would abort them mid-actuation.
        std::mem::forget((engine_a, engine_b));
        let proxy = idle_drain_proxy(&[a, b], "drain");

        advance_and_converge(&proxy, 61_000).await;
        advance_and_converge(&proxy, 63_000).await;

        let unknown = park_states(&proxy)
            .iter()
            .position(|state| *state == ParkState::Unknown)
            .expect("the failed replica is unknown, not awake");
        assert!(
            proxy.inner.router.drained(unknown),
            "an engine that may or may not have slept must not receive traffic"
        );
    }

    #[tokio::test]
    async fn an_unknown_replica_is_reconciled_from_the_engine_rather_than_guessed() {
        let (proxy, first, _second) = sleepy_fleet("drain").await;
        {
            let state = proxy.inner.idle_drain.as_ref().unwrap();
            *state.park.lock() = vec![ParkState::Unknown, ParkState::Awake];
        }
        // The engine reports it is awake, so the balancer may unfence it.
        advance_and_converge(&proxy, 1_000).await;
        assert_eq!(park_states(&proxy)[0], ParkState::Awake);
        assert_eq!(first.wake_calls.load(Ordering::Acquire), 0);
        assert_eq!(first.sleep_calls.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn park_state_is_exported_in_observe_mode_so_a_soak_can_read_it() {
        let (proxy, _first, _second) = sleepy_fleet("observe").await;
        advance_and_converge(&proxy, 61_000).await;
        let exported = proxy
            .inner
            .metrics
            .engine_park_state
            .with_label_values(&[proxy.upstream_label(0)])
            .get();
        assert!(exported.to_bits() == ParkState::Awake.code().to_bits());
    }

    #[tokio::test]
    async fn the_actuator_never_touches_an_engine_in_observe_mode() {
        // Observe mode with the sleep actuator is rejected at startup, so the
        // only reachable observe configuration is a non-actuating one.
        let (proxy, first, second) = sleepy_fleet("observe").await;
        advance_and_converge(&proxy, 61_000).await;
        advance_and_converge(&proxy, 63_000).await;
        assert_eq!(first.sleep_calls.load(Ordering::Acquire), 0);
        assert_eq!(second.sleep_calls.load(Ordering::Acquire), 0);
        assert!(
            park_states(&proxy)
                .iter()
                .all(|state| *state == ParkState::Awake)
        );
    }

    #[tokio::test]
    async fn idle_drain_disabled_by_default_and_carries_no_state() {
        let proxy = proxy_for(&upstreams_pair());
        assert!(proxy.inner.idle_drain.is_none());
        // The loop must return immediately rather than spin when disabled.
        tokio::time::timeout(Duration::from_secs(1), proxy.clone().idle_drain_loop())
            .await
            .expect("disabled drain loop returns");
    }

    #[tokio::test]
    async fn idle_drain_fences_one_replica_from_routing_after_the_idle_window() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        // Inside the window nothing is fenced.
        advance_idle_drain(&proxy, 30_000);
        assert!(!proxy.inner.router.drained(0));
        assert!(!proxy.inner.router.drained(1));

        advance_idle_drain(&proxy, 90_000);
        assert!(!proxy.inner.router.drained(0), "one replica stays warm");
        assert!(proxy.inner.router.drained(1));

        // The fenced replica must not be selectable for dispatch.
        assert!(proxy.inner.router.acquire_if_healthy(1, 1).is_none());
        assert!(proxy.inner.router.acquire_if_healthy(0, 1).is_some());
    }

    #[tokio::test]
    async fn idle_drain_observe_mode_never_fences_routing() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "observe");
        advance_idle_drain(&proxy, 90_000);
        advance_idle_drain(&proxy, 120_000);
        // State advanced, but both replicas remain routable.
        assert!(!proxy.inner.router.drained(0));
        assert!(!proxy.inner.router.drained(1));
        assert!(proxy.inner.router.acquire_if_healthy(1, 1).is_some());
    }

    #[tokio::test]
    async fn adaptive_topology_fence_survives_idle_drain_ticks() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        proxy.set_topology_active(&[0]).unwrap();
        assert!(!proxy.inner.router.drained(0));
        assert!(proxy.inner.router.drained(1));

        advance_idle_drain(&proxy, 90_000);
        advance_idle_drain(&proxy, 120_000);
        assert!(
            proxy.inner.router.drained(1),
            "idle-drain must not admit an inactive topology member"
        );

        proxy.set_topology_active(&[1]).unwrap();
        assert!(proxy.inner.router.drained(0));
        assert!(
            proxy.inner.router.drained(1),
            "changing topology must preserve an independent idle-drain fence"
        );

        let observe = idle_drain_proxy(&upstreams_pair(), "observe");
        observe.set_topology_active(&[0]).unwrap();
        observe.set_topology_active(&[1]).unwrap();
        assert!(!observe.inner.router.drained(1));
    }

    #[tokio::test]
    async fn health_counts_only_active_topology_members() {
        let proxy = proxy_for(&upstreams_pair());
        proxy.router().set_healthy(0, true);
        proxy.router().set_healthy(1, false);
        proxy.set_topology_active(&[0]).unwrap();
        let response = Proxy::health(State(proxy)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(body["healthy_replicas"], 1);
        assert_eq!(body["active_replicas"], 1);
        assert_eq!(body["total_replicas"], 2);
        assert_eq!(body["replicas"][0]["active"], true);
        assert_eq!(body["replicas"][1]["active"], false);
    }

    /// Records activity on the policy's injected clock. Production calls
    /// [`Proxy::observe_idle_drain_activity`], which reads the same monotonic
    /// origin the loop ticks from; tests drive both explicitly so the two
    /// cannot disagree.
    fn observe_idle_drain_activity_at(proxy: &Proxy, ms: u64) {
        proxy
            .inner
            .idle_drain
            .as_ref()
            .expect("policy enabled")
            .policy
            .lock()
            .observe_activity(ms);
    }

    #[tokio::test]
    async fn request_activity_resumes_a_fenced_replica() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        advance_idle_drain(&proxy, 90_000);
        assert!(proxy.inner.router.drained(1));

        observe_idle_drain_activity_at(&proxy, 90_050);
        advance_idle_drain(&proxy, 90_100);
        assert!(
            !proxy.inner.router.drained(1),
            "traffic must restore capacity immediately"
        );
        assert!(proxy.inner.router.acquire_if_healthy(1, 1).is_some());
    }

    #[tokio::test]
    async fn serving_a_request_records_idle_drain_activity() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        let state = proxy.inner.idle_drain.as_ref().expect("policy enabled");
        // The real request path stamps activity from the shared monotonic
        // origin, which must be at or after the policy's construction point.
        proxy.observe_idle_drain_activity();
        let stamped = state.policy.lock().config().mode;
        assert_eq!(stamped, crate::idle_drain::IdleDrainMode::Drain);
        // A tick at that same origin sees a fleet that is not yet idle.
        let observations = vec![
            UpstreamObservation {
                healthy: true,
                inflight: 0,
                awake: true,
            };
            2
        ];
        let decision = state.policy.lock().tick(state.now_ms(), &observations);
        assert!(!decision.idle, "activity just recorded cannot be idle");
        assert_eq!(decision.desired_running(), 2);
    }

    #[tokio::test]
    async fn idle_drain_publishes_state_and_stop_intent_metrics() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        advance_idle_drain(&proxy, 90_000);
        let metrics = &proxy.inner.metrics;
        assert!((metrics.idle_drain_fleet_idle.get() - 1.0).abs() < f64::EPSILON);
        let parked = metrics
            .idle_drain_state
            .with_label_values(&["http://b:8000"])
            .get();
        assert!((parked - 1.0).abs() < f64::EPSILON, "draining");
        assert!(
            (metrics
                .idle_drain_desired_running
                .with_label_values(&["http://b:8000"])
                .get())
            .abs()
                < f64::EPSILON,
            "policy no longer wants the parked engine running"
        );
        // Still draining, so stopping it is not yet safe.
        assert!(
            (metrics
                .idle_drain_safe_to_stop
                .with_label_values(&["http://b:8000"])
                .get())
            .abs()
                < f64::EPSILON
        );

        // Past the grace period it becomes safe to stop.
        advance_idle_drain(&proxy, 92_000);
        assert!(
            (metrics
                .idle_drain_safe_to_stop
                .with_label_values(&["http://b:8000"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        // The warm replica is never reported stoppable.
        assert!(
            (metrics
                .idle_drain_safe_to_stop
                .with_label_values(&["http://a:8000"])
                .get())
            .abs()
                < f64::EPSILON
        );
    }

    /// The Grafana readiness panel combines `ramjet_upstream_up` with
    /// `ramjet_idle_drain_state` by matching on the `upstream` label. If the
    /// two ever disagree on the label value the join silently yields nothing
    /// and the panel goes blank, so the contract is pinned here.
    fn upstream_labels(collector: &dyn prometheus::core::Collector) -> Vec<String> {
        let mut values = collector
            .collect()
            .iter()
            .flat_map(prometheus::proto::MetricFamily::get_metric)
            .flat_map(prometheus::proto::Metric::get_label)
            .filter(|label| label.name() == "upstream")
            .map(|label| label.value().to_owned())
            .collect::<Vec<_>>();
        values.sort_unstable();
        values.dedup();
        values
    }

    #[tokio::test]
    async fn idle_drain_metrics_use_the_same_upstream_labels_as_upstream_up() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        advance_idle_drain(&proxy, 90_000);
        proxy.publish_upstream_health(0, true);
        proxy.publish_upstream_health(1, true);

        let metrics = &proxy.inner.metrics;
        let up = upstream_labels(&metrics.upstream_up);
        assert_eq!(up, vec!["http://a:8000", "http://b:8000"]);
        assert_eq!(upstream_labels(&metrics.idle_drain_state), up);
        assert_eq!(upstream_labels(&metrics.idle_drain_desired_running), up);
        assert_eq!(upstream_labels(&metrics.idle_drain_safe_to_stop), up);
    }

    #[tokio::test]
    async fn health_reports_drain_state_without_marking_a_parked_replica_unhealthy() {
        let proxy = idle_drain_proxy(&upstreams_pair(), "drain");
        advance_idle_drain(&proxy, 90_000);
        let response = Proxy::health(State(proxy.clone())).await;
        let body = axum::body::to_bytes(response.into_body(), 64 << 10)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let replicas = value["replicas"].as_array().expect("replicas");
        assert_eq!(replicas[0]["idle_drain"], "warm");
        assert_eq!(replicas[1]["idle_drain"], "draining");
        // A parked replica is still healthy; only its routing is withheld.
        assert_eq!(replicas[1]["healthy"], true);
        assert_eq!(value["status"], "ok");
    }

    fn guarded_proxy(upstreams: &[Url]) -> (Proxy, TestDsparkState) {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let mut config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_DSPARK_GUARD_MODE" => Some("observe".to_owned()),
            _ => None,
        })
        .unwrap();
        // Production config requires compatibility admission before this mode;
        // the integration test injects the already-attested commitment below.
        config.dspark_guard_mode = DsparkGuardMode::Quarantine;
        let state = TestDsparkState::configure(&mut config);
        (proxy_for_config(config, Arc::from([])), state)
    }

    fn dspark_counters(window: u64) -> DsparkCounters {
        DsparkCounters::synthetic(window, window * 256, 0, vec![0; 5].into_boxed_slice())
    }

    fn quarantine_replica(proxy: &Proxy, upstream: usize, commitment: u8) {
        let guard = &proxy.inner.dspark_guards[upstream];
        let incarnation = Some([commitment; 32]);
        let upstream_label = proxy.upstream_label(upstream);
        for window in 0..=3 {
            let application = guard.apply(
                GuardPublication {
                    router: &proxy.inner.router,
                    metrics: proxy.inner.metrics.as_ref(),
                    warmup: None,
                    upstream,
                    upstream_label,
                    store: proxy.inner.dspark_guard_store.as_deref(),
                },
                Ok(dspark_counters(window)),
                incarnation,
            );
            proxy.record_dspark_guard(upstream, &application);
        }
        let status = guard.status();
        assert_eq!(status.state, ReliabilityState::Quarantined);
        assert!(status.quarantined);
        assert!(!status.effective_healthy);
    }

    fn proxy_for_config_with_manifest(config: Config, manifest: CompatibilityManifest) -> Proxy {
        let registry = Registry::new();
        let metrics = Arc::new(Metrics::new(&registry).unwrap());
        let router = Arc::new(Router::new(crate::router::RouterConfig {
            upstreams: config.upstreams.clone(),
            alpha: config.route_alpha,
            chunk_bytes: config.route_chunk_bytes,
            max_prefix_bytes: config.route_max_prefix_bytes,
            max_overlap_blocks: config.route_max_overlap_blocks,
            index_capacity: config.route_index_capacity,
            load_unit_bytes: config.route_load_unit_bytes,
            max_load_units: config.route_max_load_units,
            projected_load: config.route_projected_load,
            speculation_mode: config.route_speculation_mode,
            speculation_profiles: config.route_speculation_profiles.clone(),
            affinity: config.affinity,
            affinity_horizon: config.route_affinity_horizon.clone(),
            affinity_basis: crate::config::AffinityBasis::Absolute,
            affinity_groups: Vec::new(),
        }));
        let client = reqwest::Client::new();
        let tokenizer = TokenizerObserver::with_test_attestation(
            &config,
            client.clone(),
            Arc::clone(&metrics),
            manifest,
            test_serving_runtime_manifest(),
        );
        let journal = RouteJournal::new(config.route_journal);
        let session_affinity = SessionAffinity::new(&config, Arc::clone(&metrics));
        let decision_state_affinity = DecisionStateAffinity::new(
            config.api_profile == ApiProfile::Solomon,
            config.decision_state_affinity_capacity,
        );
        Proxy::from_parts(
            config,
            client,
            metrics,
            router,
            Arc::from([]),
            journal,
            session_affinity,
            decision_state_affinity,
            tokenizer,
        )
        .unwrap()
    }

    fn test_compatibility_manifest() -> CompatibilityManifest {
        CompatibilityManifest {
            schema_version: 1,
            model: ModelIdentity {
                id: "model".to_owned(),
                root: "root".to_owned(),
                max_model_len: 4096,
            },
            engine: EngineIdentity {
                version: "v1".to_owned(),
                image_digest: format!("sha256:{}", "a".repeat(64)),
            },
            tokenizer: TokenizerIdentity {
                sha256: "b".repeat(64),
            },
            renderer: RendererIdentity {
                profile: "profile".to_owned(),
            },
            admitted_request_classes: vec!["plain".to_owned()],
            goldens: Vec::new(),
        }
    }

    fn test_serving_runtime_manifest() -> ServingRuntimeManifest {
        let mut runtime: ServingRuntimeManifest = serde_json::from_slice(include_bytes!(
            "../compat/deepseek-v4-r34-serving-runtime.json"
        ))
        .unwrap();
        runtime.compatibility_manifest_sha256 = "c".repeat(64);
        runtime
    }

    fn test_serving_identity(digest: &str) -> serde_json::Value {
        let runtime = test_serving_runtime_manifest();
        serde_json::json!({
            "schema_version": 3,
            "incarnation": {
                "frontend": "boot-1:1:10",
                "engine_core": ["boot-1:2:20"],
            },
            "model": {"id": "model", "root": "root", "max_model_len": 4096},
            "engine": {
                "version": "v1",
                "image_digest": format!("sha256:{digest}"),
                "core_process_count": 1,
                "kv_events": {
                    "enable_kv_cache_events": true,
                    "publisher": "zmq",
                    "endpoint": "tcp://*:5557",
                    "replay_endpoint": "tcp://*:5558",
                    "buffer_steps": 10000,
                    "hwm": 100_000,
                    "max_queue_size": 100_000,
                    "topic": "",
                },
            },
            "tokenizer": {"sha256": "b".repeat(64)},
            "renderer": {"profile": "profile"},
            "runtime": {
                "argv_sha256": runtime.process.argv_sha256,
                "environment_sha256": runtime.process.environment_sha256,
                "packages_sha256": runtime.process.packages_sha256,
                "artifacts_sha256": runtime.process.artifacts_sha256,
            },
        })
    }

    fn trusted_inventory(tokens: &[u32]) -> SharedFencedInventory {
        let events = (!tokens.is_empty())
            .then(|| {
                KvEvent::BlockStored(BlockStored {
                    block_hashes: vec![ExternalBlockHash::Unsigned(1)],
                    parent_block_hash: None,
                    token_ids: tokens.to_vec(),
                    block_size: tokens.len(),
                    group_idx: Some(0),
                    kv_cache_spec_kind: Some("full_attention".to_owned()),
                    kv_cache_spec_sliding_window: None,
                    medium: Some("GPU".to_owned()),
                    locality: Some("LOCAL".to_owned()),
                    lora_name: None,
                    cache_namespace: None,
                    has_extra_keys: false,
                })
            })
            .into_iter()
            .collect();
        let mut inventory = FencedExactKvInventory::new(8, ExactIndexLimits::default());
        inventory
            .ingest_live(
                0,
                &KvEventBatch {
                    timestamp: 1.0,
                    events,
                    data_parallel_rank: Some(0),
                },
            )
            .unwrap();
        Arc::new(parking_lot::RwLock::new(inventory))
    }

    #[test]
    fn strips_hop_and_route_headers() {
        let mut source = HeaderMap::new();
        source.insert("authorization", "Bearer okay".parse().unwrap());
        source.insert("connection", "close".parse().unwrap());
        source.insert("x-ramjet-upstream", "secret".parse().unwrap());
        source.insert("x-session-id", "private-session".parse().unwrap());
        source.insert("x-request-id", "req_private".parse().unwrap());
        source.insert("x-ramjet-shadow-soak", "capture".parse().unwrap());
        let result = filtered_headers(&source);
        assert!(result.contains_key("authorization"));
        assert!(!result.contains_key("connection"));
        assert!(!result.contains_key("x-ramjet-upstream"));
        assert!(!result.contains_key("x-session-id"));
        assert_eq!(result["x-request-id"], "req_private");
        assert!(!result.contains_key("x-ramjet-shadow-soak"));
    }

    #[tokio::test]
    async fn atomic_identity_control_path_is_never_publicly_proxied() {
        let requests = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&requests);
        let upstream = AxumRouter::new().fallback(any(move || {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::Relaxed);
                Response::new(Body::from("private identity"))
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        for uri in [
            "/v1/mini-dynamo/identity",
            "/v1/mini-dynamo/identity/",
            "/v1/mini-dynamo/identity/private",
        ] {
            let request = Request::builder()
                .method(Method::GET)
                .uri(uri)
                .body(Body::empty())
                .unwrap();
            assert_eq!(proxy.serve(request).await.status(), StatusCode::NOT_FOUND);
        }
        assert_eq!(requests.load(Ordering::Relaxed), 0);
        task.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn minted_tokens_are_exchanged_for_the_master_bearer_and_accounted() {
        let seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let observed = Arc::clone(&seen);
        let upstream = AxumRouter::new().fallback(any(move |headers: HeaderMap| {
            let observed = Arc::clone(&observed);
            async move {
                observed.lock().push(
                    headers
                        .get("authorization")
                        .and_then(|value| value.to_str().ok())
                        .map(ToOwned::to_owned),
                );
                assert!(headers.get("x-api-key").is_none());
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":80}}}"#,
                    ))
                    .unwrap()
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let mut proxy = proxy_for_with_token(&[url], "engine-master");
        let mut nonce = [0_u8; 8];
        getrandom::fill(&mut nonce).unwrap();
        let dir =
            std::env::temp_dir().join(format!("rj-proxy-acct-{}", crate::ui_auth::hex(&nonce)));
        std::fs::create_dir(&dir).unwrap();
        let settings = crate::accounting::Settings::from_lookup(|key| match key {
            "RJ_API_TOKENS_MODE" => Some("on".to_owned()),
            "RJ_API_STATE_DIR" => Some(dir.to_string_lossy().into_owned()),
            _ => None,
        })
        .unwrap();
        let accounting =
            Arc::new(Accounting::new(&settings, Some("engine-master"), Vec::new(), None).unwrap());
        proxy.install_accounting(Arc::clone(&accounting)).unwrap();
        let router = accounting.tokens_router();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let admin = listener.local_addr().unwrap();
        let admin_task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let created: Value = serde_json::from_str(
            &reqwest::Client::new()
                .post(format!("http://{admin}/api/tokens"))
                .header("content-type", "application/json")
                .body(r#"{"name":"fleet"}"#)
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
        )
        .unwrap();
        let id = created["token"]["id"].as_str().unwrap().to_owned();
        let secret = created["secret"].as_str().unwrap().to_owned();

        let send = |credential: Option<(&'static str, String)>| {
            let mut builder = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header("content-type", "application/json");
            if let Some((name, value)) = credential {
                builder = builder.header(name, value);
            }
            builder
                .body(Body::from(
                    r#"{"model":"qwen","messages":[{"role":"user","content":"hello"}]}"#,
                ))
                .unwrap()
        };
        for credential in [
            ("authorization", format!("Bearer {secret}")),
            ("x-api-key", secret.clone()),
            ("authorization", "Bearer engine-master".to_owned()),
        ] {
            let response = proxy.serve(send(Some(credential))).await;
            assert_eq!(response.status(), StatusCode::OK);
            to_bytes(response.into_body(), usize::MAX).await.unwrap();
        }
        for credential in [
            None,
            Some(("authorization", "Bearer wrong".to_owned())),
            // Flip the last character; a fixed replacement equals the real
            // secret whenever the random secret already ends with it.
            Some((
                "authorization",
                format!(
                    "Bearer {}{}",
                    &secret[..secret.len() - 1],
                    if secret.ends_with('0') { '1' } else { '0' }
                ),
            )),
        ] {
            let response = proxy.serve(send(credential)).await;
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        }
        assert_eq!(
            *seen.lock(),
            vec![Some("Bearer engine-master".to_owned()); 3],
            "engines only ever see the master bearer"
        );

        let series = accounting
            .ledger()
            .series(
                &crate::usage_ledger::SeriesQuery {
                    granularity: crate::usage_ledger::Granularity::Minute,
                    ..crate::usage_ledger::SeriesQuery::default()
                },
                crate::usage_ledger::unix_ms(),
            )
            .unwrap();
        let totals = series
            .totals
            .iter()
            .map(|total| (total.key.as_str(), total.stats.requests))
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(totals.get(id.as_str()), Some(&2));
        assert_eq!(totals.get("master"), Some(&1));
        assert_eq!(totals.get("rejected"), Some(&3));
        let token_stats = &series
            .totals
            .iter()
            .find(|total| total.key == id)
            .unwrap()
            .stats;
        assert_eq!(token_stats.prompt_tokens, 200);
        assert_eq!(token_stats.cached_tokens, 160);
        assert_eq!(token_stats.cache_hit_ratio, Some(0.8));
        let recent = accounting
            .ledger()
            .recent(&crate::usage_ledger::RecentQuery::default())
            .unwrap();
        assert_eq!(recent[recent.len() - 1].model, "qwen");
        assert_eq!(recent[0].result, "auth_rejected");
        admin_task.abort();
        task.abort();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn shadow_soak_bearer_requires_one_exact_authorization_value() {
        let mut headers = HeaderMap::new();
        assert!(!bearer_matches(&headers, "secret"));
        headers.insert("authorization", "Basic secret".parse().unwrap());
        assert!(!bearer_matches(&headers, "secret"));
        headers.insert("authorization", "Bearer wrong".parse().unwrap());
        assert!(!bearer_matches(&headers, "secret"));
        headers.insert("authorization", "Bearer secret".parse().unwrap());
        assert!(bearer_matches(&headers, "secret"));
        headers.append("authorization", "Bearer secret".parse().unwrap());
        assert!(!bearer_matches(&headers, "secret"));
    }

    #[test]
    fn shadow_soak_marker_is_exact_single_and_bearer_authenticated() {
        let mut headers = HeaderMap::new();
        assert_eq!(
            shadow_soak_capture_requested(&headers, Some("secret")),
            Ok(false)
        );
        headers.insert("x-ramjet-shadow-soak", "wrong".parse().unwrap());
        assert_eq!(
            shadow_soak_capture_requested(&headers, Some("secret")),
            Err(StatusCode::BAD_REQUEST)
        );
        headers.insert("x-ramjet-shadow-soak", "capture".parse().unwrap());
        assert_eq!(
            shadow_soak_capture_requested(&headers, Some("secret")),
            Err(StatusCode::UNAUTHORIZED)
        );
        headers.insert("authorization", "Bearer secret".parse().unwrap());
        assert_eq!(
            shadow_soak_capture_requested(&headers, Some("secret")),
            Ok(true)
        );
        headers.append("x-ramjet-shadow-soak", "capture".parse().unwrap());
        assert_eq!(
            shadow_soak_capture_requested(&headers, Some("secret")),
            Err(StatusCode::BAD_REQUEST)
        );
    }

    #[test]
    fn only_explicit_shadow_admission_errors_carry_the_retry_header() {
        let retryable = shadow_soak_retryable_error("tokenizer_unavailable");
        assert_eq!(retryable.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            retryable
                .headers()
                .get("x-ramjet-shadow-soak-retry")
                .unwrap(),
            "tokenizer_unavailable"
        );
        let ordinary = json_error(StatusCode::SERVICE_UNAVAILABLE, "upstream unavailable");
        assert!(
            ordinary
                .headers()
                .get("x-ramjet-shadow-soak-retry")
                .is_none()
        );
    }

    #[tokio::test]
    async fn shadow_soak_capture_header_authenticates_and_hides_off_mode() {
        let proxy = proxy_for_with_token(&[Url::parse("http://127.0.0.1:1").unwrap()], "secret");
        let unauthorized = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("x-ramjet-shadow-soak", "capture")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            proxy.serve(unauthorized).await.status(),
            StatusCode::UNAUTHORIZED
        );

        let disabled = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("authorization", "Bearer secret")
            .header("x-ramjet-shadow-soak", "capture")
            .body(Body::empty())
            .unwrap();
        assert_eq!(proxy.serve(disabled).await.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn opaque_session_id_requires_one_bounded_nonempty_header() {
        let mut headers = HeaderMap::new();
        assert_eq!(opaque_session_id(&headers), OpaqueSession::Missing);
        headers.insert("x-session-id", "session-a".parse().unwrap());
        assert_eq!(
            opaque_session_id(&headers),
            OpaqueSession::Valid(b"session-a")
        );
        headers.append("x-session-id", "session-b".parse().unwrap());
        assert_eq!(opaque_session_id(&headers), OpaqueSession::Invalid);

        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", "".parse().unwrap());
        assert_eq!(opaque_session_id(&headers), OpaqueSession::Invalid);
        headers.insert("x-session-id", "x".repeat(257).parse().unwrap());
        assert_eq!(opaque_session_id(&headers), OpaqueSession::Invalid);
    }

    #[test]
    fn journal_request_id_omits_untrusted_values() {
        let mut headers = HeaderMap::new();
        assert_eq!(journal_request_id(&headers), None);
        headers.insert("x-request-id", "req_01m2.test:1".parse().unwrap());
        assert_eq!(
            journal_request_id(&headers),
            Some("req_01m2.test:1".to_owned())
        );
        headers.append("x-request-id", "req_second".parse().unwrap());
        assert_eq!(journal_request_id(&headers), None);

        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", "contains space".parse().unwrap());
        assert_eq!(journal_request_id(&headers), None);
        headers.insert("x-request-id", "x".repeat(129).parse().unwrap());
        assert_eq!(journal_request_id(&headers), None);
        headers.insert(
            "x-request-id",
            axum::http::HeaderValue::from_bytes(&[0x80]).unwrap(),
        );
        assert_eq!(journal_request_id(&headers), None);
    }

    #[tokio::test]
    async fn untrusted_request_ids_do_not_change_request_handling() {
        let requests = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&requests);
        let upstream = AxumRouter::new().fallback(any(move || {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::Relaxed);
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"choices":[]}"#))
                    .unwrap()
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);

        let mut duplicated = HeaderMap::new();
        duplicated.append("x-request-id", "first".parse().unwrap());
        duplicated.append("x-request-id", "second".parse().unwrap());
        let mut malformed = HeaderMap::new();
        malformed.insert("x-request-id", "contains space".parse().unwrap());
        let mut oversized = HeaderMap::new();
        oversized.insert("x-request-id", "x".repeat(129).parse().unwrap());
        let mut non_ascii = HeaderMap::new();
        non_ascii.insert(
            "x-request-id",
            axum::http::HeaderValue::from_bytes(&[0x80]).unwrap(),
        );

        for headers in [
            HeaderMap::new(),
            duplicated,
            malformed,
            oversized,
            non_ascii,
        ] {
            let mut request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(r#"{"model":"test","messages":[]}"#))
                .unwrap();
            *request.headers_mut() = headers;
            assert_eq!(proxy.serve(request).await.status(), StatusCode::OK);
        }
        assert_eq!(requests.load(Ordering::Relaxed), 5);
        task.abort();
    }

    #[test]
    fn joins_paths_and_queries_without_losing_base_prefix() {
        let base = Url::parse("http://engine:8000/prefix/").unwrap();
        let uri: Uri = "/v1/chat/completions?x=1".parse().unwrap();
        assert_eq!(
            upstream_url(&base, &uri).as_str(),
            "http://engine:8000/prefix/v1/chat/completions?x=1"
        );
    }

    #[test]
    fn solomon_health_requires_the_published_contract() {
        assert!(solomon_health_contract_matches(
            br#"{"contract":"solomon-v1","readout":"four_collapsed"}"#
        ));
        assert!(!solomon_health_contract_matches(br#"{"contract":"other"}"#));
        assert!(!solomon_health_contract_matches(b"not-json"));
    }

    #[test]
    fn response_usage_records_bounded_cache_outcome_and_ttft() {
        let proxy = proxy_for_models(
            &[Url::parse("http://127.0.0.1:1").unwrap()],
            &["glm-5.3-flash"],
        );
        let usage = Accumulator {
            prompt: Some(100.0),
            cached: Some(64.0),
            completion: Some(10.0),
            finish_reason: "stop".to_owned(),
            ..Accumulator::default()
        };

        proxy.record_usage(
            "chat",
            0,
            &usage,
            Duration::from_secs(2),
            Some(Duration::from_millis(500)),
        );

        let requests = proxy
            .inner
            .metrics
            .cache_requests
            .with_label_values(&["chat", "partial"])
            .get();
        assert!((requests - 1.0).abs() < f64::EPSILON);
        assert_eq!(
            proxy
                .inner
                .metrics
                .cache_ttft
                .with_label_values(&["chat", "partial"])
                .get_sample_count(),
            1
        );
        for (actual, expected) in [
            (
                proxy
                    .inner
                    .metrics
                    .model_prompt_tokens
                    .with_label_values(&["glm-5.3-flash"])
                    .get(),
                100.0,
            ),
            (
                proxy
                    .inner
                    .metrics
                    .model_cached_tokens
                    .with_label_values(&["glm-5.3-flash"])
                    .get(),
                64.0,
            ),
            (
                proxy
                    .inner
                    .metrics
                    .model_completion_tokens
                    .with_label_values(&["glm-5.3-flash"])
                    .get(),
                10.0,
            ),
            (
                proxy
                    .inner
                    .metrics
                    .model_requests
                    .with_label_values(&["glm-5.3-flash"])
                    .get(),
                1.0,
            ),
        ] {
            assert!((actual - expected).abs() < f64::EPSILON);
        }
    }

    #[tokio::test]
    async fn model_alias_rewrites_body_and_never_escapes_canonical_pool() {
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for model in ["glm", "glm", "uncensored"] {
            let app = AxumRouter::new().fallback(any(move |request: Request<Body>| async move {
                let response = if is_models_request(request.method(), request.uri()) {
                    serde_json::json!({"object":"list","data":[{"id":model,"object":"model"}]})
                } else {
                    let bytes = to_bytes(request.into_body(), MAX_REQUEST_BODY)
                        .await
                        .unwrap();
                    let body: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(body["model"], model);
                    serde_json::json!({"model":model,"choices":[]})
                };
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(response.to_string()))
                    .unwrap()
            }));
            let (url, task) = start_upstream(app).await;
            urls.push(url);
            tasks.push(task);
        }
        let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => Some("glm,glm,uncensored".to_owned()),
            "RJ_MODEL_ALIASES" => Some("qwen=glm".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let response = proxy
            .serve(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
        let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
        let models: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(models["data"].as_array().unwrap().len(), 3);
        assert!(
            models["data"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["id"] == "qwen")
        );
        for stock_upstream in [0, 1] {
            proxy.inner.router.set_healthy(1 - stock_upstream, false);
            proxy.inner.router.set_healthy(stock_upstream, true);
            for model in ["qwen", "glm", "uncensored", "unknown"] {
                let response = proxy.serve(Request::builder().method(Method::POST).uri("/v1/chat/completions").body(Body::from(format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#))).unwrap()).await;
                if model == "unknown" {
                    assert_eq!(response.status(), StatusCode::NOT_FOUND);
                    continue;
                }
                assert_eq!(response.status(), StatusCode::OK);
                let expected = if model == "uncensored" {
                    2
                } else {
                    stock_upstream
                };
                assert_eq!(
                    response.headers()["x-ramjet-upstream"],
                    expected.to_string()
                );
                let _ = to_bytes(response.into_body(), 4096).await.unwrap();
            }
        }
        proxy.inner.router.set_drained(0, true);
        proxy.inner.router.set_drained(1, true);
        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(r#"{"model":"qwen","messages":[]}"#))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn managed_alias_outage_fallback_and_legacy_routing() {
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for model in ["primary", "fallback"] {
            let app = AxumRouter::new().fallback(any(move |request: Request<Body>| async move {
                let response = if is_models_request(request.method(), request.uri()) {
                    serde_json::json!({"object":"list","data":[{"id":model,"object":"model"}]})
                } else {
                    let bytes = to_bytes(request.into_body(), MAX_REQUEST_BODY)
                        .await
                        .unwrap();
                    let body: Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(body["model"], model);
                    serde_json::json!({"model":model,"choices":[]})
                };
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(response.to_string()))
                    .unwrap()
            }));
            let (url, task) = start_upstream(app).await;
            urls.push(url);
            tasks.push(task);
        }
        let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => Some("primary,fallback".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));

        // Add an on_outage fallback from primary -> fallback and a legacy alias.
        proxy
            .model_aliases()
            .create(
                &crate::model_aliases::NewAlias {
                    alias: "primary".to_owned(),
                    target: "fallback".to_owned(),
                    mode: crate::model_aliases::AliasMode::OnOutage,
                    description: "outage cover".to_owned(),
                },
                1_760_000_000_000,
                |m| proxy.is_model_healthy(m),
            )
            .unwrap();
        proxy
            .model_aliases()
            .create(
                &crate::model_aliases::NewAlias {
                    alias: "legacy-v1".to_owned(),
                    target: "primary".to_owned(),
                    mode: crate::model_aliases::AliasMode::Always,
                    description: "legacy".to_owned(),
                },
                1_760_000_000_000,
                |m| proxy.is_model_healthy(m),
            )
            .unwrap();

        // While primary is healthy, primary and legacy-v1 both hit upstream 0.
        for model in ["primary", "legacy-v1"] {
            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/chat/completions")
                        .body(Body::from(format!(
                            r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#
                        )))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], "0");
            let _ = to_bytes(response.into_body(), 4096).await.unwrap();
        }

        // Primary goes down -> both primary and legacy-v1 transparently fail over to upstream 1.
        proxy.inner.router.set_healthy(0, false);
        for model in ["primary", "legacy-v1"] {
            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/chat/completions")
                        .body(Body::from(format!(
                            r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#
                        )))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], "1");
            let _ = to_bytes(response.into_body(), 4096).await.unwrap();
        }

        // Overview reflects the active redirect while primary is down.
        let overview = proxy.models_overview(true);
        let primary_view = overview.models.iter().find(|m| m.id == "primary").unwrap();
        assert_eq!(primary_view.status, "unavailable");
        assert_eq!(
            primary_view
                .active_redirect
                .as_ref()
                .map(|r| r.target.as_str()),
            Some("fallback")
        );

        // Primary recovers -> traffic returns to upstream 0.
        proxy.inner.router.set_healthy(0, true);
        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"model":"primary","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "0");

        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn multi_model_mode_combines_discovery_and_routes_only_to_the_owner() {
        let qwen_requests = Arc::new(AtomicUsize::new(0));
        let qwen_counter = Arc::clone(&qwen_requests);
        let qwen = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&qwen_counter);
            async move {
                if is_models_request(request.method(), request.uri()) {
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"object":"list","data":[{"id":"qwen3.8-flash-next","object":"model","max_model_len":262144},{"id":"unconfigured-qwen-alias","object":"model"}]}"#,
                        ))
                        .unwrap();
                }
                counter.fetch_add(1, Ordering::Relaxed);
                let body = to_bytes(request.into_body(), MAX_REQUEST_BODY).await.unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(request["model"], "qwen3.8-flash-next");
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"engine":"qwen"}"#))
                    .unwrap()
            }
        }));
        let glm_requests = Arc::new(AtomicUsize::new(0));
        let glm_counter = Arc::clone(&glm_requests);
        let glm = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&glm_counter);
            async move {
                if is_models_request(request.method(), request.uri()) {
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"object":"list","data":[{"id":"glm-5.3-flash","object":"model","context_length":524288}]}"#,
                        ))
                        .unwrap();
                }
                counter.fetch_add(1, Ordering::Relaxed);
                let body = to_bytes(request.into_body(), MAX_REQUEST_BODY).await.unwrap();
                let request: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(request["model"], "glm-5.3-flash");
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"engine":"glm"}"#))
                    .unwrap()
            }
        }));
        let (qwen_url, qwen_task) = start_upstream(qwen).await;
        let (glm_url, glm_task) = start_upstream(glm).await;
        let proxy = proxy_for_models(
            &[qwen_url, glm_url],
            &["qwen3.8-flash-next", "glm-5.3-flash"],
        );

        let models = Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let response = proxy.serve(models).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().get("x-ramjet-upstream").is_none());
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let models: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(models["object"], "list");
        assert_eq!(models["data"].as_array().unwrap().len(), 2);
        assert_eq!(models["data"][0]["id"], "glm-5.3-flash");
        assert_eq!(models["data"][0]["context_length"], 507_904);
        assert_eq!(models["data"][1]["id"], "qwen3.8-flash-next");
        assert_eq!(models["data"][1]["max_model_len"], 245_760);

        for (model, expected_upstream, expected_body) in [
            (
                "qwen3.8-flash-next",
                "0",
                br#"{"engine":"qwen"}"#.as_slice(),
            ),
            ("glm-5.3-flash", "1", br#"{"engine":"glm"}"#.as_slice()),
        ] {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(format!(
                    r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}]}}"#
                )))
                .unwrap();
            let response = proxy.serve(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], expected_upstream);
            assert_eq!(
                to_bytes(response.into_body(), 1024).await.unwrap(),
                expected_body
            );
        }
        assert_eq!(qwen_requests.load(Ordering::Relaxed), 1);
        assert_eq!(glm_requests.load(Ordering::Relaxed), 1);
        for model in ["qwen3.8-flash-next", "glm-5.3-flash"] {
            assert_model_outcome(&proxy, model, "complete");
        }
        qwen_task.abort();
        glm_task.abort();
    }

    /// The live node06 shape with the long-prompt lane on the second GLM
    /// replica, a 4 KiB threshold, and one counting echo upstream per slot.
    async fn long_prompt_lane_fleet(
        short: &'static str,
    ) -> (Proxy, Vec<Url>, Vec<tokio::task::JoinHandle<()>>) {
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for index in 0..4 {
            let app = AxumRouter::new().fallback(any(move || async move {
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(format!(r#"{{"engine":{index}}}"#)))
                    .unwrap()
            }));
            let (url, task) = start_upstream(app).await;
            urls.push(url);
            tasks.push(task);
        }
        let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => {
                Some("qwen3.8-flash-next,glm-5.3-flash,glm-5.3-flash,kev-latest".to_owned())
            }
            "RJ_UPSTREAM_APIS" => Some("openai,openai,openai,systemone".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_BYTES" => Some("4096".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_UPSTREAMS" => Some("-,-,lane,-".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_SHORT" => Some(short.to_owned()),
            _ => None,
        })
        .unwrap();
        (proxy_for_config(config, Arc::from([])), urls, tasks)
    }

    async fn served_upstream(proxy: &Proxy, model: &str, salt: usize, bytes: usize) -> String {
        // A distinct leading salt keeps every prompt cold, so prefix affinity
        // cannot explain where it lands.
        let content = format!("{salt:08} {}", "x".repeat(bytes));
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                serde_json::json!({
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                })
                .to_string(),
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        response.headers()["x-ramjet-upstream"]
            .to_str()
            .unwrap()
            .to_owned()
    }

    fn long_prompt_count(proxy: &Proxy, upstream: &Url, outcome: &str) -> f64 {
        proxy
            .inner
            .metrics
            .route_long_prompt
            .with_label_values(&[upstream.as_str().trim_end_matches('/'), outcome])
            .get()
    }

    #[tokio::test]
    async fn long_prompts_are_confined_to_the_lane_and_short_prompts_are_not() {
        let (proxy, urls, tasks) = long_prompt_lane_fleet("shared").await;

        let mut short = HashSet::new();
        for salt in 0..8 {
            short.insert(served_upstream(&proxy, "glm-5.3-flash", salt, 256).await);
        }
        assert_eq!(
            short,
            ["1".to_owned(), "2".to_owned()].into(),
            "short prompts still use both GLM replicas, lane included"
        );

        for salt in 100..108 {
            assert_eq!(
                served_upstream(&proxy, "glm-5.3-flash", salt, 8_192).await,
                "2"
            );
        }
        // A model without a lane member is unaffected by the threshold.
        assert_eq!(
            served_upstream(&proxy, "qwen3.8-flash-next", 200, 8_192).await,
            "0"
        );

        assert!((long_prompt_count(&proxy, &urls[2], "lane") - 8.0).abs() < f64::EPSILON);
        for url in &urls {
            assert!(long_prompt_count(&proxy, url, "fallback").abs() < f64::EPSILON);
        }
        assert!(long_prompt_count(&proxy, &urls[0], "lane").abs() < f64::EPSILON);
        for task in tasks {
            task.abort();
        }
    }

    async fn long_session_fleet() -> (Proxy, Vec<Url>, Vec<tokio::task::JoinHandle<()>>) {
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for index in 0..2 {
            let app = AxumRouter::new().fallback(any(move || async move {
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(format!(
                        r#"{{"engine":{index},"choices":[{{"message":{{"content":"ok"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":400000,"completion_tokens":5,"prompt_tokens_details":{{"cached_tokens":0}}}}}}"#
                    )))
                    .unwrap()
            }));
            let (url, task) = start_upstream(app).await;
            urls.push(url);
            tasks.push(task);
        }
        let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_ROUTE_LONG_SESSION_TOKENS" => Some("50000".to_owned()),
            "RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS" => Some("450000".to_owned()),
            _ => None,
        })
        .unwrap();
        (proxy_for_config(config, Arc::from([])), urls, tasks)
    }

    /// A conversation sharing the fleet's system prompt, distinct after it.
    async fn conversation_upstream(proxy: &Proxy, conversation: char, turns: usize) -> String {
        let mut messages =
            vec![serde_json::json!({"role": "system", "content": "s".repeat(2_048)})];
        for turn in 0..turns {
            messages.push(serde_json::json!({
                "role": "user",
                "content": format!("{turn}{}", conversation.to_string().repeat(8_192)),
            }));
            messages.push(serde_json::json!({"role": "assistant", "content": "ok"}));
        }
        messages.pop();
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                serde_json::json!({"model": "m", "messages": messages}).to_string(),
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let upstream = response.headers()["x-ramjet-upstream"]
            .to_str()
            .unwrap()
            .to_owned();
        to_bytes(response.into_body(), usize::MAX).await.unwrap();
        upstream
    }

    #[tokio::test]
    async fn long_conversations_that_cannot_share_a_kv_pool_are_kept_apart() {
        let (proxy, urls, tasks) = long_session_fleet().await;
        let home_a = conversation_upstream(&proxy, 'a', 1).await;
        // B shares A's system prompt, so prefix affinity alone sends it to
        // A's replica, where 400k + B does not fit a 450k pool.
        let home_b = conversation_upstream(&proxy, 'b', 1).await;
        assert_ne!(home_a, home_b);
        let moved = proxy
            .inner
            .metrics
            .route_long_session
            .with_label_values(&[
                urls[home_b.parse::<usize>().unwrap()]
                    .as_str()
                    .trim_end_matches('/'),
                "moved",
            ])
            .get();
        assert!((moved - 1.0).abs() < f64::EPSILON);
        // Each continues on its own replica.
        for turns in 2..4 {
            assert_eq!(conversation_upstream(&proxy, 'a', turns).await, home_a);
            assert_eq!(conversation_upstream(&proxy, 'b', turns).await, home_b);
        }
        for task in tasks {
            task.abort();
        }
    }

    fn long_prompt_short_count(proxy: &Proxy, upstream: &Url, outcome: &str) -> f64 {
        proxy
            .inner
            .metrics
            .route_long_prompt_short
            .with_label_values(&[upstream.as_str().trim_end_matches('/'), outcome])
            .get()
    }

    #[tokio::test]
    async fn an_exclusive_lane_keeps_short_prompts_off_the_lane_replica() {
        let (proxy, urls, tasks) = long_prompt_lane_fleet("exclusive").await;
        for salt in 0..8 {
            assert_eq!(
                served_upstream(&proxy, "glm-5.3-flash", salt, 256).await,
                "1",
                "short prompts stay on the protected replica"
            );
        }
        for salt in 100..104 {
            assert_eq!(
                served_upstream(&proxy, "glm-5.3-flash", salt, 8_192).await,
                "2"
            );
        }
        // A model without a lane member is unaffected.
        assert_eq!(
            served_upstream(&proxy, "qwen3.8-flash-next", 200, 256).await,
            "0"
        );
        assert!((long_prompt_short_count(&proxy, &urls[1], "excluded") - 8.0).abs() < f64::EPSILON);
        assert!((long_prompt_count(&proxy, &urls[2], "lane") - 4.0).abs() < f64::EPSILON);
        assert!(long_prompt_short_count(&proxy, &urls[0], "excluded").abs() < f64::EPSILON);

        // With the protected replica fenced, short prompts use the lane.
        proxy.inner.router.set_healthy(1, false);
        for salt in 300..304 {
            assert_eq!(
                served_upstream(&proxy, "glm-5.3-flash", salt, 256).await,
                "2",
                "availability beats isolation"
            );
        }
        assert!(
            (long_prompt_short_count(&proxy, &urls[2], "excluded_fallback") - 4.0).abs()
                < f64::EPSILON
        );
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn an_excluded_short_prompt_fails_over_to_the_lane() {
        let calls = [0, 1].map(|_| Arc::new(AtomicUsize::new(0)));
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for (status, calls) in [StatusCode::SERVICE_UNAVAILABLE, StatusCode::OK]
            .iter()
            .zip(&calls)
        {
            let (url, task) = start_upstream(counting_upstream(*status, Arc::clone(calls))).await;
            urls.push(url);
            tasks.push(task);
        }
        let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => Some("glm-5.3-flash,glm-5.3-flash".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_BYTES" => Some("4096".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_UPSTREAMS" => Some("-,lane".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_SHORT" => Some("exclusive".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));

        // The protected replica still looks healthy, so the request is
        // excluded from the lane; its 503 must not end the request.
        assert_eq!(
            served_upstream(&proxy, "glm-5.3-flash", 0, 256).await,
            "1",
            "availability beats isolation"
        );
        assert_eq!(
            calls.each_ref().map(|calls| calls.load(Ordering::Relaxed)),
            [1, 1]
        );
        assert!((long_prompt_short_count(&proxy, &urls[0], "excluded") - 1.0).abs() < f64::EPSILON);
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn failover_tries_every_protected_replica_before_the_lane() {
        let calls = [0, 1, 2].map(|_| Arc::new(AtomicUsize::new(0)));
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for (status, calls) in [
            StatusCode::SERVICE_UNAVAILABLE,
            StatusCode::OK,
            StatusCode::OK,
        ]
        .iter()
        .zip(&calls)
        {
            let (url, task) = start_upstream(counting_upstream(*status, Arc::clone(calls))).await;
            urls.push(url);
            tasks.push(task);
        }
        // The lane is on another node, so node-aware failover would prefer
        // it over the protected replica sharing the failed one's node.
        urls[2].set_host(Some("localhost")).unwrap();
        let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => Some("glm-5.3-flash,glm-5.3-flash,glm-5.3-flash".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_BYTES" => Some("4096".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_UPSTREAMS" => Some("-,-,lane".to_owned()),
            "RJ_ROUTE_LONG_PROMPT_SHORT" => Some("exclusive".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        for salt in 0..6 {
            // A 503 marks the replica down; restore it so every request
            // starts from both protected replicas.
            proxy.inner.router.set_healthy(0, true);
            assert_eq!(
                served_upstream(&proxy, "glm-5.3-flash", salt, 256).await,
                "1"
            );
        }
        assert!(
            calls[0].load(Ordering::Relaxed) > 0,
            "the failing replica was tried"
        );
        assert_eq!(calls[2].load(Ordering::Relaxed), 0, "the lane stayed idle");
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn a_fenced_lane_falls_back_to_the_protected_replica() {
        let (proxy, urls, tasks) = long_prompt_lane_fleet("shared").await;
        for (fence, restore) in [
            (
                (|proxy: &Proxy| proxy.inner.router.set_healthy(2, false)) as fn(&Proxy),
                (|proxy: &Proxy| proxy.inner.router.set_healthy(2, true)) as fn(&Proxy),
            ),
            (
                |proxy: &Proxy| proxy.inner.router.set_drained(2, true),
                |proxy: &Proxy| proxy.inner.router.set_drained(2, false),
            ),
        ] {
            fence(&proxy);
            for salt in 0..4 {
                assert_eq!(
                    served_upstream(&proxy, "glm-5.3-flash", salt, 8_192).await,
                    "1",
                    "availability beats isolation"
                );
            }
            restore(&proxy);
        }
        assert!((long_prompt_count(&proxy, &urls[1], "fallback") - 8.0).abs() < f64::EPSILON);
        assert_eq!(
            served_upstream(&proxy, "glm-5.3-flash", 100, 8_192).await,
            "2",
            "the lane resumes as soon as it is serving again"
        );
        assert!((long_prompt_count(&proxy, &urls[2], "lane") - 1.0).abs() < f64::EPSILON);
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn configured_model_transport_failure_records_upstream_error() {
        let proxy = proxy_for_models(
            &[Url::parse("http://127.0.0.1:1").unwrap()],
            &["glm-5.3-flash"],
        );
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"model":"glm-5.3-flash","messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();

        let response = proxy.serve(request).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_model_outcome(&proxy, "glm-5.3-flash", "upstream_error");
    }

    #[tokio::test]
    async fn api_profiles_route_systemone_and_openai_without_crossing() {
        let openai_requests = Arc::new(AtomicUsize::new(0));
        let openai_counter = Arc::clone(&openai_requests);
        let openai = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&openai_counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                assert_eq!(request.uri().path(), "/v1/chat/completions");
                (StatusCode::OK, r#"{"engine":"openai"}"#)
            }
        }));
        let systemone_requests = Arc::new(AtomicUsize::new(0));
        let systemone_counter = Arc::clone(&systemone_requests);
        let systemone = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&systemone_counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                assert_eq!(request.uri().path(), "/v1/systemone");
                (StatusCode::OK, r#"{"engine":"systemone"}"#)
            }
        }));
        let (openai_url, openai_task) = start_upstream(openai).await;
        let (systemone_url, systemone_task) = start_upstream(systemone).await;
        let proxy = proxy_for_models_and_profiles(
            &[openai_url, systemone_url],
            &["qwen", "kev-latest"],
            Some(&["openai", "systemone"]),
        );

        for (path, model, expected_upstream) in [
            ("/v1/chat/completions", "qwen", "0"),
            ("/v1/systemone", "kev-latest", "1"),
        ] {
            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri(path)
                        .body(Body::from(format!(r#"{{"model":"{model}"}}"#)))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], expected_upstream);
            let _ = to_bytes(response.into_body(), 1024).await.unwrap();
        }

        for (path, model) in [
            ("/v1/chat/completions", "kev-latest"),
            ("/v1/systemone", "qwen"),
        ] {
            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri(path)
                        .body(Body::from(format!(r#"{{"model":"{model}"}}"#)))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::NOT_FOUND);
        }
        assert_eq!(openai_requests.load(Ordering::Relaxed), 1);
        assert_eq!(systemone_requests.load(Ordering::Relaxed), 1);
        openai_task.abort();
        systemone_task.abort();
    }

    #[tokio::test]
    async fn multi_model_mode_routes_between_duplicate_owners_and_deduplicates_discovery() {
        let qwen = AxumRouter::new().fallback(any(|request: Request<Body>| async move {
            assert!(is_models_request(request.method(), request.uri()));
            Response::builder()
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"object":"list","data":[{"id":"qwen3.8-flash-next","object":"model"}]}"#,
                ))
                .unwrap()
        }));

        let first_replica_requests = Arc::new(AtomicUsize::new(0));
        let first_replica_counter = Arc::clone(&first_replica_requests);
        let first_replica = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&first_replica_counter);
            async move {
                if is_models_request(request.method(), request.uri()) {
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"object":"list","data":[{"id":"glm-5.3-flash","object":"model","context_length":524288}]}"#,
                        ))
                        .unwrap();
                }
                counter.fetch_add(1, Ordering::Relaxed);
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"engine":"glm-b"}"#))
                    .unwrap()
            }
        }));

        let second_replica_requests = Arc::new(AtomicUsize::new(0));
        let second_replica_counter = Arc::clone(&second_replica_requests);
        let second_replica = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&second_replica_counter);
            async move {
                if is_models_request(request.method(), request.uri()) {
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"object":"list","data":[{"id":"glm-5.3-flash","object":"model","context_length":524288}]}"#,
                        ))
                        .unwrap();
                }
                counter.fetch_add(1, Ordering::Relaxed);
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"engine":"glm-c"}"#))
                    .unwrap()
            }
        }));

        let (qwen_url, qwen_task) = start_upstream(qwen).await;
        let (first_replica_url, first_replica_task) = start_upstream(first_replica).await;
        let (second_replica_url, second_replica_task) = start_upstream(second_replica).await;
        let proxy = proxy_for_models(
            &[qwen_url, first_replica_url, second_replica_url],
            &["qwen3.8-flash-next", "glm-5.3-flash", "glm-5.3-flash"],
        );

        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let models: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(models["data"].as_array().unwrap().len(), 2);

        let mut selected = std::collections::BTreeSet::new();
        for salt in 0..4 {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(format!(
                    r#"{{"model":"glm-5.3-flash","messages":[{{"role":"user","content":"unique request {salt}"}}]}}"#
                )))
                .unwrap();
            let response = proxy.serve(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            selected.insert(
                response.headers()["x-ramjet-upstream"]
                    .to_str()
                    .unwrap()
                    .to_owned(),
            );
            let _ = to_bytes(response.into_body(), 1024).await.unwrap();
        }
        assert_eq!(selected, ["1".to_owned(), "2".to_owned()].into());
        assert_eq!(
            first_replica_requests.load(Ordering::Relaxed)
                + second_replica_requests.load(Ordering::Relaxed),
            4
        );
        assert!(first_replica_requests.load(Ordering::Relaxed) > 0);
        assert!(second_replica_requests.load(Ordering::Relaxed) > 0);

        qwen_task.abort();
        first_replica_task.abort();
        second_replica_task.abort();
    }

    #[tokio::test]
    async fn response_inspection_cap_preserves_the_entire_wire_body() {
        let mut payload = br#"{"usage":{"prompt_tokens":29}}"#.to_vec();
        payload.resize(crate::usage::INSPECTION_LIMIT + 1, b' ');
        let expected = Bytes::from(payload);
        let body = expected.clone();
        let app = AxumRouter::new().fallback(any(move || {
            let body = body.clone();
            async move { body }
        }));
        let (url, server) = start_upstream(app).await;
        let proxy = proxy_for(&[url]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from("{}"))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        let wire = to_bytes(response.into_body(), expected.len())
            .await
            .unwrap();
        assert_eq!(wire.len(), expected.len());
        assert!(wire == expected);
        assert!(
            proxy
                .inner
                .metrics
                .prompt_tokens
                .with_label_values(&[Endpoint::Chat.label()])
                .get()
                < f64::EPSILON
        );
        server.abort();
    }

    #[tokio::test]
    async fn multi_model_mode_rejects_missing_invalid_and_unknown_models_without_dispatch() {
        let requests = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&requests);
        let upstream = AxumRouter::new().fallback(any(move || {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                (StatusCode::OK, "should not be called")
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for_models(&[url], &["qwen3.8-flash-next"]);
        for (body, expected) in [
            (r#"{"messages":[]}"#, StatusCode::BAD_REQUEST),
            (r#"{"model":7,"messages":[]}"#, StatusCode::BAD_REQUEST),
            (
                r#"{"model":"unknown","messages":[]}"#,
                StatusCode::NOT_FOUND,
            ),
        ] {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(body))
                .unwrap();
            assert_eq!(proxy.serve(request).await.status(), expected);
        }
        assert_eq!(requests.load(Ordering::Relaxed), 0);
        task.abort();
    }

    #[tokio::test]
    async fn multi_model_fail_open_never_crosses_model_ownership() {
        let qwen_requests = Arc::new(AtomicUsize::new(0));
        let qwen_counter = Arc::clone(&qwen_requests);
        let qwen = AxumRouter::new().fallback(any(move || {
            let counter = Arc::clone(&qwen_counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                (StatusCode::SERVICE_UNAVAILABLE, "qwen unavailable")
            }
        }));
        let glm_requests = Arc::new(AtomicUsize::new(0));
        let glm_counter = Arc::clone(&glm_requests);
        let glm = AxumRouter::new().fallback(any(move || {
            let counter = Arc::clone(&glm_counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                (StatusCode::OK, "wrong model")
            }
        }));
        let (qwen_url, qwen_task) = start_upstream(qwen).await;
        let (glm_url, glm_task) = start_upstream(glm).await;
        let proxy = proxy_for_models(
            &[qwen_url, glm_url],
            &["qwen3.8-flash-next", "glm-5.3-flash"],
        );
        proxy.publish_upstream_health(0, false);

        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"model":"qwen3.8-flash-next","messages":[]}"#,
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let _ = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(qwen_requests.load(Ordering::Relaxed), 1);
        assert_eq!(glm_requests.load(Ordering::Relaxed), 0);
        qwen_task.abort();
        glm_task.abort();
    }

    #[tokio::test]
    async fn proxies_sanitized_requests_and_usage_responses() {
        let upstream = AxumRouter::new().fallback(any(|request: Request<Body>| async move {
            let body = to_bytes(request.into_body(), MAX_REQUEST_BODY).await.unwrap();
            let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
            if request.get("max_tokens").is_some()
                || request.get("reasoning_effort").and_then(serde_json::Value::as_str)
                    != Some("none")
            {
                return json_error(StatusCode::BAD_REQUEST, "request was not sanitized");
            }
            Response::builder()
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#,
                ))
                .unwrap()
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":100000,"reasoning_effort":"none"}"#,
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "0");
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("prompt_tokens"));
        task.abort();
    }

    /// A vision request must reach the engine with its image intact.
    ///
    /// The sanitizer rewrites the body that is actually forwarded, so a
    /// regression here does not fail the request — it silently answers a
    /// question about an image the model never saw.
    #[tokio::test]
    async fn vision_content_parts_reach_the_upstream_unaltered() {
        let seen = Arc::new(std::sync::Mutex::new(serde_json::Value::Null));
        let upstream = {
            let seen = Arc::clone(&seen);
            AxumRouter::new().fallback(any(move |request: Request<Body>| {
                let seen = Arc::clone(&seen);
                async move {
                    let body = to_bytes(request.into_body(), MAX_REQUEST_BODY).await.unwrap();
                    *seen.lock().unwrap() = serde_json::from_slice(&body).unwrap();
                    Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"choices":[{"message":{"content":"a cat"},"finish_reason":"stop"}],"usage":{"prompt_tokens":800,"completion_tokens":3}}"#,
                        ))
                        .unwrap()
                }
            }))
        };
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"qwen3.8-27b","messages":[{"role":"user","content":[{"type":"text","text":"what is this?"},{"type":"image_url","image_url":{"url":"https://example.invalid/cat.png"}}]}]}"#,
            ))
            .unwrap();
        assert_eq!(proxy.serve(request).await.status(), StatusCode::OK);

        let seen = seen.lock().unwrap().clone();
        let content = &seen["messages"][0]["content"];
        assert!(
            content.is_array(),
            "multimodal content was flattened into {content}"
        );
        assert_eq!(content[0]["text"], "what is this?");
        assert_eq!(
            content[1]["image_url"]["url"], "https://example.invalid/cat.png",
            "the image part must survive the proxy"
        );
        task.abort();
    }

    /// A message whose parts are all text is still normalized, so the existing
    /// text path and its fingerprints are unchanged by the vision fix.
    #[tokio::test]
    async fn all_text_content_parts_are_still_flattened() {
        let seen = Arc::new(std::sync::Mutex::new(serde_json::Value::Null));
        let upstream = {
            let seen = Arc::clone(&seen);
            AxumRouter::new().fallback(any(move |request: Request<Body>| {
                let seen = Arc::clone(&seen);
                async move {
                    let body = to_bytes(request.into_body(), MAX_REQUEST_BODY)
                        .await
                        .unwrap();
                    *seen.lock().unwrap() = serde_json::from_slice(&body).unwrap();
                    (StatusCode::OK, r#"{"ok":true}"#)
                }
            }))
        };
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
            ))
            .unwrap();
        assert_eq!(proxy.serve(request).await.status(), StatusCode::OK);
        assert_eq!(seen.lock().unwrap()["messages"][0]["content"], "a\nb");
        task.abort();
    }

    #[tokio::test]
    async fn session_affinity_shadow_is_header_private_and_does_not_change_dispatch() {
        let requests_a = Arc::new(AtomicUsize::new(0));
        let requests_b = Arc::new(AtomicUsize::new(0));
        let leaked_session = Arc::new(AtomicBool::new(false));
        let upstream = |requests: Arc<AtomicUsize>| {
            let leaked_session = Arc::clone(&leaked_session);
            AxumRouter::new().fallback(any(move |headers: HeaderMap| {
                let requests = Arc::clone(&requests);
                let leaked_session = Arc::clone(&leaked_session);
                async move {
                    requests.fetch_add(1, Ordering::Relaxed);
                    leaked_session
                        .fetch_or(headers.contains_key("x-session-id"), Ordering::Relaxed);
                    (StatusCode::OK, r#"{"ok":true}"#)
                }
            }))
        };
        let (url_a, task_a) = start_upstream(upstream(Arc::clone(&requests_a))).await;
        let (url_b, task_b) = start_upstream(upstream(Arc::clone(&requests_b))).await;
        let joined = format!("{url_a},{url_b}");
        let values = HashMap::from([
            ("RJ_UPSTREAM", joined),
            ("RJ_SESSION_AFFINITY_MODE", "shadow".to_owned()),
            (
                "RJ_SESSION_AFFINITY_KEY",
                "0123456789abcdef0123456789abcdef".to_owned(),
            ),
        ]);
        let config = Config::from_lookup(|key| values.get(key).cloned()).unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            // This golden maps to primary 0, while the first cold approximate
            // rotation selects 1. Shadow must observe but still dispatch to 1.
            .header("x-session-id", "session-c")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "1");
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(requests_a.load(Ordering::Relaxed), 0);
        assert_eq!(requests_b.load(Ordering::Relaxed), 1);
        assert!(!leaked_session.load(Ordering::Relaxed));
        assert!(
            (proxy
                .inner
                .metrics
                .session_affinity
                .with_label_values(&["chat", "would_prefer_primary"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        task_a.abort();
        task_b.abort();
    }

    #[tokio::test]
    async fn session_affinity_shadow_evaluates_model_restricted_requests() {
        let requests = Arc::new([
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ]);
        let upstream = |index: usize| {
            let requests = Arc::clone(&requests);
            AxumRouter::new().fallback(any(move || {
                let requests = Arc::clone(&requests);
                async move {
                    requests[index].fetch_add(1, Ordering::Relaxed);
                    (StatusCode::OK, r#"{"ok":true}"#)
                }
            }))
        };
        let (url_a, task_a) = start_upstream(upstream(0)).await;
        let (url_b, task_b) = start_upstream(upstream(1)).await;
        let (url_c, task_c) = start_upstream(upstream(2)).await;
        let values = HashMap::from([
            ("RJ_UPSTREAM", format!("{url_a},{url_b},{url_c}")),
            ("RJ_UPSTREAM_MODELS", "model-a,model-b,model-a".to_owned()),
            ("RJ_SESSION_AFFINITY_MODE", "shadow".to_owned()),
            (
                "RJ_SESSION_AFFINITY_KEY",
                "0123456789abcdef0123456789abcdef".to_owned(),
            ),
        ]);
        let config = Config::from_lookup(|key| values.get(key).cloned()).unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let sessions = 8;
        for session in 0..sessions {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .header("x-session-id", format!("session-{session}"))
                .body(Body::from(
                    r#"{"model":"model-a","messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap();
            let response = proxy.serve(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        }
        assert_eq!(requests[1].load(Ordering::Relaxed), 0);
        let metric = |outcome: crate::session_affinity::SessionAffinityOutcome| {
            proxy
                .inner
                .metrics
                .session_affinity
                .with_label_values(&["chat", outcome.label()])
                .get()
        };
        // Before the fix every restricted request was `invalid_decision`.
        assert!(
            metric(crate::session_affinity::SessionAffinityOutcome::InvalidDecision).abs()
                < f64::EPSILON
        );
        let observed: f64 = crate::session_affinity::SessionAffinityOutcome::ALL
            .into_iter()
            .map(metric)
            .sum();
        assert!((observed - f64::from(sessions)).abs() < f64::EPSILON);
        task_a.abort();
        task_b.abort();
        task_c.abort();
    }

    #[tokio::test]
    async fn response_usage_drives_unbiased_exact_route_shadow() {
        let upstream = || {
            AxumRouter::new().fallback(any(|request: Request<Body>| async move {
                if request.uri().path() == "/tokenize" {
                    return Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"count":2,"tokens":[3,5]}"#))
                        .unwrap();
                }
                Response::builder()
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":0}}}"#,
                    ))
                    .unwrap()
            }))
        };
        let (url_a, task_a) = start_upstream(upstream()).await;
        let (url_b, task_b) = start_upstream(upstream()).await;
        let joined = format!("{url_a},{url_b}");
        let values = HashMap::from([
            ("RJ_UPSTREAM", joined),
            ("RJ_TOKENIZER_MODE", "remote-shadow".to_owned()),
            ("RJ_TOKENIZER_MIN_BYTES", "0".to_owned()),
        ]);
        let config = Config::from_lookup(|key| values.get(key).cloned()).unwrap();
        let metrics = Arc::new(Metrics::new(&Registry::new()).unwrap());
        let router = Arc::new(Router::new(crate::router::RouterConfig {
            upstreams: config.upstreams.clone(),
            alpha: config.route_alpha,
            chunk_bytes: config.route_chunk_bytes,
            max_prefix_bytes: config.route_max_prefix_bytes,
            max_overlap_blocks: config.route_max_overlap_blocks,
            index_capacity: config.route_index_capacity,
            load_unit_bytes: config.route_load_unit_bytes,
            max_load_units: config.route_max_load_units,
            projected_load: config.route_projected_load,
            speculation_mode: config.route_speculation_mode,
            speculation_profiles: config.route_speculation_profiles.clone(),
            affinity: config.affinity,
            affinity_horizon: config.route_affinity_horizon.clone(),
            affinity_basis: crate::config::AffinityBasis::Absolute,
            affinity_groups: Vec::new(),
        }));
        let proxy = Proxy::new(
            config,
            reqwest::Client::new(),
            Arc::clone(&metrics),
            router,
            Arc::from([trusted_inventory(&[3, 5]), trusted_inventory(&[])]),
        )
        .unwrap();
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hello"}]}"#,
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.headers()["x-ramjet-upstream"], "1");
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if metrics
                    .exact_route_shadow
                    .with_label_values(&["remote", "chat", "would_move"])
                    .get()
                    >= 1.0
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        task_a.abort();
        task_b.abort();
    }

    #[tokio::test]
    async fn fails_over_on_retryable_status() {
        let failing = AxumRouter::new().fallback(any(|| async { StatusCode::SERVICE_UNAVAILABLE }));
        let healthy = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                "{\"ok\":true}",
            )
        }));
        let (healthy_url, healthy_task) = start_upstream(healthy).await;
        let (failing_url, failing_task) = start_upstream(failing).await;
        // The first cold decision starts at ordinal 1, so this exercises 1 -> 0 failover.
        let healthy_label = healthy_url.as_str().trim_end_matches('/').to_owned();
        let proxy = proxy_for(&[healthy_url, failing_url]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "0");
        assert_eq!(
            to_bytes(response.into_body(), 1024).await.unwrap(),
            Bytes::from_static(b"{\"ok\":true}")
        );
        let failovers = &proxy.inner.metrics.upstream_failovers;
        assert!((counter_sum(failovers, "reason", "status_503") - 1.0).abs() < f64::EPSILON);
        assert!((counter_sum(failovers, "to", &healthy_label) - 1.0).abs() < f64::EPSILON);
        healthy_task.abort();
        failing_task.abort();
    }

    #[test]
    fn pinning_appends_the_rank_so_it_wins_over_a_caller_value() {
        let pin = |body: &str, rank| {
            String::from_utf8(pin_dp_rank(&Bytes::from(body.to_owned()), rank).to_vec()).unwrap()
        };
        assert_eq!(pin(r#"{"a":1}"#, None), r#"{"a":1}"#);
        assert_eq!(pin(r#"{"a":1}"#, Some(3)), r#"{"a":1,"routed_dp_rank":3}"#);
        let empty: serde_json::Value = serde_json::from_str(&pin(" { } \n", Some(0))).unwrap();
        assert_eq!(empty, serde_json::json!({"routed_dp_rank": 0}));
        assert_eq!(pin("[1,2]", Some(2)), "[1,2]");
        let pinned = pin(r#"{"routed_dp_rank":7,"messages":[]}"#, Some(1));
        let parsed: serde_json::Value = serde_json::from_str(&pinned).unwrap();
        assert_eq!(parsed["routed_dp_rank"], 1, "the last duplicate key wins");
    }

    #[tokio::test]
    async fn each_dp_rank_upstream_pins_its_requests_and_has_its_own_label() {
        let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let recorder = Arc::clone(&seen);
        let (url, task) = start_upstream(AxumRouter::new().fallback(any(move |body: Bytes| {
            let recorder = Arc::clone(&recorder);
            async move {
                let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
                recorder.lock().push(value["routed_dp_rank"].as_u64());
                (StatusCode::OK, [("content-type", "application/json")], "{}")
            }
        })))
        .await;
        let joined = format!("{url},{url}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_DP_RANKS" => Some("0,1".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        // The rank each request carries must be the upstream the router chose.
        let mut chosen = Vec::new();
        for _ in 0..2 {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"x"}]}"#,
                ))
                .unwrap();
            let response = proxy.serve(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            let upstream: usize = response.headers()["x-ramjet-upstream"]
                .to_str()
                .unwrap()
                .parse()
                .unwrap();
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            chosen.push(Some(u64::try_from(upstream).unwrap()));
            proxy.publish_upstream_health(upstream, false);
        }
        assert_eq!(*seen.lock(), chosen);
        let mut ranks = chosen.clone();
        ranks.sort_unstable();
        assert_eq!(ranks, [Some(0), Some(1)]);
        let base = url.as_str().trim_end_matches('/');
        assert_eq!(
            upstream_labels(&proxy.inner.metrics.upstream_up),
            [format!("{base}#dp0"), format!("{base}#dp1")]
        );
        task.abort();
    }

    #[tokio::test]
    async fn health_names_topology_nodes_and_metrics_join_them() {
        let dir = std::env::temp_dir().join(format!("ramjet-health-nodes-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fleet.json");
        fs::write(
            &path,
            r#"{"nodes": [
                {"name": "h200-01", "replicas": [{"url": "http://127.0.0.1:1"}, {"url": "http://127.0.0.1:2"}]},
                {"name": "h200-02", "replicas": [{"url": "http://127.0.0.1:3"}]}]}"#,
        )
        .unwrap();
        let path = path.to_str().unwrap().to_owned();
        let config =
            Config::from_lookup(|key| (key == "RJ_TOPOLOGY_FILE").then(|| path.clone())).unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let response = Proxy::health(State(proxy.clone())).await;
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let nodes = health["replicas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|replica| replica["node"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(nodes, ["h200-01", "h200-01", "h200-02"]);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_info
                .with_label_values(&["http://127.0.0.1:3", "h200-02"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
    }

    fn counting_upstream(status: StatusCode, calls: Arc<AtomicUsize>) -> AxumRouter {
        AxumRouter::new().fallback(any(move || {
            let calls = Arc::clone(&calls);
            async move {
                calls.fetch_add(1, Ordering::Relaxed);
                (status, [("content-type", "application/json")], "{}")
            }
        }))
    }

    fn write_topology(name: &str, contents: &str) -> String {
        let dir = std::env::temp_dir().join(format!("ramjet-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fleet.json");
        fs::write(&path, contents).unwrap();
        path.to_str().unwrap().to_owned()
    }

    /// A body long enough to span `blocks` 2KiB fingerprint blocks.
    fn long_chat(blocks: usize) -> String {
        let content = "x".repeat(blocks * 2048);
        format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}]}}"#)
    }

    #[tokio::test]
    async fn failover_tries_another_node_before_the_failed_nodes_siblings() {
        let calls = [0, 1, 2].map(|_| Arc::new(AtomicUsize::new(0)));
        let (a0, t0) = start_upstream(counting_upstream(
            StatusCode::SERVICE_UNAVAILABLE,
            Arc::clone(&calls[0]),
        ))
        .await;
        let (a1, t1) = start_upstream(counting_upstream(
            StatusCode::SERVICE_UNAVAILABLE,
            Arc::clone(&calls[1]),
        ))
        .await;
        let (b0, t2) =
            start_upstream(counting_upstream(StatusCode::OK, Arc::clone(&calls[2]))).await;
        let path = write_topology(
            "failover-node",
            &format!(
                r#"{{"nodes": [
                    {{"name": "a", "replicas": [{{"url": "{a0}"}}, {{"url": "{a1}"}}]}},
                    {{"name": "b", "replicas": [{{"url": "{b0}"}}]}}]}}"#
            ),
        );
        let config = Config::from_lookup(|key| match key {
            "RJ_TOPOLOGY_FILE" => Some(path.clone()),
            "RJ_ROUTE_MAX_ATTEMPTS" => Some("2".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        // Prefix affinity ranks node a's replicas first: a0 fully warm, a1
        // partly, b0 cold. Without node awareness both attempts go to node a.
        let body = long_chat(20);
        let fingerprints = proxy.inner.router.fingerprints(body.as_bytes());
        proxy.inner.router.observe(0, &fingerprints);
        proxy.inner.router.observe(1, &fingerprints[..10]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(body))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "2");
        let counts = calls.each_ref().map(|calls| calls.load(Ordering::Relaxed));
        assert_eq!(counts, [1, 0, 1], "a1 shares a0's node and is skipped");
        for task in [t0, t1, t2] {
            task.abort();
        }
    }

    #[tokio::test]
    async fn a_refused_connection_marks_the_engines_other_ranks_down() {
        let dead = {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            drop(listener);
            Url::parse(&format!("http://{address}")).unwrap()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let (live, task) =
            start_upstream(counting_upstream(StatusCode::OK, Arc::clone(&calls))).await;
        let joined = format!("{dead},{dead},{live}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_DP_RANKS" => Some("0,1,-".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let body = long_chat(20);
        let fingerprints = proxy.inner.router.fingerprints(body.as_bytes());
        proxy.inner.router.observe(0, &fingerprints);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(body))
            .unwrap();
        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "2");
        assert!(!proxy.inner.router.state(0).unwrap().3);
        assert!(
            !proxy.inner.router.state(1).unwrap().3,
            "rank 1 shares the unreachable engine"
        );
        assert!(proxy.inner.router.state(2).unwrap().3);
        task.abort();
    }

    #[tokio::test]
    async fn rank_probe_fences_a_wedged_rank_but_not_a_serving_one() {
        let engine = AxumRouter::new()
            .route(
                "/v1/models",
                get(|| async {
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        r#"{"object":"list","data":[{"id":"glm"}]}"#,
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                axum::routing::post(|body: Bytes| async move {
                    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(value["model"], "glm");
                    if value["routed_dp_rank"] == 1 {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                    (StatusCode::OK, [("content-type", "application/json")], "{}")
                }),
            );
        let (url, task) = start_upstream(engine).await;
        let joined = format!("{url},{url}");
        // `all` must keep pinning DP ranks exactly as `on` does.
        for scope in ["on", "all"] {
            let config = Config::from_lookup(|key| match key {
                "RJ_UPSTREAM" => Some(joined.clone()),
                "RJ_UPSTREAM_DP_RANKS" => Some("0,1".to_owned()),
                "RJ_UPSTREAM_RANK_PROBE" => Some(scope.to_owned()),
                "RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS" => Some("300".to_owned()),
                _ => None,
            })
            .unwrap();
            let proxy = proxy_for_config(config, Arc::from([]));
            proxy.probe_round().await;
            assert!(proxy.inner.router.state(0).unwrap().3, "{scope}");
            assert!(
                !proxy.inner.router.state(1).unwrap().3,
                "{scope}: a rank that cannot generate is fenced although /v1/models answers"
            );

            // A rank that has just completed real traffic is busy, not wedged.
            proxy.note_upstream_serving_success(1);
            proxy.probe_round().await;
            assert!(proxy.inner.router.state(1).unwrap().3, "{scope}");
        }
        task.abort();
    }

    #[tokio::test]
    async fn suppressed_rank_timeout_preserves_attestation_and_skips_version_probe() {
        let rank_status = Arc::new(AtomicUsize::new(0));
        let version_calls = Arc::new(AtomicUsize::new(0));
        let engine = AxumRouter::new().fallback(any({
            let rank_status = Arc::clone(&rank_status);
            let version_calls = Arc::clone(&version_calls);
            move |request: Request<Body>| {
                let rank_status = Arc::clone(&rank_status);
                let version_calls = Arc::clone(&version_calls);
                async move {
                    match request.uri().path() {
                        "/v1/models" => Response::new(Body::from(
                            r#"{"data":[{"id":"model","root":"root","max_model_len":4096}]}"#,
                        )),
                        "/version" => {
                            version_calls.fetch_add(1, Ordering::Relaxed);
                            Response::new(Body::from(r#"{"version":"v1"}"#))
                        }
                        "/v1/chat/completions" => match rank_status.load(Ordering::Relaxed) {
                            0 => Response::new(Body::empty()),
                            1 => std::future::pending().await,
                            _ => Response::builder()
                                .status(StatusCode::SERVICE_UNAVAILABLE)
                                .body(Body::empty())
                                .unwrap(),
                        },
                        _ => unreachable!(),
                    }
                }
            }
        }));
        let (url, task) = start_upstream(engine).await;
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(url.to_string()),
            "RJ_UPSTREAM_RANK_PROBE" => Some("all".to_owned()),
            "RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS" => Some("300".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config_with_manifest(config, test_compatibility_manifest());
        let attested = proxy
            .inner
            .metrics
            .compat_attested
            .with_label_values(&[&proxy.upstream_label(0)]);
        proxy.probe(0).await;
        assert!((attested.get() - 1.0).abs() < f64::EPSILON);
        proxy.note_upstream_serving_success(0);
        rank_status.store(1, Ordering::Relaxed);
        proxy.probe(0).await;
        assert!((attested.get() - 1.0).abs() < f64::EPSILON);
        rank_status.store(2, Ordering::Relaxed);
        proxy.probe(0).await;
        assert!(attested.get().abs() < f64::EPSILON);
        assert_eq!(version_calls.load(Ordering::Relaxed), 1);
        task.abort();
    }

    #[tokio::test]
    async fn generation_probe_all_fences_a_replica_that_cannot_generate() {
        let probes = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
        let recorded = Arc::clone(&probes);
        let serving = AxumRouter::new()
            .route(
                "/v1/models",
                get(|| async {
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        r#"{"object":"list","data":[{"id":"glm"}]}"#,
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                axum::routing::post(move |body: Bytes| {
                    let recorded = Arc::clone(&recorded);
                    async move {
                        recorded
                            .lock()
                            .push(serde_json::from_slice(&body).unwrap_or_default());
                        (StatusCode::OK, [("content-type", "application/json")], "{}")
                    }
                }),
            );
        // Answers /v1/models but never finishes a generation, like a front end
        // whose scheduler no longer receives its requests.
        let stuck = AxumRouter::new()
            .route(
                "/v1/models",
                get(|| async {
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        r#"{"object":"list","data":[{"id":"glm"}]}"#,
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                axum::routing::post(|| async {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                    StatusCode::OK
                }),
            );
        let (serving_url, serving_task) = start_upstream(serving).await;
        let (stuck_url, stuck_task) = start_upstream(stuck).await;
        let joined = format!("{serving_url},{stuck_url}");
        for (scope, stuck_fenced) in [("on", false), ("all", true)] {
            let config = Config::from_lookup(|key| match key {
                "RJ_UPSTREAM" => Some(joined.clone()),
                "RJ_UPSTREAM_RANK_PROBE" => Some(scope.to_owned()),
                "RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS" => Some("300".to_owned()),
                _ => None,
            })
            .unwrap();
            let proxy = proxy_for_config(config, Arc::from([]));
            proxy.probe_round().await;
            assert!(proxy.inner.router.state(0).unwrap().3, "{scope}");
            assert_eq!(
                !proxy.inner.router.state(1).unwrap().3,
                stuck_fenced,
                "{scope}: only `all` probes plain upstreams with a generation"
            );
            if stuck_fenced {
                // Recent real completions still prove liveness.
                proxy.note_upstream_serving_success(1);
                proxy.probe_round().await;
                assert!(proxy.inner.router.state(1).unwrap().3);
            }
        }
        let probes = probes.lock();
        assert!(
            !probes.is_empty(),
            "`all` probes the serving plain upstream"
        );
        assert!(
            probes
                .iter()
                .all(|body| body.get("routed_dp_rank").is_none()),
            "a plain upstream is not pinned to a rank"
        );
        drop(probes);
        serving_task.abort();
        stuck_task.abort();
    }

    /// Counts generations and records the model each one asked for.
    fn generation_counter(
        models: &'static str,
    ) -> (AxumRouter, Arc<AtomicUsize>, Arc<Mutex<Vec<String>>>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(Mutex::new(Vec::new()));
        let (counter, names) = (Arc::clone(&calls), Arc::clone(&asked));
        let router = AxumRouter::new()
            .route(
                "/v1/models",
                get(move || async move {
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        models,
                    )
                }),
            )
            .route(
                "/v1/chat/completions",
                axum::routing::post(move |body: Bytes| {
                    let (counter, names) = (Arc::clone(&counter), Arc::clone(&names));
                    async move {
                        counter.fetch_add(1, Ordering::Relaxed);
                        let value: serde_json::Value =
                            serde_json::from_slice(&body).unwrap_or_default();
                        names
                            .lock()
                            .push(value["model"].as_str().unwrap_or_default().to_owned());
                        (StatusCode::OK, [("content-type", "application/json")], "{}")
                    }
                }),
            );
        (router, calls, asked)
    }

    #[tokio::test]
    async fn generation_probe_all_uses_the_configured_model_and_skips_systemone() {
        let (openai, openai_calls, openai_models) =
            generation_counter(r#"{"object":"list","data":[{"id":"other"},{"id":"glm"}]}"#);
        // A System One server answers its own model schema everywhere and has
        // no chat-completions endpoint.
        let systemone_calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&systemone_calls);
        let systemone = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let counter = Arc::clone(&counter);
            async move {
                if request.uri().path() == "/v1/chat/completions" {
                    counter.fetch_add(1, Ordering::Relaxed);
                }
                (
                    StatusCode::OK,
                    [("content-type", "application/json")],
                    r#"{"models":[{"id":"kev-latest"}]}"#,
                )
            }
        }));
        let (openai_url, openai_task) = start_upstream(openai).await;
        let (systemone_url, systemone_task) = start_upstream(systemone).await;
        let joined = format!("{openai_url},{systemone_url}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_MODELS" => Some("glm,kev-latest".to_owned()),
            "RJ_UPSTREAM_APIS" => Some("openai,systemone".to_owned()),
            "RJ_UPSTREAM_RANK_PROBE" => Some("all".to_owned()),
            "RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS" => Some("300".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        proxy.probe_round().await;
        assert!(proxy.inner.router.state(0).unwrap().3);
        assert!(
            proxy.inner.router.state(1).unwrap().3,
            "System One stays healthy"
        );
        assert_eq!(openai_calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            *openai_models.lock(),
            ["glm"],
            "the configured model, not the first advertised one"
        );
        assert_eq!(
            systemone_calls.load(Ordering::Relaxed),
            0,
            "no chat completion is sent to a System One upstream"
        );
        openai_task.abort();
        systemone_task.abort();
    }

    #[tokio::test]
    async fn generation_probe_all_skips_a_parked_engine() {
        let (first, first_calls, _) =
            generation_counter(r#"{"object":"list","data":[{"id":"glm"}]}"#);
        let (second, second_calls, _) =
            generation_counter(r#"{"object":"list","data":[{"id":"glm"}]}"#);
        let (a, task_a) = start_upstream(first).await;
        let (b, task_b) = start_upstream(second).await;
        let joined = format!("{a},{b}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_IDLE_DRAIN_MODE" => Some("drain".to_owned()),
            "RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS" | "RJ_IDLE_DRAIN_COOLDOWN_SECONDS" => {
                Some("60".to_owned())
            }
            "RJ_IDLE_DRAIN_GRACE_SECONDS" => Some("1".to_owned()),
            "RJ_UPSTREAM_RANK_PROBE" => Some("all".to_owned()),
            "RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS" => Some("300".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        {
            let state = proxy.inner.idle_drain.as_ref().expect("policy enabled");
            *state.park.lock() = vec![ParkState::Parked, ParkState::Awake];
        }
        proxy.probe_round().await;
        assert_eq!(
            first_calls.load(Ordering::Relaxed),
            0,
            "a parked engine hangs on generation, so it is not probed with one"
        );
        assert_eq!(second_calls.load(Ordering::Relaxed), 1);
        task_a.abort();
        task_b.abort();
    }

    #[tokio::test]
    async fn max_attempts_bounds_failover_across_a_failing_fleet() {
        for (limit, expected_calls) in [(None, 4), (Some("2"), 2)] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut urls = Vec::new();
            let mut tasks = Vec::new();
            for _ in 0..4 {
                let counter = Arc::clone(&calls);
                let (url, task) = start_upstream(AxumRouter::new().fallback(any(move || {
                    let counter = Arc::clone(&counter);
                    async move {
                        counter.fetch_add(1, Ordering::Relaxed);
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                })))
                .await;
                urls.push(url);
                tasks.push(task);
            }
            let joined = urls.iter().map(Url::as_str).collect::<Vec<_>>().join(",");
            let config = Config::from_lookup(|key| match key {
                "RJ_UPSTREAM" => Some(joined.clone()),
                "RJ_ROUTE_MAX_ATTEMPTS" => limit.map(str::to_owned),
                _ => None,
            })
            .unwrap();
            let proxy = proxy_for_config(config, Arc::from([]));
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap();
            let response = proxy.serve(request).await;
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(calls.load(Ordering::Relaxed), expected_calls, "{limit:?}");
            for task in tasks {
                task.abort();
            }
        }
    }

    #[tokio::test]
    async fn healthy_replicas_are_probed_concurrently_without_compatibility_admission() {
        let mut urls = Vec::new();
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let (url, task) = start_upstream(AxumRouter::new().route(
                "/v1/models",
                get(|| async {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        r#"{"object":"list","data":[]}"#,
                    )
                }),
            ))
            .await;
            urls.push(url);
            tasks.push(task);
        }
        let proxy = proxy_for(&urls);
        let started = Instant::now();
        proxy.probe_round().await;
        // One at a time this round takes 4s; a 40-replica fleet would take 20s,
        // longer than the probe interval.
        assert!(started.elapsed() < Duration::from_millis(2_500));
        for upstream in 0..urls.len() {
            assert!(proxy.inner.router.state(upstream).unwrap().3);
        }
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn solomon_state_creation_pins_later_decisions_to_its_replica() {
        let exists_a = Arc::new(AtomicBool::new(false));
        let exists_b = Arc::new(AtomicBool::new(false));
        let decide_a = Arc::new(AtomicUsize::new(0));
        let decide_b = Arc::new(AtomicUsize::new(0));
        let (url_a, task_a) = start_upstream(solomon_upstream(
            "state-a",
            Arc::clone(&exists_a),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&decide_a),
        ))
        .await;
        let (url_b, task_b) = start_upstream(solomon_upstream(
            "state-b",
            Arc::clone(&exists_b),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&decide_b),
        ))
        .await;
        let proxy = solomon_proxy(&[url_a, url_b]);

        let create = Request::builder()
            .method(Method::POST)
            .uri("/states")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"state":"document"}"#))
            .unwrap();
        let response = proxy.serve(create).await;
        assert_eq!(response.status(), StatusCode::CREATED);
        let owner = response.headers()["x-ramjet-upstream"].clone();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let state_id = serde_json::from_slice::<serde_json::Value>(&body).unwrap()["state_id"]
            .as_str()
            .unwrap()
            .to_owned();

        let decide = Request::builder()
            .method(Method::POST)
            .uri("/v1/decide")
            .header("content-type", "application/json")
            .body(Body::from(format!(
                r#"{{"state_id":"{state_id}","questions":{{}}}}"#
            )))
            .unwrap();
        let response = proxy.serve(decide).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], owner);
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(
            decide_a.load(Ordering::Relaxed) + decide_b.load(Ordering::Relaxed),
            1
        );

        task_a.abort();
        task_b.abort();
    }

    #[tokio::test]
    async fn solomon_unknown_state_recovers_on_404_and_learns_the_owner() {
        let decide_a = Arc::new(AtomicUsize::new(0));
        let decide_b = Arc::new(AtomicUsize::new(0));
        let (url_a, task_a) = start_upstream(solomon_upstream(
            "state-a",
            Arc::new(AtomicBool::new(true)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&decide_a),
        ))
        .await;
        let (url_b, task_b) = start_upstream(solomon_upstream(
            "state-b",
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&decide_b),
        ))
        .await;
        let proxy = solomon_proxy(&[url_a, url_b]);
        let body = br#"{"state_id":"state-a","questions":{}}"#;
        let fingerprints = proxy.router().fingerprints(body);
        proxy.router().observe(1, &fingerprints);

        for _ in 0..2 {
            let decide = Request::builder()
                .method(Method::POST)
                .uri("/v1/decide")
                .header("content-type", "application/json")
                .body(Body::from(body.as_slice()))
                .unwrap();
            let response = proxy.serve(decide).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], "0");
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        }
        assert_eq!(decide_a.load(Ordering::Relaxed), 2);
        assert_eq!(decide_b.load(Ordering::Relaxed), 1);

        task_a.abort();
        task_b.abort();
    }

    #[tokio::test]
    async fn solomon_profile_probes_health_instead_of_openai_models() {
        let health_calls = Arc::new(AtomicUsize::new(0));
        let model_calls = Arc::new(AtomicUsize::new(0));
        let generation_calls = Arc::new(AtomicUsize::new(0));
        let calls = Arc::clone(&generation_calls);
        let (url, task) = start_upstream(
            solomon_upstream(
                "state-a",
                Arc::new(AtomicBool::new(false)),
                Arc::clone(&health_calls),
                Arc::clone(&model_calls),
                Arc::new(AtomicUsize::new(0)),
            )
            .route(
                "/v1/chat/completions",
                any(move || async move {
                    calls.fetch_add(1, Ordering::Relaxed);
                    StatusCode::OK
                }),
            ),
        )
        .await;
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(url.to_string()),
            "RJ_API_PROFILE" => Some("solomon".to_owned()),
            "RJ_UPSTREAM_RANK_PROBE" => Some("all".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        proxy.publish_upstream_health(0, false);
        proxy.probe(0).await;

        assert_eq!(generation_calls.load(Ordering::Relaxed), 0);
        assert_eq!(health_calls.load(Ordering::Relaxed), 1);
        assert_eq!(model_calls.load(Ordering::Relaxed), 0);
        assert!(proxy.router().state(0).unwrap().3);

        task.abort();
    }

    #[tokio::test]
    async fn known_unhealthy_replica_never_receives_serving_traffic() {
        let unhealthy_requests = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&unhealthy_requests);
        let unhealthy = AxumRouter::new().fallback(any(move || {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                (StatusCode::OK, "should not be called")
            }
        }));
        let healthy = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                r#"{"ok":true}"#,
            )
        }));
        let (healthy_url, healthy_task) = start_upstream(healthy).await;
        let (unhealthy_url, unhealthy_task) = start_upstream(unhealthy).await;
        let proxy = proxy_for(&[healthy_url, unhealthy_url]);
        proxy.publish_upstream_health(1, false);

        for _ in 0..4 {
            let request = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                ))
                .unwrap();
            let response = proxy.serve(request).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], "0");
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        }
        assert_eq!(unhealthy_requests.load(Ordering::Relaxed), 0);
        healthy_task.abort();
        unhealthy_task.abort();
    }

    #[tokio::test]
    async fn health_reports_each_replica_and_requires_one_healthy() {
        let proxy = proxy_for(&[
            Url::parse("http://127.0.0.1:1").unwrap(),
            Url::parse("http://127.0.0.1:2").unwrap(),
        ]);
        proxy.publish_upstream_health(1, false);
        let response = Proxy::health(State(proxy.clone())).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["status"], "degraded");
        assert_eq!(health["admission_mode"], "http");
        assert_eq!(health["healthy_replicas"], 1);
        assert_eq!(health["total_replicas"], 2);
        assert_eq!(health["replicas"][0]["healthy"], true);
        assert_eq!(health["replicas"][1]["healthy"], false);
        assert_eq!(health["replicas"][0]["reliability_state"], "disabled");
        assert!(health["replicas"][0].get("node").is_none());
        assert_eq!(health["replicas"][0]["quarantined"], false);
        assert!(health["replicas"][0].get("exact_inventory").is_none());
        assert!(
            health["replicas"][0]
                .get("compatibility_attested")
                .is_none()
        );

        proxy.publish_upstream_health(0, false);
        let response = Proxy::health(State(proxy)).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["status"], "unhealthy");
        assert_eq!(health["healthy_replicas"], 0);
    }

    #[tokio::test]
    async fn dspark_quarantine_survives_health_probe_and_fails_over_without_dialing_replica() {
        let quarantined_requests = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&quarantined_requests);
        let quarantined = AxumRouter::new().fallback(any(move || {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::Relaxed);
                (StatusCode::OK, "must not be called")
            }
        }));
        let healthy = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                r#"{"ok":true}"#,
            )
        }));
        let (healthy_url, healthy_task) = start_upstream(healthy).await;
        let (quarantined_url, quarantined_task) = start_upstream(quarantined).await;
        let (proxy, _state) = guarded_proxy(&[healthy_url, quarantined_url]);
        quarantine_replica(&proxy, 1, 7);

        assert!(!proxy.publish_upstream_health(1, true));
        assert!(!proxy.router().state(1).unwrap().3);
        for _ in 0..4 {
            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/chat/completions")
                        .body(Body::from(
                            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                        ))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], "0");
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        }
        assert_eq!(quarantined_requests.load(Ordering::Relaxed), 0);

        let response = Proxy::health(State(proxy)).await;
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let text = std::str::from_utf8(&body).unwrap();
        assert!(!text.contains("127.0.0.1"));
        assert!(!text.contains("070707"));
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["replicas"][1]["reliability_state"], "quarantined");
        assert_eq!(health["replicas"][1]["quarantined"], true);
        healthy_task.abort();
        quarantined_task.abort();
    }

    #[tokio::test]
    async fn all_dspark_quarantined_returns_503_without_dialing_either_replica() {
        let requests = Arc::new(AtomicUsize::new(0));
        let upstream = |requests: Arc<AtomicUsize>| {
            AxumRouter::new().fallback(any(move || {
                let requests = Arc::clone(&requests);
                async move {
                    requests.fetch_add(1, Ordering::Relaxed);
                    (StatusCode::OK, "must not be called")
                }
            }))
        };
        let (url_a, task_a) = start_upstream(upstream(Arc::clone(&requests))).await;
        let (url_b, task_b) = start_upstream(upstream(Arc::clone(&requests))).await;
        let (proxy, _state) = guarded_proxy(&[url_a, url_b]);
        quarantine_replica(&proxy, 0, 1);
        quarantine_replica(&proxy, 1, 2);
        let config = proxy.inner.config.clone();
        drop(proxy);
        let proxy = proxy_for_config(config, Arc::from([]));

        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(requests.load(Ordering::Relaxed), 0);
        task_a.abort();
        task_b.abort();
    }

    #[test]
    fn durable_quarantine_survives_lb_restart_and_only_changed_core_rearms() {
        let upstreams = [
            Url::parse("http://127.0.0.1:1").unwrap(),
            Url::parse("http://127.0.0.1:2").unwrap(),
        ];
        let (proxy, _state) = guarded_proxy(&upstreams);
        quarantine_replica(&proxy, 0, 7);
        let config = proxy.inner.config.clone();
        drop(proxy);

        let restored = proxy_for_config(config, Arc::from([]));
        let status = restored.inner.dspark_guards[0].status();
        assert_eq!(status.state, ReliabilityState::Quarantined);
        assert!(status.quarantined);
        assert!(!restored.publish_upstream_health(0, true));

        let label = restored.upstream_label(0);
        let same = restored.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &restored.inner.router,
                metrics: restored.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: restored.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(4)),
            Some([7; 32]),
        );
        restored.record_dspark_guard(0, &same);
        assert!(restored.inner.dspark_guards[0].status().quarantined);
        assert!(!restored.router().state(0).unwrap().3);

        let changed = restored.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &restored.inner.router,
                metrics: restored.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: restored.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(5)),
            Some([8; 32]),
        );
        restored.record_dspark_guard(0, &changed);
        let status = restored.inner.dspark_guards[0].status();
        assert_eq!(status.state, ReliabilityState::Baseline);
        assert!(!status.quarantined);
        assert!(status.effective_healthy);

        let config = restored.inner.config.clone();
        drop(restored);
        let reloaded = proxy_for_config(config, Arc::from([]));
        assert!(!reloaded.inner.dspark_guards[0].status().quarantined);
    }

    #[test]
    fn failed_durable_rearm_keeps_the_replica_fenced() {
        let upstreams = [
            Url::parse("http://127.0.0.1:1").unwrap(),
            Url::parse("http://127.0.0.1:2").unwrap(),
        ];
        let (proxy, state) = guarded_proxy(&upstreams);
        quarantine_replica(&proxy, 0, 7);
        fs::set_permissions(&state.root, fs::Permissions::from_mode(0o500)).unwrap();

        let label = proxy.upstream_label(0);
        let application = proxy.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &proxy.inner.router,
                metrics: proxy.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: proxy.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(4)),
            Some([8; 32]),
        );
        proxy.record_dspark_guard(0, &application);
        let status = proxy.inner.dspark_guards[0].status();
        assert_eq!(status.state, ReliabilityState::PersistenceFailure);
        assert!(status.quarantined);
        assert!(!status.effective_healthy);
        assert!(!proxy.router().state(0).unwrap().3);
        let failures = proxy
            .inner
            .metrics
            .dspark_guard_persistence_failures
            .with_label_values(&["0", "rearm"])
            .get();
        assert!((failures - 1.0).abs() < f64::EPSILON);

        fs::set_permissions(&state.root, fs::Permissions::from_mode(0o700)).unwrap();
    }

    #[test]
    fn failed_quarantine_add_remains_fenced_across_lb_restart() {
        let upstreams = [Url::parse("http://127.0.0.1:1").unwrap()];
        let (proxy, state) = guarded_proxy(&upstreams);
        let label = proxy.upstream_label(0);
        for window in 0..3 {
            let application = proxy.inner.dspark_guards[0].apply(
                GuardPublication {
                    router: &proxy.inner.router,
                    metrics: proxy.inner.metrics.as_ref(),
                    warmup: None,
                    upstream: 0,
                    upstream_label: label,
                    store: proxy.inner.dspark_guard_store.as_deref(),
                },
                Ok(dspark_counters(window)),
                Some([7; 32]),
            );
            proxy.record_dspark_guard(0, &application);
        }
        fs::set_permissions(&state.root, fs::Permissions::from_mode(0o500)).unwrap();
        let failed = proxy.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &proxy.inner.router,
                metrics: proxy.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: proxy.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(3)),
            Some([7; 32]),
        );
        proxy.record_dspark_guard(0, &failed);
        assert_eq!(failed.persistence_failure, Some("quarantine"));
        assert!(!proxy.router().state(0).unwrap().3);

        let config = proxy.inner.config.clone();
        fs::set_permissions(&state.root, fs::Permissions::from_mode(0o700)).unwrap();
        drop(proxy);
        let restarted = proxy_for_config(config, Arc::from([]));
        let uncertain = restarted.inner.dspark_guards[0].status();
        assert_eq!(uncertain.state, ReliabilityState::PersistenceFailure);
        assert!(uncertain.quarantined);
        assert!(!restarted.publish_upstream_health(0, true));

        let label = restarted.upstream_label(0);
        let recovered = restarted.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &restarted.inner.router,
                metrics: restarted.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: restarted.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(4)),
            Some([7; 32]),
        );
        restarted.record_dspark_guard(0, &recovered);
        assert_eq!(recovered.quarantine_reason, Some("unclean_restart"));
        assert_eq!(
            restarted.inner.dspark_guards[0].status().state,
            ReliabilityState::Quarantined
        );
        assert!(!restarted.router().state(0).unwrap().3);
    }

    #[test]
    fn threshold_without_current_attestation_fences_probe_race_immediately() {
        let upstreams = [Url::parse("http://127.0.0.1:1").unwrap()];
        let (proxy, _state) = guarded_proxy(&upstreams);
        let label = proxy.upstream_label(0);
        for window in 0..3 {
            let application = proxy.inner.dspark_guards[0].apply(
                GuardPublication {
                    router: &proxy.inner.router,
                    metrics: proxy.inner.metrics.as_ref(),
                    warmup: None,
                    upstream: 0,
                    upstream_label: label,
                    store: proxy.inner.dspark_guard_store.as_deref(),
                },
                Ok(dspark_counters(window)),
                Some([7; 32]),
            );
            proxy.record_dspark_guard(0, &application);
        }

        // Model the worst ordering: the guard poll read no current
        // attestation, then a successful compatibility probe published health
        // before the poll acquired the per-replica guard lock.
        assert!(proxy.publish_upstream_health(0, true));
        let unresolved = proxy.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &proxy.inner.router,
                metrics: proxy.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: proxy.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(3)),
            None,
        );
        proxy.record_dspark_guard(0, &unresolved);
        assert_eq!(unresolved.quarantine_reason, Some("unattested_threshold"));
        assert!(proxy.inner.dspark_guards[0].status().quarantined);
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(!proxy.publish_upstream_health(0, true));

        let persisted = proxy.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &proxy.inner.router,
                metrics: proxy.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: proxy.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(4)),
            Some([8; 32]),
        );
        proxy.record_dspark_guard(0, &persisted);
        assert_eq!(persisted.quarantine_reason, Some("zero_acceptance"));
        assert_eq!(
            proxy.inner.dspark_guards[0].status().state,
            ReliabilityState::Quarantined
        );
        assert!(!proxy.router().state(0).unwrap().3);

        let same_current_core = proxy.inner.dspark_guards[0].apply(
            GuardPublication {
                router: &proxy.inner.router,
                metrics: proxy.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: proxy.inner.dspark_guard_store.as_deref(),
            },
            Ok(dspark_counters(5)),
            Some([8; 32]),
        );
        proxy.record_dspark_guard(0, &same_current_core);
        assert!(proxy.inner.dspark_guards[0].status().quarantined);
        assert!(!proxy.router().state(0).unwrap().3);
    }

    #[tokio::test(start_paused = true)]
    async fn dspark_poll_interval_delays_instead_of_bursting_after_a_slow_scrape() {
        let mut interval = dspark_poll_interval(Duration::from_secs(1));
        interval.tick().await;
        tokio::time::advance(Duration::from_secs(5)).await;
        interval.tick().await;
        assert!(
            tokio::time::timeout(Duration::from_millis(1), interval.tick())
                .await
                .is_err()
        );
    }

    #[test]
    fn stale_guard_observation_cannot_restore_upstream_metric_after_probe_failure() {
        let upstream = Url::parse("http://127.0.0.1:1").unwrap();
        let proxy = proxy_for(std::slice::from_ref(&upstream));
        let guard = &proxy.inner.dspark_guards[0];
        let label = proxy.upstream_label(0);
        let stale = guard.apply(
            GuardPublication {
                router: &proxy.inner.router,
                metrics: proxy.inner.metrics.as_ref(),
                warmup: None,
                upstream: 0,
                upstream_label: label,
                store: None,
            },
            Ok(dspark_counters(0)),
            None,
        );
        assert!(!proxy.publish_upstream_health(0, false));
        proxy.record_dspark_guard(0, &stale);
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(
            proxy
                .inner
                .metrics
                .upstream_up
                .with_label_values(&[upstream.as_str().trim_end_matches('/')])
                .get()
                .abs()
                < f64::EPSILON
        );
    }

    #[tokio::test]
    async fn observe_mode_polls_native_metrics_without_fencing_at_threshold() {
        let samples = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&samples);
        let upstream = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let observed = Arc::clone(&observed);
            async move {
                if request.uri().path() != "/metrics" {
                    return Response::new(Body::from("ok"));
                }
                let window = observed.fetch_add(1, Ordering::Relaxed);
                let proposed = window * 256;
                let mut body = format!(
                    "vllm:spec_decode_num_drafts_total {window}\n\
                     vllm:spec_decode_num_draft_tokens_total {proposed}\n\
                     vllm:spec_decode_num_accepted_tokens_total 0\n"
                );
                for position in 0..5 {
                    writeln!(
                        body,
                        "vllm:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{position}\"}} 0"
                    )
                    .unwrap();
                }
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/plain")
                    .body(Body::from(body))
                    .unwrap()
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let joined = url.to_string();
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_DSPARK_GUARD_MODE" => Some("observe".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));

        for _ in 0..4 {
            proxy.poll_dspark_guard(0).await;
        }
        assert_eq!(samples.load(Ordering::Relaxed), 4);
        assert!(proxy.router().state(0).unwrap().3);
        let status = proxy.inner.dspark_guards[0].status();
        assert_eq!(status.state, ReliabilityState::WouldQuarantine);
        assert!(!status.quarantined);
        assert!(status.effective_healthy);
        let measurement_available = proxy
            .inner
            .metrics
            .dspark_guard_measurement_available
            .with_label_values(&["0"])
            .get();
        let effective = proxy
            .inner
            .metrics
            .dspark_guard_effective_tokens_per_step
            .with_label_values(&["0"])
            .get();
        let position = proxy
            .inner
            .metrics
            .dspark_guard_position_acceptance
            .with_label_values(&["0", "4"])
            .get();
        assert!((measurement_available - 1.0).abs() < f64::EPSILON);
        assert!((effective - 1.0).abs() < f64::EPSILON);
        assert!(position.abs() < f64::EPSILON);
        task.abort();
    }

    #[tokio::test]
    async fn compatibility_admission_starts_fenced_and_fails_closed_without_attestation() {
        let inference_requests = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&inference_requests);
        let upstream = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let observed = Arc::clone(&observed);
            async move {
                if request.uri().path() == "/v1/models" {
                    return Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"data":[{"id":"model"}]}"#))
                        .unwrap();
                }
                observed.fetch_add(1, Ordering::Relaxed);
                Response::new(Body::from("must not be served"))
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let joined = url.as_str().to_owned();
        let mut config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| joined.clone())).unwrap();
        // Config parsing requires a real manifest before this mode can be set.
        // Mutating the public structure here proves the proxy still fails closed
        // if an embedding constructs an inconsistent Config directly.
        config.upstream_admission_mode = UpstreamAdmissionMode::Compatibility;
        let proxy = proxy_for_config(config, Arc::from([]));

        assert!(!proxy.router().state(0).unwrap().3);
        let health = Proxy::health(State(proxy.clone())).await;
        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(health.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["admission_mode"], "compatibility");

        proxy.probe(0).await;
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_probe_errors
                .with_label_values(&[
                    url.as_str().trim_end_matches('/'),
                    "compatibility_unavailable"
                ])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );

        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        assert_eq!(
            proxy.serve(request).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(inference_requests.load(Ordering::Relaxed), 0);
        task.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)] // One end-to-end admission/fencing/recovery lifecycle.
    async fn compatibility_admission_fences_during_check_mismatch_and_recovers() {
        let identity_matches = Arc::new(AtomicBool::new(true));
        let block_identity = Arc::new(AtomicBool::new(false));
        let identity_entered = Arc::new(tokio::sync::Notify::new());
        let identity_release = Arc::new(tokio::sync::Notify::new());
        let inference_requests = Arc::new(AtomicUsize::new(0));
        let upstream = {
            let identity_matches = Arc::clone(&identity_matches);
            let block_identity = Arc::clone(&block_identity);
            let identity_entered = Arc::clone(&identity_entered);
            let identity_release = Arc::clone(&identity_release);
            let inference_requests = Arc::clone(&inference_requests);
            AxumRouter::new().fallback(any(move |request: Request<Body>| {
                let identity_matches = Arc::clone(&identity_matches);
                let block_identity = Arc::clone(&block_identity);
                let identity_entered = Arc::clone(&identity_entered);
                let identity_release = Arc::clone(&identity_release);
                let inference_requests = Arc::clone(&inference_requests);
                async move {
                    match request.uri().path() {
                        "/v1/models" => Response::new(Body::from(
                            r#"{"data":[{"id":"model","root":"root","max_model_len":4096}]}"#,
                        )),
                        "/version" => Response::new(Body::from(r#"{"version":"v1"}"#)),
                        "/v1/mini-dynamo/identity" => {
                            if block_identity.load(Ordering::Acquire) {
                                identity_entered.notify_one();
                                identity_release.notified().await;
                            }
                            let digest = if identity_matches.load(Ordering::Acquire) {
                                "a".repeat(64)
                            } else {
                                "c".repeat(64)
                            };
                            Response::new(Body::from(test_serving_identity(&digest).to_string()))
                        }
                        _ => {
                            inference_requests.fetch_add(1, Ordering::Relaxed);
                            Response::new(Body::from(r#"{"ok":true}"#))
                        }
                    }
                }
            }))
        };
        let (url, task) = start_upstream(upstream).await;
        let joined = url.as_str().to_owned();
        let mut config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| joined.clone())).unwrap();
        config.upstream_admission_mode = UpstreamAdmissionMode::Compatibility;
        let proxy = proxy_for_config_with_manifest(config, test_compatibility_manifest());

        assert!(!proxy.router().state(0).unwrap().3);
        proxy.probe(0).await;
        assert!(proxy.router().state(0).unwrap().3);
        let first_incarnation = proxy
            .inner
            .tokenizer
            .compatibility_engine_core_incarnation_commitment(0);
        assert!(first_incarnation.is_some());
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        assert_eq!(proxy.serve(request).await.status(), StatusCode::OK);
        assert_eq!(inference_requests.load(Ordering::Relaxed), 1);

        identity_matches.store(false, Ordering::Release);
        block_identity.store(true, Ordering::Release);
        let checking_proxy = proxy.clone();
        let checking = tokio::spawn(async move { checking_proxy.probe(0).await });
        tokio::time::timeout(Duration::from_secs(1), identity_entered.notified())
            .await
            .expect("identity check must start");
        assert!(!proxy.router().state(0).unwrap().3);
        assert_eq!(proxy.inner.tokenizer.compatibility_attested(0), Some(false));
        assert!(
            proxy
                .inner
                .tokenizer
                .compatibility_engine_core_incarnation_commitment(0)
                .is_none()
        );
        identity_release.notify_one();
        checking.await.unwrap();
        block_identity.store(false, Ordering::Release);
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(
            proxy
                .inner
                .tokenizer
                .compatibility_engine_core_incarnation_commitment(0)
                .is_none()
        );

        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ))
            .unwrap();
        assert_eq!(
            proxy.serve(request).await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(inference_requests.load(Ordering::Relaxed), 1);

        identity_matches.store(true, Ordering::Release);
        proxy.probe(0).await;
        assert!(proxy.router().state(0).unwrap().3);
        assert_eq!(
            proxy
                .inner
                .tokenizer
                .compatibility_engine_core_incarnation_commitment(0),
            first_incarnation
        );
        task.abort();
    }

    #[tokio::test]
    async fn compatibility_health_never_reports_a_router_admission_mixed_state() {
        let upstream = AxumRouter::new().fallback(any(|request: Request<Body>| async move {
            match request.uri().path() {
                "/v1/models" => Response::new(Body::from(
                    r#"{"data":[{"id":"model","root":"root","max_model_len":4096}]}"#,
                )),
                "/version" => Response::new(Body::from(r#"{"version":"v1"}"#)),
                "/v1/mini-dynamo/identity" => Response::new(Body::from(
                    test_serving_identity(&"a".repeat(64)).to_string(),
                )),
                _ => Response::new(Body::empty()),
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let joined = url.as_str().to_owned();
        let mut config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| joined.clone())).unwrap();
        config.upstream_admission_mode = UpstreamAdmissionMode::Compatibility;
        let proxy = proxy_for_config_with_manifest(config, test_compatibility_manifest());
        proxy.probe(0).await;
        assert!(proxy.router().state(0).unwrap().3);

        // Simulate the only cross-source snapshot that could otherwise expose
        // a stale router=true together with a newly published admission=false.
        proxy.inner.tokenizer.invalidate_admission(0);
        assert!(proxy.router().state(0).unwrap().3);
        let health = Proxy::health(State(proxy)).await;
        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(health.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["replicas"][0]["healthy"], false);
        assert_eq!(health["replicas"][0]["compatibility_attested"], false);
        task.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn compatibility_startup_probes_all_fenced_replicas_concurrently() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let slow_matches = Arc::new(AtomicBool::new(true));
        let fast_matches = Arc::new(AtomicBool::new(true));
        let slow_identity_calls = Arc::new(AtomicUsize::new(0));
        let fast_identity_calls = Arc::new(AtomicUsize::new(0));
        let fast_second_entered = Arc::new(tokio::sync::Notify::new());
        let fast_second_release = Arc::new(tokio::sync::Notify::new());
        let slow = {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let slow_matches = Arc::clone(&slow_matches);
            let identity_calls = Arc::clone(&slow_identity_calls);
            AxumRouter::new().fallback(any(move |request: Request<Body>| {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let slow_matches = Arc::clone(&slow_matches);
                let identity_calls = Arc::clone(&identity_calls);
                async move {
                    match request.uri().path() {
                        "/v1/models" => Response::new(Body::from(
                            r#"{"data":[{"id":"model","root":"root","max_model_len":4096}]}"#,
                        )),
                        "/version" => Response::new(Body::from(r#"{"version":"v1"}"#)),
                        "/v1/mini-dynamo/identity" => {
                            identity_calls.fetch_add(1, Ordering::Relaxed);
                            entered.notify_one();
                            if identity_calls.load(Ordering::Relaxed) == 1 {
                                release.notified().await;
                            }
                            let digest = if slow_matches.load(Ordering::Acquire) {
                                "a".repeat(64)
                            } else {
                                "c".repeat(64)
                            };
                            Response::new(Body::from(test_serving_identity(&digest).to_string()))
                        }
                        _ => Response::new(Body::empty()),
                    }
                }
            }))
        };
        let fast_calls = Arc::clone(&fast_identity_calls);
        let fast_matches_for_handler = Arc::clone(&fast_matches);
        let fast_entered = Arc::clone(&fast_second_entered);
        let fast_release = Arc::clone(&fast_second_release);
        let fast = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let fast_calls = Arc::clone(&fast_calls);
            let fast_matches = Arc::clone(&fast_matches_for_handler);
            let fast_entered = Arc::clone(&fast_entered);
            let fast_release = Arc::clone(&fast_release);
            async move {
                match request.uri().path() {
                    "/v1/models" => Response::new(Body::from(
                        r#"{"data":[{"id":"model","root":"root","max_model_len":4096}]}"#,
                    )),
                    "/version" => Response::new(Body::from(r#"{"version":"v1"}"#)),
                    "/v1/mini-dynamo/identity" => {
                        let call = fast_calls.fetch_add(1, Ordering::Relaxed) + 1;
                        if call == 2 {
                            fast_entered.notify_one();
                            fast_release.notified().await;
                        }
                        let digest = if fast_matches.load(Ordering::Acquire) {
                            "a".repeat(64)
                        } else {
                            "c".repeat(64)
                        };
                        Response::new(Body::from(test_serving_identity(&digest).to_string()))
                    }
                    _ => Response::new(Body::empty()),
                }
            }
        }));
        let (slow_url, slow_task) = start_upstream(slow).await;
        let (fast_url, fast_task) = start_upstream(fast).await;
        let joined = format!("{slow_url},{fast_url}");
        let mut config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| joined.clone())).unwrap();
        config.upstream_admission_mode = UpstreamAdmissionMode::Compatibility;
        let proxy = proxy_for_config_with_manifest(config, test_compatibility_manifest());

        let probing_proxy = proxy.clone();
        let probing = tokio::spawn(async move { probing_proxy.probe_round().await });
        tokio::time::timeout(Duration::from_secs(1), entered.notified())
            .await
            .expect("slow identity probe must start");
        tokio::time::timeout(Duration::from_secs(1), async {
            while !proxy.router().state(1).unwrap().3 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("fast peer must admit while the first peer remains blocked");
        assert!(!proxy.router().state(0).unwrap().3);
        release.notify_one();
        probing.await.unwrap();
        assert!(proxy.router().state(0).unwrap().3);
        assert_eq!(slow_identity_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fast_identity_calls.load(Ordering::Relaxed), 1);

        slow_matches.store(false, Ordering::Release);
        proxy.router().set_healthy(0, false);
        let second_proxy = proxy.clone();
        let second_round = tokio::spawn(async move { second_proxy.probe_round().await });
        tokio::time::timeout(Duration::from_secs(1), fast_second_entered.notified())
            .await
            .expect("the sole admitted peer must still receive an atomic recheck");
        assert!(proxy.router().state(1).unwrap().3);
        assert_eq!(proxy.inner.tokenizer.compatibility_attested(1), Some(true));
        let health = Proxy::health(State(proxy.clone())).await;
        assert_eq!(health.status(), StatusCode::OK);
        let body = to_bytes(health.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["replicas"][1]["healthy"], true);
        assert_eq!(health["replicas"][1]["compatibility_attested"], true);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_compatibility_admitted
                .with_label_values(&[fast_url.as_str().trim_end_matches('/')])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        fast_matches.store(false, Ordering::Release);
        fast_second_release.notify_one();
        second_round.await.unwrap();
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(!proxy.router().state(1).unwrap().3);
        assert_eq!(proxy.inner.tokenizer.compatibility_attested(1), Some(false));
        assert!(
            proxy
                .inner
                .metrics
                .upstream_compatibility_admitted
                .with_label_values(&[fast_url.as_str().trim_end_matches('/')])
                .get()
                .abs()
                < f64::EPSILON
        );
        assert_eq!(slow_identity_calls.load(Ordering::Relaxed), 2);
        assert_eq!(fast_identity_calls.load(Ordering::Relaxed), 2);
        slow_task.abort();
        fast_task.abort();
    }

    #[tokio::test]
    async fn all_fenced_probe_fanout_is_bounded() {
        let identity_calls = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(tokio::sync::Semaphore::new(0));
        let calls = Arc::clone(&identity_calls);
        let permits = Arc::clone(&release);
        let upstream = AxumRouter::new().fallback(any(move |request: Request<Body>| {
            let calls = Arc::clone(&calls);
            let permits = Arc::clone(&permits);
            async move {
                match request.uri().path() {
                    "/v1/models" => Response::new(Body::from(
                        r#"{"data":[{"id":"model","root":"root","max_model_len":4096}]}"#,
                    )),
                    "/version" => Response::new(Body::from(r#"{"version":"v1"}"#)),
                    "/v1/mini-dynamo/identity" => {
                        calls.fetch_add(1, Ordering::Relaxed);
                        permits.acquire().await.unwrap().forget();
                        Response::new(Body::from(
                            test_serving_identity(&"a".repeat(64)).to_string(),
                        ))
                    }
                    _ => Response::new(Body::empty()),
                }
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let upstream_count = MAX_CONCURRENT_UPSTREAM_PROBES + 1;
        let joined = (0..upstream_count)
            .map(|_| url.as_str())
            .collect::<Vec<_>>()
            .join(",");
        let mut config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| joined.clone())).unwrap();
        config.upstream_admission_mode = UpstreamAdmissionMode::Compatibility;
        let proxy = proxy_for_config_with_manifest(config, test_compatibility_manifest());

        let probing_proxy = proxy.clone();
        let probing = tokio::spawn(async move { probing_proxy.probe_round().await });
        tokio::time::timeout(Duration::from_secs(1), async {
            while identity_calls.load(Ordering::Relaxed) < MAX_CONCURRENT_UPSTREAM_PROBES {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the bounded probe group must fill");
        tokio::time::sleep(Duration::from_millis(25)).await;
        assert_eq!(
            identity_calls.load(Ordering::Relaxed),
            MAX_CONCURRENT_UPSTREAM_PROBES
        );

        release.add_permits(upstream_count);
        probing.await.unwrap();
        assert_eq!(identity_calls.load(Ordering::Relaxed), upstream_count);
        assert!((0..upstream_count).all(|index| proxy.router().state(index).unwrap().3));
        task.abort();
    }

    #[tokio::test]
    async fn health_reports_content_free_exact_inventory_by_replica_index() {
        let proxy = proxy_for_with_inventories(
            &[
                Url::parse("http://127.0.0.1:1").unwrap(),
                Url::parse("http://127.0.0.1:2").unwrap(),
            ],
            Arc::from([trusted_inventory(&[1, 2, 3]), trusted_inventory(&[])]),
        );
        let response = Proxy::health(State(proxy)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let health: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(health["replicas"][0]["exact_inventory"]["trusted"], true);
        assert_eq!(
            health["replicas"][0]["exact_inventory"]["placement_ready"],
            true
        );
        assert_eq!(health["replicas"][0]["exact_inventory"]["main_groups"], 1);
        assert_eq!(
            health["replicas"][0]["exact_inventory"]["unlearned_groups"],
            0
        );
        assert_eq!(
            health["replicas"][0]["exact_inventory"]["resident_blocks"],
            1
        );
        assert_eq!(
            health["replicas"][0]["exact_inventory"]["resident_tokens"],
            3
        );
        assert_eq!(
            health["replicas"][1]["exact_inventory"]["resident_tokens"],
            0
        );
        assert!(
            !String::from_utf8(body.to_vec())
                .unwrap()
                .contains("127.0.0.1")
        );
    }

    #[tokio::test]
    async fn successful_probe_restores_a_failed_replica() {
        let available = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let state = Arc::clone(&available);
        let upstream = AxumRouter::new().fallback(any(move || {
            let state = Arc::clone(&state);
            async move {
                if state.load(Ordering::Acquire) {
                    (
                        StatusCode::OK,
                        [("content-type", "application/json")],
                        r#"{"data":[{"id":"model"}]}"#,
                    )
                } else {
                    (
                        StatusCode::SERVICE_UNAVAILABLE,
                        [("content-type", "application/json")],
                        r#"{"error":"unavailable"}"#,
                    )
                }
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        proxy.probe(0).await;
        assert!(!proxy.router().state(0).unwrap().3);
        available.store(true, Ordering::Release);
        proxy.probe(0).await;
        assert!(proxy.router().state(0).unwrap().3);
        let response = Proxy::health(State(proxy)).await;
        assert_eq!(response.status(), StatusCode::OK);
        task.abort();
    }

    #[tokio::test]
    async fn multi_model_probe_requires_the_configured_model_id() {
        let upstream = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                r#"{"object":"list","data":[{"id":"different-model"}]}"#,
            )
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for_models(&[url], &["glm-5.3-flash"]);
        proxy.probe(0).await;
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_probe_errors
                .with_label_values(&[proxy.upstream_label(0), "model_mismatch"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        task.abort();
    }

    #[tokio::test]
    async fn systemone_probe_accepts_the_typesafe_model_schema() {
        let upstream = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                r#"{"models":[{"id":"kev-latest"}]}"#,
            )
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for_models_and_profiles(&[url], &["kev-latest"], Some(&["systemone"]));
        proxy.probe(0).await;
        assert!(proxy.router().state(0).unwrap().3);
        task.abort();
    }

    /// Issue #170: at c512 every readiness probe starved at once, the balancer
    /// fenced all eight engines, and 512 of 512 requests were shed in 0.309s
    /// while every engine was still answering. With nothing healthy left to
    /// protect, dispatching is strictly better than shedding.
    #[tokio::test]
    async fn every_upstream_down_fails_open_instead_of_shedding_the_request() {
        let requests = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&requests);
        let upstream = AxumRouter::new().fallback(any(move || {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::Relaxed);
                (
                    StatusCode::OK,
                    [("content-type", "application/json")],
                    r#"{"ok":true}"#,
                )
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        let label = proxy.upstream_label(0);
        proxy.publish_upstream_health(0, false);

        // Failing open must not make the balancer claim the replica is up.
        let health = Proxy::health(State(proxy.clone())).await;
        assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            proxy
                .inner
                .metrics
                .upstream_up
                .with_label_values(&[label])
                .get()
                .abs()
                < f64::EPSILON
        );

        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            to_bytes(response.into_body(), 1 << 20).await.unwrap(),
            Bytes::from_static(br#"{"ok":true}"#)
        );
        assert_eq!(requests.load(Ordering::Relaxed), 1);
        assert!(
            (proxy
                .inner
                .metrics
                .route_fail_open_dispatches
                .with_label_values(&[label])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        assert!((proxy.inner.metrics.route_fail_open.get() - 1.0).abs() < f64::EPSILON);

        // The completed request is fresher liveness evidence than the failed
        // probe, so the replica returns to normal admission without waiting for
        // the next probe round, and the fail-open interval ends.
        tokio::time::timeout(Duration::from_secs(5), async {
            while !proxy.router().state(0).unwrap().3 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("a completed request must restore serving admission");
        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert!(proxy.inner.metrics.route_fail_open.get().abs() < f64::EPSILON);
        assert!(
            (proxy
                .inner
                .metrics
                .route_fail_open_dispatches
                .with_label_values(&[label])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON,
            "a healthy upstream must be routed to normally, not through fail-open"
        );
        task.abort();
    }

    #[tokio::test]
    async fn passive_warmup_keeps_reachability_separate_from_routing_admission() {
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://engine:8000".to_owned()),
            "RJ_UPSTREAM_WARMUP_MODE" => Some("enforce".to_owned()),
            "RJ_UPSTREAM_WARMUP_CONSECUTIVE_SUCCESSES" => Some("2".to_owned()),
            "RJ_UPSTREAM_WARMUP_STABLE_SECONDS" => Some("30".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let label = proxy.upstream_label(0);

        assert!(!proxy.publish_probed_upstream_health(0, false));
        assert!(!proxy.publish_probed_upstream_health(0, true));
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_up
                .with_label_values(&[label])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON,
            "the engine is reachable even while passive warmup fences routing"
        );
        assert!(
            proxy
                .inner
                .metrics
                .upstream_warmup_ready
                .with_label_values(&[label])
                .get()
                .abs()
                < f64::EPSILON
        );

        assert_eq!(
            proxy
                .inner
                .warmup_admission
                .as_ref()
                .unwrap()
                .observe_probe(0, true, Duration::from_secs(31)),
            WarmupAdmissionOutcome::Admitted
        );
        assert!(proxy.publish_probed_upstream_health(0, true));
        assert!(proxy.router().state(0).unwrap().3);
    }

    #[tokio::test]
    async fn fail_open_never_dispatches_into_a_parked_replica() {
        let parked_requests = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&parked_requests);
        let parked = AxumRouter::new().fallback(any(move || {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::Relaxed);
                (StatusCode::OK, "must not be called")
            }
        }));
        let serving = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                r#"{"ok":true}"#,
            )
        }));
        let (serving_url, serving_task) = start_upstream(serving).await;
        let (parked_url, parked_task) = start_upstream(parked).await;
        let proxy = proxy_for(&[serving_url, parked_url]);
        // A parked replica may be stopped by the converging actor at any
        // moment, so availability pressure must not reach it.
        proxy.router().set_drained(1, true);
        proxy.publish_upstream_health(0, false);
        proxy.publish_upstream_health(1, false);

        for _ in 0..4 {
            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/chat/completions")
                        .body(Body::from(
                            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                        ))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["x-ramjet-upstream"], "0");
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        }
        assert_eq!(parked_requests.load(Ordering::Relaxed), 0);
        serving_task.abort();
        parked_task.abort();
    }

    /// The other half of issue #170: the probe loses its race with request
    /// traffic first, so a starved probe must not be allowed to fence a replica
    /// that is demonstrably still completing requests.
    #[tokio::test(start_paused = true)]
    async fn a_starved_probe_never_fences_a_recently_serving_upstream() {
        let proxy = proxy_for(&[Url::parse("http://127.0.0.1:1").unwrap()]);
        let label = proxy.upstream_label(0);
        proxy.record_upstream_request(0, StatusCode::OK);

        assert!(!proxy.mark_probe(0, false, "timeout"));
        assert!(
            proxy.router().state(0).unwrap().3,
            "a probe timeout alone must not fence a replica that just served"
        );
        proxy.mark_probe(0, false, "connect");
        assert!(proxy.router().state(0).unwrap().3);
        let suppressed = proxy.inner.metrics.upstream_probe_suppressed.clone();
        assert!(
            (suppressed.with_label_values(&[label, "timeout"]).get() - 1.0).abs() < f64::EPSILON
        );
        assert!(
            (suppressed.with_label_values(&[label, "connect"]).get() - 1.0).abs() < f64::EPSILON
        );
        // The probe failures themselves stay visible to operators.
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_probe_errors
                .with_label_values(&[label, "timeout"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );

        // An engine that answers the probe with a real error is stating
        // something about itself, and is fenced whatever traffic it served.
        proxy.mark_probe(0, false, "http");
        assert!(!proxy.router().state(0).unwrap().3);
    }

    #[tokio::test(start_paused = true)]
    async fn serving_evidence_expires_so_a_silent_upstream_is_still_fenced() {
        let proxy = proxy_for(&[Url::parse("http://127.0.0.1:1").unwrap()]);
        proxy.record_upstream_request(0, StatusCode::OK);
        tokio::time::advance(Duration::from_millis(RECENT_SERVING_SUCCESS_WINDOW_MS + 1)).await;
        proxy.mark_probe(0, false, "timeout");
        assert!(
            !proxy.router().state(0).unwrap().3,
            "stale traffic must not keep an engine that answers nothing admitted"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_shedding_upstream_does_not_earn_probe_immunity() {
        let proxy = proxy_for(&[Url::parse("http://127.0.0.1:1").unwrap()]);
        // A 5xx is how both an overloaded engine and a broken one answer, so it
        // is not liveness evidence.
        proxy.record_upstream_request(0, StatusCode::SERVICE_UNAVAILABLE);
        proxy.mark_probe(0, false, "timeout");
        assert!(!proxy.router().state(0).unwrap().3);
    }

    #[tokio::test]
    async fn phase_aware_load_releases_prefill_to_the_bounded_decode_reservation() {
        let release_first_token = Arc::new(tokio::sync::Notify::new());
        let release_finish = Arc::new(tokio::sync::Notify::new());
        let first_gate = Arc::clone(&release_first_token);
        let finish_gate = Arc::clone(&release_finish);
        let upstream = AxumRouter::new().fallback(any(move || {
            let first_gate = Arc::clone(&first_gate);
            let finish_gate = Arc::clone(&finish_gate);
            async move {
                let stream = futures_util::stream::unfold(
                    (0_u8, first_gate, finish_gate),
                    |(step, first_gate, finish_gate)| async move {
                        match step {
                            0 => {
                                first_gate.notified().await;
                                Some((
                                    Ok::<Bytes, io::Error>(Bytes::from_static(
                                        b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n",
                                    )),
                                    (1, first_gate, finish_gate),
                                ))
                            }
                            1 => {
                                finish_gate.notified().await;
                                Some((
                                    Ok::<Bytes, io::Error>(Bytes::from_static(
                                        b"data: {\"choices\":[{\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\ndata: [DONE]\n\n",
                                    )),
                                    (2, first_gate, finish_gate),
                                ))
                            }
                            _ => None,
                        }
                    },
                );
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(stream))
                    .unwrap()
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let joined = url.as_str().to_owned();
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_ROUTE_PHASE_AWARE_LOAD" => Some("true".to_owned()),
            "RJ_ROUTE_LOAD_UNIT_BYTES" => Some("32".to_owned()),
            "RJ_ROUTE_MAX_LOAD_UNITS" | "RJ_ROUTE_DECODE_MAX_LOAD_UNITS" => Some("4".to_owned()),
            "RJ_ROUTE_DECODE_LOAD_UNIT_TOKENS" => Some("128".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"max_tokens\":256,\"stream\":true}}",
                "x".repeat(256)
            )))
            .unwrap();

        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(proxy.router().state(0).unwrap().0, 1);
        assert_eq!(proxy.router().state(0).unwrap().1, 4);

        release_first_token.notify_one();
        tokio::time::timeout(Duration::from_secs(1), async {
            while proxy.router().state(0).unwrap().1 != 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("first generated token must retain the decode reservation");
        assert_eq!(proxy.router().state(0).unwrap().0, 1);

        release_finish.notify_one();
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while proxy.router().state(0).unwrap().0 != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("completed stream must release the remaining decode reservation");
        assert_eq!(proxy.router().state(0).unwrap().1, 0);
        task.abort();
    }

    async fn assert_dropping_downstream_body_cancels_silent_upstream(content_type: &'static str) {
        let dropped = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(tokio::sync::Notify::new());
        let upstream_dropped = Arc::clone(&dropped);
        let upstream_notify = Arc::clone(&notify);
        let upstream = AxumRouter::new().fallback(any(move || {
            let signal = DropSignal {
                dropped: Arc::clone(&upstream_dropped),
                notify: Arc::clone(&upstream_notify),
            };
            async move {
                let silent = futures_util::stream::unfold(signal, |signal| async move {
                    std::future::pending::<()>().await;
                    Some((Ok::<Bytes, io::Error>(Bytes::new()), signal))
                });
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", content_type)
                    .body(Body::from_stream(silent))
                    .unwrap()
            }
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for_models(&[url], &["glm-5.3-flash"]);
        let request = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(
                r#"{"model":"glm-5.3-flash","messages":[{"role":"user","content":"cancel me"}]}"#,
            ))
            .unwrap();

        let response = proxy.serve(request).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(proxy.router().state(0).unwrap().0, 1);
        drop(response);

        tokio::time::timeout(Duration::from_secs(1), async {
            while !dropped.load(Ordering::Acquire) {
                notify.notified().await;
            }
        })
        .await
        .expect("dropping the downstream must promptly drop the upstream body");
        tokio::time::timeout(Duration::from_secs(1), async {
            while proxy.router().state(0).unwrap().0 != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("route load must be released when the upstream request is cancelled");
        assert!(
            (proxy
                .inner
                .metrics
                .client_disconnects
                .with_label_values(&["chat"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        assert_model_outcome(&proxy, "glm-5.3-flash", "client_disconnect");
        assert_eq!(proxy.router().state(0).unwrap().1, 0);
        task.abort();
    }

    #[tokio::test]
    async fn dropping_downstream_body_cancels_silent_sse_and_json_upstreams() {
        assert_dropping_downstream_body_cancels_silent_upstream("text/event-stream").await;
        assert_dropping_downstream_body_cancels_silent_upstream("application/json").await;
    }

    #[tokio::test]
    async fn tcp_disconnect_before_headers_cancels_upstream_and_releases_load() {
        use tokio::io::AsyncWriteExt as _;

        let entered = Arc::new(tokio::sync::Notify::new());
        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_notify = Arc::new(tokio::sync::Notify::new());
        let upstream_entered = Arc::clone(&entered);
        let upstream_dropped = Arc::clone(&dropped);
        let upstream_dropped_notify = Arc::clone(&dropped_notify);
        let upstream = AxumRouter::new().fallback(any(move || {
            let signal = DropSignal {
                dropped: Arc::clone(&upstream_dropped),
                notify: Arc::clone(&upstream_dropped_notify),
            };
            let entered = Arc::clone(&upstream_entered);
            async move {
                entered.notify_one();
                let _signal = signal;
                std::future::pending::<Response<Body>>().await
            }
        }));
        let (upstream_url, upstream_task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[upstream_url]);
        let app = AxumRouter::new()
            .fallback(any(Proxy::handle))
            .with_state(proxy.clone());
        let (proxy_url, proxy_task) = start_upstream(app).await;
        let address = proxy_url
            .socket_addrs(|| None)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let body = r#"{"messages":[{"role":"user","content":"disconnect TCP"}]}"#;
        let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
        client
            .write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), entered.notified())
            .await
            .expect("upstream must receive the request before TCP disconnect");
        assert_eq!(proxy.router().state(0).unwrap().0, 1);
        assert_eq!(proxy.router().state(0).unwrap().1, 1);

        drop(client);
        tokio::time::timeout(Duration::from_secs(1), async {
            while !dropped.load(Ordering::Acquire) {
                dropped_notify.notified().await;
            }
        })
        .await
        .expect("TCP disconnect before headers must promptly drop the upstream request");
        tokio::time::timeout(Duration::from_secs(1), async {
            while proxy.router().state(0).unwrap().0 != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("TCP disconnect before headers must release route load");
        assert_eq!(proxy.router().state(0).unwrap().1, 0);
        proxy_task.abort();
        upstream_task.abort();
    }

    #[tokio::test]
    async fn rewrites_every_advertised_model_context() {
        let upstream = AxumRouter::new().fallback(any(|| async {
            (
                StatusCode::OK,
                [("content-type", "application/json")],
                r#"{"data":[{"max_model_len":393216},{"context_length":262144}]}"#,
            )
        }));
        let (url, task) = start_upstream(upstream).await;
        let proxy = proxy_for(&[url]);
        let request = Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let response = proxy.serve(request).await;
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        let models: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(models["data"][0]["max_model_len"], 376_832);
        assert_eq!(models["data"][1]["context_length"], 245_760);
        task.abort();
    }

    fn warming_config(upstreams: &str, extra: &[(&str, &str)]) -> Config {
        let extra = extra
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect::<std::collections::HashMap<_, _>>();
        Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(upstreams.to_owned()),
            "RJ_UPSTREAM_WARMUP_MODE" => Some("enforce".to_owned()),
            "RJ_UPSTREAM_WARMUP_CONSECUTIVE_SUCCESSES" => Some("2".to_owned()),
            "RJ_UPSTREAM_WARMUP_STABLE_SECONDS" => Some("300".to_owned()),
            _ => extra.get(key).cloned(),
        })
        .unwrap()
    }

    /// Drive replica 0 into passive warmup: it lost health and has since
    /// passed one probe, so it is reachable but not yet admitted.
    fn start_warmup(proxy: &Proxy) {
        assert!(!proxy.publish_probed_upstream_health(0, false));
        assert!(!proxy.publish_probed_upstream_health(0, true));
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(!proxy.inner.warmup_admission.as_ref().unwrap().ready(0));
    }

    #[tokio::test]
    async fn a_dspark_guard_poll_never_unfences_a_warming_replica() {
        let config = warming_config("http://127.0.0.1:1", &[("RJ_DSPARK_GUARD_MODE", "observe")]);
        let proxy = proxy_for_config(config, Arc::from([]));
        start_warmup(&proxy);

        // Observe mode never quarantines, so before the fix the guard's own
        // publication restored `healthy = probe_healthy` on every poll.
        proxy.poll_dspark_guard(0).await;
        assert!(
            !proxy.router().state(0).unwrap().3,
            "a guard poll must not admit a replica that warmup still fences"
        );
        assert!(!proxy.upstream_ready(0));
        let label = proxy.upstream_label(0);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_up
                .with_label_values(&[label])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON,
            "reachability stays published while warmup fences routing"
        );
    }

    #[test]
    fn a_warming_replica_is_never_observably_routable_during_a_probe() {
        let config = warming_config("http://127.0.0.1:1", &[]);
        let proxy = proxy_for_config(config, Arc::from([]));
        start_warmup(&proxy);
        let stop = AtomicBool::new(false);
        let seen_routable = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !stop.load(Ordering::Acquire) {
                    if proxy.router().state(0).unwrap().3 {
                        seen_routable.store(true, Ordering::Release);
                    }
                }
            });
            // Each passing probe keeps the replica pending (the stable window
            // is five minutes). Publishing probe health before warmup observed it
            // flipped routing on and back off inside every call.
            for _ in 0..20_000 {
                assert!(!proxy.publish_probed_upstream_health(0, true));
            }
            stop.store(true, Ordering::Release);
        });
        assert!(!seen_routable.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn model_discovery_is_not_serving_evidence_for_warmup() {
        let models = AxumRouter::new().route(
            "/v1/models",
            get(|| async {
                (
                    StatusCode::OK,
                    [("content-type", "application/json")],
                    r#"{"object":"list","data":[{"id":"glm","object":"model"}]}"#,
                )
            }),
        );
        let (url, task) = start_upstream(models).await;
        let config = warming_config(url.as_str(), &[("RJ_UPSTREAM_MODELS", "glm")]);
        let proxy = proxy_for_config(config, Arc::from([]));
        start_warmup(&proxy);

        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::GET)
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert!(
            !proxy.inner.warmup_admission.as_ref().unwrap().ready(0),
            "a model listing must not admit a warming replica"
        );
        assert!(!proxy.router().state(0).unwrap().3);
        assert!(
            !proxy.inner.upstream_liveness[0].served_within(proxy.inner.now_ms(), u64::MAX),
            "a model listing is not inference liveness"
        );
        let label = proxy.upstream_label(0);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_requests
                .with_label_values(&[label, "200"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON,
            "the answer is still counted"
        );
        task.abort();
    }

    #[tokio::test]
    async fn marking_an_upstream_unavailable_survives_the_next_guard_poll() {
        for warmup in ["off", "enforce"] {
            let config = Config::from_lookup(|key| match key {
                "RJ_UPSTREAM" => Some("http://127.0.0.1:1".to_owned()),
                "RJ_DSPARK_GUARD_MODE" => Some("observe".to_owned()),
                "RJ_UPSTREAM_WARMUP_MODE" => Some(warmup.to_owned()),
                _ => None,
            })
            .unwrap();
            let proxy = proxy_for_config(config, Arc::from([]));
            assert!(proxy.upstream_ready(0), "{warmup}");

            proxy.mark_upstream_unavailable(0);
            assert!(!proxy.inner.dspark_guards[0].status().effective_healthy);
            if let Some(warmup) = proxy.inner.warmup_admission.as_ref() {
                assert!(!warmup.ready(0), "a restarted engine must warm up again");
            }
            // The guard republishes on every poll; it must not restore the
            // stale probe health of a container that is being stopped.
            proxy.poll_dspark_guard(0).await;
            assert!(!proxy.router().state(0).unwrap().3, "{warmup}");
            assert!(!proxy.upstream_ready(0), "{warmup}");
        }
    }

    #[test]
    fn marking_an_upstream_unavailable_revokes_compatibility_attestation() {
        let mut config =
            Config::from_lookup(|key| (key == "RJ_UPSTREAM").then(|| "http://127.0.0.1:1".into()))
                .unwrap();
        config.upstream_admission_mode = UpstreamAdmissionMode::Compatibility;
        let proxy = proxy_for_config_with_manifest(config, test_compatibility_manifest());
        proxy.inner.tokenizer.publish_admission(0, true);
        assert_eq!(proxy.inner.tokenizer.compatibility_attested(0), Some(true));
        proxy.mark_upstream_unavailable(0);
        assert_eq!(proxy.inner.tokenizer.compatibility_attested(0), Some(false));
        assert!(!proxy.upstream_ready(0));
    }

    #[tokio::test]
    async fn a_stream_that_dies_after_its_headers_is_not_serving_evidence() {
        let engine = AxumRouter::new().fallback(any(|| async {
            // Headers and a first event reach the client before the engine
            // dies; the pause keeps the failure strictly after the headers.
            let chunks = futures_util::stream::unfold(0, |step| async move {
                match step {
                    0 => Some((Ok(Bytes::from_static(b"data: {\"choices\":[]}\n\n")), 1)),
                    1 => {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        Some((Err(io::Error::other("engine died")), 2))
                    }
                    _ => None,
                }
            });
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/event-stream")
                .body(Body::from_stream(chunks))
                .unwrap()
        }));
        let (url, task) = start_upstream(engine).await;
        let proxy = proxy_for(&[url]);
        let label = proxy.upstream_label(0);
        // Down, so the request is dispatched fail-open: exactly the case in
        // which a completed request would restore health.
        proxy.publish_upstream_health(0, false);

        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(
                        r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(to_bytes(response.into_body(), 1 << 20).await.is_err());
        tokio::time::timeout(Duration::from_secs(5), async {
            while proxy
                .inner
                .metrics
                .upstream_requests
                .with_label_values(&[label, "200"])
                .get()
                < 1.0
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the relay must finish accounting the response");
        assert!(
            !proxy.router().state(0).unwrap().3,
            "a mid-stream failure must not restore health"
        );
        assert!(!proxy.inner.upstream_liveness[0].served_within(proxy.inner.now_ms(), u64::MAX));
        task.abort();
    }

    fn solomon_proxy_with_attempts(upstreams: &[Url], attempts: &str) -> Proxy {
        let joined = upstreams
            .iter()
            .map(Url::as_str)
            .collect::<Vec<_>>()
            .join(",");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_API_PROFILE" => Some("solomon".to_owned()),
            "RJ_ROUTE_MAX_ATTEMPTS" => Some(attempts.to_owned()),
            _ => None,
        })
        .unwrap();
        proxy_for_config(config, Arc::from([]))
    }

    async fn solomon_pair(
        exists: [bool; 2],
    ) -> (
        [Url; 2],
        [Arc<AtomicUsize>; 2],
        [tokio::task::JoinHandle<()>; 2],
    ) {
        let decides = [0, 1].map(|_| Arc::new(AtomicUsize::new(0)));
        let (url_a, task_a) = start_upstream(solomon_upstream(
            "state-a",
            Arc::new(AtomicBool::new(exists[0])),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&decides[0]),
        ))
        .await;
        let (url_b, task_b) = start_upstream(solomon_upstream(
            "state-a",
            Arc::new(AtomicBool::new(exists[1])),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::clone(&decides[1]),
        ))
        .await;
        ([url_a, url_b], decides, [task_a, task_b])
    }

    fn decide_state_a() -> Request<Body> {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/decide")
            .header("content-type", "application/json")
            .body(Body::from(r#"{"state_id":"state-a","questions":{}}"#))
            .unwrap()
    }

    #[tokio::test]
    async fn a_state_404_on_the_last_allowed_attempt_is_forwarded_not_a_503() {
        let (urls, decides, tasks) = solomon_pair([false, false]).await;
        let proxy = solomon_proxy_with_attempts(&urls, "1");
        let response = proxy.serve(decide_state_a()).await;
        assert_eq!(
            response.status(),
            StatusCode::NOT_FOUND,
            "the only allowed attempt's answer is terminal"
        );
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(
            decides[0].load(Ordering::Relaxed) + decides[1].load(Ordering::Relaxed),
            1,
            "the attempt budget bounds dispatches"
        );
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn a_state_404_retry_records_its_failover_reason() {
        let (urls, decides, tasks) = solomon_pair([true, false]).await;
        let proxy = solomon_proxy_with_attempts(&urls, "2");
        // Rank replica 1, which does not hold the state, first.
        let fingerprints = proxy
            .router()
            .fingerprints(br#"{"state_id":"state-a","questions":{}}"#);
        proxy.router().observe(1, &fingerprints);

        let response = proxy.serve(decide_state_a()).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "0");
        let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert_eq!(decides[1].load(Ordering::Relaxed), 1);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_failovers
                .with_label_values(&[
                    proxy.upstream_label(1),
                    proxy.upstream_label(0),
                    "state_not_found",
                ])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON
        );
        for task in tasks {
            task.abort();
        }
    }

    #[tokio::test]
    async fn a_candidate_fenced_before_dispatch_does_not_spend_the_attempt_budget() {
        let dead = {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            drop(listener);
            Url::parse(&format!("http://{address}")).unwrap()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let (live, task) =
            start_upstream(counting_upstream(StatusCode::OK, Arc::clone(&calls))).await;
        let joined = format!("{dead},{dead},{live}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_UPSTREAM_DP_RANKS" => Some("0,1,-".to_owned()),
            "RJ_ROUTE_MAX_ATTEMPTS" => Some("2".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        // Rank 0 then rank 1 of the dead engine lead. The refused connection
        // fences rank 1 after routing, so it is skipped without a dispatch and
        // the second allowed dispatch reaches the live replica.
        let body = long_chat(20);
        let fingerprints = proxy.inner.router.fingerprints(body.as_bytes());
        proxy.inner.router.observe(0, &fingerprints);
        proxy.inner.router.observe(1, &fingerprints[..10]);
        let response = proxy
            .serve(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/chat/completions")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["x-ramjet-upstream"], "2");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(
            (proxy
                .inner
                .metrics
                .upstream_failovers
                .with_label_values(&[proxy.upstream_label(0), proxy.upstream_label(2), "connect"])
                .get()
                - 1.0)
                .abs()
                < f64::EPSILON,
            "the skip does not mask the failure that caused the failover"
        );
        task.abort();
    }

    #[tokio::test]
    async fn long_session_anti_crowding_is_not_defeated_by_prefix_single_flight_on_concurrent_cold_launches()
     {
        let entered = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let held_first = Arc::new(AtomicBool::new(false));
        let up0_calls = Arc::new(AtomicUsize::new(0));
        let up1_calls = Arc::new(AtomicUsize::new(0));

        let make_app = |calls: Arc<AtomicUsize>| {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let held_first = Arc::clone(&held_first);
            AxumRouter::new().fallback(any(move || {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let held_first = Arc::clone(&held_first);
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::AcqRel);
                    let hold = held_first
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok();
                    if hold {
                        entered.notify_one();
                        release.notified().await;
                    }
                    Response::builder()
                        .header("content-type", "application/json")
                        .body(Body::from(
                            r#"{"id":"ok","usage":{"prompt_tokens":300000,"completion_tokens":8}}"#,
                        ))
                        .unwrap()
                }
            }))
        };
        let (u0, t0) = start_upstream(make_app(Arc::clone(&up0_calls))).await;
        let (u1, t1) = start_upstream(make_app(Arc::clone(&up1_calls))).await;
        let joined = format!("{u0},{u1}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_ROUTE_LONG_SESSION_TOKENS" => Some("100000".to_owned()),
            "RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS" => Some("500000,500000".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE" => Some("prefer".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MIN_BLOCKS" => Some("2".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MAX_LOAD_DELTA" => Some("8".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));

        // Two distinct ~300k-token conversations (~1.25 MiB each -> ~610 blocks
        // -> ~312k default estimated tokens, so two together exceed 500k)
        // sharing an identical leading system prompt so PrefixSingleFlight
        // sees the exact same flight key.
        let shared_prefix = "system prompt block ".repeat(600);
        let body_a = serde_json::json!({
            "messages": [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": "conversation-alpha ".repeat(65_000)}
            ]
        })
        .to_string();
        let body_b = serde_json::json!({
            "messages": [
                {"role": "system", "content": shared_prefix},
                {"role": "user", "content": "conversation-beta ".repeat(65_000)}
            ]
        })
        .to_string();

        let proxy_a = proxy.clone();
        let task_a = tokio::spawn(async move {
            let req = Request::builder()
                .method(Method::POST)
                .uri("/v1/chat/completions")
                .body(Body::from(body_a))
                .unwrap();
            let resp = proxy_a.serve(req).await;
            assert_eq!(resp.status(), StatusCode::OK);
            let upstream = resp.headers()["x-ramjet-upstream"]
                .to_str()
                .unwrap()
                .to_owned();
            let _ = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            upstream
        });

        // Wait until conversation A is in flight on whichever replica it chose.
        entered.notified().await;

        // While A is still in flight (not yet recorded as resident), send
        // conversation B. LongSessions' in-flight reservation must spread B
        // to the other replica, and PrefixSingleFlight must NOT pull B back
        // onto A's crowded replica.
        let req_b = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .body(Body::from(body_b))
            .unwrap();
        let resp_b = proxy.serve(req_b).await;
        assert_eq!(resp_b.status(), StatusCode::OK);
        let upstream_b = resp_b.headers()["x-ramjet-upstream"]
            .to_str()
            .unwrap()
            .to_owned();
        let _ = to_bytes(resp_b.into_body(), 1 << 20).await.unwrap();

        release.notify_one();
        let upstream_a = task_a.await.unwrap();
        assert_ne!(
            upstream_a, upstream_b,
            "concurrent cold 300k conversations must spread across replicas instead of co-locating"
        );
        assert_eq!(up0_calls.load(Ordering::Acquire), 1);
        assert_eq!(up1_calls.load(Ordering::Acquire), 1);
        t0.abort();
        t1.abort();
    }

    #[tokio::test]
    async fn client_4xx_does_not_restore_unhealthy_replica_or_bypass_warmup() {
        for status in [
            StatusCode::BAD_REQUEST,
            StatusCode::UNAUTHORIZED,
            StatusCode::NOT_FOUND,
            StatusCode::TOO_MANY_REQUESTS,
        ] {
            let upstream = AxumRouter::new().fallback(any(move || async move {
                (
                    status,
                    [("content-type", "application/json")],
                    r#"{"error":"client error"}"#,
                )
            }));
            let (url, task) = start_upstream(upstream).await;
            let proxy = proxy_for(&[url]);
            proxy.publish_upstream_health(0, false);
            assert!(!proxy.router().state(0).unwrap().3);

            let response = proxy
                .serve(
                    Request::builder()
                        .method(Method::POST)
                        .uri("/v1/chat/completions")
                        .body(Body::from(
                            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
                        ))
                        .unwrap(),
                )
                .await;
            assert_eq!(response.status(), status);
            let _ = to_bytes(response.into_body(), 1 << 20).await.unwrap();
            tokio::task::yield_now().await;

            assert!(
                !proxy.router().state(0).unwrap().3,
                "status {status} must not restore an unhealthy replica"
            );
            assert!(
                !proxy.probe_failure_is_starvation(0, "timeout"),
                "status {status} must not record serving-success liveness"
            );
            task.abort();
        }

        // Warmup admission must also stay closed after 4xx and only open on 2xx.
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://a:8000".to_owned()),
            "RJ_UPSTREAM_WARMUP_SUCCESSES" => Some("2".to_owned()),
            "RJ_UPSTREAM_WARMUP_WINDOW_SECONDS" => Some("60".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));
        proxy.publish_probed_upstream_health(0, false);
        assert!(!proxy.router().state(0).unwrap().3);
        proxy.record_upstream_request(0, StatusCode::NOT_FOUND);
        proxy.record_upstream_request(0, StatusCode::TOO_MANY_REQUESTS);
        assert!(
            !proxy.router().state(0).unwrap().3,
            "4xx must not bypass warmup admission"
        );
        proxy.record_upstream_request(0, StatusCode::OK);
        assert!(
            proxy.router().state(0).unwrap().3,
            "200 OK serving evidence should admit the replica"
        );
    }

    #[tokio::test]
    async fn unsupported_sleep_and_reconcile_endpoints_leave_replica_awake_and_unparkable() {
        for unsupported_status in [
            StatusCode::NOT_FOUND,
            StatusCode::METHOD_NOT_ALLOWED,
            StatusCode::NOT_IMPLEMENTED,
        ] {
            let first = SleepyEngine::default();
            let app_unsupported = AxumRouter::new()
                .route(
                    "/sleep",
                    axum::routing::post(move || async move { unsupported_status }),
                )
                .route(
                    "/is_sleeping",
                    axum::routing::get(move || async move { unsupported_status }),
                );
            let (a, task_a) = start_upstream(first.router()).await;
            let (b, task_b) = start_upstream(app_unsupported).await;
            let proxy = idle_drain_proxy(&[a, b], "drain");

            // Seed cache locality on replica 1 so we verify unsupported /sleep
            // does NOT discard its cache model.
            let body = long_chat(8);
            let fingerprints = proxy.inner.router.fingerprints(body.as_bytes());
            proxy.inner.router.observe(1, &fingerprints);

            advance_and_converge(&proxy, 61_000).await;
            advance_and_converge(&proxy, 63_000).await;

            assert_eq!(
                park_states(&proxy)[1],
                ParkState::Awake,
                "{unsupported_status} on /sleep must not trap replica in Unknown"
            );
            assert!(
                !proxy.inner.router.drained(1),
                "{unsupported_status} on /sleep must unfence replica 1"
            );
            assert!(
                proxy.inner.router.route(body.as_bytes()).overlap_blocks > 0,
                "{unsupported_status} on /sleep must not invalidate replica 1's cache"
            );

            // Subsequent idle ticks must never re-fence replica 1 either.
            advance_and_converge(&proxy, 300_000).await;
            assert!(!proxy.inner.router.drained(1));
            assert_eq!(park_states(&proxy)[1], ParkState::Awake);

            // Also verify Reconcile hitting 404/405/501 on /is_sleeping clears
            // a previously Unknown replica back to Awake and unfenced.
            {
                let state = proxy.inner.idle_drain.as_ref().unwrap();
                state.sleep_unsupported.lock()[1] = false;
                state.park.lock()[1] = ParkState::Unknown;
            }
            advance_and_converge(&proxy, 400_000).await;
            assert_eq!(park_states(&proxy)[1], ParkState::Awake);
            assert!(!proxy.inner.router.drained(1));

            task_a.abort();
            task_b.abort();
        }
    }

    #[tokio::test]
    async fn activity_arriving_mid_sleep_triggers_immediate_follow_up_wake() {
        let sleep_entered = Arc::new(tokio::sync::Notify::new());
        let sleep_release = Arc::new(tokio::sync::Notify::new());
        let wake_calls = Arc::new(AtomicU64::new(0));
        let sleeping = Arc::new(AtomicBool::new(false));

        let se = Arc::clone(&sleep_entered);
        let sr = Arc::clone(&sleep_release);
        let s_flag = Arc::clone(&sleeping);
        let wc = Arc::clone(&wake_calls);
        let w_flag = Arc::clone(&sleeping);
        let q_flag = Arc::clone(&sleeping);
        let slow_sleep_app = AxumRouter::new()
            .route(
                "/sleep",
                axum::routing::post(move || {
                    let se = Arc::clone(&se);
                    let sr = Arc::clone(&sr);
                    let s_flag = Arc::clone(&s_flag);
                    async move {
                        se.notify_one();
                        sr.notified().await;
                        s_flag.store(true, Ordering::Release);
                        StatusCode::OK
                    }
                }),
            )
            .route(
                "/wake_up",
                axum::routing::post(move || {
                    let wc = Arc::clone(&wc);
                    let w_flag = Arc::clone(&w_flag);
                    async move {
                        wc.fetch_add(1, Ordering::AcqRel);
                        w_flag.store(false, Ordering::Release);
                        StatusCode::OK
                    }
                }),
            )
            .route(
                "/is_sleeping",
                axum::routing::get(move || {
                    let q_flag = Arc::clone(&q_flag);
                    async move {
                        axum::Json(serde_json::json!({
                            "is_sleeping": q_flag.load(Ordering::Acquire),
                        }))
                    }
                }),
            );

        let first = SleepyEngine::default();
        let (a, task_a) = start_upstream(first.router()).await;
        let (b, task_b) = start_upstream(slow_sleep_app).await;
        let proxy = idle_drain_proxy(&[a, b], "drain");

        // Drain replica 1, then start sleeping it while activity arrives mid-flight.
        advance_and_converge(&proxy, 61_000).await;
        let proxy_bg = proxy.clone();
        let converge_task = tokio::spawn(async move {
            advance_and_converge(&proxy_bg, 63_000).await;
        });

        sleep_entered.notified().await;
        // Traffic arrives while POST /sleep is awaiting on replica 1.
        observe_idle_drain_activity_at(&proxy, 63_100);
        sleep_release.notify_one();
        converge_task.await.unwrap();

        assert_eq!(
            wake_calls.load(Ordering::Acquire),
            1,
            "activity arriving during sleep must trigger an immediate follow-up wake"
        );
        assert_eq!(park_states(&proxy)[1], ParkState::Awake);
        assert!(
            !proxy.inner.router.drained(1),
            "replica 1 must be unfenced after follow-up wake completes"
        );
        task_a.abort();
        task_b.abort();
    }

    #[tokio::test]
    async fn lifetime_max_parked_prevents_parking_second_replica_after_first_woke() {
        let e0 = SleepyEngine::default();
        let e1 = SleepyEngine::default();
        let e2 = SleepyEngine::default();
        let (u0, t0) = start_upstream(e0.router()).await;
        let (u1, t1) = start_upstream(e1.router()).await;
        let (u2, t2) = start_upstream(e2.router()).await;
        let joined = format!("{u0},{u1},{u2}");
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(joined.clone()),
            "RJ_IDLE_DRAIN_MODE" => Some("drain".to_owned()),
            "RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS" | "RJ_IDLE_DRAIN_COOLDOWN_SECONDS" => {
                Some("60".to_owned())
            }
            "RJ_IDLE_DRAIN_GRACE_SECONDS" | "RJ_ENGINE_PARK_MAX_PARKED" => Some("1".to_owned()),
            _ => None,
        })
        .unwrap();
        let proxy = proxy_for_config(config, Arc::from([]));

        // Replica 2 sleeps first (consuming the sole lifetime host-RAM slot).
        advance_and_converge(&proxy, 61_000).await;
        advance_and_converge(&proxy, 63_000).await;
        assert_eq!(e2.sleep_calls.load(Ordering::Acquire), 1);
        assert_eq!(park_states(&proxy)[2], ParkState::Parked);

        // Activity wakes replica 2 back to Awake.
        observe_idle_drain_activity_at(&proxy, 64_000);
        advance_and_converge(&proxy, 64_100).await;
        assert_eq!(park_states(&proxy)[2], ParkState::Awake);
        assert_eq!(e2.wake_calls.load(Ordering::Acquire), 1);

        // Now mark replica 2 unhealthy so the policy selects replica 1 to drain
        // during the next idle window. Because replica 2 already allocated the
        // sole lifetime host-RAM slot, replica 1 must NOT be slept.
        proxy.publish_upstream_health(2, false);
        advance_and_converge(&proxy, 200_000).await;
        advance_and_converge(&proxy, 202_000).await;
        assert_eq!(
            e1.sleep_calls.load(Ordering::Acquire),
            0,
            "brand-new replica must not allocate a second lifetime host-RAM park slot"
        );
        assert_eq!(park_states(&proxy)[1], ParkState::Awake);
        t0.abort();
        t1.abort();
        t2.abort();
    }
}
