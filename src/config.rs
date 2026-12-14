use std::{
    collections::{BTreeMap, HashSet},
    env, fmt,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::{Component, Path, PathBuf},
    time::Duration,
};

use thiserror::Error;
use url::Url;

use crate::{
    affinity_horizon::{AffinityHorizonConfig, AffinityHorizonMode, AffinityHorizonSource},
    engine_park::{EngineParkConfig, ParkActuator, SleepLevel},
    idle_drain::{IdleDrainConfig, IdleDrainMode, IdleDrainRelease},
    latency_model::{AdaptiveCostMode, LatencyModelConfig},
    long_session::LongSessionConfig,
    topology::{self, Topology},
};

const MAX_SNAPSHOT_ROUTE_SOCKET_PATH_BYTES: usize = 64;
const MAX_SNAPSHOT_ROUTE_PATH_BYTES: usize = 4_096;
const MAX_SNAPSHOT_ROUTE_ATTEMPT_TIMEOUT_MS: usize = 15 * 60 * 1_000;
const MAX_SNAPSHOT_ROUTE_RECONNECT_MS: usize = 60_000;
const MAX_SHADOW_SOAK_SOURCES: usize = 256;
const MAX_SHADOW_SOAK_COMPARISONS: usize = 1_000_000;
const MAX_SHADOW_SOAK_ATTEMPTS: usize = 2_000_000;
const MAX_SHADOW_SOAK_TOKEN_BYTES: usize = 256 << 20;
const MAX_SHADOW_SOAK_TIMEOUT_MS: usize = 15 * 60 * 1_000;
const MAX_UPSTREAM_ADMISSION_TIMEOUT_MS: usize = 30_000;
const MAX_UPSTREAM_POOL_IDLE_TIMEOUT_MS: usize = 300_000;
const MAX_UPSTREAM_CONNECT_TIMEOUT_MS: usize = 300_000;
const MAX_ROUTE_ATTEMPTS: usize = 64;
const MAX_DSPARK_GUARD_INTERVAL_MS: usize = 60_000;
/// A day of quiet is far beyond any useful setting and keeps the internal
/// millisecond arithmetic well clear of overflow.
const MAX_IDLE_DRAIN_SECONDS: usize = 24 * 60 * 60;
const MIN_IDLE_DRAIN_IDLE_AFTER_SECONDS: usize = 60;
const MAX_IDLE_DRAIN_INTERVAL_SECONDS: usize = 300;
const MIN_DSPARK_GUARD_INTERVAL_MS: usize = 1_000;
const MAX_DSPARK_GUARD_CONSECUTIVE_WINDOWS: usize = 12;
const MAX_DSPARK_GUARD_MIN_PROPOSED_TOKENS: usize = 10_000_000;
const MIN_DSPARK_QUARANTINE_CONSECUTIVE_WINDOWS: usize = 3;
const MIN_DSPARK_QUARANTINE_PROPOSED_TOKENS: usize = 256;
const MAX_DSPARK_GUARD_EXPECTED_POSITIONS: usize = 16;
const MAX_PREFIX_SINGLE_FLIGHT_CAPACITY: usize = 100_000;
const MAX_DECISION_STATE_AFFINITY_CAPACITY: usize = 1_000_000;
/// A week is far beyond any measured eviction horizon; the bound keeps the
/// millisecond age arithmetic clear of overflow.
const MAX_AFFINITY_HORIZON_SECONDS: u64 = 7 * 24 * 60 * 60;
const MAX_UPSTREAM_WARMUP_STABLE_SECONDS: usize = 15 * 60;
const MAX_UPSTREAM_WARMUP_CONSECUTIVE_SUCCESSES: usize = 60;
const MAX_UPSTREAM_WARMUP_RAMP_SECONDS: usize = 3_600;
const MAX_UPSTREAM_WARMUP_RAMP_LOAD_UNITS: usize = 64;
const MAX_SATURATION_TTFT_PENALTY_MS: u64 = 600_000;
const MAX_SHADOW_EVAL_INFLIGHT: usize = 64;
const MAX_UPSTREAM_MODEL_BYTES: usize = 256;
const DEFAULT_API_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8000);
const DEFAULT_METRICS_ADDR: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 9090);

/// Which upstreams `RJ_UPSTREAM_RANK_PROBE` sends a one-token generation to.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RankProbeScope {
    /// `on`: data-parallel rank upstreams only.
    #[default]
    DpRanks,
    /// `all`: every OpenAI-profile upstream that is not parked; DP ranks are
    /// still pinned with `routed_dp_rank`.
    All,
}

/// Whether prompts below the long-prompt threshold may use lane members
/// (`RJ_ROUTE_LONG_PROMPT_SHORT`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LongPromptLaneSharing {
    /// `shared`: short prompts may use any replica of their model, lane
    /// members included.
    #[default]
    Shared,
    /// `exclusive`: short prompts stay off lane members while another replica
    /// of their model is serving, and fail over to them only once those
    /// replicas fail.
    Exclusive,
}

#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct Config {
    pub upstreams: Vec<Url>,
    /// Exact model ID owned by each upstream. Empty preserves the legacy
    /// homogeneous-fleet contract in which every upstream may serve every
    /// request and `/v1/models` is proxied from one selected replica.
    pub upstream_models: Vec<String>,
    /// Explicit one-hop aliases to configured canonical model IDs.
    pub model_aliases: BTreeMap<String, String>,
    /// API family served by each upstream. This map is always dense so a
    /// request can never fail open from one protocol into another. An unset
    /// `RJ_UPSTREAM_APIS` preserves the historical all-OpenAI deployment.
    pub upstream_api_profiles: Vec<UpstreamApiProfile>,
    pub upstream_token: Option<String>,
    /// `SGLang` data-parallel attention rank each upstream pins its requests
    /// to with `routed_dp_rank`, or `None` for a whole engine. Empty when
    /// `RJ_UPSTREAM_DP_RANKS` is unset.
    pub upstream_dp_ranks: Vec<Option<u32>>,
    /// When set, upstreams in `upstream_rank_probe_scope` are also probed with
    /// a one-token generation within this budget, pinned to the rank for a DP
    /// rank. The `/v1/models` probe cannot see a wedged rank or scheduler.
    pub upstream_rank_probe_timeout_ms: Option<usize>,
    /// Which upstreams that generation probe covers.
    pub upstream_rank_probe_scope: RankProbeScope,
    /// Node name of each upstream, in upstream order, when `RJ_TOPOLOGY_FILE`
    /// declares them. Operator-chosen names, unlike hosts, are safe to publish
    /// on `/health`.
    pub upstream_nodes: Option<Vec<String>>,
    pub api_profile: ApiProfile,
    pub decision_state_affinity_capacity: usize,
    pub upstream_admission_mode: UpstreamAdmissionMode,
    pub upstream_admission_timeout_ms: usize,
    /// How long an idle pooled upstream connection may be reused. It must stay
    /// below the engines' HTTP keep-alive (5s in both `vLLM` and `SGLang`), or a
    /// request can be written onto a socket the server is closing.
    pub upstream_pool_idle_timeout_ms: usize,
    /// TCP connect budget per upstream attempt. A replica on another node that
    /// has lost its network should fail over in well under the default.
    pub upstream_connect_timeout_ms: usize,
    /// Most candidates one request may try before returning the last failure;
    /// `None` tries every serving replica, which is unbounded in fleet size.
    pub route_max_attempts: Option<usize>,
    pub upstream_warmup_mode: WarmupAdmissionMode,
    pub upstream_warmup_consecutive_successes: usize,
    pub upstream_warmup_stable_seconds: usize,
    pub upstream_warmup_ramp_seconds: usize,
    pub upstream_warmup_ramp_load_units: usize,
    pub cache_isolation_mode: CacheIsolationMode,
    pub cache_isolation_inject_salt: bool,
    pub route_policy: RoutePolicy,
    pub route_saturation: SaturationConfig,
    pub route_cold_picker: ColdPicker,
    pub route_latency_model: LatencyModelConfig,
    pub shadow_eval: ShadowEvalConfig,
    pub model_compaction_routes: BTreeMap<String, String>,
    pub dspark_guard_mode: DsparkGuardMode,
    pub dspark_guard_interval_ms: usize,
    pub dspark_guard_consecutive_windows: usize,
    pub dspark_guard_min_proposed_tokens: usize,
    pub dspark_guard_expected_positions: usize,
    pub dspark_guard_state_path: Option<PathBuf>,
    pub dspark_guard_state_owner_uid: u32,
    pub dspark_guard_state_group_gid: u32,
    pub idle_drain: IdleDrainConfig,
    pub idle_drain_interval_seconds: usize,
    pub engine_park: EngineParkConfig,
    pub max_tokens_strip: i64,
    pub advertise_ctx_margin: i64,
    pub route_alpha: f64,
    pub route_chunk_bytes: usize,
    pub route_max_prefix_bytes: usize,
    pub route_max_overlap_blocks: usize,
    pub route_index_capacity: usize,
    pub route_load_unit_bytes: usize,
    pub route_max_load_units: usize,
    pub route_phase_aware_load: bool,
    pub route_decode_load_unit_tokens: usize,
    pub route_decode_max_load_units: usize,
    pub route_projected_load: bool,
    pub route_speculation_mode: SpeculationRouteMode,
    pub route_speculation_profiles: Vec<SpeculationProfile>,
    pub route_prefix_single_flight_mode: PrefixSingleFlightMode,
    pub route_prefix_single_flight_min_blocks: usize,
    pub route_prefix_single_flight_capacity: usize,
    pub route_prefix_single_flight_max_load_delta: usize,
    /// Request-body byte threshold at or above which a prompt is confined to
    /// its model's long-prompt lane. Zero disables the lane.
    pub route_long_prompt_bytes: usize,
    /// Lane membership per upstream, aligned with `upstreams`. Empty when the
    /// lane is not configured.
    pub route_long_prompt_upstreams: Vec<bool>,
    /// Whether prompts below the threshold may use lane members. Always
    /// `Shared` while the lane is off.
    pub route_long_prompt_sharing: LongPromptLaneSharing,
    /// Long-conversation placement by modelled KV residency; off by default.
    pub route_long_session: LongSessionConfig,
    pub affinity: Affinity,
    pub route_affinity_basis: AffinityBasis,
    pub route_affinity_horizon: AffinityHorizonConfig,
    pub session_affinity_mode: SessionAffinityMode,
    pub session_affinity_key: Option<SecretString>,
    pub session_affinity_bonus_blocks: usize,
    pub session_affinity_max_load_delta: usize,
    pub route_journal: bool,
    pub tokenizer_mode: TokenizerMode,
    pub tokenizer_path: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub tokenizer_profile: &'static str,
    pub chat_template_path: Option<String>,
    pub chat_template_sha256: Option<String>,
    pub tokenizer_min_bytes: usize,
    pub tokenizer_max_bytes: usize,
    pub tokenizer_workers: usize,
    pub tokenizer_queue_capacity: usize,
    pub tokenizer_timeout_ms: usize,
    pub exact_route_mode: ExactRouteMode,
    pub exact_route_manifest_path: Option<String>,
    pub exact_route_manifest_sha256: Option<String>,
    pub serving_runtime_manifest_path: Option<String>,
    pub serving_runtime_manifest_sha256: Option<String>,
    pub exact_route_workers: usize,
    pub exact_route_timeout_ms: usize,
    pub exact_route_min_gain_tokens: usize,
    pub exact_route_max_load_delta: usize,
    pub exact_route_canary_bps: usize,
    pub exact_route_canary_key: Option<SecretString>,
    pub shadow_soak_mode: ShadowSoakMode,
    pub shadow_soak_source_target: usize,
    pub shadow_soak_comparison_target: usize,
    pub shadow_soak_attempt_limit: usize,
    pub shadow_soak_max_token_bytes: usize,
    pub shadow_soak_timeout_ms: usize,
    pub kv_event_mode: KvEventMode,
    pub kv_event_sources: Vec<KvEventSourceConfig>,
    pub kv_event_replay_limit: usize,
    pub kv_event_replay_tail_limit: usize,
    pub kv_event_timeout_ms: usize,
    pub kv_event_reconnect_min_ms: usize,
    pub kv_event_reconnect_max_ms: usize,
    /// The engine publisher's replay ring capacity (vLLM `buffer_steps`).
    /// Only with it can a replay whose first retained batch is newer than the
    /// requested start prove that nothing was evicted; see
    /// `kv_fence::ReplayCoverage`.
    pub kv_event_publisher_buffer_steps: Option<usize>,
    pub snapshot_route_mode: SnapshotRouteMode,
    pub snapshot_route_sources: Vec<SnapshotRouteSourceConfig>,
    pub snapshot_route_secret_owner_uid: u32,
    pub snapshot_route_attestation_refresh_ms: usize,
    pub snapshot_route_attempt_timeout_ms: usize,
    pub snapshot_route_reconnect_min_ms: usize,
    pub snapshot_route_reconnect_max_ms: usize,
    /// Address the API listener binds. Defaults to `0.0.0.0:8000` and is
    /// overridden by `RJ_API_ADDR` for hosts where those ports are taken, for
    /// example deployments whose containers share the host network.
    pub api_addr: SocketAddr,
    /// Address the metrics listener binds. Defaults to `0.0.0.0:9090` and is
    /// overridden by `RJ_METRICS_ADDR` for hosts where those ports are taken.
    pub metrics_addr: SocketAddr,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApiProfile {
    OpenAi,
    Solomon,
}

impl ApiProfile {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Solomon => "solomon",
        }
    }

    #[must_use]
    pub const fn health_path(self) -> &'static str {
        match self {
            Self::OpenAi => "/v1/models",
            Self::Solomon => "/health",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Affinity {
    Prefix,
    Load,
}

/// What a candidate's cached prefix is measured against before the
/// `RJ_ROUTE_MAX_OVERLAP_BLOCKS` cap applies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AffinityBasis {
    /// Leading blocks the candidate has served, capped. A prefix every peer
    /// already holds can fill the cap on all of them.
    Absolute,
    /// Leading blocks beyond the least-warm serving peer that could take the
    /// same request, capped: only the prefix peers would have to recompute.
    /// Exact for two replicas; with more, one cold peer drops the floor to
    /// zero and it scores like `Absolute`.
    Marginal,
    /// Scored against the warmest serving peer: equal to `Absolute` until that
    /// peer's overlap passes the cap, after which a candidate loses one block
    /// of affinity per block it trails the leader. Makes the same decisions as
    /// `Marginal` for two replicas and keeps session history visible past a
    /// shared prompt at any fleet size.
    Relative,
}

impl AffinityBasis {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Absolute => "absolute",
            Self::Marginal => "marginal",
            Self::Relative => "relative",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpeculationRouteMode {
    Off,
    Shadow,
    Prefer,
}

impl SpeculationRouteMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::Prefer => "prefer",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpeculationProfile {
    Standard,
    Mtp,
}

impl SpeculationProfile {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Mtp => "mtp",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefixSingleFlightMode {
    Off,
    Shadow,
    Prefer,
}

impl PrefixSingleFlightMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::Prefer => "prefer",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpstreamAdmissionMode {
    Http,
    Compatibility,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UpstreamApiProfile {
    OpenAi,
    SystemOne,
}

impl UpstreamApiProfile {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::SystemOne => "systemone",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CacheIsolationMode {
    #[default]
    Off,
    Principal,
}

impl CacheIsolationMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Principal => "principal",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RoutePolicy {
    #[default]
    Linear,
    StickyUntilSaturated,
}

impl RoutePolicy {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::StickyUntilSaturated => "sticky_until_saturated",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SaturationBottleneck {
    #[default]
    Prefill,
    Decode,
}

impl SaturationBottleneck {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaturationConfig {
    /// Calibrated peak uncached prefill throughput per upstream (tokens/s).
    pub peak_prefill_tps: Vec<f64>,
    /// Maximum acceptable TTFT queueing penalty before spilling off a warm replica.
    pub max_ttft_penalty_ms: u64,
    /// Minimum estimated prefix hit fraction (`0.0..=1.0`) to qualify as sticky.
    pub affinity_threshold: f64,
    /// Bottleneck load signal (`prefill` uncached tokens vs `decode` active streams).
    pub bottleneck: SaturationBottleneck,
}

impl Default for SaturationConfig {
    fn default() -> Self {
        Self {
            peak_prefill_tps: Vec::new(),
            max_ttft_penalty_ms: 14_000,
            affinity_threshold: 0.5,
            bottleneck: SaturationBottleneck::Prefill,
        }
    }
}

impl SaturationConfig {
    /// Hardware-calibrated saturation threshold `τ = peak_prefill_tps * max_ttft_penalty_ms / 1000`
    /// in uncached prefill tokens for `upstream`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn tau_tokens(&self, upstream: usize) -> f64 {
        let tps = self
            .peak_prefill_tps
            .get(upstream)
            .copied()
            .unwrap_or(16_384.0);
        tps * (self.max_ttft_penalty_ms as f64 / 1_000.0)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ColdPicker {
    #[default]
    LeastLoad,
    P2c,
}

impl ColdPicker {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LeastLoad => "least_load",
            Self::P2c => "p2c",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ShadowEvalConfig {
    pub target_model: Option<String>,
    pub sample_rate: f64,
    pub max_inflight: usize,
}

impl Default for ShadowEvalConfig {
    fn default() -> Self {
        Self {
            target_model: None,
            sample_rate: 0.0,
            max_inflight: 4,
        }
    }
}

impl ShadowEvalConfig {
    #[must_use]
    pub fn enabled(&self) -> bool {
        self.target_model.is_some() && self.sample_rate > 0.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarmupAdmissionMode {
    Off,
    Shadow,
    Enforce,
}

impl WarmupAdmissionMode {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Shadow => "shadow",
            Self::Enforce => "enforce",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DsparkGuardMode {
    Off,
    Observe,
    Quarantine,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionAffinityMode {
    Off,
    Shadow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenizerMode {
    Off,
    RemoteShadow,
    LocalShadow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactRouteMode {
    Off,
    Shadow,
    Placement,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShadowSoakMode {
    Off,
    Capture,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvEventMode {
    Off,
    Shadow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SnapshotRouteMode {
    Off,
    Shadow,
}

#[derive(Clone, Eq, PartialEq)]
pub struct SnapshotRouteSourceConfig {
    pub socket_path: PathBuf,
    pub companion_uid: u32,
    pub session_secret_path: PathBuf,
    pub digest_secret_path: PathBuf,
    pub attestation_path: PathBuf,
    pub data_parallel_rank: u32,
    pub group_idx: u32,
}

impl fmt::Debug for SnapshotRouteSourceConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SnapshotRouteSourceConfig")
            .field("socket_path", &"<redacted>")
            .field("companion_uid", &"<redacted>")
            .field("session_secret_path", &"<redacted>")
            .field("digest_secret_path", &"<redacted>")
            .field("attestation_path", &"<redacted>")
            .field("data_parallel_rank", &self.data_parallel_rank)
            .field("group_idx", &self.group_idx)
            .finish()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KvEventSourceConfig {
    pub live_endpoint: String,
    pub replay_endpoint: String,
    pub topic: String,
}

struct TokenizerSettings {
    mode: TokenizerMode,
    path: Option<String>,
    sha256: Option<String>,
    profile: &'static str,
    chat_template_path: Option<String>,
    chat_template_sha256: Option<String>,
    min_bytes: usize,
    max_bytes: usize,
}

struct KvEventSettings {
    mode: KvEventMode,
    sources: Vec<KvEventSourceConfig>,
    replay_limit: usize,
    replay_tail_limit: usize,
    timeout_ms: usize,
    reconnect_min_ms: usize,
    reconnect_max_ms: usize,
    publisher_buffer_steps: Option<usize>,
}

struct ExactRouteSettings {
    mode: ExactRouteMode,
    manifest_path: Option<String>,
    manifest_sha256: Option<String>,
    workers: usize,
    timeout_ms: usize,
    min_gain_tokens: usize,
    max_load_delta: usize,
    canary_bps: usize,
    canary_key: Option<SecretString>,
}

struct ServingRuntimeSettings {
    manifest_path: Option<String>,
    manifest_sha256: Option<String>,
}

struct SessionAffinitySettings {
    mode: SessionAffinityMode,
    key: Option<SecretString>,
    bonus_blocks: usize,
    max_load_delta: usize,
}

struct SnapshotRouteSettings {
    mode: SnapshotRouteMode,
    sources: Vec<SnapshotRouteSourceConfig>,
    secret_owner_uid: u32,
    attestation_refresh_ms: usize,
    attempt_timeout_ms: usize,
    reconnect_min_ms: usize,
    reconnect_max_ms: usize,
}

struct ShadowSoakSettings {
    mode: ShadowSoakMode,
    source_target: usize,
    comparison_target: usize,
    attempt_limit: usize,
    max_token_bytes: usize,
    timeout_ms: usize,
}

#[derive(Clone, Eq, PartialEq)]
pub struct SecretString(String);

impl SecretString {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    #[cfg(test)]
    fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("<redacted>")
    }
}

#[derive(Debug, Error, PartialEq)]
pub enum ConfigError {
    #[error("RJ_UPSTREAM contains no upstreams")]
    NoUpstreams,
    #[error("invalid RJ_UPSTREAM entry {0:?}")]
    InvalidUpstream(String),
    #[error("invalid {key}={value:?}: {reason}")]
    InvalidValue {
        key: &'static str,
        value: String,
        reason: &'static str,
    },
    #[error(transparent)]
    Topology(#[from] crate::topology::TopologyError),
    #[error(
        "legacy {}-prefixed settings are no longer read; rename them to RJ_: {}",
        legacy_prefix_list(),
        .0.join(", ")
    )]
    LegacyEnv(Vec<String>),
}

/// Prefixes this binary once read and has since retired.
const LEGACY_ENV_PREFIXES: [&str; 2] = ["DS4_", "MD_"];

fn legacy_prefix_list() -> String {
    LEGACY_ENV_PREFIXES.join("/")
}

/// Fails startup when a retired `DS4_`- or `MD_`-prefixed setting is still in
/// the environment.
///
/// Each prefix change is a hard cut, so a stale variable in a compose overlay
/// would otherwise be inert and the setting would silently revert to its
/// default. Refusing to start converts that into an obvious failure.
///
/// # Errors
///
/// Returns [`ConfigError::LegacyEnv`] listing every retired name found.
pub fn reject_legacy_env(keys: impl Iterator<Item = String>) -> Result<(), ConfigError> {
    let mut legacy = keys
        .filter(|key| {
            LEGACY_ENV_PREFIXES
                .iter()
                .any(|prefix| key.starts_with(prefix))
        })
        .collect::<Vec<_>>();
    if legacy.is_empty() {
        return Ok(());
    }
    legacy.sort_unstable();
    Err(ConfigError::LegacyEnv(legacy))
}

impl Config {
    /// DP rank this upstream pins requests to, if any.
    #[must_use]
    pub fn upstream_dp_rank(&self, index: usize) -> Option<u32> {
        self.upstream_dp_ranks.get(index).copied().flatten()
    }

    /// The `upstream` metric label: the URL without a trailing slash, plus
    /// `#dp<rank>` for a data-parallel rank, so ranks of one engine stay
    /// distinct series.
    #[must_use]
    pub fn upstream_label(&self, index: usize) -> String {
        let url = self.upstreams[index].as_str().trim_end_matches('/');
        self.upstream_dp_rank(index)
            .map_or_else(|| url.to_owned(), |rank| format!("{url}#dp{rank}"))
    }

    /// Node each upstream runs on: the topology file's name, else the URL host.
    #[must_use]
    pub fn upstream_node(&self, index: usize) -> &str {
        self.upstream_nodes
            .as_ref()
            .and_then(|nodes| nodes.get(index))
            .map_or_else(
                || self.upstreams[index].host_str().unwrap_or_default(),
                String::as_str,
            )
    }

    /// Peer group per upstream for marginal affinity: replicas share a group
    /// exactly when they serve the same API profile and model, which is the
    /// set model/API ownership narrows a request to after scoring.
    #[must_use]
    pub fn route_affinity_groups(&self) -> Vec<usize> {
        let mut keys: Vec<(UpstreamApiProfile, Option<&str>)> = Vec::new();
        (0..self.upstreams.len())
            .map(|index| {
                let key = (
                    self.upstream_api_profiles
                        .get(index)
                        .copied()
                        .unwrap_or(UpstreamApiProfile::OpenAi),
                    self.upstream_models.get(index).map(String::as_str),
                );
                keys.iter()
                    .position(|known| *known == key)
                    .unwrap_or_else(|| {
                        keys.push(key);
                        keys.len() - 1
                    })
            })
            .collect()
    }

    /// Loads and validates the public environment-variable contract.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when an upstream URL or typed setting is invalid.
    pub fn from_env() -> Result<Self, ConfigError> {
        reject_legacy_env(env::vars().map(|(key, _)| key))?;
        Self::from_lookup(|key| env::var(key).ok())
    }

    /// Builds configuration from a lookup function, primarily for deterministic tests.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] when an upstream URL or typed setting is invalid.
    #[allow(clippy::too_many_lines)]
    pub fn from_lookup(mut env: impl FnMut(&str) -> Option<String>) -> Result<Self, ConfigError> {
        let topology = match env("RJ_TOPOLOGY_FILE") {
            None => None,
            Some(path) => {
                let topology = Topology::load(&path)?;
                for key in topology::OWNED_KEYS {
                    if let Some(value) = env(key) {
                        return Err(invalid(
                            key,
                            value,
                            "unset when RJ_TOPOLOGY_FILE describes the fleet",
                        ));
                    }
                }
                Some(topology)
            }
        };
        let mut get = |key: &str| match &topology {
            Some(topology) if topology::OWNED_KEYS.contains(&key) => topology.lookup(key),
            _ => env(key),
        };
        let raw_upstreams =
            get("RJ_UPSTREAM").unwrap_or_else(|| "http://ds4-flash:8000".to_owned());
        let upstreams = raw_upstreams
            .split(',')
            .filter_map(|raw| {
                let trimmed = raw.trim().trim_end_matches('/');
                (!trimmed.is_empty()).then_some(trimmed)
            })
            .map(|raw| {
                Url::parse(raw)
                    .ok()
                    .filter(Url::has_host)
                    .ok_or_else(|| ConfigError::InvalidUpstream(raw.to_owned()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if upstreams.is_empty() {
            return Err(ConfigError::NoUpstreams);
        }
        let upstream_nodes = topology.as_ref().map(Topology::upstream_nodes);
        let upstream_dp_ranks = upstream_dp_ranks(&mut get, &upstreams)?;
        let upstream_models = match get("RJ_UPSTREAM_MODELS") {
            None => Vec::new(),
            Some(raw) => {
                let models = raw.split(',').map(str::trim).collect::<Vec<_>>();
                if models.len() != upstreams.len() {
                    return Err(invalid(
                        "RJ_UPSTREAM_MODELS",
                        raw,
                        "exactly one model ID per RJ_UPSTREAM entry",
                    ));
                }
                if models.iter().any(|model| {
                    model.is_empty()
                        || model.len() > MAX_UPSTREAM_MODEL_BYTES
                        || model.chars().any(char::is_control)
                }) {
                    return Err(invalid(
                        "RJ_UPSTREAM_MODELS",
                        raw,
                        "non-empty model IDs of at most 256 bytes without control characters",
                    ));
                }
                models.into_iter().map(str::to_owned).collect()
            }
        };
        let model_aliases = match get("RJ_MODEL_ALIASES") {
            None => BTreeMap::new(),
            Some(raw) => {
                if raw.chars().any(char::is_control) {
                    return Err(invalid(
                        "RJ_MODEL_ALIASES",
                        raw,
                        "aliases without control characters",
                    ));
                }
                let mut aliases = BTreeMap::new();
                for entry in raw.split(',') {
                    let Some((alias, target)) = entry.split_once('=') else {
                        return Err(invalid(
                            "RJ_MODEL_ALIASES",
                            raw,
                            "comma-separated alias=canonical-model pairs",
                        ));
                    };
                    let (alias, target) = (alias.trim(), target.trim());
                    if aliases.len() >= 64
                        || alias.is_empty()
                        || alias.len() > MAX_UPSTREAM_MODEL_BYTES
                        || alias.chars().any(char::is_control)
                        || upstream_models.iter().any(|model| model == alias)
                        || !upstream_models.iter().any(|model| model == target)
                        || aliases
                            .insert(alias.to_owned(), target.to_owned())
                            .is_some()
                    {
                        return Err(invalid(
                            "RJ_MODEL_ALIASES",
                            raw,
                            "at most 64 unique non-canonical aliases of 1-256 bytes targeting configured models",
                        ));
                    }
                }
                aliases
            }
        };
        let upstream_api_profiles = match get("RJ_UPSTREAM_APIS") {
            None => vec![UpstreamApiProfile::OpenAi; upstreams.len()],
            Some(raw) => {
                let profiles = raw
                    .split(',')
                    .map(str::trim)
                    .map(|profile| match profile {
                        "openai" => Ok(UpstreamApiProfile::OpenAi),
                        "systemone" => Ok(UpstreamApiProfile::SystemOne),
                        _ => Err(invalid(
                            "RJ_UPSTREAM_APIS",
                            raw.clone(),
                            "exactly one openai or systemone profile per RJ_UPSTREAM entry",
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if profiles.len() != upstreams.len() {
                    return Err(invalid(
                        "RJ_UPSTREAM_APIS",
                        raw,
                        "exactly one openai or systemone profile per RJ_UPSTREAM entry",
                    ));
                }
                profiles
            }
        };
        let upstream_token = get("RJ_UPSTREAM_TOKEN").filter(|value| !value.is_empty());
        let api_profile = match get("RJ_API_PROFILE").as_deref().unwrap_or("openai") {
            "openai" => ApiProfile::OpenAi,
            "solomon" => ApiProfile::Solomon,
            value => {
                return Err(invalid(
                    "RJ_API_PROFILE",
                    value.to_owned(),
                    "openai or solomon",
                ));
            }
        };
        let decision_state_affinity_capacity = bounded_positive(
            &mut get,
            "RJ_DECISION_STATE_AFFINITY_CAPACITY",
            100_000,
            MAX_DECISION_STATE_AFFINITY_CAPACITY,
        )?;

        let route_alpha = parse(
            &mut get,
            "RJ_ROUTE_ALPHA",
            4.0_f64,
            "a finite non-negative float",
        )?;
        if !route_alpha.is_finite() || route_alpha < 0.0 {
            return Err(invalid(
                "RJ_ROUTE_ALPHA",
                route_alpha.to_string(),
                "a finite non-negative float",
            ));
        }
        let route_chunk_bytes = positive(&mut get, "RJ_ROUTE_CHUNK_BYTES", 2_048)?;
        let route_max_prefix_bytes = positive(&mut get, "RJ_ROUTE_MAX_PREFIX_BYTES", 2 << 20)?;
        let route_max_overlap_blocks = positive(&mut get, "RJ_ROUTE_MAX_OVERLAP_BLOCKS", 32)?;
        let route_index_capacity = positive(&mut get, "RJ_ROUTE_INDEX_CAPACITY", 100_000)?;
        let route_load_unit_bytes = positive(&mut get, "RJ_ROUTE_LOAD_UNIT_BYTES", 32 << 10)?;
        let route_max_load_units = positive(&mut get, "RJ_ROUTE_MAX_LOAD_UNITS", 8)?;
        let route_decode_load_unit_tokens = parse(
            &mut get,
            "RJ_ROUTE_DECODE_LOAD_UNIT_TOKENS",
            0_usize,
            "a non-negative integer",
        )?;
        let route_decode_max_load_units = positive(
            &mut get,
            "RJ_ROUTE_DECODE_MAX_LOAD_UNITS",
            route_max_load_units.min(4),
        )?;
        if route_decode_max_load_units > route_max_load_units {
            return Err(invalid(
                "RJ_ROUTE_DECODE_MAX_LOAD_UNITS",
                route_decode_max_load_units.to_string(),
                "no greater than RJ_ROUTE_MAX_LOAD_UNITS",
            ));
        }
        let (route_speculation_mode, route_speculation_profiles) =
            speculation_route_settings(&mut get, upstreams.len())?;
        let affinity = match get("RJ_AFFINITY").as_deref().unwrap_or("prefix") {
            "prefix" => Affinity::Prefix,
            "load" => Affinity::Load,
            value => return Err(invalid("RJ_AFFINITY", value.to_owned(), "prefix or load")),
        };
        let route_affinity_basis = match get("RJ_ROUTE_AFFINITY_BASIS")
            .as_deref()
            .unwrap_or("absolute")
        {
            "absolute" => AffinityBasis::Absolute,
            "marginal" => AffinityBasis::Marginal,
            "relative" => AffinityBasis::Relative,
            value => {
                return Err(invalid(
                    "RJ_ROUTE_AFFINITY_BASIS",
                    value.to_owned(),
                    "absolute, marginal, or relative",
                ));
            }
        };
        if route_affinity_basis != AffinityBasis::Absolute && affinity != Affinity::Prefix {
            return Err(invalid(
                "RJ_ROUTE_AFFINITY_BASIS",
                route_affinity_basis.label().to_owned(),
                "absolute unless RJ_AFFINITY=prefix",
            ));
        }
        let route_affinity_horizon =
            affinity_horizon_settings(&mut get, upstreams.len(), affinity)?;
        let route_prefix_single_flight_mode = match get("RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE")
            .as_deref()
            .unwrap_or("off")
        {
            "off" => PrefixSingleFlightMode::Off,
            "shadow" => PrefixSingleFlightMode::Shadow,
            "prefer" => PrefixSingleFlightMode::Prefer,
            value => {
                return Err(invalid(
                    "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE",
                    value.to_owned(),
                    "off, shadow, or prefer",
                ));
            }
        };
        if route_prefix_single_flight_mode != PrefixSingleFlightMode::Off
            && affinity != Affinity::Prefix
        {
            return Err(invalid(
                "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE",
                route_prefix_single_flight_mode.label().to_owned(),
                "off unless RJ_AFFINITY=prefix",
            ));
        }
        let route_prefix_single_flight_min_blocks =
            positive(&mut get, "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MIN_BLOCKS", 8)?;
        if route_prefix_single_flight_min_blocks
            > route_max_prefix_bytes.div_ceil(route_chunk_bytes)
        {
            return Err(invalid(
                "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MIN_BLOCKS",
                route_prefix_single_flight_min_blocks.to_string(),
                "no more blocks than RJ_ROUTE_MAX_PREFIX_BYTES can produce",
            ));
        }
        let route_prefix_single_flight_capacity = bounded_positive(
            &mut get,
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_CAPACITY",
            1_024,
            MAX_PREFIX_SINGLE_FLIGHT_CAPACITY,
        )?;
        let route_prefix_single_flight_max_load_delta = parse(
            &mut get,
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MAX_LOAD_DELTA",
            1_usize,
            "a non-negative integer",
        )?;
        if route_prefix_single_flight_max_load_delta > route_max_load_units {
            return Err(invalid(
                "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MAX_LOAD_DELTA",
                route_prefix_single_flight_max_load_delta.to_string(),
                "no greater than RJ_ROUTE_MAX_LOAD_UNITS",
            ));
        }
        let (route_long_prompt_bytes, route_long_prompt_upstreams, route_long_prompt_sharing) =
            long_prompt_lane_settings(&mut get, &upstream_api_profiles)?;
        let route_long_session = long_session_settings(&mut get, upstreams.len())?;
        let session_affinity = session_affinity_settings(
            &mut get,
            upstreams.len(),
            route_max_overlap_blocks,
            route_max_load_units,
        )?;
        let tokenizer = tokenizer_settings(&mut get)?;
        let kv_events = kv_event_settings(&mut get, upstreams.len())?;
        let snapshot_route = snapshot_route_settings(&mut get, upstreams.len())?;
        let exact_route =
            exact_route_settings(&mut get, &tokenizer, &kv_events, &snapshot_route, affinity)?;
        let serving_runtime = serving_runtime_settings(&mut get)?;
        let upstream_admission_mode = upstream_admission_mode(
            &mut get,
            upstreams.len(),
            &tokenizer,
            &exact_route,
            &serving_runtime,
        )?;
        if api_profile == ApiProfile::Solomon
            && upstream_admission_mode != UpstreamAdmissionMode::Http
        {
            return Err(invalid(
                "RJ_UPSTREAM_ADMISSION_MODE",
                "compatibility".to_owned(),
                "http when RJ_API_PROFILE=solomon",
            ));
        }
        let upstream_warmup_mode = match get("RJ_UPSTREAM_WARMUP_MODE").as_deref().unwrap_or("off")
        {
            "off" => WarmupAdmissionMode::Off,
            "shadow" => WarmupAdmissionMode::Shadow,
            "enforce" => WarmupAdmissionMode::Enforce,
            value => {
                return Err(invalid(
                    "RJ_UPSTREAM_WARMUP_MODE",
                    value.to_owned(),
                    "off, shadow, or enforce",
                ));
            }
        };
        if upstream_warmup_mode != WarmupAdmissionMode::Off
            && upstream_admission_mode != UpstreamAdmissionMode::Http
        {
            return Err(invalid(
                "RJ_UPSTREAM_WARMUP_MODE",
                upstream_warmup_mode.label().to_owned(),
                "off unless RJ_UPSTREAM_ADMISSION_MODE=http",
            ));
        }
        let upstream_warmup_consecutive_successes = bounded_positive(
            &mut get,
            "RJ_UPSTREAM_WARMUP_CONSECUTIVE_SUCCESSES",
            3,
            MAX_UPSTREAM_WARMUP_CONSECUTIVE_SUCCESSES,
        )?;
        let upstream_warmup_stable_seconds = bounded_positive(
            &mut get,
            "RJ_UPSTREAM_WARMUP_STABLE_SECONDS",
            30,
            MAX_UPSTREAM_WARMUP_STABLE_SECONDS,
        )?;
        let upstream_warmup_ramp_seconds = parse(
            &mut get,
            "RJ_UPSTREAM_WARMUP_RAMP_SECONDS",
            60_usize,
            "a non-negative integer",
        )?;
        if upstream_warmup_ramp_seconds > MAX_UPSTREAM_WARMUP_RAMP_SECONDS {
            return Err(invalid(
                "RJ_UPSTREAM_WARMUP_RAMP_SECONDS",
                upstream_warmup_ramp_seconds.to_string(),
                "at most 3600 seconds",
            ));
        }
        let upstream_warmup_ramp_load_units = bounded_positive(
            &mut get,
            "RJ_UPSTREAM_WARMUP_RAMP_LOAD_UNITS",
            8,
            MAX_UPSTREAM_WARMUP_RAMP_LOAD_UNITS,
        )?;
        let cache_isolation_mode = match get("RJ_CACHE_ISOLATION").as_deref().unwrap_or("principal")
        {
            "off" => CacheIsolationMode::Off,
            "principal" => CacheIsolationMode::Principal,
            value => {
                return Err(invalid(
                    "RJ_CACHE_ISOLATION",
                    value.to_owned(),
                    "off or principal",
                ));
            }
        };
        let cache_isolation_inject_salt = parse(
            &mut get,
            "RJ_CACHE_ISOLATION_INJECT_SALT",
            false,
            "a boolean",
        )?;
        if cache_isolation_inject_salt && cache_isolation_mode == CacheIsolationMode::Off {
            return Err(invalid(
                "RJ_CACHE_ISOLATION_INJECT_SALT",
                "true".to_owned(),
                "false unless RJ_CACHE_ISOLATION=principal",
            ));
        }
        let route_policy = match get("RJ_ROUTE_POLICY")
            .as_deref()
            .unwrap_or("sticky_until_saturated")
        {
            "linear" => RoutePolicy::Linear,
            "sticky_until_saturated" => RoutePolicy::StickyUntilSaturated,
            value => {
                return Err(invalid(
                    "RJ_ROUTE_POLICY",
                    value.to_owned(),
                    "linear or sticky_until_saturated",
                ));
            }
        };
        let route_saturation = saturation_settings(&mut get, route_policy, upstreams.len())?;
        let route_cold_picker = match get("RJ_ROUTE_COLD_PICKER").as_deref().unwrap_or("p2c") {
            "least_load" => ColdPicker::LeastLoad,
            "p2c" => ColdPicker::P2c,
            value => {
                return Err(invalid(
                    "RJ_ROUTE_COLD_PICKER",
                    value.to_owned(),
                    "least_load or p2c",
                ));
            }
        };
        let route_latency_model = latency_model_settings(&mut get)?;
        let shadow_eval = shadow_eval_settings(&mut get, &upstream_models)?;
        let model_compaction_routes = model_compaction_route_settings(&mut get, &upstream_models)?;
        let dspark_guard_mode = dspark_guard_mode(&mut get, upstream_admission_mode)?;
        let dspark_guard_interval_ms = bounded_positive(
            &mut get,
            "RJ_DSPARK_GUARD_INTERVAL_MS",
            5_000,
            MAX_DSPARK_GUARD_INTERVAL_MS,
        )?;
        if dspark_guard_interval_ms < MIN_DSPARK_GUARD_INTERVAL_MS {
            return Err(invalid(
                "RJ_DSPARK_GUARD_INTERVAL_MS",
                dspark_guard_interval_ms.to_string(),
                "an integer from 1000 through 60000",
            ));
        }
        let dspark_guard_consecutive_windows = bounded_positive(
            &mut get,
            "RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS",
            3,
            MAX_DSPARK_GUARD_CONSECUTIVE_WINDOWS,
        )?;
        if dspark_guard_consecutive_windows < 2 {
            return Err(invalid(
                "RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS",
                dspark_guard_consecutive_windows.to_string(),
                "an integer from 2 through 12",
            ));
        }
        let dspark_guard_min_proposed_tokens = bounded_positive(
            &mut get,
            "RJ_DSPARK_GUARD_MIN_PROPOSED_TOKENS",
            256,
            MAX_DSPARK_GUARD_MIN_PROPOSED_TOKENS,
        )?;
        if dspark_guard_mode == DsparkGuardMode::Quarantine
            && dspark_guard_consecutive_windows < MIN_DSPARK_QUARANTINE_CONSECUTIVE_WINDOWS
        {
            return Err(invalid(
                "RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS",
                dspark_guard_consecutive_windows.to_string(),
                "at least 3 when RJ_DSPARK_GUARD_MODE=quarantine",
            ));
        }
        if dspark_guard_mode == DsparkGuardMode::Quarantine
            && dspark_guard_min_proposed_tokens < MIN_DSPARK_QUARANTINE_PROPOSED_TOKENS
        {
            return Err(invalid(
                "RJ_DSPARK_GUARD_MIN_PROPOSED_TOKENS",
                dspark_guard_min_proposed_tokens.to_string(),
                "at least 256 when RJ_DSPARK_GUARD_MODE=quarantine",
            ));
        }
        let dspark_guard_expected_positions = bounded_positive(
            &mut get,
            "RJ_DSPARK_GUARD_EXPECTED_POSITIONS",
            5,
            MAX_DSPARK_GUARD_EXPECTED_POSITIONS,
        )?;
        let raw_dspark_guard_state_path =
            get("RJ_DSPARK_GUARD_STATE_PATH").filter(|value| !value.is_empty());
        let dspark_guard_state_path = raw_dspark_guard_state_path
            .as_deref()
            .and_then(|value| normalized_absolute_path(value, MAX_SNAPSHOT_ROUTE_PATH_BYTES));
        if raw_dspark_guard_state_path.is_some() && dspark_guard_state_path.is_none() {
            return Err(invalid(
                "RJ_DSPARK_GUARD_STATE_PATH",
                "<redacted>".to_owned(),
                "a normalized absolute path no longer than 4096 bytes",
            ));
        }
        if dspark_guard_mode == DsparkGuardMode::Quarantine && dspark_guard_state_path.is_none() {
            return Err(invalid(
                "RJ_DSPARK_GUARD_STATE_PATH",
                String::new(),
                "an absolute pre-created state file in quarantine mode",
            ));
        }
        if dspark_guard_mode != DsparkGuardMode::Quarantine && dspark_guard_state_path.is_some() {
            return Err(invalid(
                "RJ_DSPARK_GUARD_STATE_PATH",
                "configured".to_owned(),
                "unset unless RJ_DSPARK_GUARD_MODE=quarantine",
            ));
        }
        let dspark_guard_state_owner_uid =
            parse(&mut get, "RJ_DSPARK_GUARD_STATE_OWNER_UID", 0_u32, "a UID")?;
        let dspark_guard_state_group_gid =
            parse(&mut get, "RJ_DSPARK_GUARD_STATE_GROUP_GID", 0_u32, "a GID")?;
        if snapshot_route.mode == SnapshotRouteMode::Shadow
            && exact_route.mode != ExactRouteMode::Shadow
        {
            return Err(invalid(
                "RJ_SNAPSHOT_ROUTE_MODE",
                "shadow".to_owned(),
                "RJ_EXACT_ROUTE_MODE=shadow",
            ));
        }
        let shadow_soak = shadow_soak_settings(
            &mut get,
            &tokenizer,
            &exact_route,
            &snapshot_route,
            upstream_token.is_some(),
        )?;
        if shadow_soak.mode == ShadowSoakMode::Capture
            && route_prefix_single_flight_mode == PrefixSingleFlightMode::Prefer
        {
            return Err(invalid(
                "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE",
                "prefer".to_owned(),
                "off or shadow while RJ_SHADOW_SOAK_MODE=capture",
            ));
        }
        let idle_drain = idle_drain_settings(&mut get, upstreams.len())?;
        let engine_park = engine_park_settings(&mut get, idle_drain.mode, upstreams.len())?;
        let api_addr = listen_addr(&mut get, "RJ_API_ADDR", DEFAULT_API_ADDR)?;
        let metrics_addr = listen_addr(&mut get, "RJ_METRICS_ADDR", DEFAULT_METRICS_ADDR)?;

        let (upstream_rank_probe_timeout_ms, upstream_rank_probe_scope) = {
            let timeout = bounded_positive(
                &mut get,
                "RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS",
                20_000,
                MAX_UPSTREAM_CONNECT_TIMEOUT_MS,
            )?;
            match get("RJ_UPSTREAM_RANK_PROBE").as_deref().unwrap_or("off") {
                "off" => (None, RankProbeScope::DpRanks),
                "on" => (Some(timeout), RankProbeScope::DpRanks),
                "all" => (Some(timeout), RankProbeScope::All),
                value => {
                    return Err(invalid(
                        "RJ_UPSTREAM_RANK_PROBE",
                        value.to_owned(),
                        "off, on or all",
                    ));
                }
            }
        };
        Ok(Self {
            upstreams,
            upstream_models,
            model_aliases,
            upstream_api_profiles,
            upstream_token,
            upstream_nodes,
            upstream_dp_ranks,
            upstream_rank_probe_timeout_ms,
            upstream_rank_probe_scope,
            api_profile,
            decision_state_affinity_capacity,
            upstream_admission_mode,
            upstream_warmup_mode,
            upstream_warmup_consecutive_successes,
            upstream_warmup_stable_seconds,
            upstream_warmup_ramp_seconds,
            upstream_warmup_ramp_load_units,
            cache_isolation_mode,
            cache_isolation_inject_salt,
            route_policy,
            route_saturation,
            route_cold_picker,
            route_latency_model,
            shadow_eval,
            model_compaction_routes,
            upstream_admission_timeout_ms: bounded_positive(
                &mut get,
                "RJ_UPSTREAM_ADMISSION_TIMEOUT_MS",
                5_000,
                MAX_UPSTREAM_ADMISSION_TIMEOUT_MS,
            )?,
            upstream_pool_idle_timeout_ms: bounded_positive(
                &mut get,
                "RJ_UPSTREAM_POOL_IDLE_TIMEOUT_MS",
                4_000,
                MAX_UPSTREAM_POOL_IDLE_TIMEOUT_MS,
            )?,
            upstream_connect_timeout_ms: bounded_positive(
                &mut get,
                "RJ_UPSTREAM_CONNECT_TIMEOUT_MS",
                30_000,
                MAX_UPSTREAM_CONNECT_TIMEOUT_MS,
            )?,
            route_max_attempts: match get("RJ_ROUTE_MAX_ATTEMPTS") {
                None => None,
                Some(_) => Some(bounded_positive(
                    &mut get,
                    "RJ_ROUTE_MAX_ATTEMPTS",
                    1,
                    MAX_ROUTE_ATTEMPTS,
                )?),
            },
            dspark_guard_mode,
            dspark_guard_interval_ms,
            dspark_guard_consecutive_windows,
            dspark_guard_min_proposed_tokens,
            dspark_guard_expected_positions,
            dspark_guard_state_path,
            dspark_guard_state_owner_uid,
            dspark_guard_state_group_gid,
            idle_drain,
            engine_park,
            idle_drain_interval_seconds: bounded_positive(
                &mut get,
                "RJ_IDLE_DRAIN_INTERVAL_SECONDS",
                15,
                MAX_IDLE_DRAIN_INTERVAL_SECONDS,
            )?,
            max_tokens_strip: parse(&mut get, "RJ_MAX_TOKENS_STRIP", 100_000, "an integer")?,
            advertise_ctx_margin: parse(&mut get, "RJ_ADVERTISE_CTX_MARGIN", 16_384, "an integer")?,
            route_alpha,
            route_chunk_bytes,
            route_max_prefix_bytes,
            route_max_overlap_blocks,
            route_index_capacity,
            route_load_unit_bytes,
            route_max_load_units,
            route_phase_aware_load: parse(
                &mut get,
                "RJ_ROUTE_PHASE_AWARE_LOAD",
                false,
                "a boolean",
            )?,
            route_decode_load_unit_tokens,
            route_decode_max_load_units,
            route_projected_load: parse(&mut get, "RJ_ROUTE_PROJECTED_LOAD", false, "a boolean")?,
            route_speculation_mode,
            route_speculation_profiles,
            route_prefix_single_flight_mode,
            route_prefix_single_flight_min_blocks,
            route_prefix_single_flight_capacity,
            route_prefix_single_flight_max_load_delta,
            route_long_prompt_bytes,
            route_long_prompt_upstreams,
            route_long_prompt_sharing,
            route_long_session,
            affinity,
            route_affinity_basis,
            route_affinity_horizon,
            session_affinity_mode: session_affinity.mode,
            session_affinity_key: session_affinity.key,
            session_affinity_bonus_blocks: session_affinity.bonus_blocks,
            session_affinity_max_load_delta: session_affinity.max_load_delta,
            route_journal: parse(&mut get, "RJ_ROUTE_JOURNAL", false, "a boolean")?,
            tokenizer_mode: tokenizer.mode,
            tokenizer_path: tokenizer.path,
            tokenizer_sha256: tokenizer.sha256,
            tokenizer_profile: tokenizer.profile,
            chat_template_path: tokenizer.chat_template_path,
            chat_template_sha256: tokenizer.chat_template_sha256,
            tokenizer_min_bytes: tokenizer.min_bytes,
            tokenizer_max_bytes: tokenizer.max_bytes,
            tokenizer_workers: positive(&mut get, "RJ_TOKENIZER_WORKERS", 1)?,
            tokenizer_queue_capacity: positive(&mut get, "RJ_TOKENIZER_QUEUE_CAPACITY", 8)?,
            tokenizer_timeout_ms: positive(&mut get, "RJ_TOKENIZER_TIMEOUT_MS", 2_000)?,
            exact_route_mode: exact_route.mode,
            exact_route_manifest_path: exact_route.manifest_path,
            exact_route_manifest_sha256: exact_route.manifest_sha256,
            serving_runtime_manifest_path: serving_runtime.manifest_path,
            serving_runtime_manifest_sha256: serving_runtime.manifest_sha256,
            exact_route_workers: exact_route.workers,
            exact_route_timeout_ms: exact_route.timeout_ms,
            exact_route_min_gain_tokens: exact_route.min_gain_tokens,
            exact_route_max_load_delta: exact_route.max_load_delta,
            exact_route_canary_bps: exact_route.canary_bps,
            exact_route_canary_key: exact_route.canary_key,
            shadow_soak_mode: shadow_soak.mode,
            shadow_soak_source_target: shadow_soak.source_target,
            shadow_soak_comparison_target: shadow_soak.comparison_target,
            shadow_soak_attempt_limit: shadow_soak.attempt_limit,
            shadow_soak_max_token_bytes: shadow_soak.max_token_bytes,
            shadow_soak_timeout_ms: shadow_soak.timeout_ms,
            kv_event_mode: kv_events.mode,
            kv_event_sources: kv_events.sources,
            kv_event_replay_limit: kv_events.replay_limit,
            kv_event_replay_tail_limit: kv_events.replay_tail_limit,
            kv_event_timeout_ms: kv_events.timeout_ms,
            kv_event_reconnect_min_ms: kv_events.reconnect_min_ms,
            kv_event_reconnect_max_ms: kv_events.reconnect_max_ms,
            kv_event_publisher_buffer_steps: kv_events.publisher_buffer_steps,
            snapshot_route_mode: snapshot_route.mode,
            snapshot_route_sources: snapshot_route.sources,
            snapshot_route_secret_owner_uid: snapshot_route.secret_owner_uid,
            snapshot_route_attestation_refresh_ms: snapshot_route.attestation_refresh_ms,
            snapshot_route_attempt_timeout_ms: snapshot_route.attempt_timeout_ms,
            snapshot_route_reconnect_min_ms: snapshot_route.reconnect_min_ms,
            snapshot_route_reconnect_max_ms: snapshot_route.reconnect_max_ms,
            api_addr,
            metrics_addr,
        })
    }
}

fn dspark_guard_mode(
    get: &mut impl FnMut(&str) -> Option<String>,
    admission_mode: UpstreamAdmissionMode,
) -> Result<DsparkGuardMode, ConfigError> {
    let mode = match get("RJ_DSPARK_GUARD_MODE").as_deref().unwrap_or("off") {
        "off" => DsparkGuardMode::Off,
        "observe" => DsparkGuardMode::Observe,
        "quarantine" => DsparkGuardMode::Quarantine,
        value => {
            return Err(invalid(
                "RJ_DSPARK_GUARD_MODE",
                value.to_owned(),
                "off, observe, or quarantine",
            ));
        }
    };
    if mode == DsparkGuardMode::Quarantine && admission_mode != UpstreamAdmissionMode::Compatibility
    {
        return Err(invalid(
            "RJ_DSPARK_GUARD_MODE",
            "quarantine".to_owned(),
            "quarantine requires RJ_UPSTREAM_ADMISSION_MODE=compatibility",
        ));
    }
    Ok(mode)
}

fn upstream_admission_mode(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_count: usize,
    tokenizer: &TokenizerSettings,
    exact_route: &ExactRouteSettings,
    serving_runtime: &ServingRuntimeSettings,
) -> Result<UpstreamAdmissionMode, ConfigError> {
    let mode = match get("RJ_UPSTREAM_ADMISSION_MODE")
        .as_deref()
        .unwrap_or("http")
    {
        "http" => UpstreamAdmissionMode::Http,
        "compatibility" => UpstreamAdmissionMode::Compatibility,
        value => {
            return Err(invalid(
                "RJ_UPSTREAM_ADMISSION_MODE",
                value.to_owned(),
                "http or compatibility",
            ));
        }
    };
    if mode == UpstreamAdmissionMode::Compatibility {
        if upstream_count < 2 {
            return Err(invalid(
                "RJ_UPSTREAM_ADMISSION_MODE",
                "compatibility".to_owned(),
                "compatibility admission requires at least two upstreams",
            ));
        }
        if tokenizer.mode != TokenizerMode::LocalShadow {
            return Err(invalid(
                "RJ_UPSTREAM_ADMISSION_MODE",
                "compatibility".to_owned(),
                "compatibility admission requires RJ_TOKENIZER_MODE=local-shadow",
            ));
        }
        if exact_route.manifest_path.is_none() || exact_route.manifest_sha256.is_none() {
            return Err(invalid(
                "RJ_UPSTREAM_ADMISSION_MODE",
                "compatibility".to_owned(),
                "compatibility admission requires a path and SHA-pinned manifest",
            ));
        }
        if serving_runtime.manifest_path.is_none() || serving_runtime.manifest_sha256.is_none() {
            return Err(invalid(
                "RJ_UPSTREAM_ADMISSION_MODE",
                "compatibility".to_owned(),
                "compatibility admission requires a path and SHA-pinned serving runtime manifest",
            ));
        }
    }
    Ok(mode)
}

fn serving_runtime_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
) -> Result<ServingRuntimeSettings, ConfigError> {
    let manifest_path = get("RJ_SERVING_RUNTIME_MANIFEST_PATH").filter(|value| !value.is_empty());
    let manifest_sha256 = get("RJ_SERVING_RUNTIME_MANIFEST_SHA256")
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase());
    if let Some(value) = &manifest_sha256
        && !valid_sha256(value)
    {
        return Err(invalid(
            "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
            value.clone(),
            "a 64-character hexadecimal SHA-256",
        ));
    }
    if manifest_path.is_some() != manifest_sha256.is_some() {
        let key = if manifest_path.is_none() {
            "RJ_SERVING_RUNTIME_MANIFEST_PATH"
        } else {
            "RJ_SERVING_RUNTIME_MANIFEST_SHA256"
        };
        return Err(invalid(
            key,
            String::new(),
            "a path and SHA-256 must be configured together",
        ));
    }
    Ok(ServingRuntimeSettings {
        manifest_path,
        manifest_sha256,
    })
}

fn session_affinity_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_count: usize,
    max_overlap_blocks: usize,
    max_load_units: usize,
) -> Result<SessionAffinitySettings, ConfigError> {
    let mode = match get("RJ_SESSION_AFFINITY_MODE").as_deref().unwrap_or("off") {
        "off" => SessionAffinityMode::Off,
        "shadow" => SessionAffinityMode::Shadow,
        value => {
            return Err(invalid(
                "RJ_SESSION_AFFINITY_MODE",
                value.to_owned(),
                "off or shadow",
            ));
        }
    };
    if mode == SessionAffinityMode::Shadow && upstream_count < 2 {
        return Err(invalid(
            "RJ_SESSION_AFFINITY_MODE",
            "shadow".to_owned(),
            "shadow requires at least two upstreams",
        ));
    }
    let key = get("RJ_SESSION_AFFINITY_KEY")
        .filter(|value| !value.is_empty())
        .map(SecretString);
    if mode == SessionAffinityMode::Shadow
        && key
            .as_ref()
            .is_none_or(|key| !(32..=256).contains(&key.as_bytes().len()))
    {
        return Err(invalid(
            "RJ_SESSION_AFFINITY_KEY",
            "<redacted>".to_owned(),
            "a secret from 32 through 256 bytes in shadow mode",
        ));
    }
    if mode == SessionAffinityMode::Off && key.is_some() {
        return Err(invalid(
            "RJ_SESSION_AFFINITY_KEY",
            "<redacted>".to_owned(),
            "unset unless RJ_SESSION_AFFINITY_MODE=shadow",
        ));
    }
    let bonus_blocks = positive(get, "RJ_SESSION_AFFINITY_BONUS_BLOCKS", 4)?;
    if bonus_blocks > max_overlap_blocks {
        return Err(invalid(
            "RJ_SESSION_AFFINITY_BONUS_BLOCKS",
            bonus_blocks.to_string(),
            "no greater than RJ_ROUTE_MAX_OVERLAP_BLOCKS",
        ));
    }
    let max_load_delta = parse(
        get,
        "RJ_SESSION_AFFINITY_MAX_LOAD_DELTA",
        0_usize,
        "a non-negative integer",
    )?;
    if max_load_delta > max_load_units {
        return Err(invalid(
            "RJ_SESSION_AFFINITY_MAX_LOAD_DELTA",
            max_load_delta.to_string(),
            "no greater than RJ_ROUTE_MAX_LOAD_UNITS",
        ));
    }
    Ok(SessionAffinitySettings {
        mode,
        key,
        bonus_blocks,
        max_load_delta,
    })
}

fn exact_route_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    tokenizer: &TokenizerSettings,
    kv_events: &KvEventSettings,
    snapshot_route: &SnapshotRouteSettings,
    affinity: Affinity,
) -> Result<ExactRouteSettings, ConfigError> {
    let mode = match get("RJ_EXACT_ROUTE_MODE").as_deref().unwrap_or("off") {
        "off" => ExactRouteMode::Off,
        "shadow" => ExactRouteMode::Shadow,
        "placement" => ExactRouteMode::Placement,
        value => {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MODE",
                value.to_owned(),
                "off, shadow, or placement",
            ));
        }
    };
    let manifest_path = get("RJ_EXACT_ROUTE_MANIFEST_PATH").filter(|value| !value.is_empty());
    let manifest_sha256 = get("RJ_EXACT_ROUTE_MANIFEST_SHA256")
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase());
    if let Some(value) = &manifest_sha256
        && !valid_sha256(value)
    {
        return Err(invalid(
            "RJ_EXACT_ROUTE_MANIFEST_SHA256",
            value.clone(),
            "a 64-character hexadecimal SHA-256",
        ));
    }
    if mode != ExactRouteMode::Off {
        let mode_label = match mode {
            ExactRouteMode::Shadow => "shadow",
            ExactRouteMode::Placement => "placement",
            ExactRouteMode::Off => unreachable!("off mode is excluded"),
        };
        if tokenizer.mode != TokenizerMode::LocalShadow {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MODE",
                mode_label.to_owned(),
                "exact routing requires RJ_TOKENIZER_MODE=local-shadow",
            ));
        }
        let direct = kv_events.mode == KvEventMode::Shadow;
        let snapshot = snapshot_route.mode == SnapshotRouteMode::Shadow;
        if direct == snapshot {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MODE",
                mode_label.to_owned(),
                "exact routing requires exactly one of direct KV events or snapshot shadow",
            ));
        }
        if snapshot && mode != ExactRouteMode::Shadow {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MODE",
                mode_label.to_owned(),
                "snapshot inventory is observation-only and requires shadow mode",
            ));
        }
        if manifest_path.is_none() {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MANIFEST_PATH",
                String::new(),
                "a compatibility manifest path when exact routing is enabled",
            ));
        }
        if manifest_sha256.is_none() {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MANIFEST_SHA256",
                String::new(),
                "the expected manifest SHA-256 when exact routing is enabled",
            ));
        }
        if mode == ExactRouteMode::Placement && affinity != Affinity::Prefix {
            return Err(invalid(
                "RJ_EXACT_ROUTE_MODE",
                "placement".to_owned(),
                "placement requires RJ_AFFINITY=prefix",
            ));
        }
    }
    let (canary_bps, canary_key) = exact_canary_settings(get, mode)?;
    Ok(ExactRouteSettings {
        mode,
        manifest_path,
        manifest_sha256,
        workers: positive(get, "RJ_EXACT_ROUTE_WORKERS", 4)?,
        timeout_ms: positive(get, "RJ_EXACT_ROUTE_TIMEOUT_MS", 250)?,
        min_gain_tokens: positive(get, "RJ_EXACT_ROUTE_MIN_GAIN_TOKENS", 8_192)?,
        max_load_delta: parse(
            get,
            "RJ_EXACT_ROUTE_MAX_LOAD_DELTA",
            0_usize,
            "a non-negative integer",
        )?,
        canary_bps,
        canary_key,
    })
}

fn shadow_soak_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    tokenizer: &TokenizerSettings,
    exact_route: &ExactRouteSettings,
    snapshot_route: &SnapshotRouteSettings,
    has_upstream_token: bool,
) -> Result<ShadowSoakSettings, ConfigError> {
    let mode = match get("RJ_SHADOW_SOAK_MODE").as_deref().unwrap_or("off") {
        "off" => ShadowSoakMode::Off,
        "capture" => ShadowSoakMode::Capture,
        value => {
            return Err(invalid(
                "RJ_SHADOW_SOAK_MODE",
                value.to_owned(),
                "off or capture",
            ));
        }
    };
    let source_target = bounded_positive(
        get,
        "RJ_SHADOW_SOAK_SOURCE_TARGET",
        104,
        MAX_SHADOW_SOAK_SOURCES,
    )?;
    let comparison_target = bounded_positive(
        get,
        "RJ_SHADOW_SOAK_COMPARISON_TARGET",
        100_000,
        MAX_SHADOW_SOAK_COMPARISONS,
    )?;
    let attempt_limit = bounded_positive(
        get,
        "RJ_SHADOW_SOAK_ATTEMPT_LIMIT",
        110_000,
        MAX_SHADOW_SOAK_ATTEMPTS,
    )?;
    let max_token_bytes = bounded_positive(
        get,
        "RJ_SHADOW_SOAK_MAX_TOKEN_BYTES",
        96 << 20,
        MAX_SHADOW_SOAK_TOKEN_BYTES,
    )?;
    let timeout_ms = bounded_positive(
        get,
        "RJ_SHADOW_SOAK_TIMEOUT_MS",
        300_000,
        MAX_SHADOW_SOAK_TIMEOUT_MS,
    )?;
    if attempt_limit < comparison_target {
        return Err(invalid(
            "RJ_SHADOW_SOAK_ATTEMPT_LIMIT",
            attempt_limit.to_string(),
            "at least RJ_SHADOW_SOAK_COMPARISON_TARGET",
        ));
    }
    if mode == ShadowSoakMode::Capture {
        if tokenizer.mode != TokenizerMode::LocalShadow
            || exact_route.mode != ExactRouteMode::Shadow
            || snapshot_route.mode != SnapshotRouteMode::Shadow
        {
            return Err(invalid(
                "RJ_SHADOW_SOAK_MODE",
                "capture".to_owned(),
                "capture requires local tokenization and snapshot exact shadow",
            ));
        }
        if !has_upstream_token {
            return Err(invalid(
                "RJ_SHADOW_SOAK_MODE",
                "capture".to_owned(),
                "capture requires RJ_UPSTREAM_TOKEN authentication",
            ));
        }
    }
    Ok(ShadowSoakSettings {
        mode,
        source_target,
        comparison_target,
        attempt_limit,
        max_token_bytes,
        timeout_ms,
    })
}

#[allow(clippy::too_many_lines)]
fn snapshot_route_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_count: usize,
) -> Result<SnapshotRouteSettings, ConfigError> {
    let mode = match get("RJ_SNAPSHOT_ROUTE_MODE").as_deref().unwrap_or("off") {
        "off" => SnapshotRouteMode::Off,
        "shadow" => SnapshotRouteMode::Shadow,
        value => {
            return Err(invalid(
                "RJ_SNAPSHOT_ROUTE_MODE",
                value.to_owned(),
                "off or shadow",
            ));
        }
    };
    if mode == SnapshotRouteMode::Off {
        return Ok(SnapshotRouteSettings {
            mode,
            sources: Vec::new(),
            secret_owner_uid: 0,
            attestation_refresh_ms: 1_000,
            attempt_timeout_ms: 30_000,
            reconnect_min_ms: 250,
            reconnect_max_ms: 5_000,
        });
    }
    let attestation_refresh_ms = bounded_positive(
        get,
        "RJ_SNAPSHOT_ROUTE_ATTESTATION_REFRESH_MS",
        1_000,
        MAX_SNAPSHOT_ROUTE_RECONNECT_MS,
    )?;
    let attempt_timeout_ms = bounded_positive(
        get,
        "RJ_SNAPSHOT_ROUTE_ATTEMPT_TIMEOUT_MS",
        30_000,
        MAX_SNAPSHOT_ROUTE_ATTEMPT_TIMEOUT_MS,
    )?;
    let reconnect_min_ms = bounded_positive(
        get,
        "RJ_SNAPSHOT_ROUTE_RECONNECT_MIN_MS",
        250,
        MAX_SNAPSHOT_ROUTE_RECONNECT_MS,
    )?;
    let reconnect_max_ms = bounded_positive(
        get,
        "RJ_SNAPSHOT_ROUTE_RECONNECT_MAX_MS",
        5_000,
        MAX_SNAPSHOT_ROUTE_RECONNECT_MS,
    )?;
    if reconnect_min_ms > reconnect_max_ms {
        return Err(invalid(
            "RJ_SNAPSHOT_ROUTE_RECONNECT_MIN_MS",
            reconnect_min_ms.to_string(),
            "no greater than RJ_SNAPSHOT_ROUTE_RECONNECT_MAX_MS",
        ));
    }
    let secret_owner_uid = parse(get, "RJ_SNAPSHOT_ROUTE_SECRET_OWNER_UID", 0_u32, "a UID")?;
    let sockets = value_list(get, "RJ_SNAPSHOT_ROUTE_SOCKET_PATHS")?;
    let companion_uids = parsed_list::<u32>(get, "RJ_SNAPSHOT_ROUTE_COMPANION_UIDS", "UIDs")?;
    let session_secrets = value_list(get, "RJ_SNAPSHOT_ROUTE_SESSION_SECRET_PATHS")?;
    let digest_secrets = value_list(get, "RJ_SNAPSHOT_ROUTE_DIGEST_SECRET_PATHS")?;
    let attestations = value_list(get, "RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS")?;
    let groups = value_list(get, "RJ_SNAPSHOT_ROUTE_GROUPS")?;
    let lengths = [
        sockets.len(),
        companion_uids.len(),
        session_secrets.len(),
        digest_secrets.len(),
        attestations.len(),
        groups.len(),
    ];
    if lengths.iter().any(|length| *length != upstream_count) {
        return Err(invalid(
            "RJ_SNAPSHOT_ROUTE_SOCKET_PATHS",
            format!("list lengths {lengths:?}, {upstream_count} upstreams"),
            "one socket, UID, session secret, digest secret, attestation, and group per upstream",
        ));
    }
    if companion_uids.contains(&0) {
        return Err(invalid(
            "RJ_SNAPSHOT_ROUTE_COMPANION_UIDS",
            "<redacted>".to_owned(),
            "non-root UIDs",
        ));
    }
    let mut sources = Vec::with_capacity(upstream_count);
    let mut unique_paths = HashSet::with_capacity(upstream_count.saturating_mul(4));
    for index in 0..upstream_count {
        let socket_path =
            normalized_absolute_path(&sockets[index], MAX_SNAPSHOT_ROUTE_SOCKET_PATH_BYTES)
                .ok_or_else(|| {
                    invalid(
                        "RJ_SNAPSHOT_ROUTE_SOCKET_PATHS",
                        "<redacted>".to_owned(),
                        "normalized absolute paths",
                    )
                })?;
        let session_secret_path =
            normalized_absolute_path(&session_secrets[index], MAX_SNAPSHOT_ROUTE_PATH_BYTES)
                .ok_or_else(|| {
                    invalid(
                        "RJ_SNAPSHOT_ROUTE_SESSION_SECRET_PATHS",
                        "<redacted>".to_owned(),
                        "normalized absolute paths",
                    )
                })?;
        let digest_secret_path =
            normalized_absolute_path(&digest_secrets[index], MAX_SNAPSHOT_ROUTE_PATH_BYTES)
                .ok_or_else(|| {
                    invalid(
                        "RJ_SNAPSHOT_ROUTE_DIGEST_SECRET_PATHS",
                        "<redacted>".to_owned(),
                        "normalized absolute paths",
                    )
                })?;
        let attestation_path =
            normalized_absolute_path(&attestations[index], MAX_SNAPSHOT_ROUTE_PATH_BYTES)
                .ok_or_else(|| {
                    invalid(
                        "RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS",
                        "<redacted>".to_owned(),
                        "normalized absolute paths",
                    )
                })?;
        if session_secret_path == digest_secret_path
            || session_secret_path == attestation_path
            || digest_secret_path == attestation_path
        {
            return Err(invalid(
                "RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS",
                "<redacted>".to_owned(),
                "three distinct protected paths per upstream",
            ));
        }
        if [
            &socket_path,
            &session_secret_path,
            &digest_secret_path,
            &attestation_path,
        ]
        .into_iter()
        .any(|path| !unique_paths.insert(path.clone()))
        {
            return Err(invalid(
                "RJ_SNAPSHOT_ROUTE_SOCKET_PATHS",
                "<redacted>".to_owned(),
                "distinct authority paths across upstreams",
            ));
        }
        let (data_parallel_rank, group_idx) = parse_group(&groups[index])?;
        sources.push(SnapshotRouteSourceConfig {
            socket_path,
            companion_uid: companion_uids[index],
            session_secret_path,
            digest_secret_path,
            attestation_path,
            data_parallel_rank,
            group_idx,
        });
    }
    Ok(SnapshotRouteSettings {
        mode,
        sources,
        secret_owner_uid,
        attestation_refresh_ms,
        attempt_timeout_ms,
        reconnect_min_ms,
        reconnect_max_ms,
    })
}

fn exact_canary_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    mode: ExactRouteMode,
) -> Result<(usize, Option<SecretString>), ConfigError> {
    let canary_bps = parse(
        get,
        "RJ_EXACT_ROUTE_CANARY_BPS",
        0_usize,
        "an integer from 0 through 10000",
    )?;
    if canary_bps > 10_000 {
        return Err(invalid(
            "RJ_EXACT_ROUTE_CANARY_BPS",
            canary_bps.to_string(),
            "an integer from 0 through 10000",
        ));
    }
    if mode != ExactRouteMode::Placement && canary_bps != 0 {
        return Err(invalid(
            "RJ_EXACT_ROUTE_CANARY_BPS",
            canary_bps.to_string(),
            "zero unless RJ_EXACT_ROUTE_MODE=placement",
        ));
    }
    let canary_key = get("RJ_EXACT_ROUTE_CANARY_KEY")
        .filter(|value| !value.is_empty())
        .map(SecretString);
    if mode == ExactRouteMode::Placement
        && canary_bps != 0
        && canary_key
            .as_ref()
            .is_none_or(|key| !(32..=256).contains(&key.as_bytes().len()))
    {
        return Err(invalid(
            "RJ_EXACT_ROUTE_CANARY_KEY",
            "<redacted>".to_owned(),
            "a secret from 32 through 256 bytes when placement canary is nonzero",
        ));
    }
    if mode != ExactRouteMode::Placement && canary_key.is_some() {
        return Err(invalid(
            "RJ_EXACT_ROUTE_CANARY_KEY",
            "<redacted>".to_owned(),
            "unset unless RJ_EXACT_ROUTE_MODE=placement",
        ));
    }
    Ok((canary_bps, canary_key))
}

fn kv_event_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_count: usize,
) -> Result<KvEventSettings, ConfigError> {
    let mode = match get("RJ_KV_EVENT_MODE").as_deref().unwrap_or("off") {
        "off" => KvEventMode::Off,
        "shadow" => KvEventMode::Shadow,
        value => {
            return Err(invalid(
                "RJ_KV_EVENT_MODE",
                value.to_owned(),
                "off or shadow",
            ));
        }
    };
    let sources = kv_event_sources(get, mode, upstream_count)?;
    let reconnect_min_ms = positive(get, "RJ_KV_EVENT_RECONNECT_MIN_MS", 250)?;
    let reconnect_max_ms = positive(get, "RJ_KV_EVENT_RECONNECT_MAX_MS", 10_000)?;
    if reconnect_min_ms > reconnect_max_ms {
        return Err(invalid(
            "RJ_KV_EVENT_RECONNECT_MIN_MS",
            reconnect_min_ms.to_string(),
            "no greater than RJ_KV_EVENT_RECONNECT_MAX_MS",
        ));
    }
    Ok(KvEventSettings {
        mode,
        sources,
        replay_limit: positive(get, "RJ_KV_EVENT_REPLAY_LIMIT", 1_024)?,
        replay_tail_limit: positive(get, "RJ_KV_EVENT_REPLAY_TAIL_LIMIT", 64)?,
        timeout_ms: positive(get, "RJ_KV_EVENT_TIMEOUT_MS", 5_000)?,
        reconnect_min_ms,
        reconnect_max_ms,
        publisher_buffer_steps: match get("RJ_KV_EVENT_PUBLISHER_BUFFER_STEPS") {
            None => None,
            Some(_) => Some(positive(get, "RJ_KV_EVENT_PUBLISHER_BUFFER_STEPS", 1)?),
        },
    })
}

fn kv_event_sources(
    get: &mut impl FnMut(&str) -> Option<String>,
    mode: KvEventMode,
    upstream_count: usize,
) -> Result<Vec<KvEventSourceConfig>, ConfigError> {
    if mode == KvEventMode::Off {
        return Ok(Vec::new());
    }
    let live = endpoint_list(get, "RJ_KV_EVENT_LIVE_ENDPOINTS")?;
    let replay = endpoint_list(get, "RJ_KV_EVENT_REPLAY_ENDPOINTS")?;
    if live.len() != upstream_count || replay.len() != upstream_count {
        return Err(invalid(
            "RJ_KV_EVENT_LIVE_ENDPOINTS",
            format!(
                "{} live, {} replay, {upstream_count} upstreams",
                live.len(),
                replay.len()
            ),
            "one live and replay endpoint per upstream",
        ));
    }
    let topic = get("RJ_KV_EVENT_TOPIC").unwrap_or_default();
    if topic.len() > 256 {
        return Err(invalid(
            "RJ_KV_EVENT_TOPIC",
            "<oversized>".to_owned(),
            "at most 256 bytes",
        ));
    }
    Ok(live
        .into_iter()
        .zip(replay)
        .map(|(live_endpoint, replay_endpoint)| KvEventSourceConfig {
            live_endpoint,
            replay_endpoint,
            topic: topic.clone(),
        })
        .collect())
}

fn endpoint_list(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
) -> Result<Vec<String>, ConfigError> {
    get(key)
        .unwrap_or_default()
        .split(',')
        .filter_map(|value| {
            let value = value.trim();
            (!value.is_empty()).then_some(value)
        })
        .map(|value| {
            let parsed = Url::parse(value).ok();
            if parsed.as_ref().is_some_and(|url| {
                url.scheme() == "tcp"
                    && url.has_host()
                    && url.port().is_some()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && matches!(url.path(), "" | "/")
                    && url.query().is_none()
                    && url.fragment().is_none()
            }) {
                Ok(value.to_owned())
            } else {
                Err(invalid(
                    key,
                    value.to_owned(),
                    "a comma-separated list of tcp://host:port endpoints",
                ))
            }
        })
        .collect()
}

fn value_list(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
) -> Result<Vec<String>, ConfigError> {
    let raw = get(key).unwrap_or_default();
    let values = raw
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    if raw.split(',').any(|value| value.trim().is_empty()) && !raw.is_empty() {
        return Err(invalid(
            key,
            "<redacted>".to_owned(),
            "a dense comma-separated list",
        ));
    }
    Ok(values)
}

fn speculation_route_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_count: usize,
) -> Result<(SpeculationRouteMode, Vec<SpeculationProfile>), ConfigError> {
    let mode = match get("RJ_ROUTE_SPECULATION_MODE").as_deref().unwrap_or("off") {
        "off" => SpeculationRouteMode::Off,
        "shadow" => SpeculationRouteMode::Shadow,
        "prefer" => SpeculationRouteMode::Prefer,
        value => {
            return Err(invalid(
                "RJ_ROUTE_SPECULATION_MODE",
                value.to_owned(),
                "off, shadow, or prefer",
            ));
        }
    };
    let raw_profiles = value_list(get, "RJ_ROUTE_SPECULATION_PROFILES")?;
    let profiles = if raw_profiles.is_empty() {
        vec![SpeculationProfile::Standard; upstream_count]
    } else {
        if raw_profiles.len() != upstream_count {
            return Err(invalid(
                "RJ_ROUTE_SPECULATION_PROFILES",
                "<redacted>".to_owned(),
                "exactly one standard or mtp profile per upstream",
            ));
        }
        raw_profiles
            .into_iter()
            .map(|value| match value.as_str() {
                "standard" => Ok(SpeculationProfile::Standard),
                "mtp" => Ok(SpeculationProfile::Mtp),
                _ => Err(invalid(
                    "RJ_ROUTE_SPECULATION_PROFILES",
                    "<redacted>".to_owned(),
                    "a comma-separated list of standard or mtp",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    if mode != SpeculationRouteMode::Off
        && (!profiles.contains(&SpeculationProfile::Standard)
            || !profiles.contains(&SpeculationProfile::Mtp))
    {
        return Err(invalid(
            "RJ_ROUTE_SPECULATION_PROFILES",
            "<redacted>".to_owned(),
            "both standard and mtp profiles when routing is enabled",
        ));
    }
    Ok((mode, profiles))
}

/// Parses the long-prompt lane.
///
/// Both settings are required together. The threshold is the rollback flip:
/// an explicit `0` disables the lane while leaving a still-validated member
/// list inert, so an operator can switch it off without editing the list.
/// Lane members must be OpenAI-profile upstreams because the size signal is
/// an OpenAI-family request body. A non-`shared` `RJ_ROUTE_LONG_PROMPT_SHORT`
/// needs a member list and is inert while the threshold is `0`.
fn long_prompt_lane_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    profiles: &[UpstreamApiProfile],
) -> Result<(usize, Vec<bool>, LongPromptLaneSharing), ConfigError> {
    const BYTES: &str = "RJ_ROUTE_LONG_PROMPT_BYTES";
    const UPSTREAMS: &str = "RJ_ROUTE_LONG_PROMPT_UPSTREAMS";
    const SHORT: &str = "RJ_ROUTE_LONG_PROMPT_SHORT";
    let sharing = match get(SHORT).filter(|value| !value.is_empty()).as_deref() {
        None | Some("shared") => LongPromptLaneSharing::Shared,
        Some("exclusive") => LongPromptLaneSharing::Exclusive,
        Some(value) => {
            return Err(invalid(SHORT, value.to_owned(), "shared or exclusive"));
        }
    };
    let raw_bytes = get(BYTES).filter(|value| !value.is_empty());
    let threshold = match &raw_bytes {
        None => None,
        Some(raw) => Some(
            raw.parse::<usize>()
                .map_err(|_| invalid(BYTES, raw.clone(), "a non-negative integer"))?,
        ),
    };
    let raw_members = value_list(get, UPSTREAMS)?;
    let members = if raw_members.is_empty() {
        Vec::new()
    } else {
        if raw_members.len() != profiles.len() {
            return Err(invalid(
                UPSTREAMS,
                raw_members.join(","),
                "exactly one lane or - per RJ_UPSTREAM entry",
            ));
        }
        let members = raw_members
            .iter()
            .map(|value| match value.as_str() {
                "lane" => Ok(true),
                "-" => Ok(false),
                _ => Err(invalid(
                    UPSTREAMS,
                    raw_members.join(","),
                    "a comma-separated list of lane or -",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if !members.contains(&true) {
            return Err(invalid(
                UPSTREAMS,
                raw_members.join(","),
                "at least one lane member",
            ));
        }
        if members
            .iter()
            .zip(profiles)
            .any(|(member, profile)| *member && *profile != UpstreamApiProfile::OpenAi)
        {
            return Err(invalid(
                UPSTREAMS,
                raw_members.join(","),
                "lane members on openai RJ_UPSTREAM_APIS upstreams only",
            ));
        }
        members
    };
    if sharing != LongPromptLaneSharing::Shared && members.is_empty() {
        return Err(invalid(
            SHORT,
            "exclusive".to_owned(),
            "shared unless RJ_ROUTE_LONG_PROMPT_UPSTREAMS is set",
        ));
    }
    match (threshold, members.is_empty()) {
        (None, true) | (Some(0), _) => Ok((0, Vec::new(), LongPromptLaneSharing::Shared)),
        (None, false) => Err(invalid(
            BYTES,
            String::new(),
            "set whenever RJ_ROUTE_LONG_PROMPT_UPSTREAMS is set",
        )),
        (Some(_), true) => Err(invalid(
            UPSTREAMS,
            String::new(),
            "set whenever RJ_ROUTE_LONG_PROMPT_BYTES is positive",
        )),
        (Some(threshold), false) => Ok((threshold, members, sharing)),
    }
}

/// Parses the time-decayed affinity policy.
///
/// The mode is the single rollback flip: `off` leaves both horizon inputs
/// inert. A non-off mode needs exactly one source. The `static` source takes
/// one fixed age for every replica; the `fill` source takes one KV capacity
/// in tokens per replica (or one value applied to all) and derives the
/// horizon from served fill. An input that belongs to the other source is an
/// error rather than silently ignored, so an operator cannot believe a
/// setting applies when it does not.
fn affinity_horizon_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstreams: usize,
    affinity: Affinity,
) -> Result<AffinityHorizonConfig, ConfigError> {
    let mode = match get("RJ_ROUTE_AFFINITY_HORIZON_MODE")
        .as_deref()
        .unwrap_or("off")
    {
        "off" => AffinityHorizonMode::Off,
        "observe" => AffinityHorizonMode::Observe,
        "enforce" => AffinityHorizonMode::Enforce,
        value => {
            return Err(invalid(
                "RJ_ROUTE_AFFINITY_HORIZON_MODE",
                value.to_owned(),
                "off, observe, or enforce",
            ));
        }
    };
    if mode == AffinityHorizonMode::Off {
        return Ok(AffinityHorizonConfig::off());
    }
    if affinity != Affinity::Prefix {
        return Err(invalid(
            "RJ_ROUTE_AFFINITY_HORIZON_MODE",
            mode.label().to_owned(),
            "off unless RJ_AFFINITY=prefix",
        ));
    }
    let seconds = get("RJ_ROUTE_AFFINITY_HORIZON_SECONDS").filter(|value| !value.is_empty());
    let capacities = value_list(get, "RJ_ROUTE_KV_CAPACITY_TOKENS")?;
    let source = match get("RJ_ROUTE_AFFINITY_HORIZON_SOURCE")
        .as_deref()
        .unwrap_or("static")
    {
        "static" => {
            if !capacities.is_empty() {
                return Err(invalid(
                    "RJ_ROUTE_KV_CAPACITY_TOKENS",
                    "<redacted>".to_owned(),
                    "unset when RJ_ROUTE_AFFINITY_HORIZON_SOURCE=static",
                ));
            }
            static_affinity_horizon(seconds)?
        }
        "fill" => {
            if let Some(raw) = seconds {
                return Err(invalid(
                    "RJ_ROUTE_AFFINITY_HORIZON_SECONDS",
                    raw,
                    "unset when RJ_ROUTE_AFFINITY_HORIZON_SOURCE=fill",
                ));
            }
            fill_affinity_horizon(get, upstreams)?
        }
        value => {
            return Err(invalid(
                "RJ_ROUTE_AFFINITY_HORIZON_SOURCE",
                value.to_owned(),
                "static or fill",
            ));
        }
    };
    let l3_capacity_tokens = {
        let raw = value_list(get, "RJ_ROUTE_KV_L3_CAPACITY_TOKENS")?;
        if raw.is_empty() {
            Vec::new()
        } else {
            if !matches!(source, AffinityHorizonSource::Fill { .. }) {
                return Err(invalid(
                    "RJ_ROUTE_KV_L3_CAPACITY_TOKENS",
                    "<redacted>".to_owned(),
                    "unset unless RJ_ROUTE_AFFINITY_HORIZON_SOURCE=fill",
                ));
            }
            capacity_list(
                get,
                "RJ_ROUTE_KV_L3_CAPACITY_TOKENS",
                upstreams,
                "positive integer L3 KV capacities in tokens, or - for an unknown replica",
            )?
        }
    };
    let l3_affinity_weight = parse(
        get,
        "RJ_ROUTE_L3_AFFINITY_WEIGHT",
        0.5_f64,
        "a number between 0 and 1",
    )?;
    if !(0.0..=1.0).contains(&l3_affinity_weight) || !l3_affinity_weight.is_finite() {
        return Err(invalid(
            "RJ_ROUTE_L3_AFFINITY_WEIGHT",
            l3_affinity_weight.to_string(),
            "a finite number from 0.0 through 1.0",
        ));
    }
    Ok(AffinityHorizonConfig {
        mode,
        source: Some(source),
        l3_capacity_tokens,
        l3_affinity_weight,
    })
}

fn saturation_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    policy: RoutePolicy,
    upstreams: usize,
) -> Result<SaturationConfig, ConfigError> {
    let bottleneck = match get("RJ_ROUTE_SATURATION_BOTTLENECK")
        .as_deref()
        .unwrap_or("prefill")
    {
        "prefill" => SaturationBottleneck::Prefill,
        "decode" => SaturationBottleneck::Decode,
        value => {
            return Err(invalid(
                "RJ_ROUTE_SATURATION_BOTTLENECK",
                value.to_owned(),
                "prefill or decode",
            ));
        }
    };
    let max_ttft_penalty_ms = parse(
        get,
        "RJ_ROUTE_SATURATION_MAX_TTFT_PENALTY_MS",
        1_500_u64,
        "a positive integer",
    )?;
    if max_ttft_penalty_ms == 0 || max_ttft_penalty_ms > MAX_SATURATION_TTFT_PENALTY_MS {
        return Err(invalid(
            "RJ_ROUTE_SATURATION_MAX_TTFT_PENALTY_MS",
            max_ttft_penalty_ms.to_string(),
            "an integer from 1 through 600000",
        ));
    }
    let affinity_threshold = parse(
        get,
        "RJ_ROUTE_SATURATION_AFFINITY_THRESHOLD",
        0.35_f64,
        "a number between 0 and 1",
    )?;
    if !(0.0..=1.0).contains(&affinity_threshold) || !affinity_threshold.is_finite() {
        return Err(invalid(
            "RJ_ROUTE_SATURATION_AFFINITY_THRESHOLD",
            affinity_threshold.to_string(),
            "a finite number from 0.0 through 1.0",
        ));
    }
    let raw_tps = value_list(get, "RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS")?;
    let peak_prefill_tps = if raw_tps.is_empty() {
        if policy == RoutePolicy::StickyUntilSaturated {
            vec![16_000.0; upstreams]
        } else {
            Vec::new()
        }
    } else {
        let parsed = raw_tps
            .into_iter()
            .map(|value| {
                value
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or(())
            })
            .collect::<Result<Vec<_>, ()>>()
            .map_err(|()| {
                invalid(
                    "RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS",
                    "<redacted>".to_owned(),
                    "positive finite tok/s values",
                )
            })?;
        if parsed.len() == 1 {
            vec![parsed[0]; upstreams]
        } else if parsed.len() == upstreams {
            parsed
        } else {
            return Err(invalid(
                "RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS",
                format!("{} values for {upstreams} upstreams", parsed.len()),
                "one value or one per upstream",
            ));
        }
    };
    Ok(SaturationConfig {
        peak_prefill_tps,
        max_ttft_penalty_ms,
        affinity_threshold,
        bottleneck,
    })
}

fn latency_model_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
) -> Result<LatencyModelConfig, ConfigError> {
    let mode = match get("RJ_ROUTE_ADAPTIVE_COST_MODE")
        .as_deref()
        .unwrap_or("enforce")
    {
        "off" => AdaptiveCostMode::Off,
        "observe" => AdaptiveCostMode::Observe,
        "enforce" => AdaptiveCostMode::Enforce,
        value => {
            return Err(invalid(
                "RJ_ROUTE_ADAPTIVE_COST_MODE",
                value.to_owned(),
                "off, observe, or enforce",
            ));
        }
    };
    let error_penalty_weight = parse(
        get,
        "RJ_ROUTE_ERROR_PENALTY_WEIGHT",
        8.0_f64,
        "a non-negative finite number",
    )?;
    if !(0.0..=100.0).contains(&error_penalty_weight) || !error_penalty_weight.is_finite() {
        return Err(invalid(
            "RJ_ROUTE_ERROR_PENALTY_WEIGHT",
            error_penalty_weight.to_string(),
            "a finite number from 0.0 through 100.0",
        ));
    }
    let latency_gradient_weight = parse(
        get,
        "RJ_ROUTE_LATENCY_GRADIENT_WEIGHT",
        1.0_f64,
        "a non-negative finite number",
    )?;
    if !(0.0..=100.0).contains(&latency_gradient_weight) || !latency_gradient_weight.is_finite() {
        return Err(invalid(
            "RJ_ROUTE_LATENCY_GRADIENT_WEIGHT",
            latency_gradient_weight.to_string(),
            "a finite number from 0.0 through 100.0",
        ));
    }
    Ok(LatencyModelConfig {
        mode,
        error_penalty_weight,
        latency_gradient_weight,
    })
}

fn shadow_eval_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_models: &[String],
) -> Result<ShadowEvalConfig, ConfigError> {
    let target_model = get("RJ_SHADOW_EVAL_TARGET_MODEL")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    let sample_rate = parse(
        get,
        "RJ_SHADOW_EVAL_SAMPLE_RATE",
        0.0_f64,
        "a number between 0 and 1",
    )?;
    if !(0.0..=1.0).contains(&sample_rate) || !sample_rate.is_finite() {
        return Err(invalid(
            "RJ_SHADOW_EVAL_SAMPLE_RATE",
            sample_rate.to_string(),
            "a finite number from 0.0 through 1.0",
        ));
    }
    let max_inflight = bounded_positive(
        get,
        "RJ_SHADOW_EVAL_MAX_INFLIGHT",
        4,
        MAX_SHADOW_EVAL_INFLIGHT,
    )?;
    if sample_rate > 0.0 && target_model.is_none() {
        return Err(invalid(
            "RJ_SHADOW_EVAL_TARGET_MODEL",
            String::new(),
            "a configured model ID when RJ_SHADOW_EVAL_SAMPLE_RATE > 0",
        ));
    }
    if let Some(ref model) = target_model
        && (upstream_models.is_empty() || !upstream_models.iter().any(|m| m == model))
    {
        return Err(invalid(
            "RJ_SHADOW_EVAL_TARGET_MODEL",
            model.clone(),
            "a model present in RJ_UPSTREAM_MODELS",
        ));
    }
    Ok(ShadowEvalConfig {
        target_model,
        sample_rate,
        max_inflight,
    })
}

fn model_compaction_route_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstream_models: &[String],
) -> Result<BTreeMap<String, String>, ConfigError> {
    let mut routes = BTreeMap::new();
    for entry in value_list(get, "RJ_MODEL_COMPACTION_ROUTES")? {
        let Some((source, target)) = entry.split_once('=') else {
            return Err(invalid(
                "RJ_MODEL_COMPACTION_ROUTES",
                entry,
                "source=target model pairs",
            ));
        };
        let source = source.trim();
        let target = target.trim();
        if source.is_empty()
            || target.is_empty()
            || source == target
            || !upstream_models.iter().any(|m| m == source)
            || !upstream_models.iter().any(|m| m == target)
        {
            return Err(invalid(
                "RJ_MODEL_COMPACTION_ROUTES",
                entry,
                "distinct source=target models present in RJ_UPSTREAM_MODELS",
            ));
        }
        if routes
            .insert(source.to_owned(), target.to_owned())
            .is_some()
        {
            return Err(invalid(
                "RJ_MODEL_COMPACTION_ROUTES",
                source.to_owned(),
                "unique source models",
            ));
        }
    }
    Ok(routes)
}

fn static_affinity_horizon(seconds: Option<String>) -> Result<AffinityHorizonSource, ConfigError> {
    let Some(raw) = seconds else {
        return Err(invalid(
            "RJ_ROUTE_AFFINITY_HORIZON_SECONDS",
            String::new(),
            "a positive integer when RJ_ROUTE_AFFINITY_HORIZON_SOURCE=static",
        ));
    };
    let seconds = raw
        .parse::<u64>()
        .ok()
        .filter(|value| (1..=MAX_AFFINITY_HORIZON_SECONDS).contains(value))
        .ok_or_else(|| {
            invalid(
                "RJ_ROUTE_AFFINITY_HORIZON_SECONDS",
                raw.clone(),
                "a positive integer of at most one week",
            )
        })?;
    Ok(AffinityHorizonSource::Static { seconds })
}

fn fill_affinity_horizon(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstreams: usize,
) -> Result<AffinityHorizonSource, ConfigError> {
    let capacity_tokens = capacity_list(
        get,
        "RJ_ROUTE_KV_CAPACITY_TOKENS",
        upstreams,
        "positive integer KV capacities in tokens, or - for an unknown replica, when RJ_ROUTE_AFFINITY_HORIZON_SOURCE=fill",
    )?;
    Ok(AffinityHorizonSource::Fill { capacity_tokens })
}

/// One positive token capacity, or `-` for unknown, broadcast or per upstream.
fn capacity_list(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
    upstreams: usize,
    reason: &'static str,
) -> Result<Vec<Option<u64>>, ConfigError> {
    let parsed = value_list(get, key)?
        .into_iter()
        .map(|value| match value.as_str() {
            "-" => Ok(None),
            raw => raw
                .parse::<u64>()
                .ok()
                .filter(|capacity| *capacity > 0)
                .map(Some)
                .ok_or(()),
        })
        .collect::<Result<Vec<_>, ()>>()
        .ok()
        .filter(|parsed| !parsed.is_empty())
        .ok_or_else(|| invalid(key, "<redacted>".to_owned(), reason))?;
    if parsed.len() == 1 {
        Ok(vec![parsed[0]; upstreams])
    } else if parsed.len() == upstreams {
        Ok(parsed)
    } else {
        Err(invalid(
            key,
            "<redacted>".to_owned(),
            "one value or one value per upstream",
        ))
    }
}

fn long_session_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstreams: usize,
) -> Result<LongSessionConfig, ConfigError> {
    const TOKENS: &str = "RJ_ROUTE_LONG_SESSION_TOKENS";
    const CAPACITY: &str = "RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS";
    const TTL: &str = "RJ_ROUTE_LONG_SESSION_TTL_SECONDS";
    let threshold_tokens = match get(TOKENS).filter(|value| !value.is_empty()) {
        None => 0,
        Some(raw) => raw
            .parse::<u64>()
            .map_err(|_| invalid(TOKENS, raw.clone(), "a non-negative integer"))?,
    };
    // Zero is the one-variable rollback: the capacity and TTL may stay
    // rendered while placement is off.
    if threshold_tokens == 0 {
        return Ok(LongSessionConfig::off());
    }
    let raw_ttl = get(TTL).filter(|value| !value.is_empty());
    let capacity_tokens = capacity_list(
        get,
        CAPACITY,
        upstreams,
        "positive integer KV capacities in tokens, or - for an unknown replica",
    )?;
    if capacity_tokens
        .iter()
        .flatten()
        .any(|capacity| *capacity < threshold_tokens)
    {
        return Err(invalid(
            CAPACITY,
            "<redacted>".to_owned(),
            "no smaller than RJ_ROUTE_LONG_SESSION_TOKENS",
        ));
    }
    let ttl_seconds = match raw_ttl {
        None => 1800,
        Some(raw) => raw
            .parse::<u64>()
            .ok()
            .filter(|value| (1..=MAX_AFFINITY_HORIZON_SECONDS).contains(value))
            .ok_or_else(|| invalid(TTL, raw.clone(), "a positive integer of at most one week"))?,
    };
    Ok(LongSessionConfig {
        threshold_tokens,
        capacity_tokens,
        ttl: Duration::from_secs(ttl_seconds),
    })
}

fn parsed_list<T: std::str::FromStr>(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
    reason: &'static str,
) -> Result<Vec<T>, ConfigError> {
    value_list(get, key)?
        .into_iter()
        .map(|value| {
            value
                .parse()
                .map_err(|_| invalid(key, "<redacted>".to_owned(), reason))
        })
        .collect()
}

fn normalized_absolute_path(raw: &str, max_bytes: usize) -> Option<PathBuf> {
    let path = Path::new(raw);
    if raw.is_empty()
        || raw.len() > max_bytes
        || !path.is_absolute()
        || path.components().any(|component| {
            matches!(
                component,
                Component::CurDir | Component::ParentDir | Component::Prefix(_)
            )
        })
    {
        return None;
    }
    Some(path.to_path_buf())
}

fn parse_group(raw: &str) -> Result<(u32, u32), ConfigError> {
    let Some((rank, index)) = raw.split_once(':') else {
        return Err(invalid(
            "RJ_SNAPSHOT_ROUTE_GROUPS",
            raw.to_owned(),
            "rank:index pairs",
        ));
    };
    if index.contains(':') {
        return Err(invalid(
            "RJ_SNAPSHOT_ROUTE_GROUPS",
            raw.to_owned(),
            "rank:index pairs",
        ));
    }
    let rank = rank.parse().map_err(|_| {
        invalid(
            "RJ_SNAPSHOT_ROUTE_GROUPS",
            raw.to_owned(),
            "rank:index pairs",
        )
    })?;
    let index = index.parse().map_err(|_| {
        invalid(
            "RJ_SNAPSHOT_ROUTE_GROUPS",
            raw.to_owned(),
            "rank:index pairs",
        )
    })?;
    Ok((rank, index))
}

fn tokenizer_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
) -> Result<TokenizerSettings, ConfigError> {
    let mode = match get("RJ_TOKENIZER_MODE").as_deref().unwrap_or("off") {
        "off" => TokenizerMode::Off,
        "remote-shadow" => TokenizerMode::RemoteShadow,
        "local-shadow" => TokenizerMode::LocalShadow,
        value => {
            return Err(invalid(
                "RJ_TOKENIZER_MODE",
                value.to_owned(),
                "off, remote-shadow, or local-shadow",
            ));
        }
    };
    let path = get("RJ_TOKENIZER_PATH").filter(|value| !value.is_empty());
    let sha256 = get("RJ_TOKENIZER_SHA256")
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase());
    let requested = get("RJ_TOKENIZER_PROFILE").unwrap_or_else(|| "deepseek-v4-r34".to_owned());
    let Some(profile) = crate::model::profile_for(&requested) else {
        return Err(invalid(
            "RJ_TOKENIZER_PROFILE",
            requested,
            "a registered model profile label",
        ));
    };
    let profile = profile.label();
    let chat_template_path = get("RJ_CHAT_TEMPLATE_PATH").filter(|value| !value.is_empty());
    let chat_template_sha256 = get("RJ_CHAT_TEMPLATE_SHA256")
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_lowercase());
    if chat_template_path.is_some() != chat_template_sha256.is_some() {
        return Err(invalid(
            "RJ_CHAT_TEMPLATE_SHA256",
            String::new(),
            "both RJ_CHAT_TEMPLATE_PATH and RJ_CHAT_TEMPLATE_SHA256, or neither",
        ));
    }
    if mode == TokenizerMode::LocalShadow {
        if path.is_none() {
            return Err(invalid(
                "RJ_TOKENIZER_PATH",
                String::new(),
                "a tokenizer.json path in local-shadow mode",
            ));
        }
        if sha256.is_none() {
            return Err(invalid(
                "RJ_TOKENIZER_SHA256",
                String::new(),
                "the expected 64-character tokenizer SHA-256 in local-shadow mode",
            ));
        }
    }
    if let Some(value) = &sha256
        && !valid_sha256(value)
    {
        return Err(invalid(
            "RJ_TOKENIZER_SHA256",
            value.clone(),
            "a 64-character hexadecimal SHA-256",
        ));
    }
    let min_bytes = parse(
        get,
        "RJ_TOKENIZER_MIN_BYTES",
        32 << 10,
        "a non-negative integer",
    )?;
    let max_bytes = positive(get, "RJ_TOKENIZER_MAX_BYTES", 2 << 20)?;
    if min_bytes > max_bytes {
        return Err(invalid(
            "RJ_TOKENIZER_MIN_BYTES",
            min_bytes.to_string(),
            "no greater than RJ_TOKENIZER_MAX_BYTES",
        ));
    }
    Ok(TokenizerSettings {
        mode,
        path,
        sha256,
        profile,
        chat_template_path,
        chat_template_sha256,
        min_bytes,
        max_bytes,
    })
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn parse<T: std::str::FromStr>(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
    fallback: T,
    reason: &'static str,
) -> Result<T, ConfigError> {
    let Some(value) = get(key).filter(|value| !value.is_empty()) else {
        return Ok(fallback);
    };
    value.parse().map_err(|_| invalid(key, value, reason))
}

/// Parses a listener `IP:port` setting, falling back to the documented
/// default. Hostnames are rejected on purpose: startup should bind exactly
/// the address the operator wrote, not whatever a resolver answers with.
fn listen_addr(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
    fallback: SocketAddr,
) -> Result<SocketAddr, ConfigError> {
    let Some(value) = get(key).filter(|value| !value.is_empty()) else {
        return Ok(fallback);
    };
    value
        .parse()
        .map_err(|_| invalid(key, value, "an IP:port listen address"))
}

fn positive(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
    fallback: usize,
) -> Result<usize, ConfigError> {
    let value = parse(get, key, fallback, "a positive integer")?;
    if value == 0 {
        return Err(invalid(key, value.to_string(), "a positive integer"));
    }
    Ok(value)
}

/// Largest data-parallel attention size a rank map may address.
const MAX_UPSTREAM_DP_RANK: u32 = 255;

fn upstream_dp_ranks(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstreams: &[Url],
) -> Result<Vec<Option<u32>>, ConfigError> {
    const KEY: &str = "RJ_UPSTREAM_DP_RANKS";
    let Some(raw) = get(KEY) else {
        return Ok(Vec::new());
    };
    let entries = raw.split(',').map(str::trim).collect::<Vec<_>>();
    if entries.len() != upstreams.len() {
        return Err(invalid(
            KEY,
            raw,
            "exactly one rank or - per RJ_UPSTREAM entry",
        ));
    }
    let mut ranks = Vec::with_capacity(entries.len());
    for entry in &entries {
        ranks.push(match *entry {
            "-" => None,
            value => match value.parse::<u32>() {
                Ok(rank) if rank <= MAX_UPSTREAM_DP_RANK => Some(rank),
                _ => return Err(invalid(KEY, raw, "each entry a rank 0-255 or -")),
            },
        });
    }
    // Two upstreams may share an engine URL only as different ranks of it.
    let mut seen = HashSet::new();
    for (url, rank) in upstreams.iter().zip(&ranks) {
        if !seen.insert((url.as_str(), *rank)) {
            return Err(invalid(KEY, raw, "each engine URL at most once per rank"));
        }
    }
    Ok(ranks)
}

fn bounded_positive(
    get: &mut impl FnMut(&str) -> Option<String>,
    key: &'static str,
    fallback: usize,
    maximum: usize,
) -> Result<usize, ConfigError> {
    let value = positive(get, key, fallback)?;
    if value > maximum {
        return Err(invalid(
            key,
            value.to_string(),
            "a bounded positive integer",
        ));
    }
    Ok(value)
}

fn invalid(key: &'static str, value: String, reason: &'static str) -> ConfigError {
    ConfigError::InvalidValue { key, value, reason }
}

/// Widens a bounds-checked seconds setting. Every caller has already been
/// clamped to [`MAX_IDLE_DRAIN_SECONDS`], so saturation is unreachable.
fn seconds_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Parses the idle-drain policy.
///
/// Draining is rejected outright on a single-upstream deployment: there is no
/// replica to fall back to, so the only reachable outcome would be parking the
/// engine that serves every request.
/// Parses the engine-parking actuator.
///
/// The actuator defaults to `sleep`, but that is not by itself a behaviour
/// change: it can only act once `RJ_IDLE_DRAIN_MODE` is `drain`, which is
/// still off by default.
///
/// `observe` is deliberately not rejected here even though it can never
/// actuate. Observe is the documented way to qualify the policy against real
/// traffic, and refusing to start on the default actuator would make the safe
/// mode the one that needs extra configuration. Actuation is gated at the
/// point of use instead.
fn engine_park_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    mode: IdleDrainMode,
    upstreams: usize,
) -> Result<EngineParkConfig, ConfigError> {
    let actuator = match get("RJ_IDLE_DRAIN_ACTUATOR").as_deref().unwrap_or("sleep") {
        "off" => ParkActuator::Off,
        "sleep" => ParkActuator::Sleep,
        value => {
            return Err(invalid(
                "RJ_IDLE_DRAIN_ACTUATOR",
                value.to_owned(),
                "off or sleep",
            ));
        }
    };
    let level = match get("RJ_IDLE_DRAIN_SLEEP_LEVEL").as_deref().unwrap_or("1") {
        "1" => SleepLevel::Offload,
        "2" => SleepLevel::Discard,
        value => {
            return Err(invalid(
                "RJ_IDLE_DRAIN_SLEEP_LEVEL",
                value.to_owned(),
                "1 (offload weights to host memory) or 2 (discard weights)",
            ));
        }
    };

    // Level-1 sleep moves weights into host RAM, so the number of replicas
    // parked at once bounds host memory rather than GPU memory. The warm floor
    // cannot express that: it counts replicas, and a fleet of small engines
    // has a very different host cost from one large engine.
    let max_parked = positive(get, "RJ_IDLE_DRAIN_MAX_PARKED", 1)?;
    // Bound the cap only where it can act. `drain` already requires two
    // replicas, so the default of one always fits; validating unconditionally
    // would instead reject every single-upstream deployment at startup for a
    // setting that can never be reached.
    if mode == IdleDrainMode::Drain && max_parked >= upstreams {
        return Err(invalid(
            "RJ_IDLE_DRAIN_MAX_PARKED",
            max_parked.to_string(),
            "fewer than the number of RJ_UPSTREAM replicas; something must stay warm",
        ));
    }

    Ok(EngineParkConfig {
        actuator,
        level,
        max_parked,
    })
}

fn idle_drain_settings(
    get: &mut impl FnMut(&str) -> Option<String>,
    upstreams: usize,
) -> Result<IdleDrainConfig, ConfigError> {
    let mode = match get("RJ_IDLE_DRAIN_MODE").as_deref().unwrap_or("off") {
        "off" => IdleDrainMode::Off,
        "observe" => IdleDrainMode::Observe,
        "drain" => IdleDrainMode::Drain,
        value => {
            return Err(invalid(
                "RJ_IDLE_DRAIN_MODE",
                value.to_owned(),
                "off, observe, or drain",
            ));
        }
    };
    if mode == IdleDrainMode::Drain && upstreams < 2 {
        return Err(invalid(
            "RJ_IDLE_DRAIN_MODE",
            "drain".to_owned(),
            "drain requires at least two RJ_UPSTREAM replicas",
        ));
    }

    let release = match get("RJ_IDLE_DRAIN_RELEASE")
        .as_deref()
        .unwrap_or("fleet-idle")
    {
        "fleet-idle" => IdleDrainRelease::FleetIdle,
        "utilization" => IdleDrainRelease::Utilization,
        value => {
            return Err(invalid(
                "RJ_IDLE_DRAIN_RELEASE",
                value.to_owned(),
                "fleet-idle or utilization",
            ));
        }
    };

    let idle_after_seconds = bounded_positive(
        get,
        "RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS",
        900,
        MAX_IDLE_DRAIN_SECONDS,
    )?;
    if idle_after_seconds < MIN_IDLE_DRAIN_IDLE_AFTER_SECONDS {
        return Err(invalid(
            "RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS",
            idle_after_seconds.to_string(),
            "at least 60; a shorter window parks engines between ordinary requests",
        ));
    }
    let cooldown_seconds = bounded_positive(
        get,
        "RJ_IDLE_DRAIN_COOLDOWN_SECONDS",
        300,
        MAX_IDLE_DRAIN_SECONDS,
    )?;
    let drain_grace_seconds = bounded_positive(
        get,
        "RJ_IDLE_DRAIN_GRACE_SECONDS",
        30,
        MAX_IDLE_DRAIN_SECONDS,
    )?;

    // A per-replica quiet window is measured against one replica while its
    // peers keep serving, so it does not carry the fleet-wide window's
    // "nothing happened anywhere" evidence. It is floored well above a request
    // gap for the same reason: a replica between two turns of one conversation
    // is not idle, it is waiting.
    let upstream_idle_after_seconds = bounded_positive(
        get,
        "RJ_IDLE_DRAIN_UPSTREAM_IDLE_AFTER_SECONDS",
        300,
        MAX_IDLE_DRAIN_SECONDS,
    )?;
    if release == IdleDrainRelease::Utilization
        && upstream_idle_after_seconds < MIN_IDLE_DRAIN_IDLE_AFTER_SECONDS
    {
        return Err(invalid(
            "RJ_IDLE_DRAIN_UPSTREAM_IDLE_AFTER_SECONDS",
            upstream_idle_after_seconds.to_string(),
            "at least 60; a shorter window parks a replica between conversation turns",
        ));
    }
    let resume_load_per_replica = positive(get, "RJ_IDLE_DRAIN_RESUME_LOAD_PER_REPLICA", 4)?;

    // The warm floor may equal the fleet size, which simply disables parking.
    // It may never be zero: something must stay warm to answer the next
    // request, and that invariant is the whole reason this policy is safe.
    let min_warm = positive(get, "RJ_IDLE_DRAIN_MIN_WARM", 1)?;
    if min_warm > upstreams {
        return Err(invalid(
            "RJ_IDLE_DRAIN_MIN_WARM",
            min_warm.to_string(),
            "at most the number of RJ_UPSTREAM replicas",
        ));
    }

    Ok(IdleDrainConfig {
        mode,
        release,
        idle_after: Duration::from_secs(seconds_to_u64(idle_after_seconds)),
        min_warm,
        cooldown: Duration::from_secs(seconds_to_u64(cooldown_seconds)),
        drain_grace: Duration::from_secs(seconds_to_u64(drain_grace_seconds)),
        upstream_idle_after: Duration::from_secs(seconds_to_u64(upstream_idle_after_seconds)),
        resume_load_per_replica,
    })
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs};

    use super::*;

    #[test]
    fn a_retired_ds4_setting_refuses_to_start() {
        // The rename is a hard cut, so a leftover DS4_ variable would be inert
        // and its setting would silently revert to the default. Refusing to
        // start is the only way an operator finds out.
        let error = reject_legacy_env(
            ["RJ_UPSTREAM", "DS4_ROUTE_ALPHA", "PATH", "DS4_AFFINITY"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect_err("a legacy setting must fail startup");
        let message = error.to_string();
        assert!(message.contains("DS4_AFFINITY"), "{message}");
        assert!(message.contains("DS4_ROUTE_ALPHA"), "{message}");
        assert!(!message.contains("RJ_UPSTREAM"), "{message}");
    }

    #[test]
    fn a_retired_md_setting_refuses_to_start() {
        // MD_ retired the same way DS4_ did. A compose overlay that still sets
        // MD_ROUTE_ALPHA would otherwise start a differently tuned proxy that
        // looks healthy, which is the failure this whole check exists to stop.
        let error = reject_legacy_env(
            ["RJ_UPSTREAM", "MD_ROUTE_ALPHA", "PATH", "MD_UPSTREAM"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect_err("a legacy setting must fail startup");
        let message = error.to_string();
        assert!(message.contains("MD_ROUTE_ALPHA"), "{message}");
        assert!(message.contains("MD_UPSTREAM"), "{message}");
        assert!(message.contains("RJ_"), "{message}");
        assert!(!message.contains("RJ_UPSTREAM"), "{message}");
    }

    #[test]
    fn both_retired_prefixes_are_reported_together() {
        let error = reject_legacy_env(
            ["DS4_AFFINITY", "MD_AFFINITY"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect_err("a legacy setting must fail startup");
        let message = error.to_string();
        assert!(message.contains("DS4_AFFINITY"), "{message}");
        assert!(message.contains("MD_AFFINITY"), "{message}");
    }

    #[test]
    fn an_environment_with_no_legacy_settings_starts() {
        reject_legacy_env(
            ["RJ_UPSTREAM", "PATH", "HOME"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("only RJ_ settings are present");
    }

    #[test]
    fn every_registered_model_profile_is_selectable() {
        for label in crate::model::profile_labels() {
            let config = two_upstreams(&[("RJ_TOKENIZER_PROFILE", label)])
                .unwrap_or_else(|error| panic!("profile {label} rejected: {error}"));
            assert_eq!(config.tokenizer_profile, label);
        }
    }

    #[test]
    fn an_unregistered_profile_is_rejected() {
        let error = two_upstreams(&[("RJ_TOKENIZER_PROFILE", "llama-9")])
            .expect_err("an unknown profile must not fall back to a default");
        assert!(error.to_string().contains("llama-9"), "{error}");
    }

    #[test]
    fn a_chat_template_needs_its_digest() {
        assert!(
            two_upstreams(&[("RJ_CHAT_TEMPLATE_PATH", "/tmp/tokenizer_config.json")]).is_err(),
            "an unpinned chat template silently changes token IDs"
        );
        assert!(
            two_upstreams(&[("RJ_CHAT_TEMPLATE_SHA256", "abc")]).is_err(),
            "a digest with no template is a misconfiguration"
        );
    }

    fn two_upstreams(extra: &[(&'static str, &'static str)]) -> Result<Config, ConfigError> {
        let overrides: HashMap<&str, &str> = extra.iter().copied().collect();
        Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://a:8000,http://b:8000".to_owned()),
            other => overrides.get(other).map(|value| (*value).to_owned()),
        })
    }

    #[test]
    fn listen_addresses_default_to_the_documented_ports() {
        let config = two_upstreams(&[]).expect("defaults must start");
        assert_eq!(config.api_addr, "0.0.0.0:8000".parse().unwrap());
        assert_eq!(config.metrics_addr, "0.0.0.0:9090".parse().unwrap());
    }

    #[test]
    fn listen_addresses_move_to_any_ip_and_port() {
        let config = two_upstreams(&[
            ("RJ_API_ADDR", "127.0.0.1:18000"),
            ("RJ_METRICS_ADDR", "127.0.0.1:19090"),
        ])
        .expect("valid listen addresses must start");
        assert_eq!(config.api_addr, "127.0.0.1:18000".parse().unwrap());
        assert_eq!(config.metrics_addr, "127.0.0.1:19090".parse().unwrap());
    }

    #[test]
    fn an_invalid_listen_address_refuses_to_start() {
        for (key, value) in [
            ("RJ_API_ADDR", "localhost:8000"),
            ("RJ_API_ADDR", "0.0.0.0"),
            ("RJ_API_ADDR", "0.0.0.0:not-a-port"),
            ("RJ_METRICS_ADDR", "10.0.0.1:99999"),
            ("RJ_METRICS_ADDR", "nope"),
        ] {
            let error = two_upstreams(&[(key, value)])
                .expect_err("an invalid listen address must fail startup");
            let message = error.to_string();
            assert!(message.contains(key), "{message}");
            assert!(message.contains(value), "{message}");
        }
    }

    #[test]
    fn an_empty_listen_address_falls_back_to_the_default() {
        let config = two_upstreams(&[("RJ_API_ADDR", ""), ("RJ_METRICS_ADDR", "")])
            .expect("an empty value must not fail startup");
        assert_eq!(config.api_addr, "0.0.0.0:8000".parse().unwrap());
        assert_eq!(config.metrics_addr, "0.0.0.0:9090".parse().unwrap());
    }

    #[test]
    fn affinity_basis_defaults_to_absolute_and_others_need_prefix_routing() {
        assert_eq!(
            two_upstreams(&[]).unwrap().route_affinity_basis,
            AffinityBasis::Absolute
        );
        assert_eq!(
            two_upstreams(&[("RJ_ROUTE_AFFINITY_BASIS", "marginal")])
                .unwrap()
                .route_affinity_basis,
            AffinityBasis::Marginal
        );
        assert_eq!(
            two_upstreams(&[("RJ_ROUTE_AFFINITY_BASIS", "relative")])
                .unwrap()
                .route_affinity_basis,
            AffinityBasis::Relative
        );
        assert!(two_upstreams(&[("RJ_ROUTE_AFFINITY_BASIS", "leader")]).is_err());
        for basis in ["marginal", "relative"] {
            assert!(
                two_upstreams(&[("RJ_ROUTE_AFFINITY_BASIS", basis), ("RJ_AFFINITY", "load")])
                    .is_err(),
                "load routing scores no prefix, so a basis has nothing to change"
            );
        }
        assert!(
            two_upstreams(&[
                ("RJ_ROUTE_AFFINITY_BASIS", "absolute"),
                ("RJ_AFFINITY", "load"),
            ])
            .is_ok()
        );
    }

    #[test]
    fn affinity_groups_follow_model_and_api_ownership() {
        assert_eq!(two_upstreams(&[]).unwrap().route_affinity_groups(), [0, 0]);
        let values = HashMap::from([
            (
                "RJ_UPSTREAM",
                "http://q:8000,http://g1:8000,http://g2:8000,http://s:8000",
            ),
            ("RJ_UPSTREAM_MODELS", "qwen,glm,glm,glm"),
            ("RJ_UPSTREAM_APIS", "openai,openai,openai,systemone"),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.route_affinity_groups(), [0, 1, 1, 2]);
    }

    #[test]
    fn upstream_model_ownership_is_explicit_dense_and_bounded() {
        let legacy = two_upstreams(&[]).unwrap();
        assert!(legacy.upstream_models.is_empty());

        let mapped =
            two_upstreams(&[("RJ_UPSTREAM_MODELS", "qwen3.8-flash-next, glm-5.3-flash")]).unwrap();
        assert_eq!(
            mapped.upstream_models,
            ["qwen3.8-flash-next", "glm-5.3-flash"]
        );

        for invalid_models in [
            "qwen3.8-flash-next",
            "qwen3.8-flash-next,",
            "qwen3.8-flash-next,glm-5.3-flash,third",
            "qwen3.8-flash-next,glm\n5.3-flash",
        ] {
            let error = two_upstreams(&[("RJ_UPSTREAM_MODELS", invalid_models)])
                .expect_err("an ambiguous model ownership map must fail startup");
            assert!(
                matches!(
                    error,
                    ConfigError::InvalidValue {
                        key: "RJ_UPSTREAM_MODELS",
                        ..
                    }
                ),
                "{invalid_models:?}: {error}"
            );
        }
    }

    #[test]
    fn model_aliases_require_unique_names_and_canonical_targets() {
        let config = two_upstreams(&[
            ("RJ_UPSTREAM_MODELS", "glm,uncensored"),
            ("RJ_MODEL_ALIASES", "qwen=glm,old=glm"),
        ])
        .unwrap();
        assert_eq!(config.model_aliases["qwen"], "glm");
        for aliases in [
            "",
            "qwen",
            "qwen=missing",
            "glm=uncensored",
            "qwen=glm,qwen=uncensored",
            "qwen=glm,old=qwen",
            "=glm",
            "qwen\n=glm",
        ] {
            assert!(
                two_upstreams(&[
                    ("RJ_UPSTREAM_MODELS", "glm,uncensored"),
                    ("RJ_MODEL_ALIASES", aliases)
                ])
                .is_err(),
                "{aliases:?}"
            );
        }
        assert!(two_upstreams(&[("RJ_MODEL_ALIASES", "qwen=glm")]).is_err());
    }

    #[test]
    fn upstream_model_ownership_allows_replicas_of_the_same_model() {
        let config = two_upstreams(&[("RJ_UPSTREAM_MODELS", "model-a,model-a")]).unwrap();
        assert_eq!(config.upstream_models, ["model-a", "model-a"]);
    }

    fn live_shape(extra: &[(&'static str, &'static str)]) -> Result<Config, ConfigError> {
        let overrides: HashMap<&str, &str> = extra.iter().copied().collect();
        Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some(
                "http://qwen38flashnext-a:8000,http://glm53sm120-b:8000,\
                 http://glm53sm120-c:8000,http://kev-small:8009"
                    .to_owned(),
            ),
            "RJ_UPSTREAM_MODELS" => {
                Some("qwen3.8-flash-next,glm-5.3-flash,glm-5.3-flash,kev-latest".to_owned())
            }
            "RJ_UPSTREAM_APIS" => Some("openai,openai,openai,systemone".to_owned()),
            other => overrides.get(other).map(|value| (*value).to_owned()),
        })
    }

    fn assert_invalid(result: Result<Config, ConfigError>, expected: &str, case: &str) {
        match result {
            Err(ConfigError::InvalidValue { key, .. }) => assert_eq!(key, expected, "{case}"),
            other => panic!("{case}: expected {expected} rejection, got {other:?}"),
        }
    }

    #[test]
    fn long_session_placement_is_off_by_default_and_parses_capacities() {
        let off = live_shape(&[]).unwrap();
        assert!(!off.route_long_session.enabled());

        let on = live_shape(&[
            ("RJ_ROUTE_LONG_SESSION_TOKENS", "100000"),
            ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "-,500000,500000,-"),
            ("RJ_ROUTE_LONG_SESSION_TTL_SECONDS", "600"),
        ])
        .unwrap();
        assert_eq!(on.route_long_session.threshold_tokens, 100_000);
        assert_eq!(
            on.route_long_session.capacity_tokens,
            [None, Some(500_000), Some(500_000), None]
        );
        assert_eq!(on.route_long_session.ttl, Duration::from_mins(10));

        let broadcast = live_shape(&[
            ("RJ_ROUTE_LONG_SESSION_TOKENS", "100000"),
            ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "500000"),
        ])
        .unwrap();
        assert_eq!(
            broadcast.route_long_session.capacity_tokens,
            [Some(500_000); 4]
        );
        assert_eq!(broadcast.route_long_session.ttl, Duration::from_mins(30));

        let rolled_back = live_shape(&[
            ("RJ_ROUTE_LONG_SESSION_TOKENS", "0"),
            ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "500000"),
        ])
        .unwrap();
        assert!(!rolled_back.route_long_session.enabled());

        for (case, extra, key) in [
            (
                "threshold without capacity",
                vec![("RJ_ROUTE_LONG_SESSION_TOKENS", "100000")],
                "RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS",
            ),
            (
                "capacity below threshold",
                vec![
                    ("RJ_ROUTE_LONG_SESSION_TOKENS", "100000"),
                    ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "50000"),
                ],
                "RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS",
            ),
            (
                "wrong cardinality",
                vec![
                    ("RJ_ROUTE_LONG_SESSION_TOKENS", "100000"),
                    ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "500000,500000"),
                ],
                "RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS",
            ),
            (
                "zero ttl",
                vec![
                    ("RJ_ROUTE_LONG_SESSION_TOKENS", "100000"),
                    ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "500000"),
                    ("RJ_ROUTE_LONG_SESSION_TTL_SECONDS", "0"),
                ],
                "RJ_ROUTE_LONG_SESSION_TTL_SECONDS",
            ),
        ] {
            assert_invalid(live_shape(&extra), key, case);
        }
    }

    #[test]
    fn long_prompt_lane_is_off_by_default_and_parses_the_live_shape() {
        let off = live_shape(&[]).unwrap();
        assert_eq!(off.route_long_prompt_bytes, 0);
        assert!(off.route_long_prompt_upstreams.is_empty());

        let lane = live_shape(&[
            ("RJ_ROUTE_LONG_PROMPT_BYTES", "600000"),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-, -, lane, -"),
        ])
        .unwrap();
        assert_eq!(lane.route_long_prompt_bytes, 600_000);
        assert_eq!(
            lane.route_long_prompt_upstreams,
            [false, false, true, false]
        );
        assert_eq!(
            lane.route_long_prompt_sharing,
            LongPromptLaneSharing::Shared
        );
        assert_eq!(off.route_long_prompt_sharing, LongPromptLaneSharing::Shared);

        // An explicit zero is the rollback flip: the list stays validated but
        // the lane is inert.
        let rolled_back = live_shape(&[
            ("RJ_ROUTE_LONG_PROMPT_BYTES", "0"),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,lane,-"),
        ])
        .unwrap();
        assert_eq!(rolled_back.route_long_prompt_bytes, 0);
        assert!(rolled_back.route_long_prompt_upstreams.is_empty());
        assert_invalid(
            live_shape(&[
                ("RJ_ROUTE_LONG_PROMPT_BYTES", "0"),
                ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,lane"),
            ]),
            "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
            "zero still validates the list",
        );

        // Empty values are unset, matching every other setting.
        let empty = live_shape(&[
            ("RJ_ROUTE_LONG_PROMPT_BYTES", ""),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", ""),
        ])
        .unwrap();
        assert_eq!(empty.route_long_prompt_bytes, 0);
        assert!(empty.route_long_prompt_upstreams.is_empty());
    }

    #[test]
    fn long_prompt_short_sharing_parses_and_validates() {
        for (short, expected) in [
            ("shared", LongPromptLaneSharing::Shared),
            ("exclusive", LongPromptLaneSharing::Exclusive),
        ] {
            let values = [
                ("RJ_ROUTE_LONG_PROMPT_BYTES", "600000"),
                ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,lane,-"),
                ("RJ_ROUTE_LONG_PROMPT_SHORT", short),
            ];
            assert_eq!(
                live_shape(&values).unwrap().route_long_prompt_sharing,
                expected,
                "{short}"
            );
        }

        let rolled_back_exclusive = live_shape(&[
            ("RJ_ROUTE_LONG_PROMPT_BYTES", "0"),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,lane,-"),
            ("RJ_ROUTE_LONG_PROMPT_SHORT", "exclusive"),
        ])
        .unwrap();
        assert_eq!(
            rolled_back_exclusive.route_long_prompt_sharing,
            LongPromptLaneSharing::Shared,
            "the rollback flip also disables exclusion"
        );
        for (value, with_lane, case) in [
            ("always", true, "unknown mode"),
            ("avoid", true, "the withdrawn avoid mode"),
            ("exclusive", false, "without lane members"),
        ] {
            let mut extra = vec![("RJ_ROUTE_LONG_PROMPT_SHORT", value)];
            if with_lane {
                extra.push(("RJ_ROUTE_LONG_PROMPT_BYTES", "600000"));
                extra.push(("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,lane,-"));
            }
            assert_invalid(live_shape(&extra), "RJ_ROUTE_LONG_PROMPT_SHORT", case);
        }
    }

    #[test]
    fn long_prompt_lane_rejects_partial_or_ambiguous_configuration() {
        for (bytes, upstreams, key, case) in [
            (
                Some("600000"),
                None,
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "threshold without lanes",
            ),
            (
                None,
                Some("-,-,lane,-"),
                "RJ_ROUTE_LONG_PROMPT_BYTES",
                "lanes without threshold",
            ),
            (
                Some("600000"),
                Some("-,lane,-"),
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "too few entries",
            ),
            (
                Some("600000"),
                Some("-,-,lane,-,-"),
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "too many entries",
            ),
            (
                Some("600000"),
                Some("-,,lane,-"),
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "sparse entry",
            ),
            (
                Some("600000"),
                Some("-,-,true,-"),
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "unknown token",
            ),
            (
                Some("600000"),
                Some("-,-,-,-"),
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "no lane member",
            ),
            (
                Some("600000"),
                Some("-,-,-,lane"),
                "RJ_ROUTE_LONG_PROMPT_UPSTREAMS",
                "lane on a systemone upstream",
            ),
            (
                Some("-1"),
                Some("-,-,lane,-"),
                "RJ_ROUTE_LONG_PROMPT_BYTES",
                "negative threshold",
            ),
            (
                Some("600k"),
                Some("-,-,lane,-"),
                "RJ_ROUTE_LONG_PROMPT_BYTES",
                "non-numeric threshold",
            ),
        ] {
            let mut extra = Vec::new();
            if let Some(bytes) = bytes {
                extra.push(("RJ_ROUTE_LONG_PROMPT_BYTES", bytes));
            }
            if let Some(upstreams) = upstreams {
                extra.push(("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", upstreams));
            }
            assert_invalid(live_shape(&extra), key, case);
        }
    }

    #[test]
    fn upstream_api_profiles_are_dense_typed_and_default_to_openai() {
        let legacy = two_upstreams(&[]).unwrap();
        assert_eq!(
            legacy.upstream_api_profiles,
            [UpstreamApiProfile::OpenAi, UpstreamApiProfile::OpenAi]
        );

        let mixed = two_upstreams(&[("RJ_UPSTREAM_APIS", "openai, systemone")]).unwrap();
        assert_eq!(
            mixed.upstream_api_profiles,
            [UpstreamApiProfile::OpenAi, UpstreamApiProfile::SystemOne]
        );

        for invalid_profiles in ["openai", "openai,", "openai,jev", "openai,systemone,openai"] {
            let error = two_upstreams(&[("RJ_UPSTREAM_APIS", invalid_profiles)])
                .expect_err("an ambiguous API ownership map must fail startup");
            assert!(
                matches!(
                    error,
                    ConfigError::InvalidValue {
                        key: "RJ_UPSTREAM_APIS",
                        ..
                    }
                ),
                "{invalid_profiles:?}: {error}"
            );
        }
    }

    /// The seconds-suffixed names are the deployment contract. A half-finished
    /// rename that left a millisecond alias in place would silently apply a
    /// value a thousand times too small, so the old names must be inert.
    #[test]
    fn the_release_trigger_defaults_to_fleet_idle() {
        // Utilization trades burst headroom and cache residency for power.
        // Fleet idleness cannot make serving worse, so it stays the default
        // and utilization is opted into per deployment.
        let config = two_upstreams(&[]).unwrap();
        assert_eq!(config.idle_drain.release, IdleDrainRelease::FleetIdle);
        assert_eq!(
            config.idle_drain.upstream_idle_after,
            Duration::from_mins(5)
        );
        assert_eq!(config.idle_drain.resume_load_per_replica, 4);
    }

    #[test]
    fn utilization_release_rejects_a_quiet_window_shorter_than_a_conversation_gap() {
        let error = two_upstreams(&[
            ("RJ_IDLE_DRAIN_RELEASE", "utilization"),
            ("RJ_IDLE_DRAIN_UPSTREAM_IDLE_AFTER_SECONDS", "30"),
        ])
        .unwrap_err();
        assert!(
            format!("{error}").contains("RJ_IDLE_DRAIN_UPSTREAM_IDLE_AFTER_SECONDS"),
            "{error}"
        );
        let ok = two_upstreams(&[
            ("RJ_IDLE_DRAIN_RELEASE", "utilization"),
            ("RJ_IDLE_DRAIN_UPSTREAM_IDLE_AFTER_SECONDS", "600"),
        ])
        .unwrap();
        assert_eq!(ok.idle_drain.release, IdleDrainRelease::Utilization);
        assert_eq!(ok.idle_drain.upstream_idle_after, Duration::from_mins(10));
    }

    #[test]
    fn an_unknown_release_trigger_is_rejected_at_startup() {
        assert!(two_upstreams(&[("RJ_IDLE_DRAIN_RELEASE", "aggressive")]).is_err());
    }

    #[test]
    fn the_park_actuator_defaults_to_sleep_but_cannot_act_until_drain_mode() {
        // Default-on is safe because the actuator is gated by the drain mode,
        // which is itself off by default. A deployment that never enables
        // idle drain is unaffected by this setting existing.
        let config = two_upstreams(&[]).unwrap();
        assert_eq!(config.engine_park.actuator, ParkActuator::Sleep);
        assert_eq!(config.engine_park.level, SleepLevel::Offload);
        assert_eq!(config.engine_park.max_parked, 1);
        assert_eq!(config.idle_drain.mode, IdleDrainMode::Off);
    }

    #[test]
    fn observe_mode_starts_with_the_default_actuator_rather_than_refusing() {
        // Observe is the documented qualification path. Rejecting it on the
        // default actuator would make the safe mode the one needing extra
        // configuration.
        let config = two_upstreams(&[("RJ_IDLE_DRAIN_MODE", "observe")]).unwrap();
        assert_eq!(config.idle_drain.mode, IdleDrainMode::Observe);
        assert_eq!(config.engine_park.actuator, ParkActuator::Sleep);
    }

    #[test]
    fn a_single_upstream_deployment_still_starts_on_the_default_cap() {
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://only:8000".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(config.engine_park.max_parked, 1);
    }

    #[test]
    fn the_park_cap_must_leave_a_replica_warm_once_draining_is_enforced() {
        let error = two_upstreams(&[
            ("RJ_IDLE_DRAIN_MODE", "drain"),
            ("RJ_IDLE_DRAIN_MAX_PARKED", "2"),
        ])
        .unwrap_err();
        assert!(
            format!("{error}").contains("RJ_IDLE_DRAIN_MAX_PARKED"),
            "{error}"
        );
    }

    #[test]
    fn unknown_actuator_and_sleep_level_values_are_rejected_at_startup() {
        assert!(two_upstreams(&[("RJ_IDLE_DRAIN_ACTUATOR", "stop")]).is_err());
        assert!(two_upstreams(&[("RJ_IDLE_DRAIN_SLEEP_LEVEL", "3")]).is_err());
        let discard = two_upstreams(&[("RJ_IDLE_DRAIN_SLEEP_LEVEL", "2")]).unwrap();
        assert_eq!(discard.engine_park.level, SleepLevel::Discard);
        let off = two_upstreams(&[("RJ_IDLE_DRAIN_ACTUATOR", "off")]).unwrap();
        assert_eq!(off.engine_park.actuator, ParkActuator::Off);
    }

    #[test]
    fn idle_drain_reads_seconds_keys_and_ignores_millisecond_names() {
        let config = two_upstreams(&[
            ("RJ_IDLE_DRAIN_MODE", "drain"),
            ("RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS", "1200"),
            // Stale millisecond spellings must be ignored entirely.
            ("RJ_IDLE_DRAIN_IDLE_AFTER_MS", "1"),
            ("RJ_IDLE_DRAIN_COOLDOWN_MS", "1"),
            ("RJ_IDLE_DRAIN_GRACE_MS", "1"),
            ("RJ_IDLE_DRAIN_INTERVAL_MS", "1"),
        ])
        .unwrap();
        assert_eq!(config.idle_drain.idle_after, Duration::from_mins(20));
        assert_eq!(config.idle_drain.cooldown, Duration::from_mins(5));
        assert_eq!(config.idle_drain.drain_grace, Duration::from_secs(30));
        assert_eq!(config.idle_drain_interval_seconds, 15);
    }

    #[test]
    fn idle_drain_defaults_to_off() {
        let config = Config::from_lookup(|_| None).unwrap();
        assert_eq!(config.idle_drain.mode, IdleDrainMode::Off);
        assert!(!config.idle_drain.mode.enabled());
        assert_eq!(config.idle_drain.min_warm, 1);
        assert_eq!(config.idle_drain.idle_after, Duration::from_mins(15));
        assert_eq!(config.idle_drain_interval_seconds, 15);
    }

    #[test]
    fn idle_drain_rejects_draining_a_single_upstream_deployment() {
        let error = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://only:8000".to_owned()),
            "RJ_IDLE_DRAIN_MODE" => Some("drain".to_owned()),
            _ => None,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_IDLE_DRAIN_MODE",
                ..
            }
        ));
    }

    #[test]
    fn idle_drain_observe_is_allowed_on_a_single_upstream() {
        // Observing cannot fence anything, so it is safe to qualify anywhere.
        let config = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://only:8000".to_owned()),
            "RJ_IDLE_DRAIN_MODE" => Some("observe".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(config.idle_drain.mode, IdleDrainMode::Observe);
    }

    #[test]
    fn idle_drain_rejects_an_unknown_mode() {
        let error = two_upstreams(&[("RJ_IDLE_DRAIN_MODE", "stop")]).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_IDLE_DRAIN_MODE",
                ..
            }
        ));
    }

    #[test]
    fn idle_drain_rejects_a_window_short_enough_to_park_between_requests() {
        let error = two_upstreams(&[
            ("RJ_IDLE_DRAIN_MODE", "drain"),
            ("RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS", "5"),
        ])
        .unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS",
                ..
            }
        ));
    }

    #[test]
    fn idle_drain_rejects_a_zero_or_oversized_warm_floor() {
        let zero = two_upstreams(&[
            ("RJ_IDLE_DRAIN_MODE", "drain"),
            ("RJ_IDLE_DRAIN_MIN_WARM", "0"),
        ])
        .unwrap_err();
        assert!(matches!(
            zero,
            ConfigError::InvalidValue {
                key: "RJ_IDLE_DRAIN_MIN_WARM",
                ..
            }
        ));
        let oversized = two_upstreams(&[
            ("RJ_IDLE_DRAIN_MODE", "drain"),
            ("RJ_IDLE_DRAIN_MIN_WARM", "3"),
        ])
        .unwrap_err();
        assert!(matches!(
            oversized,
            ConfigError::InvalidValue {
                key: "RJ_IDLE_DRAIN_MIN_WARM",
                ..
            }
        ));
    }

    #[test]
    fn idle_drain_accepts_a_tuned_two_engine_policy() {
        let config = two_upstreams(&[
            ("RJ_IDLE_DRAIN_MODE", "drain"),
            ("RJ_IDLE_DRAIN_IDLE_AFTER_SECONDS", "600"),
            ("RJ_IDLE_DRAIN_COOLDOWN_SECONDS", "120"),
            ("RJ_IDLE_DRAIN_GRACE_SECONDS", "45"),
            ("RJ_IDLE_DRAIN_MIN_WARM", "1"),
            ("RJ_IDLE_DRAIN_INTERVAL_SECONDS", "30"),
        ])
        .unwrap();
        assert_eq!(config.idle_drain.mode, IdleDrainMode::Drain);
        assert_eq!(config.idle_drain.idle_after, Duration::from_mins(10));
        assert_eq!(config.idle_drain.cooldown, Duration::from_mins(2));
        assert_eq!(config.idle_drain.drain_grace, Duration::from_secs(45));
        assert_eq!(config.idle_drain_interval_seconds, 30);
    }

    #[test]
    fn idle_drain_rejects_an_evaluation_interval_outside_its_bounds() {
        for value in ["0", "600"] {
            let error = two_upstreams(&[
                ("RJ_IDLE_DRAIN_MODE", "drain"),
                ("RJ_IDLE_DRAIN_INTERVAL_SECONDS", value),
            ])
            .unwrap_err();
            assert!(matches!(
                error,
                ConfigError::InvalidValue {
                    key: "RJ_IDLE_DRAIN_INTERVAL_SECONDS",
                    ..
                }
            ));
        }
    }

    fn topology_file(name: &str, contents: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ramjet-topology-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn topology_file_describes_the_fleet_by_node() {
        let path = topology_file(
            "fleet.json",
            r#"{"nodes": [
                {"name": "h200-01", "replicas": [
                    {"url": "http://10.0.0.11:8070", "model": "glm-5.3"},
                    {"url": "http://10.0.0.11:8071", "model": "glm-5.3"}]},
                {"name": "h200-02", "replicas": [
                    {"url": "http://10.0.0.12:8070", "model": "glm-5.3"}]}]}"#,
        );
        let path = path.to_str().unwrap().to_owned();
        let values = HashMap::from([
            ("RJ_TOPOLOGY_FILE", path.clone()),
            ("RJ_ROUTE_AFFINITY_BASIS", "relative".to_owned()),
        ]);
        let config = Config::from_lookup(|key| values.get(key).cloned()).unwrap();
        assert_eq!(config.upstreams.len(), 3);
        assert_eq!(config.upstreams[2].as_str(), "http://10.0.0.12:8070/");
        assert_eq!(config.upstream_models, ["glm-5.3", "glm-5.3", "glm-5.3"]);
        assert_eq!(
            config.upstream_nodes.as_deref(),
            Some(
                &[
                    "h200-01".to_owned(),
                    "h200-01".to_owned(),
                    "h200-02".to_owned()
                ][..]
            )
        );
        assert_eq!(config.upstream_node(2), "h200-02");
        assert_eq!(config.route_affinity_groups(), [0, 0, 0]);

        // A second source for a list the file owns is refused, not merged.
        let values = HashMap::from([
            ("RJ_TOPOLOGY_FILE", path),
            ("RJ_UPSTREAM", "http://other:8000".to_owned()),
        ]);
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).cloned()),
            Err(ConfigError::InvalidValue {
                key: "RJ_UPSTREAM",
                ..
            })
        ));
        let values = HashMap::from([("RJ_TOPOLOGY_FILE", "/nonexistent/fleet.json".to_owned())]);
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).cloned()),
            Err(ConfigError::Topology(_))
        ));
    }

    #[test]
    fn without_a_topology_each_upstream_is_named_by_its_host() {
        let config = two_upstreams(&[]).unwrap();
        assert_eq!(config.upstream_nodes, None);
        for (index, url) in config.upstreams.iter().enumerate() {
            assert_eq!(config.upstream_node(index), url.host_str().unwrap());
        }
    }

    #[test]
    fn dp_rank_map_is_dense_bounded_and_unique_per_engine() {
        let with = |ranks: &str| {
            let values = HashMap::from([
                ("RJ_UPSTREAM", "http://e:8000,http://e:8000,http://f:8000"),
                ("RJ_UPSTREAM_DP_RANKS", ranks),
            ]);
            Config::from_lookup(|key| values.get(key).map(ToString::to_string))
        };
        let config = with("0,1,-").unwrap();
        assert_eq!(config.upstream_dp_ranks, [Some(0), Some(1), None]);
        assert_eq!(config.upstream_label(1), "http://e:8000#dp1");
        assert_eq!(config.upstream_label(2), "http://f:8000");
        for invalid in ["0,1", "0,0,-", "0,256,-", "0,x,-"] {
            assert!(
                matches!(
                    with(invalid),
                    Err(ConfigError::InvalidValue {
                        key: "RJ_UPSTREAM_DP_RANKS",
                        ..
                    })
                ),
                "{invalid}"
            );
        }
        assert!(two_upstreams(&[]).unwrap().upstream_dp_ranks.is_empty());
    }

    #[test]
    fn rank_probe_is_off_by_default_and_validated() {
        let defaults = Config::from_lookup(|_| None).unwrap();
        assert_eq!(defaults.upstream_rank_probe_timeout_ms, None);
        let values = HashMap::from([
            ("RJ_UPSTREAM_RANK_PROBE", "on"),
            ("RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS", "5000"),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.upstream_rank_probe_timeout_ms, Some(5_000));
        assert_eq!(config.upstream_rank_probe_scope, RankProbeScope::DpRanks);
        assert_eq!(defaults.upstream_rank_probe_scope, RankProbeScope::DpRanks);
        let values = HashMap::from([("RJ_UPSTREAM_RANK_PROBE", "all")]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.upstream_rank_probe_timeout_ms, Some(20_000));
        assert_eq!(config.upstream_rank_probe_scope, RankProbeScope::All);
        for (key, value) in [
            ("RJ_UPSTREAM_RANK_PROBE", "yes"),
            ("RJ_UPSTREAM_RANK_PROBE_TIMEOUT_MS", "0"),
        ] {
            let values = HashMap::from([(key, value)]);
            assert!(Config::from_lookup(|k| values.get(k).map(ToString::to_string)).is_err());
        }
    }

    #[test]
    fn cross_node_dispatch_bounds_are_validated() {
        for (key, invalid) in [
            ("RJ_UPSTREAM_CONNECT_TIMEOUT_MS", "0"),
            ("RJ_UPSTREAM_CONNECT_TIMEOUT_MS", "300001"),
            ("RJ_ROUTE_MAX_ATTEMPTS", "0"),
            ("RJ_ROUTE_MAX_ATTEMPTS", "65"),
            ("RJ_ROUTE_MAX_ATTEMPTS", "all"),
        ] {
            let values = HashMap::from([(key, invalid)]);
            assert!(
                matches!(
                    Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
                    Err(ConfigError::InvalidValue { key: found, .. }) if found == key
                ),
                "{key}={invalid}"
            );
        }
        let defaults = Config::from_lookup(|_| None).unwrap();
        assert_eq!(defaults.upstream_connect_timeout_ms, 30_000);
        assert_eq!(defaults.route_max_attempts, None);
        let values = HashMap::from([
            ("RJ_UPSTREAM_CONNECT_TIMEOUT_MS", "2000"),
            ("RJ_ROUTE_MAX_ATTEMPTS", "3"),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.upstream_connect_timeout_ms, 2_000);
        assert_eq!(config.route_max_attempts, Some(3));
    }

    #[test]
    fn upstream_pool_idle_timeout_is_bounded() {
        for invalid in ["0", "300001"] {
            let values = HashMap::from([("RJ_UPSTREAM_POOL_IDLE_TIMEOUT_MS", invalid)]);
            assert!(matches!(
                Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
                Err(ConfigError::InvalidValue {
                    key: "RJ_UPSTREAM_POOL_IDLE_TIMEOUT_MS",
                    ..
                })
            ));
        }
        let values = HashMap::from([("RJ_UPSTREAM_POOL_IDLE_TIMEOUT_MS", "2500")]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.upstream_pool_idle_timeout_ms, 2_500);
    }

    #[test]
    fn defaults_match_go_contract() {
        let config = Config::from_lookup(|_| None).unwrap();
        assert_eq!(config.upstreams[0].as_str(), "http://ds4-flash:8000/");
        assert_eq!(config.api_profile, ApiProfile::OpenAi);
        assert_eq!(config.decision_state_affinity_capacity, 100_000);
        assert_eq!(config.upstream_admission_mode, UpstreamAdmissionMode::Http);
        assert_eq!(config.upstream_admission_timeout_ms, 5_000);
        assert_eq!(config.upstream_pool_idle_timeout_ms, 4_000);
        assert_eq!(config.upstream_warmup_mode, WarmupAdmissionMode::Off);
        assert_eq!(config.upstream_warmup_consecutive_successes, 3);
        assert_eq!(config.upstream_warmup_stable_seconds, 30);
        assert_eq!(config.dspark_guard_mode, DsparkGuardMode::Off);
        assert_eq!(config.dspark_guard_interval_ms, 5_000);
        assert_eq!(config.dspark_guard_consecutive_windows, 3);
        assert_eq!(config.dspark_guard_min_proposed_tokens, 256);
        assert_eq!(config.dspark_guard_expected_positions, 5);
        assert!(config.dspark_guard_state_path.is_none());
        assert_eq!(config.dspark_guard_state_owner_uid, 0);
        assert_eq!(config.dspark_guard_state_group_gid, 0);
        assert!((config.route_alpha - 4.0).abs() < f64::EPSILON);
        assert_eq!(config.route_chunk_bytes, 2_048);
        assert_eq!(config.route_max_prefix_bytes, 2 << 20);
        assert_eq!(config.route_max_overlap_blocks, 32);
        assert_eq!(config.route_load_unit_bytes, 32 << 10);
        assert_eq!(config.route_max_load_units, 8);
        assert!(!config.route_phase_aware_load);
        assert_eq!(config.route_decode_load_unit_tokens, 0);
        assert_eq!(config.route_decode_max_load_units, 4);
        assert!(!config.route_projected_load);
        assert_eq!(config.route_speculation_mode, SpeculationRouteMode::Off);
        assert_eq!(
            config.route_speculation_profiles,
            [SpeculationProfile::Standard]
        );
        assert_eq!(
            config.route_prefix_single_flight_mode,
            PrefixSingleFlightMode::Off
        );
        assert_eq!(config.route_prefix_single_flight_min_blocks, 8);
        assert_eq!(config.route_prefix_single_flight_capacity, 1_024);
        assert_eq!(config.route_prefix_single_flight_max_load_delta, 1);
        assert_eq!(config.affinity, Affinity::Prefix);
        assert_eq!(config.route_affinity_horizon, AffinityHorizonConfig::off());
        assert_eq!(config.session_affinity_mode, SessionAffinityMode::Off);
        assert!(config.session_affinity_key.is_none());
        assert_eq!(config.session_affinity_bonus_blocks, 4);
        assert_eq!(config.session_affinity_max_load_delta, 0);
        assert!(!config.route_journal);
        assert_eq!(config.tokenizer_mode, TokenizerMode::Off);
        assert!(config.tokenizer_path.is_none());
        assert!(config.tokenizer_sha256.is_none());
        assert_eq!(config.tokenizer_profile, "deepseek-v4-r34");
        assert_eq!(config.tokenizer_min_bytes, 32 << 10);
        assert_eq!(config.tokenizer_max_bytes, 2 << 20);
        assert_eq!(config.tokenizer_workers, 1);
        assert_eq!(config.tokenizer_queue_capacity, 8);
        assert_eq!(config.tokenizer_timeout_ms, 2_000);
        assert_eq!(config.exact_route_mode, ExactRouteMode::Off);

        let oversized = HashMap::from([("RJ_UPSTREAM_ADMISSION_TIMEOUT_MS", "30001")]);
        assert!(matches!(
            Config::from_lookup(|key| oversized.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_UPSTREAM_ADMISSION_TIMEOUT_MS",
                ..
            })
        ));
        assert!(config.exact_route_manifest_path.is_none());
        assert!(config.exact_route_manifest_sha256.is_none());
        assert!(config.serving_runtime_manifest_path.is_none());
        assert!(config.serving_runtime_manifest_sha256.is_none());
        assert_eq!(config.exact_route_workers, 4);
        assert_eq!(config.exact_route_timeout_ms, 250);
        assert_eq!(config.exact_route_min_gain_tokens, 8_192);
        assert_eq!(config.exact_route_max_load_delta, 0);
        assert_eq!(config.exact_route_canary_bps, 0);
        assert!(config.exact_route_canary_key.is_none());
        assert_eq!(config.shadow_soak_mode, ShadowSoakMode::Off);
        assert_eq!(config.shadow_soak_source_target, 104);
        assert_eq!(config.shadow_soak_comparison_target, 100_000);
        assert_eq!(config.shadow_soak_attempt_limit, 110_000);
        assert_eq!(config.shadow_soak_max_token_bytes, 96 << 20);
        assert_eq!(config.shadow_soak_timeout_ms, 300_000);
        assert_eq!(config.kv_event_mode, KvEventMode::Off);
        assert!(config.kv_event_sources.is_empty());
        assert_eq!(config.kv_event_replay_limit, 1_024);
        assert_eq!(config.kv_event_replay_tail_limit, 64);
        assert_eq!(config.kv_event_timeout_ms, 5_000);
        assert_eq!(config.kv_event_reconnect_min_ms, 250);
        assert_eq!(config.kv_event_reconnect_max_ms, 10_000);
        assert_eq!(config.kv_event_publisher_buffer_steps, None);
        assert_eq!(config.snapshot_route_mode, SnapshotRouteMode::Off);
        assert!(config.snapshot_route_sources.is_empty());
        assert_eq!(config.snapshot_route_secret_owner_uid, 0);
        assert_eq!(config.snapshot_route_attestation_refresh_ms, 1_000);
        assert_eq!(config.snapshot_route_attempt_timeout_ms, 30_000);
        assert_eq!(config.snapshot_route_reconnect_min_ms, 250);
        assert_eq!(config.snapshot_route_reconnect_max_ms, 5_000);
    }

    #[test]
    fn solomon_profile_selects_structured_decision_contract() {
        let config =
            Config::from_lookup(|key| (key == "RJ_API_PROFILE").then(|| "solomon".to_owned()))
                .unwrap();
        assert_eq!(config.api_profile, ApiProfile::Solomon);
        assert_eq!(config.api_profile.health_path(), "/health");

        let error = Config::from_lookup(|key| match key {
            "RJ_API_PROFILE" => Some("jev".to_owned()),
            _ => None,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_API_PROFILE",
                ..
            }
        ));
    }

    #[test]
    fn prefix_single_flight_is_explicit_bounded_and_prefix_only() {
        let configured = Config::from_lookup(|key| match key {
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE" => Some("shadow".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MIN_BLOCKS" => Some("16".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_CAPACITY" => Some("64".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MAX_LOAD_DELTA" => Some("2".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            configured.route_prefix_single_flight_mode,
            PrefixSingleFlightMode::Shadow
        );
        assert_eq!(configured.route_prefix_single_flight_min_blocks, 16);
        assert_eq!(configured.route_prefix_single_flight_capacity, 64);
        assert_eq!(configured.route_prefix_single_flight_max_load_delta, 2);

        let error = Config::from_lookup(|key| match key {
            "RJ_AFFINITY" => Some("load".to_owned()),
            "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE" => Some("prefer".to_owned()),
            _ => None,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE",
                ..
            }
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One table covers every rejected combination.
    fn affinity_horizon_is_explicit_single_sourced_and_prefix_only() {
        let stat = Config::from_lookup(|key| match key {
            "RJ_ROUTE_AFFINITY_HORIZON_MODE" => Some("observe".to_owned()),
            "RJ_ROUTE_AFFINITY_HORIZON_SECONDS" => Some("900".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            stat.route_affinity_horizon,
            AffinityHorizonConfig {
                mode: AffinityHorizonMode::Observe,
                source: Some(AffinityHorizonSource::Static { seconds: 900 }),
                ..AffinityHorizonConfig::off()
            }
        );

        let fill = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://a:8000,http://b:8000".to_owned()),
            "RJ_ROUTE_AFFINITY_HORIZON_MODE" => Some("enforce".to_owned()),
            "RJ_ROUTE_AFFINITY_HORIZON_SOURCE" => Some("fill".to_owned()),
            "RJ_ROUTE_KV_CAPACITY_TOKENS" => Some("2667258".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            fill.route_affinity_horizon,
            AffinityHorizonConfig {
                mode: AffinityHorizonMode::Enforce,
                source: Some(AffinityHorizonSource::Fill {
                    capacity_tokens: vec![Some(2_667_258), Some(2_667_258)],
                }),
                ..AffinityHorizonConfig::off()
            }
        );

        // A replica whose capacity has never been observed is marked `-` and
        // is modelled as never evicting rather than with an invented number.
        let partial = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://a:8000,http://b:8000,http://tp8:8000".to_owned()),
            "RJ_ROUTE_AFFINITY_HORIZON_MODE" => Some("observe".to_owned()),
            "RJ_ROUTE_AFFINITY_HORIZON_SOURCE" => Some("fill".to_owned()),
            "RJ_ROUTE_KV_CAPACITY_TOKENS" => Some("2667258,3033380,-".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            partial.route_affinity_horizon.source,
            Some(AffinityHorizonSource::Fill {
                capacity_tokens: vec![Some(2_667_258), Some(3_033_380), None],
            })
        );

        // Off keeps every horizon input inert: the mode is the rollback flip.
        let off = Config::from_lookup(|key| match key {
            "RJ_ROUTE_AFFINITY_HORIZON_SECONDS" => Some("garbage".to_owned()),
            "RJ_ROUTE_KV_CAPACITY_TOKENS" => Some("0".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(off.route_affinity_horizon, AffinityHorizonConfig::off());

        let rejected: [(&str, Vec<(&str, &str)>); 10] = [
            (
                "RJ_ROUTE_AFFINITY_HORIZON_MODE",
                vec![("RJ_ROUTE_AFFINITY_HORIZON_MODE", "shadow")],
            ),
            (
                "RJ_ROUTE_AFFINITY_HORIZON_MODE",
                vec![
                    ("RJ_AFFINITY", "load"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "observe"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SECONDS", "60"),
                ],
            ),
            (
                "RJ_ROUTE_AFFINITY_HORIZON_SECONDS",
                vec![("RJ_ROUTE_AFFINITY_HORIZON_MODE", "observe")],
            ),
            (
                "RJ_ROUTE_AFFINITY_HORIZON_SECONDS",
                vec![
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "observe"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SECONDS", "0"),
                ],
            ),
            (
                "RJ_ROUTE_KV_CAPACITY_TOKENS",
                vec![
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "observe"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SECONDS", "60"),
                    ("RJ_ROUTE_KV_CAPACITY_TOKENS", "100"),
                ],
            ),
            (
                "RJ_ROUTE_AFFINITY_HORIZON_SECONDS",
                vec![
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "enforce"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SOURCE", "fill"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SECONDS", "60"),
                    ("RJ_ROUTE_KV_CAPACITY_TOKENS", "100"),
                ],
            ),
            (
                "RJ_ROUTE_KV_CAPACITY_TOKENS",
                vec![
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "enforce"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SOURCE", "fill"),
                ],
            ),
            (
                "RJ_ROUTE_KV_CAPACITY_TOKENS",
                vec![
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "enforce"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SOURCE", "fill"),
                    ("RJ_ROUTE_KV_CAPACITY_TOKENS", "0"),
                ],
            ),
            (
                "RJ_ROUTE_KV_CAPACITY_TOKENS",
                vec![
                    ("RJ_UPSTREAM", "http://a:8000,http://b:8000"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "enforce"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SOURCE", "fill"),
                    ("RJ_ROUTE_KV_CAPACITY_TOKENS", "100,200,300"),
                ],
            ),
            (
                "RJ_ROUTE_AFFINITY_HORIZON_SOURCE",
                vec![
                    ("RJ_ROUTE_AFFINITY_HORIZON_MODE", "enforce"),
                    ("RJ_ROUTE_AFFINITY_HORIZON_SOURCE", "events"),
                ],
            ),
        ];
        for (expected_key, settings) in rejected {
            let error = Config::from_lookup(|key| {
                settings
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, value)| (*value).to_owned())
            })
            .unwrap_err();
            match error {
                ConfigError::InvalidValue { key, .. } => {
                    assert_eq!(key, expected_key, "settings {settings:?}");
                }
                other => panic!("unexpected error {other:?} for {settings:?}"),
            }
        }
    }

    #[test]
    fn passive_warmup_is_bounded_and_http_admission_only() {
        let configured = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM_WARMUP_MODE" => Some("shadow".to_owned()),
            "RJ_UPSTREAM_WARMUP_CONSECUTIVE_SUCCESSES" => Some("4".to_owned()),
            "RJ_UPSTREAM_WARMUP_STABLE_SECONDS" => Some("45".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(configured.upstream_warmup_mode, WarmupAdmissionMode::Shadow);
        assert_eq!(configured.upstream_warmup_consecutive_successes, 4);
        assert_eq!(configured.upstream_warmup_stable_seconds, 45);

        let compatibility = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_UPSTREAM_ADMISSION_MODE", "compatibility"),
            ("RJ_UPSTREAM_WARMUP_MODE", "enforce"),
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            (
                "RJ_TOKENIZER_SHA256",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            ("RJ_EXACT_ROUTE_MANIFEST_PATH", "/compat/manifest.json"),
            (
                "RJ_EXACT_ROUTE_MANIFEST_SHA256",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
            (
                "RJ_SERVING_RUNTIME_MANIFEST_PATH",
                "/compat/serving-runtime.json",
            ),
            (
                "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            ),
        ]);
        let error =
            Config::from_lookup(|key| compatibility.get(key).map(ToString::to_string)).unwrap_err();
        assert!(
            matches!(
                error,
                ConfigError::InvalidValue {
                    key: "RJ_UPSTREAM_WARMUP_MODE",
                    ..
                }
            ),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn projected_route_load_is_explicit_and_default_off() {
        let enabled = Config::from_lookup(|key| {
            (key == "RJ_ROUTE_PROJECTED_LOAD").then(|| "true".to_owned())
        })
        .unwrap();
        assert!(enabled.route_projected_load);

        let error = Config::from_lookup(|key| {
            (key == "RJ_ROUTE_PROJECTED_LOAD").then(|| "sometimes".to_owned())
        })
        .unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_ROUTE_PROJECTED_LOAD",
                ..
            }
        ));
    }

    #[test]
    fn decode_load_is_default_off_and_bounded_by_the_route_cap() {
        let enabled = Config::from_lookup(|key| match key {
            "RJ_ROUTE_MAX_LOAD_UNITS" => Some("8".to_owned()),
            "RJ_ROUTE_DECODE_LOAD_UNIT_TOKENS" => Some("256".to_owned()),
            "RJ_ROUTE_DECODE_MAX_LOAD_UNITS" => Some("4".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(enabled.route_decode_load_unit_tokens, 256);
        assert_eq!(enabled.route_decode_max_load_units, 4);

        let error = Config::from_lookup(|key| match key {
            "RJ_ROUTE_MAX_LOAD_UNITS" => Some("2".to_owned()),
            "RJ_ROUTE_DECODE_MAX_LOAD_UNITS" => Some("3".to_owned()),
            _ => None,
        })
        .unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_ROUTE_DECODE_MAX_LOAD_UNITS",
                ..
            }
        ));
    }

    #[test]
    fn speculation_profiles_are_explicit_cardinal_and_heterogeneous_when_enabled() {
        let enabled = two_upstreams(&[
            ("RJ_ROUTE_SPECULATION_MODE", "prefer"),
            ("RJ_ROUTE_SPECULATION_PROFILES", "mtp,standard"),
        ])
        .unwrap();
        assert_eq!(enabled.route_speculation_mode, SpeculationRouteMode::Prefer);
        assert_eq!(
            enabled.route_speculation_profiles,
            [SpeculationProfile::Mtp, SpeculationProfile::Standard]
        );

        for profiles in ["mtp", "mtp,mtp", "mtp,unknown"] {
            let error = two_upstreams(&[
                ("RJ_ROUTE_SPECULATION_MODE", "shadow"),
                ("RJ_ROUTE_SPECULATION_PROFILES", profiles),
            ])
            .unwrap_err();
            assert!(matches!(
                error,
                ConfigError::InvalidValue {
                    key: "RJ_ROUTE_SPECULATION_PROFILES",
                    ..
                }
            ));
        }
    }

    #[test]
    fn session_affinity_is_separate_redacted_and_shadow_only() {
        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_SESSION_AFFINITY_MODE", "shadow"),
            (
                "RJ_SESSION_AFFINITY_KEY",
                "0123456789abcdef0123456789abcdef",
            ),
            ("RJ_SESSION_AFFINITY_BONUS_BLOCKS", "8"),
            ("RJ_SESSION_AFFINITY_MAX_LOAD_DELTA", "2"),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.session_affinity_mode, SessionAffinityMode::Shadow);
        assert_eq!(config.session_affinity_bonus_blocks, 8);
        assert_eq!(config.session_affinity_max_load_delta, 2);
        assert!(!format!("{config:?}").contains("0123456789abcdef"));
    }

    #[test]
    fn session_affinity_rejects_unsafe_or_inapplicable_settings() {
        let mut values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_SESSION_AFFINITY_MODE", "shadow"),
            (
                "RJ_SESSION_AFFINITY_KEY",
                "0123456789abcdef0123456789abcdef",
            ),
            ("RJ_SESSION_AFFINITY_BONUS_BLOCKS", "8"),
            ("RJ_SESSION_AFFINITY_MAX_LOAD_DELTA", "2"),
        ]);
        values.insert("RJ_SESSION_AFFINITY_MODE", "off");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_KEY",
                value,
                ..
            }) if value == "<redacted>"
        ));
        values.insert("RJ_SESSION_AFFINITY_MODE", "shadow");
        values.insert("RJ_SESSION_AFFINITY_KEY", "short");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_KEY",
                value,
                ..
            }) if value == "<redacted>"
        ));
        values.insert(
            "RJ_SESSION_AFFINITY_KEY",
            "0123456789abcdef0123456789abcdef",
        );
        values.insert("RJ_SESSION_AFFINITY_BONUS_BLOCKS", "33");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_BONUS_BLOCKS",
                ..
            })
        ));
        values.insert("RJ_SESSION_AFFINITY_BONUS_BLOCKS", "8");
        values.insert("RJ_SESSION_AFFINITY_MAX_LOAD_DELTA", "9");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_MAX_LOAD_DELTA",
                ..
            })
        ));

        let single = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1"),
            ("RJ_SESSION_AFFINITY_MODE", "shadow"),
            (
                "RJ_SESSION_AFFINITY_KEY",
                "0123456789abcdef0123456789abcdef",
            ),
        ]);
        assert!(matches!(
            Config::from_lookup(|key| single.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_MODE",
                ..
            })
        ));

        let wrong_mode = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_SESSION_AFFINITY_MODE", "placement"),
        ]);
        assert!(matches!(
            Config::from_lookup(|key| wrong_mode.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_MODE",
                ..
            })
        ));

        let borrowed_canary_key = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_SESSION_AFFINITY_MODE", "shadow"),
            ("RJ_EXACT_ROUTE_CANARY_KEY", "not-a-session-affinity-key"),
        ]);
        assert!(matches!(
            Config::from_lookup(|key| borrowed_canary_key.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SESSION_AFFINITY_KEY",
                value,
                ..
            }) if value == "<redacted>"
        ));
    }

    #[test]
    fn session_affinity_key_boundaries_are_exact() {
        for (length, valid) in [(31, false), (32, true), (256, true), (257, false)] {
            let boundary = HashMap::from([
                ("RJ_UPSTREAM".to_owned(), "http://a:1,http://b:1".to_owned()),
                ("RJ_SESSION_AFFINITY_MODE".to_owned(), "shadow".to_owned()),
                ("RJ_SESSION_AFFINITY_KEY".to_owned(), "x".repeat(length)),
            ]);
            assert_eq!(
                Config::from_lookup(|key| boundary.get(key).cloned()).is_ok(),
                valid,
                "unexpected result for {length}-byte key"
            );
        }
    }

    #[test]
    fn validates_typed_environment() {
        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1/, http://b:2"),
            ("RJ_ROUTE_ALPHA", "nan"),
        ]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_ROUTE_ALPHA",
                ..
            }
        ));
    }

    #[test]
    fn snapshot_route_is_off_by_default_and_rejects_partial_cardinality() {
        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:2"),
            ("RJ_SNAPSHOT_ROUTE_MODE", "shadow"),
            ("RJ_SNAPSHOT_ROUTE_SOCKET_PATHS", "/run/a.sock,/run/b.sock"),
            ("RJ_SNAPSHOT_ROUTE_COMPANION_UIDS", "12001"),
            (
                "RJ_SNAPSHOT_ROUTE_SESSION_SECRET_PATHS",
                "/run/a-session,/run/b-session",
            ),
            (
                "RJ_SNAPSHOT_ROUTE_DIGEST_SECRET_PATHS",
                "/run/a-digest,/run/b-digest",
            ),
            (
                "RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS",
                "/run/a-attest,/run/b-attest",
            ),
            ("RJ_SNAPSHOT_ROUTE_GROUPS", "0:0,0:0"),
        ]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_SNAPSHOT_ROUTE_SOCKET_PATHS",
                ..
            }
        ));
    }

    #[test]
    fn snapshot_route_requires_shadow_and_distinct_protected_paths() {
        let mut values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1"),
            ("RJ_SNAPSHOT_ROUTE_MODE", "shadow"),
            ("RJ_SNAPSHOT_ROUTE_SOCKET_PATHS", "/run/a.sock"),
            ("RJ_SNAPSHOT_ROUTE_COMPANION_UIDS", "12001"),
            ("RJ_SNAPSHOT_ROUTE_SESSION_SECRET_PATHS", "/run/session"),
            ("RJ_SNAPSHOT_ROUTE_DIGEST_SECRET_PATHS", "/run/digest"),
            ("RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS", "/run/attest"),
            ("RJ_SNAPSHOT_ROUTE_GROUPS", "0:0"),
        ]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_SNAPSHOT_ROUTE_MODE",
                ..
            }
        ));

        values.insert("RJ_SNAPSHOT_ROUTE_DIGEST_SECRET_PATHS", "/run/session");
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS",
                ..
            }
        ));
    }

    #[test]
    fn parses_snapshot_shadow_as_the_exclusive_observation_inventory() {
        let mut values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:2"),
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            (
                "RJ_TOKENIZER_SHA256",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            ("RJ_EXACT_ROUTE_MODE", "shadow"),
            ("RJ_EXACT_ROUTE_MANIFEST_PATH", "/compat/manifest.json"),
            (
                "RJ_EXACT_ROUTE_MANIFEST_SHA256",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
            ("RJ_SNAPSHOT_ROUTE_MODE", "shadow"),
            ("RJ_SNAPSHOT_ROUTE_SOCKET_PATHS", "/run/a.sock,/run/b.sock"),
            ("RJ_SNAPSHOT_ROUTE_COMPANION_UIDS", "12001,12002"),
            (
                "RJ_SNAPSHOT_ROUTE_SESSION_SECRET_PATHS",
                "/run/a-session,/run/b-session",
            ),
            (
                "RJ_SNAPSHOT_ROUTE_DIGEST_SECRET_PATHS",
                "/run/a-digest,/run/b-digest",
            ),
            (
                "RJ_SNAPSHOT_ROUTE_ATTESTATION_PATHS",
                "/run/a-attest,/run/b-attest",
            ),
            ("RJ_SNAPSHOT_ROUTE_GROUPS", "0:0,1:2"),
            ("RJ_SNAPSHOT_ROUTE_SECRET_OWNER_UID", "12000"),
            ("RJ_SNAPSHOT_ROUTE_ATTESTATION_REFRESH_MS", "250"),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.snapshot_route_sources.len(), 2);
        assert_eq!(config.snapshot_route_sources[1].companion_uid, 12002);
        assert_eq!(config.snapshot_route_sources[1].data_parallel_rank, 1);
        assert_eq!(config.snapshot_route_sources[1].group_idx, 2);
        assert_eq!(config.snapshot_route_secret_owner_uid, 12000);
        assert_eq!(config.snapshot_route_attestation_refresh_ms, 250);
        assert!(config.kv_event_sources.is_empty());
        let debug = format!("{:?}", config.snapshot_route_sources);
        for protected in ["a.sock", "a-session", "a-digest", "a-attest", "12001"] {
            assert!(!debug.contains(protected));
        }

        values.insert("RJ_SHADOW_SOAK_MODE", "capture");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SHADOW_SOAK_MODE",
                ..
            })
        ));
        values.insert("RJ_UPSTREAM_TOKEN", "private-token");
        values.insert("RJ_SHADOW_SOAK_SOURCE_TARGET", "104");
        values.insert("RJ_SHADOW_SOAK_COMPARISON_TARGET", "100000");
        values.insert("RJ_SHADOW_SOAK_ATTEMPT_LIMIT", "100001");
        values.insert("RJ_SHADOW_SOAK_MAX_TOKEN_BYTES", "100663296");
        let soak = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(soak.shadow_soak_mode, ShadowSoakMode::Capture);
        assert_eq!(soak.shadow_soak_source_target, 104);
        assert_eq!(soak.shadow_soak_comparison_target, 100_000);
        assert_eq!(soak.shadow_soak_attempt_limit, 100_001);
        assert_eq!(soak.shadow_soak_max_token_bytes, 96 << 20);
        assert_eq!(soak.shadow_soak_timeout_ms, 300_000);
        values.insert("RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE", "prefer");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE",
                ..
            })
        ));
        values.remove("RJ_ROUTE_PREFIX_SINGLE_FLIGHT_MODE");
        values.insert("RJ_SHADOW_SOAK_ATTEMPT_LIMIT", "99999");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SHADOW_SOAK_ATTEMPT_LIMIT",
                ..
            })
        ));
        values.insert("RJ_SHADOW_SOAK_ATTEMPT_LIMIT", "100001");

        values.insert("RJ_KV_EVENT_MODE", "shadow");
        values.insert("RJ_KV_EVENT_LIVE_ENDPOINTS", "tcp://a:1,tcp://b:1");
        values.insert("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:2,tcp://b:2");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_MODE",
                ..
            })
        ));
    }

    #[test]
    fn kv_event_publisher_buffer_steps_is_optional_and_positive() {
        let mut values = HashMap::from([("RJ_KV_EVENT_PUBLISHER_BUFFER_STEPS", "10000")]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.kv_event_publisher_buffer_steps, Some(10_000));
        for invalid in ["0", "many"] {
            values.insert("RJ_KV_EVENT_PUBLISHER_BUFFER_STEPS", invalid);
            assert!(matches!(
                Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
                Err(ConfigError::InvalidValue {
                    key: "RJ_KV_EVENT_PUBLISHER_BUFFER_STEPS",
                    ..
                })
            ));
        }
    }

    #[test]
    fn validates_tokenizer_bounds_and_mode() {
        let values = HashMap::from([
            ("RJ_TOKENIZER_MODE", "remote-shadow"),
            ("RJ_TOKENIZER_MIN_BYTES", "4096"),
            ("RJ_TOKENIZER_MAX_BYTES", "1024"),
        ]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_TOKENIZER_MIN_BYTES",
                ..
            }
        ));
    }

    #[test]
    fn local_tokenizer_requires_an_artifact_path() {
        let values = HashMap::from([("RJ_TOKENIZER_MODE", "local-shadow")]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_TOKENIZER_PATH",
                ..
            }
        ));
    }

    #[test]
    fn local_tokenizer_requires_a_valid_artifact_digest() {
        let values = HashMap::from([
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            ("RJ_TOKENIZER_SHA256", "not-a-digest"),
        ]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_TOKENIZER_SHA256",
                ..
            }
        ));
    }

    #[test]
    fn exact_route_shadow_requires_local_tokens_events_and_manifest() {
        let base = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1"),
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            (
                "RJ_TOKENIZER_SHA256",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            ("RJ_EXACT_ROUTE_MODE", "shadow"),
        ]);
        let error = Config::from_lookup(|key| base.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_MODE",
                ..
            }
        ));

        let mut values = base;
        values.insert("RJ_KV_EVENT_MODE", "shadow");
        values.insert("RJ_KV_EVENT_LIVE_ENDPOINTS", "tcp://a:5557");
        values.insert("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:5558");
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_MANIFEST_PATH",
                ..
            }
        ));

        values.insert("RJ_EXACT_ROUTE_MANIFEST_PATH", "/compat/manifest.json");
        values.insert(
            "RJ_EXACT_ROUTE_MANIFEST_SHA256",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        );
        assert_eq!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string))
                .unwrap()
                .exact_route_mode,
            ExactRouteMode::Shadow
        );
    }

    #[test]
    fn compatibility_admission_is_explicit_and_requires_a_manifest() {
        let disabled = HashMap::from([("RJ_UPSTREAM_ADMISSION_MODE", "compatibility")]);
        assert!(matches!(
            Config::from_lookup(|key| disabled.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_UPSTREAM_ADMISSION_MODE",
                ..
            })
        ));

        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_UPSTREAM_ADMISSION_MODE", "compatibility"),
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            (
                "RJ_TOKENIZER_SHA256",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            ("RJ_EXACT_ROUTE_MANIFEST_PATH", "/compat/manifest.json"),
            (
                "RJ_EXACT_ROUTE_MANIFEST_SHA256",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
            (
                "RJ_SERVING_RUNTIME_MANIFEST_PATH",
                "/compat/serving-runtime.json",
            ),
            (
                "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            ),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(
            config.upstream_admission_mode,
            UpstreamAdmissionMode::Compatibility
        );
        assert_eq!(config.exact_route_mode, ExactRouteMode::Off);
        assert_eq!(
            config.serving_runtime_manifest_path.as_deref(),
            Some("/compat/serving-runtime.json")
        );

        let mut guarded = values.clone();
        guarded.insert("RJ_DSPARK_GUARD_MODE", "quarantine");
        guarded.insert(
            "RJ_DSPARK_GUARD_STATE_PATH",
            "/run/ramjet-dspark-guard/state.json",
        );
        assert_eq!(
            Config::from_lookup(|key| guarded.get(key).map(ToString::to_string))
                .unwrap()
                .dspark_guard_mode,
            DsparkGuardMode::Quarantine
        );
        let mut missing_guard_state = guarded.clone();
        missing_guard_state.remove("RJ_DSPARK_GUARD_STATE_PATH");
        assert!(matches!(
            Config::from_lookup(|name| missing_guard_state.get(name).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_DSPARK_GUARD_STATE_PATH",
                ..
            })
        ));
        for (key, value) in [
            ("RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS", "2"),
            ("RJ_DSPARK_GUARD_MIN_PROPOSED_TOKENS", "255"),
        ] {
            let mut unsafe_guard = guarded.clone();
            unsafe_guard.insert(key, value);
            assert!(matches!(
                Config::from_lookup(|name| unsafe_guard.get(name).map(ToString::to_string)),
                Err(ConfigError::InvalidValue { key: rejected, .. }) if rejected == key
            ));
        }

        let mut missing_runtime = values.clone();
        missing_runtime.remove("RJ_SERVING_RUNTIME_MANIFEST_PATH");
        missing_runtime.remove("RJ_SERVING_RUNTIME_MANIFEST_SHA256");
        assert!(matches!(
            Config::from_lookup(|key| missing_runtime.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_UPSTREAM_ADMISSION_MODE",
                ..
            })
        ));

        let invalid = HashMap::from([("RJ_UPSTREAM_ADMISSION_MODE", "permissive")]);
        assert!(matches!(
            Config::from_lookup(|key| invalid.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_UPSTREAM_ADMISSION_MODE",
                ..
            })
        ));
    }

    #[test]
    fn dspark_guard_is_explicit_bounded_and_quarantine_requires_identity_admission() {
        let observe = HashMap::from([
            ("RJ_DSPARK_GUARD_MODE", "observe"),
            ("RJ_DSPARK_GUARD_INTERVAL_MS", "1000"),
            ("RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS", "4"),
            ("RJ_DSPARK_GUARD_MIN_PROPOSED_TOKENS", "512"),
            ("RJ_DSPARK_GUARD_EXPECTED_POSITIONS", "5"),
        ]);
        let config = Config::from_lookup(|key| observe.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.dspark_guard_mode, DsparkGuardMode::Observe);
        assert_eq!(config.dspark_guard_interval_ms, 1_000);
        assert_eq!(config.dspark_guard_consecutive_windows, 4);
        assert_eq!(config.dspark_guard_min_proposed_tokens, 512);
        assert_eq!(config.dspark_guard_expected_positions, 5);

        for path in ["relative/state.json", "/run/guard/../state.json"] {
            let values = HashMap::from([
                ("RJ_DSPARK_GUARD_MODE", "observe"),
                ("RJ_DSPARK_GUARD_STATE_PATH", path),
            ]);
            assert!(matches!(
                Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
                Err(ConfigError::InvalidValue {
                    key: "RJ_DSPARK_GUARD_STATE_PATH",
                    ..
                })
            ));
        }
        let observe_with_state = HashMap::from([
            ("RJ_DSPARK_GUARD_MODE", "observe"),
            (
                "RJ_DSPARK_GUARD_STATE_PATH",
                "/run/ramjet-dspark-guard/state.json",
            ),
        ]);
        assert!(matches!(
            Config::from_lookup(|key| observe_with_state.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_DSPARK_GUARD_STATE_PATH",
                ..
            })
        ));

        let quarantine = HashMap::from([("RJ_DSPARK_GUARD_MODE", "quarantine")]);
        assert!(matches!(
            Config::from_lookup(|key| quarantine.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_DSPARK_GUARD_MODE",
                ..
            })
        ));

        for (key, value) in [
            ("RJ_DSPARK_GUARD_INTERVAL_MS", "999"),
            ("RJ_DSPARK_GUARD_INTERVAL_MS", "60001"),
            ("RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS", "1"),
            ("RJ_DSPARK_GUARD_CONSECUTIVE_WINDOWS", "13"),
            ("RJ_DSPARK_GUARD_MIN_PROPOSED_TOKENS", "10000001"),
            ("RJ_DSPARK_GUARD_EXPECTED_POSITIONS", "17"),
        ] {
            let values = HashMap::from([(key, value)]);
            assert!(matches!(
                Config::from_lookup(|name| values.get(name).map(ToString::to_string)),
                Err(ConfigError::InvalidValue { key: rejected, .. }) if rejected == key
            ));
        }

        let invalid = HashMap::from([("RJ_DSPARK_GUARD_MODE", "automatic")]);
        assert!(matches!(
            Config::from_lookup(|key| invalid.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_DSPARK_GUARD_MODE",
                ..
            })
        ));
    }

    #[test]
    fn serving_runtime_pins_are_paired_valid_and_stageable_under_http() {
        let partial = HashMap::from([(
            "RJ_SERVING_RUNTIME_MANIFEST_PATH",
            "/compat/serving-runtime.json",
        )]);
        assert!(matches!(
            Config::from_lookup(|key| partial.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
                ..
            })
        ));
        let reverse_partial = HashMap::from([(
            "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
            "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
        )]);
        assert!(matches!(
            Config::from_lookup(|key| reverse_partial.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SERVING_RUNTIME_MANIFEST_PATH",
                ..
            })
        ));
        let invalid_sha = HashMap::from([
            (
                "RJ_SERVING_RUNTIME_MANIFEST_PATH",
                "/compat/serving-runtime.json",
            ),
            ("RJ_SERVING_RUNTIME_MANIFEST_SHA256", "not-a-digest"),
        ]);
        assert!(matches!(
            Config::from_lookup(|key| invalid_sha.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
                ..
            })
        ));
        let staged = HashMap::from([
            (
                "RJ_SERVING_RUNTIME_MANIFEST_PATH",
                "/compat/serving-runtime.json",
            ),
            (
                "RJ_SERVING_RUNTIME_MANIFEST_SHA256",
                "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            ),
        ]);
        let staged = Config::from_lookup(|key| staged.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(staged.upstream_admission_mode, UpstreamAdmissionMode::Http);
        assert_eq!(
            staged.serving_runtime_manifest_path.as_deref(),
            Some("/compat/serving-runtime.json")
        );
    }

    #[test]
    fn exact_route_placement_is_explicit_and_parses_conservative_gates() {
        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:1"),
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            (
                "RJ_TOKENIZER_SHA256",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            ("RJ_KV_EVENT_MODE", "shadow"),
            ("RJ_KV_EVENT_LIVE_ENDPOINTS", "tcp://a:5557,tcp://b:5557"),
            ("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:5558,tcp://b:5558"),
            ("RJ_EXACT_ROUTE_MODE", "placement"),
            ("RJ_EXACT_ROUTE_MANIFEST_PATH", "/compat/manifest.json"),
            (
                "RJ_EXACT_ROUTE_MANIFEST_SHA256",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
            ("RJ_EXACT_ROUTE_MIN_GAIN_TOKENS", "16384"),
            ("RJ_EXACT_ROUTE_MAX_LOAD_DELTA", "1"),
            ("RJ_EXACT_ROUTE_CANARY_BPS", "250"),
            (
                "RJ_EXACT_ROUTE_CANARY_KEY",
                "0123456789abcdef0123456789abcdef",
            ),
            ("RJ_SESSION_AFFINITY_MODE", "shadow"),
            (
                "RJ_SESSION_AFFINITY_KEY",
                "fedcba9876543210fedcba9876543210",
            ),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.exact_route_mode, ExactRouteMode::Placement);
        assert_eq!(config.exact_route_min_gain_tokens, 16_384);
        assert_eq!(config.exact_route_max_load_delta, 1);
        assert_eq!(config.exact_route_canary_bps, 250);
        assert_eq!(config.session_affinity_mode, SessionAffinityMode::Shadow);
        assert_eq!(
            config
                .exact_route_canary_key
                .as_ref()
                .map(SecretString::expose),
            Some("0123456789abcdef0123456789abcdef")
        );
        assert_eq!(
            config
                .session_affinity_key
                .as_ref()
                .map(SecretString::expose),
            Some("fedcba9876543210fedcba9876543210")
        );
        let debug = format!("{config:?}");
        assert!(!debug.contains("0123456789abcdef"));
        assert!(!debug.contains("fedcba9876543210"));
        assert!(debug.contains("<redacted>"));
    }

    #[test]
    fn exact_route_placement_requires_a_bounded_explicit_canary() {
        let mut values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1"),
            ("RJ_TOKENIZER_MODE", "local-shadow"),
            ("RJ_TOKENIZER_PATH", "/models/tokenizer.json"),
            (
                "RJ_TOKENIZER_SHA256",
                "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            ),
            ("RJ_KV_EVENT_MODE", "shadow"),
            ("RJ_KV_EVENT_LIVE_ENDPOINTS", "tcp://a:5557"),
            ("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:5558"),
            ("RJ_EXACT_ROUTE_MODE", "placement"),
            ("RJ_EXACT_ROUTE_MANIFEST_PATH", "/compat/manifest.json"),
            (
                "RJ_EXACT_ROUTE_MANIFEST_SHA256",
                "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            ),
        ]);
        let disabled = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(disabled.exact_route_canary_bps, 0);
        assert!(disabled.exact_route_canary_key.is_none());
        values.insert("RJ_EXACT_ROUTE_CANARY_BPS", "10001");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_CANARY_BPS",
                ..
            })
        ));
        values.insert("RJ_EXACT_ROUTE_CANARY_BPS", "100");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_CANARY_KEY",
                value,
                ..
            }) if value == "<redacted>"
        ));
        values.insert("RJ_EXACT_ROUTE_CANARY_KEY", "too-short");
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_CANARY_KEY",
                value,
                ..
            }) if value == "<redacted>"
        ));
        values.insert("RJ_EXACT_ROUTE_CANARY_KEY", "x".repeat(32).leak());
        assert!(Config::from_lookup(|key| values.get(key).map(ToString::to_string)).is_ok());
        values.insert("RJ_EXACT_ROUTE_CANARY_KEY", "x".repeat(256).leak());
        assert!(Config::from_lookup(|key| values.get(key).map(ToString::to_string)).is_ok());
        values.insert("RJ_EXACT_ROUTE_CANARY_KEY", "x".repeat(257).leak());
        assert!(matches!(
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)),
            Err(ConfigError::InvalidValue {
                key: "RJ_EXACT_ROUTE_CANARY_KEY",
                ..
            })
        ));
    }

    #[test]
    fn shadow_kv_events_require_one_endpoint_pair_per_upstream() {
        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:2"),
            ("RJ_KV_EVENT_MODE", "shadow"),
            ("RJ_KV_EVENT_LIVE_ENDPOINTS", "tcp://a:5557"),
            ("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:5558,tcp://b:5558"),
        ]);
        let error =
            Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_KV_EVENT_LIVE_ENDPOINTS",
                ..
            }
        ));
    }

    #[test]
    fn parses_typed_kv_event_shadow_sources() {
        let values = HashMap::from([
            ("RJ_UPSTREAM", "http://a:1,http://b:2"),
            ("RJ_KV_EVENT_MODE", "shadow"),
            ("RJ_KV_EVENT_LIVE_ENDPOINTS", "tcp://a:5557, tcp://b:5557"),
            ("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:5558,tcp://b:5558"),
            ("RJ_KV_EVENT_TOPIC", "kv"),
            ("RJ_KV_EVENT_RECONNECT_MIN_MS", "100"),
            ("RJ_KV_EVENT_RECONNECT_MAX_MS", "200"),
        ]);
        let config = Config::from_lookup(|key| values.get(key).map(ToString::to_string)).unwrap();
        assert_eq!(config.kv_event_mode, KvEventMode::Shadow);
        assert_eq!(config.kv_event_sources.len(), 2);
        assert_eq!(config.kv_event_sources[1].live_endpoint, "tcp://b:5557");
        assert_eq!(config.kv_event_sources[1].replay_endpoint, "tcp://b:5558");
        assert_eq!(config.kv_event_sources[1].topic, "kv");
    }

    #[test]
    fn rejects_non_tcp_kv_event_endpoints_and_inverted_backoff() {
        let bad_endpoint = HashMap::from([
            ("RJ_KV_EVENT_MODE", "shadow"),
            ("RJ_KV_EVENT_LIVE_ENDPOINTS", "ipc:///tmp/events"),
            ("RJ_KV_EVENT_REPLAY_ENDPOINTS", "tcp://a:5558"),
        ]);
        assert!(Config::from_lookup(|key| bad_endpoint.get(key).map(ToString::to_string)).is_err());

        let bad_backoff = HashMap::from([
            ("RJ_KV_EVENT_RECONNECT_MIN_MS", "200"),
            ("RJ_KV_EVENT_RECONNECT_MAX_MS", "100"),
        ]);
        let error =
            Config::from_lookup(|key| bad_backoff.get(key).map(ToString::to_string)).unwrap_err();
        assert!(matches!(
            error,
            ConfigError::InvalidValue {
                key: "RJ_KV_EVENT_RECONNECT_MIN_MS",
                ..
            }
        ));
    }

    #[test]
    fn parses_inference_routing_upgrades_and_rejects_invalid_combinations() {
        let ok = Config::from_lookup(|key| match key {
            "RJ_UPSTREAM" => Some("http://a:8000,http://b:8000".to_owned()),
            "RJ_UPSTREAM_MODELS" => Some("glm,qwen".to_owned()),
            "RJ_CACHE_ISOLATION" => Some("principal".to_owned()),
            "RJ_CACHE_ISOLATION_INJECT_SALT" => Some("true".to_owned()),
            "RJ_ROUTE_POLICY" => Some("sticky_until_saturated".to_owned()),
            "RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS" => Some("12000,24000".to_owned()),
            "RJ_ROUTE_SATURATION_MAX_TTFT_PENALTY_MS" => Some("4000".to_owned()),
            "RJ_ROUTE_SATURATION_AFFINITY_THRESHOLD" => Some("0.7".to_owned()),
            "RJ_ROUTE_SATURATION_BOTTLENECK" => Some("prefill".to_owned()),
            "RJ_ROUTE_COLD_PICKER" => Some("p2c".to_owned()),
            "RJ_UPSTREAM_WARMUP_MODE"
            | "RJ_ROUTE_ADAPTIVE_COST_MODE"
            | "RJ_ROUTE_AFFINITY_HORIZON_MODE" => Some("enforce".to_owned()),
            "RJ_UPSTREAM_WARMUP_RAMP_SECONDS" => Some("60".to_owned()),
            "RJ_UPSTREAM_WARMUP_RAMP_LOAD_UNITS" => Some("12".to_owned()),
            "RJ_ROUTE_ERROR_PENALTY_WEIGHT" => Some("10".to_owned()),
            "RJ_ROUTE_LATENCY_GRADIENT_WEIGHT" => Some("2".to_owned()),
            "RJ_ROUTE_AFFINITY_HORIZON_SOURCE" => Some("fill".to_owned()),
            "RJ_ROUTE_KV_CAPACITY_TOKENS" => Some("500000".to_owned()),
            "RJ_ROUTE_KV_L3_CAPACITY_TOKENS" => Some("5000000".to_owned()),
            "RJ_ROUTE_L3_AFFINITY_WEIGHT" => Some("0.4".to_owned()),
            "RJ_SHADOW_EVAL_TARGET_MODEL" => Some("qwen".to_owned()),
            "RJ_SHADOW_EVAL_SAMPLE_RATE" => Some("0.1".to_owned()),
            "RJ_MODEL_COMPACTION_ROUTES" => Some("qwen=glm".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(ok.cache_isolation_mode, CacheIsolationMode::Principal);
        assert!(ok.cache_isolation_inject_salt);
        assert_eq!(ok.route_policy, RoutePolicy::StickyUntilSaturated);
        assert!((ok.route_saturation.tau_tokens(0) - 48_000.0).abs() < 1e-6);
        assert!((ok.route_saturation.tau_tokens(1) - 96_000.0).abs() < 1e-6);
        assert_eq!(ok.route_cold_picker, ColdPicker::P2c);
        assert_eq!(ok.upstream_warmup_ramp_seconds, 60);
        assert_eq!(ok.route_latency_model.mode, AdaptiveCostMode::Enforce);
        assert_eq!(
            ok.route_affinity_horizon.l3_capacity_tokens,
            vec![Some(5_000_000), Some(5_000_000)]
        );
        assert!(ok.shadow_eval.enabled());
        assert_eq!(
            ok.model_compaction_routes.get("qwen").map(String::as_str),
            Some("glm")
        );

        // Inject salt without principal isolation is rejected.
        assert!(
            Config::from_lookup(|key| match key {
                "RJ_CACHE_ISOLATION" => Some("off".to_owned()),
                "RJ_CACHE_ISOLATION_INJECT_SALT" => Some("true".to_owned()),
                _ => None,
            })
            .is_err()
        );
        // Defaults enable the qualified routing upgrades out of the box.
        let defaults = Config::from_lookup(|_| None).unwrap();
        assert_eq!(defaults.cache_isolation_mode, CacheIsolationMode::Principal);
        assert_eq!(defaults.route_policy, RoutePolicy::StickyUntilSaturated);
        assert_eq!(defaults.route_cold_picker, ColdPicker::P2c);
        assert_eq!(defaults.upstream_warmup_ramp_seconds, 60);
        assert_eq!(defaults.route_latency_model.mode, AdaptiveCostMode::Enforce);
        assert!((defaults.route_saturation.tau_tokens(0) - 24_000.0).abs() < 1e-6);
        // Invalid peak prefill TPS is still rejected.
        assert!(
            Config::from_lookup(|key| match key {
                "RJ_ROUTE_SATURATION_PEAK_PREFILL_TPS" => Some("0".to_owned()),
                _ => None,
            })
            .is_err()
        );
    }
}
