use std::sync::Arc;

use prometheus::{
    CounterVec, Gauge, GaugeVec, Histogram, HistogramOpts, HistogramVec, Opts, Registry,
};

use crate::{
    session_affinity::SessionAffinityOutcome,
    snapshot_reconnect::{
        SnapshotReconnectAttemptKind, SnapshotReconnectAttemptResult, SnapshotReconnectEvent,
        SnapshotReconnectObserver,
    },
};

pub struct Metrics {
    pub requests: CounterVec,
    pub inflight: Gauge,
    pub duration: HistogramVec,
    pub ttft: HistogramVec,
    pub prompt_tokens: CounterVec,
    pub cached_tokens: CounterVec,
    pub model_prompt_tokens: CounterVec,
    pub model_cached_tokens: CounterVec,
    pub cache_requests: CounterVec,
    pub cache_ttft: HistogramVec,
    pub completion_tokens: CounterVec,
    pub model_completion_tokens: CounterVec,
    pub model_requests: CounterVec,
    pub model_request_outcomes: CounterVec,
    pub context_size: HistogramVec,
    pub output_size: HistogramVec,
    pub decode_tps: HistogramVec,
    pub tpot: HistogramVec,
    pub request_bytes: HistogramVec,
    pub response_bytes: HistogramVec,
    pub parse_failures: CounterVec,
    pub finish_reasons: CounterVec,
    pub upstream_up: GaugeVec,
    /// Constant 1 per upstream, naming the node it runs on, for joining any
    /// `upstream`-labelled series to its machine.
    pub upstream_info: GaugeVec,
    pub upstream_warmup_ready: GaugeVec,
    pub upstream_warmup_admission: CounterVec,
    pub idle_drain_state: GaugeVec,
    pub idle_drain_desired_running: GaugeVec,
    pub idle_drain_safe_to_stop: GaugeVec,
    pub idle_drain_transitions: CounterVec,
    pub idle_drain_fleet_idle: Gauge,
    pub idle_drain_load_per_replica: Gauge,
    pub engine_park_state: GaugeVec,
    pub engine_park_actions: CounterVec,
    pub engine_park_action_seconds: HistogramVec,
    pub upstream_probe_time: GaugeVec,
    pub upstream_probe_errors: CounterVec,
    pub upstream_probe_suppressed: CounterVec,
    pub route_fail_open: Gauge,
    pub route_fail_open_dispatches: CounterVec,
    pub upstream_compatibility_admitted: GaugeVec,
    pub upstream_admission_checks: CounterVec,
    pub dspark_guard_state: GaugeVec,
    pub dspark_guard_windows: CounterVec,
    pub dspark_guard_quarantines: CounterVec,
    pub dspark_guard_persistence_failures: CounterVec,
    pub dspark_guard_measurement_available: GaugeVec,
    pub dspark_guard_strict_acceptance: GaugeVec,
    pub dspark_guard_effective_tokens_per_step: GaugeVec,
    pub dspark_guard_position_acceptance: GaugeVec,
    pub upstream_errors: CounterVec,
    pub upstream_failovers: CounterVec,
    pub client_disconnects: CounterVec,
    pub last_upstream_success: GaugeVec,
    pub upstream_requests: CounterVec,
    pub route_decisions: CounterVec,
    pub route_overlap: Histogram,
    pub route_affinity: Histogram,
    pub route_speculation_profile: CounterVec,
    pub route_prefix_single_flight: CounterVec,
    pub route_long_prompt: CounterVec,
    pub route_long_prompt_short: CounterVec,
    pub route_long_session: CounterVec,
    pub route_long_session_resident_tokens: GaugeVec,
    pub route_affinity_horizon: CounterVec,
    pub route_affinity_horizon_seconds: GaugeVec,
    pub route_stale_overlap: Histogram,
    pub session_affinity: CounterVec,
    pub upstream_inflight: GaugeVec,
    pub upstream_load_units: GaugeVec,
    pub tokenizer_shadow: CounterVec,
    pub tokenizer_duration: HistogramVec,
    pub tokenizer_tokens: HistogramVec,
    pub tokenizer_queue_depth: Gauge,
    pub exact_route_shadow: CounterVec,
    pub exact_route_preroute: CounterVec,
    pub exact_route_placement: CounterVec,
    pub exact_route_canary: CounterVec,
    pub exact_route_preroute_duration: HistogramVec,
    pub exact_route_overlap: HistogramVec,
    pub exact_route_gain: HistogramVec,
    pub exact_route_residency_delta: HistogramVec,
    pub exact_route_projected_balance: CounterVec,
    pub exact_route_projected_residency_delta: HistogramVec,
    pub shadow_soak_enabled: Gauge,
    pub shadow_soak_phase: GaugeVec,
    pub shadow_soak_sources: Gauge,
    pub shadow_soak_source_token_bytes: Gauge,
    pub shadow_soak_attempts: CounterVec,
    pub shadow_soak_comparisons: CounterVec,
    pub shadow_soak_source_comparisons: CounterVec,
    pub shadow_soak_source_attempts: CounterVec,
    pub shadow_soak_placement: CounterVec,
    pub shadow_soak_projected_balance: CounterVec,
    pub shadow_soak_overlap: HistogramVec,
    pub shadow_soak_gain: Histogram,
    pub shadow_soak_source_overlap: HistogramVec,
    pub shadow_soak_source_gain: Histogram,
    pub shadow_soak_complete: Gauge,
    pub shadow_soak_duration: Gauge,
    pub compat_attested: GaugeVec,
    pub compat_attestation_checks: CounterVec,
    pub kv_event_up: GaugeVec,
    pub kv_event_trusted: GaugeVec,
    pub kv_event_generation: GaugeVec,
    pub kv_event_index_entries: GaugeVec,
    pub kv_event_batches: CounterVec,
    pub kv_event_blocks: CounterVec,
    pub kv_event_clears: CounterVec,
    pub kv_event_filtered: CounterVec,
    pub kv_event_reconnects: CounterVec,
    pub kv_event_replay_batches: HistogramVec,
    pub kv_event_replay_duration: HistogramVec,
    pub kv_event_replay_bytes: HistogramVec,
    pub kv_event_replay_progress: HistogramVec,
    pub snapshot_route_enabled: Gauge,
    pub snapshot_route_ready: GaugeVec,
    pub snapshot_route_attempts_active: GaugeVec,
    pub snapshot_route_connections_active: GaugeVec,
    pub snapshot_route_attempts: CounterVec,
    pub snapshot_route_attempt_results: CounterVec,
    pub cache_isolation_requests: CounterVec,
    pub route_saturation: CounterVec,
    pub upstream_prefill_tokens_inflight: GaugeVec,
    pub upstream_warmup_ramp_fraction: GaugeVec,
    pub route_p2c: CounterVec,
    pub route_adaptive_cost: CounterVec,
    pub upstream_ewma_error_rate: GaugeVec,
    pub upstream_probe_rtt_seconds: GaugeVec,
    pub upstream_marginal_cost_seconds: GaugeVec,
    pub shadow_eval: CounterVec,
    pub shadow_eval_ttft: HistogramVec,
    pub model_compaction_routes: CounterVec,
}

impl Metrics {
    /// Creates and registers the dashboard-compatible metric surface.
    ///
    /// # Errors
    ///
    /// Returns a Prometheus error if a descriptor is invalid or already registered.
    #[allow(clippy::too_many_lines)]
    pub fn new(registry: &Registry) -> Result<Self, prometheus::Error> {
        let latency = vec![
            0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0,
            80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0,
        ];
        let tokens = vec![
            256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0, 131_072.0,
        ];
        let tps = vec![
            1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 120.0, 180.0, 240.0,
        ];
        let counter = |name, help, labels| CounterVec::new(Opts::new(name, help), labels);
        let histogram = |name, help, buckets, labels| {
            HistogramVec::new(HistogramOpts::new(name, help).buckets(buckets), labels)
        };
        let gauge = |name, help, labels| GaugeVec::new(Opts::new(name, help), labels);

        let metrics = Self {
            requests: counter(
                "ramjet_requests_total",
                "Completed proxied requests",
                &["endpoint", "code", "stream"],
            )?,
            inflight: Gauge::with_opts(Opts::new(
                "ramjet_requests_inflight",
                "Requests currently in flight",
            ))?,
            duration: histogram(
                "ramjet_request_duration_seconds",
                "Full request duration",
                vec![
                    0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0,
                ],
                &["endpoint"],
            )?,
            ttft: histogram(
                "ramjet_ttft_seconds",
                "Time to first generated token or tool-call delta (streaming only)",
                latency.clone(),
                &["endpoint"],
            )?,
            prompt_tokens: counter(
                "ramjet_prompt_tokens_total",
                "Prompt tokens processed",
                &["endpoint"],
            )?,
            cached_tokens: counter(
                "ramjet_cached_prompt_tokens_total",
                "Prompt tokens served from KV prefix cache",
                &["endpoint"],
            )?,
            model_prompt_tokens: counter(
                "ramjet_model_prompt_tokens_total",
                "Prompt tokens processed by configured model",
                &["model"],
            )?,
            model_cached_tokens: counter(
                "ramjet_model_cached_prompt_tokens_total",
                "Prompt tokens served from KV prefix cache by configured model",
                &["model"],
            )?,
            cache_requests: counter(
                "ramjet_cache_requests_total",
                "Completed responses by exact upstream-reported prompt-cache outcome",
                &["endpoint", "outcome"],
            )?,
            cache_ttft: histogram(
                "ramjet_cache_ttft_seconds",
                "TTFT by exact upstream-reported prompt-cache outcome (streaming responses only)",
                latency.clone(),
                &["endpoint", "outcome"],
            )?,
            completion_tokens: counter(
                "ramjet_completion_tokens_total",
                "Tokens generated",
                &["endpoint"],
            )?,
            model_completion_tokens: counter(
                "ramjet_model_completion_tokens_total",
                "Tokens generated by configured model",
                &["model"],
            )?,
            model_requests: counter(
                "ramjet_model_requests_total",
                "Successful inference responses with usage accounting by configured model",
                &["model"],
            )?,
            model_request_outcomes: counter(
                "ramjet_model_request_outcomes_total",
                "Terminal inference request outcomes by configured model",
                &["model", "outcome"],
            )?,
            context_size: histogram(
                "ramjet_context_tokens",
                "Per-request prompt size (tokens)",
                tokens,
                &["endpoint"],
            )?,
            output_size: histogram(
                "ramjet_output_tokens",
                "Per-request completion size (tokens)",
                vec![
                    64.0, 256.0, 1024.0, 4096.0, 8192.0, 16384.0, 32768.0, 65536.0,
                ],
                &["endpoint"],
            )?,
            decode_tps: histogram(
                "ramjet_decode_tokens_per_second",
                "Per-request decode throughput (completion tokens / time after first generated token)",
                tps,
                &["endpoint"],
            )?,
            tpot: histogram(
                "ramjet_time_per_output_token_seconds",
                "Per-request mean time per output token after the first token",
                vec![
                    0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
                    0.5, 0.75, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0,
                ],
                &["endpoint"],
            )?,
            request_bytes: histogram(
                "ramjet_request_body_bytes",
                "Request body size",
                vec![
                    1_024.0,
                    16_384.0,
                    131_072.0,
                    524_288.0,
                    2_097_152.0,
                    8_388_608.0,
                ],
                &["endpoint"],
            )?,
            response_bytes: histogram(
                "ramjet_response_body_bytes",
                "Response body size",
                vec![
                    1_024.0,
                    16_384.0,
                    131_072.0,
                    524_288.0,
                    2_097_152.0,
                    8_388_608.0,
                ],
                &["endpoint"],
            )?,
            parse_failures: counter(
                "ramjet_usage_parse_failures_total",
                "Responses where no usage block could be extracted",
                &["endpoint"],
            )?,
            finish_reasons: counter(
                "ramjet_finish_reasons_total",
                "Successful responses by finish reason",
                &["endpoint", "reason"],
            )?,
            upstream_up: gauge(
                "ramjet_upstream_up",
                "Whether the upstream passes the configured serving-admission probe",
                &["upstream"],
            )?,
            upstream_info: gauge(
                "ramjet_upstream_info",
                "Constant 1 naming the node each upstream runs on",
                &["upstream", "node"],
            )?,
            upstream_warmup_ready: gauge(
                "ramjet_upstream_warmup_ready",
                "Whether passive recovery warmup reached its stable admission boundary",
                &["upstream"],
            )?,
            upstream_warmup_admission: counter(
                "ramjet_upstream_warmup_admission_total",
                "Passive recovery warmup observations by upstream, mode, and bounded outcome",
                &["upstream", "mode", "outcome"],
            )?,
            idle_drain_state: gauge(
                "ramjet_idle_drain_state",
                "Idle-drain state per upstream (0=warm, 1=draining, 2=drained)",
                &["upstream"],
            )?,
            idle_drain_desired_running: gauge(
                "ramjet_idle_drain_desired_running",
                "Whether the idle-drain policy wants this engine left running",
                &["upstream"],
            )?,
            idle_drain_safe_to_stop: gauge(
                "ramjet_idle_drain_safe_to_stop",
                "Whether this upstream is fenced and quiet, so stopping it now interrupts no dispatched request",
                &["upstream"],
            )?,
            idle_drain_transitions: counter(
                "ramjet_idle_drain_transitions_total",
                "Idle-drain state transitions by upstream and target state",
                &["upstream", "state"],
            )?,
            idle_drain_fleet_idle: prometheus::Gauge::new(
                "ramjet_idle_drain_fleet_idle",
                "Whether the fleet is currently inside its configured idle window",
            )?,
            idle_drain_load_per_replica: prometheus::Gauge::new(
                "ramjet_idle_drain_load_per_replica",
                "Mean in-flight requests across serving replicas, the utilization release's decision input",
            )?,
            engine_park_state: gauge(
                "ramjet_engine_park_state",
                "Engine sleep state per upstream (0=awake, 1=parking, 2=parked, 3=waking, 4=unknown)",
                &["upstream"],
            )?,
            engine_park_actions: counter(
                "ramjet_engine_park_actions_total",
                "Engine sleep/wake actuations by upstream, action, and outcome",
                &["upstream", "action", "outcome"],
            )?,
            engine_park_action_seconds: histogram(
                "ramjet_engine_park_action_seconds",
                "Wall time of engine sleep/wake actuations by action",
                vec![0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0],
                &["action"],
            )?,
            upstream_probe_time: gauge(
                "ramjet_upstream_probe_duration_seconds",
                "Duration of the latest upstream readiness probe",
                &["upstream"],
            )?,
            upstream_probe_errors: counter(
                "ramjet_upstream_probe_failures_total",
                "Failed upstream readiness probes",
                &["upstream", "reason"],
            )?,
            upstream_probe_suppressed: counter(
                "ramjet_upstream_probe_suppressed_total",
                "Failed readiness probes that did not fence the upstream because it had completed a real request within the recent-serving window",
                &["upstream", "reason"],
            )?,
            route_fail_open: prometheus::Gauge::new(
                "ramjet_route_fail_open",
                "Whether routing is currently dispatching into upstreams that are all marked down, because shedding every request is worse than trying a busy engine",
            )?,
            route_fail_open_dispatches: counter(
                "ramjet_route_fail_open_dispatches_total",
                "Requests dispatched to an upstream that was marked down because no upstream was healthy",
                &["upstream"],
            )?,
            upstream_compatibility_admitted: gauge(
                "ramjet_upstream_compatibility_admitted",
                "Whether the latest atomic serving identity matches the configured manifest",
                &["upstream"],
            )?,
            upstream_admission_checks: counter(
                "ramjet_upstream_admission_checks_total",
                "Atomic serving-identity checks by bounded outcome",
                &["upstream", "outcome"],
            )?,
            dspark_guard_state: gauge(
                "ramjet_dspark_guard_state",
                "One-hot DSpark reliability state by opaque replica ordinal",
                &["replica", "state"],
            )?,
            dspark_guard_windows: counter(
                "ramjet_dspark_guard_windows_total",
                "DSpark reliability samples by opaque replica ordinal and bounded outcome",
                &["replica", "outcome"],
            )?,
            dspark_guard_quarantines: counter(
                "ramjet_dspark_guard_quarantines_total",
                "DSpark reliability quarantines by opaque replica ordinal and bounded reason",
                &["replica", "reason"],
            )?,
            dspark_guard_persistence_failures: counter(
                "ramjet_dspark_guard_persistence_failures_total",
                "DSpark durable quarantine failures by opaque replica ordinal and fixed operation",
                &["replica", "operation"],
            )?,
            dspark_guard_measurement_available: gauge(
                "ramjet_dspark_guard_measurement_available",
                "Whether the latest DSpark window produced internally consistent deltas",
                &["replica"],
            )?,
            dspark_guard_strict_acceptance: gauge(
                "ramjet_dspark_guard_strict_acceptance_ratio",
                "Accepted divided by proposed draft tokens in the latest valid window",
                &["replica"],
            )?,
            dspark_guard_effective_tokens_per_step: gauge(
                "ramjet_dspark_guard_effective_tokens_per_step",
                "One target token plus accepted draft tokens per draft step in the latest valid window",
                &["replica"],
            )?,
            dspark_guard_position_acceptance: gauge(
                "ramjet_dspark_guard_position_acceptance_ratio",
                "Accepted draft tokens at one fixed position divided by draft steps in the latest valid window",
                &["replica", "position"],
            )?,
            upstream_errors: counter(
                "ramjet_upstream_errors_total",
                "Proxied requests that failed before receiving a complete upstream response",
                &["endpoint", "reason"],
            )?,
            upstream_failovers: counter(
                "ramjet_upstream_failovers_total",
                "Requests served by a later candidate after the first attempt failed, by that failure",
                &["from", "to", "reason"],
            )?,
            client_disconnects: counter(
                "ramjet_client_disconnects_total",
                "Requests cancelled because the downstream client disconnected",
                &["endpoint"],
            )?,
            last_upstream_success: gauge(
                "ramjet_last_upstream_success_timestamp_seconds",
                "Unix timestamp of the latest successful upstream serving-admission probe",
                &["upstream"],
            )?,
            upstream_requests: counter(
                "ramjet_upstream_requests_total",
                "Requests dispatched per upstream engine",
                &["upstream", "code"],
            )?,
            route_decisions: counter(
                "ramjet_route_decisions_total",
                "Routing decisions by outcome (overlap|load|rr|single)",
                &["outcome"],
            )?,
            route_overlap: Histogram::with_opts(
                HistogramOpts::new(
                    "ramjet_route_overlap_blocks",
                    "Prefix-cache overlap depth of the chosen upstream, in fingerprint blocks",
                )
                .buckets(vec![
                    0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0,
                ]),
            )?,
            route_affinity: Histogram::with_opts(
                HistogramOpts::new(
                    "ramjet_route_affinity_blocks",
                    "Bounded prefix overlap contribution used in the route score",
                )
                .buckets(vec![0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]),
            )?,
            route_speculation_profile: counter(
                "ramjet_route_speculation_profile_total",
                "Approximate profile-aware route decisions by bounded mode, request preference, and outcome",
                &["mode", "preference", "outcome"],
            )?,
            route_prefix_single_flight: counter(
                "ramjet_route_prefix_single_flight_total",
                "Bounded concurrent cold-prefix coalescing decisions by mode and outcome",
                &["mode", "outcome"],
            )?,
            route_long_prompt: counter(
                "ramjet_route_long_prompt_total",
                "Requests at or above the long-prompt threshold by selected upstream and lane or fallback outcome",
                &["upstream", "outcome"],
            )?,
            route_long_prompt_short: counter(
                "ramjet_route_long_prompt_short_total",
                "Requests below the long-prompt threshold under an exclusive lane, by first selected upstream and excluded or excluded_fallback outcome",
                &["upstream", "outcome"],
            )?,
            route_long_session: counter(
                "ramjet_route_long_session_total",
                "Long-conversation placement decisions by first selected upstream and fits, moved, or all_crowded outcome",
                &["upstream", "outcome"],
            )?,
            route_long_session_resident_tokens: gauge(
                "ramjet_route_long_session_resident_tokens",
                "Modelled resident long-conversation prompt tokens per upstream",
                &["upstream"],
            )?,
            route_affinity_horizon: counter(
                "ramjet_route_affinity_horizon_total",
                "Time-decayed affinity decisions by bounded mode and outcome",
                &["mode", "outcome"],
            )?,
            route_affinity_horizon_seconds: gauge(
                "ramjet_route_affinity_horizon_seconds",
                "Estimated prefix-cache eviction horizon per upstream; +Inf while unbounded",
                &["upstream"],
            )?,
            route_stale_overlap: Histogram::with_opts(
                HistogramOpts::new(
                    "ramjet_route_stale_overlap_blocks",
                    "Served leading blocks on the chosen upstream older than its eviction horizon",
                )
                .buckets(vec![0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]),
            )?,
            session_affinity: counter(
                "ramjet_session_affinity_total",
                "Opaque-session primary/secondary shadow decisions by endpoint and bounded outcome",
                &["endpoint", "outcome"],
            )?,
            upstream_inflight: gauge(
                "ramjet_upstream_inflight",
                "In-flight requests per upstream",
                &["upstream"],
            )?,
            upstream_load_units: gauge(
                "ramjet_upstream_load_units",
                "Size-weighted in-flight work used by the router",
                &["upstream"],
            )?,
            tokenizer_shadow: counter(
                "ramjet_tokenizer_shadow_total",
                "Selective tokenizer observations by backend, endpoint, and outcome",
                &["backend", "endpoint", "outcome"],
            )?,
            tokenizer_duration: histogram(
                "ramjet_tokenizer_duration_seconds",
                "Background tokenizer request duration",
                vec![
                    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0,
                ],
                &["backend", "endpoint"],
            )?,
            tokenizer_tokens: histogram(
                "ramjet_tokenizer_tokens",
                "Exact tokens returned by a background tokenizer observation",
                vec![
                    256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ],
                &["backend", "endpoint"],
            )?,
            tokenizer_queue_depth: Gauge::with_opts(Opts::new(
                "ramjet_tokenizer_queue_depth",
                "Background tokenizer jobs waiting for a bounded worker",
            ))?,
            exact_route_shadow: counter(
                "ramjet_exact_route_shadow_total",
                "Exact-token counterfactuals by token backend, endpoint, and bounded outcome",
                &["backend", "endpoint", "outcome"],
            )?,
            exact_route_preroute: counter(
                "ramjet_exact_route_preroute_total",
                "Pre-route exact-token shadow attempts by endpoint and bounded outcome",
                &["endpoint", "outcome"],
            )?,
            exact_route_placement: counter(
                "ramjet_exact_route_placement_total",
                "Exact placement policy decisions by mode, endpoint, and bounded outcome",
                &["mode", "endpoint", "outcome"],
            )?,
            exact_route_canary: counter(
                "ramjet_exact_route_canary_total",
                "Exact placement canary admissions by endpoint and bounded outcome",
                &["endpoint", "outcome"],
            )?,
            exact_route_preroute_duration: histogram(
                "ramjet_exact_route_preroute_duration_seconds",
                "Latency added by bounded pre-route tokenization and exact lookup",
                vec![
                    0.000_1, 0.000_25, 0.000_5, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
                    0.5,
                ],
                &["endpoint", "stage"],
            )?,
            exact_route_overlap: histogram(
                "ramjet_exact_route_overlap_tokens",
                "Exact cached-prefix tokens for the selected and best eligible engine",
                vec![
                    0.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ],
                &["endpoint", "choice"],
            )?,
            exact_route_gain: histogram(
                "ramjet_exact_route_gain_tokens",
                "Additional exact cached-prefix tokens available over the selected engine",
                vec![
                    0.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ],
                &["endpoint"],
            )?,
            exact_route_residency_delta: histogram(
                "ramjet_exact_route_residency_delta_tokens",
                "Trusted exact-inventory token delta for shadow cold-balance candidates",
                vec![
                    0.0,
                    32_768.0,
                    65_536.0,
                    131_072.0,
                    262_144.0,
                    524_288.0,
                    1_048_576.0,
                    2_097_152.0,
                    4_194_304.0,
                    8_388_608.0,
                ],
                &["endpoint"],
            )?,
            exact_route_projected_balance: counter(
                "ramjet_exact_route_projected_balance_total",
                "Observation-only cold-balance decisions using exact residency plus load-equivalent in-flight pressure",
                &["endpoint", "outcome"],
            )?,
            exact_route_projected_residency_delta: histogram(
                "ramjet_exact_route_projected_residency_delta_tokens",
                "Projected token-pressure delta for observation-only cold-balance candidates",
                vec![
                    0.0,
                    32_768.0,
                    65_536.0,
                    131_072.0,
                    262_144.0,
                    524_288.0,
                    1_048_576.0,
                    2_097_152.0,
                    4_194_304.0,
                    8_388_608.0,
                ],
                &["endpoint"],
            )?,
            shadow_soak_enabled: Gauge::with_opts(Opts::new(
                "ramjet_shadow_soak_enabled",
                "Whether the bounded route-only snapshot shadow soak is enabled",
            ))?,
            shadow_soak_phase: gauge(
                "ramjet_shadow_soak_phase",
                "Current bounded soak phase as a one-hot fixed-label gauge",
                &["phase"],
            )?,
            shadow_soak_sources: Gauge::with_opts(Opts::new(
                "ramjet_shadow_soak_sources",
                "Accepted in-memory source decisions for the bounded soak",
            ))?,
            shadow_soak_source_token_bytes: Gauge::with_opts(Opts::new(
                "ramjet_shadow_soak_source_token_bytes",
                "In-memory exact-token bytes retained by the bounded soak",
            ))?,
            shadow_soak_attempts: counter(
                "ramjet_shadow_soak_attempts_total",
                "Bounded soak attempts by revision-fenced terminal outcome",
                &["outcome"],
            )?,
            shadow_soak_comparisons: counter(
                "ramjet_shadow_soak_comparisons_total",
                "Revision-stable exact versus approximate soak comparisons",
                &["outcome"],
            )?,
            shadow_soak_source_comparisons: counter(
                "ramjet_shadow_soak_source_comparisons_total",
                "Contemporaneous exact versus approximate source comparisons",
                &["outcome"],
            )?,
            shadow_soak_source_attempts: counter(
                "ramjet_shadow_soak_source_attempts_total",
                "Contemporaneous source exact evaluation attempts by terminal outcome",
                &["outcome"],
            )?,
            shadow_soak_placement: counter(
                "ramjet_shadow_soak_placement_total",
                "Contemporaneous source placement sweep by load delta and outcome",
                &["max_load_delta", "outcome"],
            )?,
            shadow_soak_projected_balance: counter(
                "ramjet_shadow_soak_projected_balance_total",
                "Contemporaneous source cold-balance sweep by load delta and outcome",
                &["max_load_delta", "outcome"],
            )?,
            shadow_soak_overlap: histogram(
                "ramjet_shadow_soak_overlap_tokens",
                "Exact overlap observed by the bounded soak",
                vec![
                    0.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ],
                &["choice"],
            )?,
            shadow_soak_gain: Histogram::with_opts(
                HistogramOpts::new(
                    "ramjet_shadow_soak_gain_tokens",
                    "Additional exact cached-prefix tokens in bounded soak comparisons",
                )
                .buckets(vec![
                    0.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ]),
            )?,
            shadow_soak_source_overlap: histogram(
                "ramjet_shadow_soak_source_overlap_tokens",
                "Contemporaneous exact overlap in captured source decisions",
                vec![
                    0.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ],
                &["choice"],
            )?,
            shadow_soak_source_gain: Histogram::with_opts(
                HistogramOpts::new(
                    "ramjet_shadow_soak_source_gain_tokens",
                    "Contemporaneous exact cached-prefix gain in source decisions",
                )
                .buckets(vec![
                    0.0, 256.0, 1_024.0, 4_096.0, 8_192.0, 16_384.0, 32_768.0, 65_536.0, 98_304.0,
                    131_072.0, 262_144.0, 393_216.0,
                ]),
            )?,
            shadow_soak_complete: Gauge::with_opts(Opts::new(
                "ramjet_shadow_soak_complete",
                "Whether the bounded soak reached its stable comparison target",
            ))?,
            shadow_soak_duration: Gauge::with_opts(Opts::new(
                "ramjet_shadow_soak_duration_seconds",
                "Wall time of the completed or failed bounded soak",
            ))?,
            compat_attested: gauge(
                "ramjet_compat_attested",
                "Whether an upstream matches the active exact-route compatibility manifest",
                &["upstream"],
            )?,
            compat_attestation_checks: counter(
                "ramjet_compat_attestation_checks_total",
                "Runtime compatibility checks by upstream and bounded outcome",
                &["upstream", "outcome"],
            )?,
            kv_event_up: gauge(
                "ramjet_kv_event_up",
                "Whether the per-upstream KV-event shadow consumer is connected",
                &["upstream"],
            )?,
            kv_event_trusted: gauge(
                "ramjet_kv_event_trusted",
                "Whether the per-upstream exact KV inventory has an authoritative generation",
                &["upstream"],
            )?,
            kv_event_generation: gauge(
                "ramjet_kv_event_generation",
                "Current fenced KV-event generation per upstream",
                &["upstream"],
            )?,
            kv_event_index_entries: gauge(
                "ramjet_kv_event_index_entries",
                "Resident exact KV index entries by bounded kind",
                &["upstream", "kind"],
            )?,
            kv_event_batches: counter(
                "ramjet_kv_event_batches_total",
                "KV-event batches by source and bounded processing outcome",
                &["upstream", "source", "outcome"],
            )?,
            kv_event_blocks: counter(
                "ramjet_kv_event_blocks_total",
                "Accepted exact-index block mutations by event source and action",
                &["upstream", "source", "action"],
            )?,
            kv_event_clears: counter(
                "ramjet_kv_event_clears_total",
                "Accepted exact-index clear events by event source",
                &["upstream", "source"],
            )?,
            kv_event_filtered: counter(
                "ramjet_kv_event_filtered_total",
                "KV events conservatively excluded from the exact index by bounded reason",
                &["upstream", "source", "reason"],
            )?,
            kv_event_reconnects: counter(
                "ramjet_kv_event_reconnects_total",
                "KV-event consumer reconnect attempts by bounded reason",
                &["upstream", "reason"],
            )?,
            kv_event_replay_batches: histogram(
                "ramjet_kv_event_replay_batches",
                "Number of batches in a bounded KV-event replay response",
                vec![
                    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0,
                ],
                &["upstream"],
            )?,
            kv_event_replay_duration: histogram(
                "ramjet_kv_event_replay_duration_seconds",
                "Content-free KV-event replay wall time by bounded phase and terminal outcome",
                latency.clone(),
                &["upstream", "phase", "outcome"],
            )?,
            kv_event_replay_bytes: histogram(
                "ramjet_kv_event_replay_bytes",
                "KV-event replay wire or payload bytes by terminal outcome",
                vec![
                    1_024.0,
                    16_384.0,
                    262_144.0,
                    1_048_576.0,
                    16_777_216.0,
                    67_108_864.0,
                    268_435_456.0,
                    536_870_912.0,
                    1_073_741_824.0,
                ],
                &["upstream", "kind", "outcome"],
            )?,
            kv_event_replay_progress: histogram(
                "ramjet_kv_event_replay_progress_batches",
                "KV-event replay message progress by kind and terminal outcome",
                vec![
                    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 4096.0,
                    8192.0, 16384.0,
                ],
                &["upstream", "kind", "outcome"],
            )?,
            snapshot_route_enabled: Gauge::with_opts(Opts::new(
                "ramjet_snapshot_route_enabled",
                "Whether LB snapshot companion consumption is configured",
            ))?,
            snapshot_route_ready: gauge(
                "ramjet_snapshot_route_ready",
                "Whether the LB has an authoritative published companion inventory",
                &["engine"],
            )?,
            snapshot_route_attempts_active: gauge(
                "ramjet_snapshot_route_attempts_active",
                "Reconnect attempts currently owned by the LB",
                &["engine"],
            )?,
            snapshot_route_connections_active: gauge(
                "ramjet_snapshot_route_connections_active",
                "Connected companion sessions currently owned by the LB",
                &["engine"],
            )?,
            snapshot_route_attempts: counter(
                "ramjet_snapshot_route_attempts_total",
                "LB snapshot companion attempts by bounded kind",
                &["engine", "kind"],
            )?,
            snapshot_route_attempt_results: counter(
                "ramjet_snapshot_route_attempt_results_total",
                "LB snapshot companion attempt results by bounded outcome",
                &["engine", "outcome"],
            )?,
            cache_isolation_requests: counter(
                "ramjet_cache_isolation_requests_total",
                "Requests handled under per-principal prefix cache isolation by outcome",
                &["outcome"],
            )?,
            route_saturation: counter(
                "ramjet_route_saturation_total",
                "Sticky-until-saturated routing decisions by upstream and outcome",
                &["upstream", "outcome"],
            )?,
            upstream_prefill_tokens_inflight: gauge(
                "ramjet_upstream_prefill_tokens_inflight",
                "Uncapped estimated uncached prefill tokens currently in flight per upstream",
                &["upstream"],
            )?,
            upstream_warmup_ramp_fraction: gauge(
                "ramjet_upstream_warmup_ramp_fraction",
                "Remaining gradual warmup ramp bias fraction (0..1) per upstream",
                &["upstream"],
            )?,
            route_p2c: counter(
                "ramjet_route_p2c_total",
                "Power-of-two-choices cold-assignment outcomes",
                &["outcome"],
            )?,
            route_adaptive_cost: counter(
                "ramjet_route_adaptive_cost_total",
                "Adaptive latency-gradient and error-folded cost outcomes",
                &["mode", "outcome"],
            )?,
            upstream_ewma_error_rate: gauge(
                "ramjet_upstream_ewma_error_rate",
                "Time-decayed EWMA upstream error rate (0..1)",
                &["upstream"],
            )?,
            upstream_probe_rtt_seconds: gauge(
                "ramjet_upstream_probe_rtt_seconds",
                "EWMA readiness probe round-trip time in seconds per upstream",
                &["upstream"],
            )?,
            upstream_marginal_cost_seconds: gauge(
                "ramjet_upstream_marginal_cost_seconds",
                "Estimated marginal latency cost (1/mu'(N) + 2*RTT) in seconds per upstream",
                &["upstream"],
            )?,
            shadow_eval: counter(
                "ramjet_shadow_eval_total",
                "Dark-launch shadow evaluation mirror requests by source, target, and outcome",
                &["source_model", "target_model", "outcome"],
            )?,
            shadow_eval_ttft: histogram(
                "ramjet_shadow_eval_ttft_seconds",
                "Time to first byte/token on dark-launch shadow evaluation requests",
                latency,
                &["target_model"],
            )?,
            model_compaction_routes: counter(
                "ramjet_model_compaction_routes_total",
                "Compaction-boundary model routing outcomes",
                &["outcome"],
            )?,
        };
        for mode in ["off", "shadow", "prefer"] {
            for outcome in crate::prefix_single_flight::PREFIX_SINGLE_FLIGHT_OUTCOMES {
                metrics
                    .route_prefix_single_flight
                    .with_label_values(&[mode, outcome]);
            }
            metrics
                .route_prefix_single_flight
                .with_label_values(&[mode, "moved"]);
        }
        for endpoint in ["chat", "messages", "responses", "completions", "other"] {
            metrics.prompt_tokens.with_label_values(&[endpoint]);
            metrics.cached_tokens.with_label_values(&[endpoint]);
            for outcome in ["cold", "partial", "full", "unknown"] {
                metrics
                    .cache_requests
                    .with_label_values(&[endpoint, outcome]);
                metrics.cache_ttft.with_label_values(&[endpoint, outcome]);
            }
            for outcome in [
                "kept_selected",
                "would_balance",
                "kept_delta_gate",
                "kept_load_gate",
                "fallback",
            ] {
                metrics
                    .exact_route_projected_balance
                    .with_label_values(&[endpoint, outcome]);
            }
            for outcome in SessionAffinityOutcome::ALL.map(SessionAffinityOutcome::label) {
                metrics
                    .session_affinity
                    .with_label_values(&[endpoint, outcome]);
            }
        }
        for mode in ["off", "observe", "enforce"] {
            for outcome in crate::affinity_horizon::AffinityHorizonOutcome::ALL
                .map(crate::affinity_horizon::AffinityHorizonOutcome::label)
            {
                metrics
                    .route_affinity_horizon
                    .with_label_values(&[mode, outcome]);
            }
        }
        for mode in ["off", "shadow", "prefer"] {
            for preference in ["neutral", "standard", "mtp"] {
                for outcome in crate::router::SpeculationRouteOutcome::ALL
                    .map(crate::router::SpeculationRouteOutcome::label)
                {
                    metrics
                        .route_speculation_profile
                        .with_label_values(&[mode, preference, outcome]);
                }
            }
        }
        for phase in [
            "off",
            "collecting",
            "ready",
            "running",
            "complete",
            "failed",
        ] {
            metrics.shadow_soak_phase.with_label_values(&[phase]);
        }
        for outcome in [
            "stable",
            "inventory_changed",
            "inventory_untrusted",
            "lookup_error",
            "candidate_mismatch",
            "attestation_wait",
            "attestation_changed",
            "cancelled",
            "attempt_limit",
            "timeout",
            "other",
        ] {
            metrics.shadow_soak_attempts.with_label_values(&[outcome]);
        }
        for outcome in ["agree", "would_move", "tie", "all_zero"] {
            metrics
                .shadow_soak_comparisons
                .with_label_values(&[outcome]);
            metrics
                .shadow_soak_source_comparisons
                .with_label_values(&[outcome]);
        }
        for outcome in [
            "stable",
            "tokenizer_unavailable",
            "inventory_changed",
            "inventory_untrusted",
            "lookup_error",
            "candidate_mismatch",
            "attestation_changed",
            "other",
        ] {
            metrics
                .shadow_soak_source_attempts
                .with_label_values(&[outcome]);
        }
        for max_load_delta in ["0", "1", "2", "4"] {
            for outcome in [
                "would_move",
                "kept_agree",
                "kept_tie",
                "kept_all_zero",
                "kept_ambiguous",
                "kept_gain_gate",
                "kept_load_gate",
                "would_balance",
                "kept_balance_delta_gate",
                "kept_balance_load_gate",
                "fallback",
            ] {
                metrics
                    .shadow_soak_placement
                    .with_label_values(&[max_load_delta, outcome]);
            }
            for outcome in [
                "not_cold",
                "kept_selected",
                "would_balance",
                "kept_delta_gate",
                "kept_load_gate",
                "fallback",
            ] {
                metrics
                    .shadow_soak_projected_balance
                    .with_label_values(&[max_load_delta, outcome]);
            }
        }
        for choice in ["selected", "best"] {
            metrics.shadow_soak_overlap.with_label_values(&[choice]);
            metrics
                .shadow_soak_source_overlap
                .with_label_values(&[choice]);
        }
        for collector in metrics.collectors() {
            registry.register(collector)?;
        }
        Ok(metrics)
    }

    /// Create one fixed-label observer for a configured snapshot source.
    ///
    /// The label is derived only from the configuration index. Endpoint URLs,
    /// socket paths, identities, and protocol errors never become labels. All
    /// bounded series are instantiated before the owner task starts.
    #[must_use]
    pub fn snapshot_route_observer(&self, index: usize) -> Arc<dyn SnapshotReconnectObserver> {
        let observer = SnapshotRouteMetricsObserver {
            engine: format!("engine-{index}"),
            ready: self.snapshot_route_ready.clone(),
            attempts_active: self.snapshot_route_attempts_active.clone(),
            connections_active: self.snapshot_route_connections_active.clone(),
            attempts: self.snapshot_route_attempts.clone(),
            results: self.snapshot_route_attempt_results.clone(),
        };
        observer.initialize_series();
        Arc::new(observer)
    }

    /// Pre-initialize every configured engine slot before an owner can start.
    pub fn initialize_snapshot_route(&self, source_count: usize, enabled: bool) {
        self.snapshot_route_enabled.set(f64::from(enabled));
        for index in 0..source_count {
            drop(self.snapshot_route_observer(index));
        }
    }

    /// Pre-initialize the bounded model-usage surface from reviewed config.
    /// Client-provided model strings must never be used to create labels.
    pub fn initialize_model_usage<'a>(&self, models: impl IntoIterator<Item = &'a str>) {
        for model in models {
            self.model_prompt_tokens.with_label_values(&[model]);
            self.model_cached_tokens.with_label_values(&[model]);
            self.model_completion_tokens.with_label_values(&[model]);
            self.model_requests.with_label_values(&[model]);
            for outcome in ["complete", "upstream_error", "client_disconnect"] {
                self.model_request_outcomes
                    .with_label_values(&[model, outcome]);
            }
        }
    }

    #[allow(clippy::too_many_lines)] // One registration entry per public series.
    fn collectors(&self) -> Vec<Box<dyn prometheus::core::Collector>> {
        vec![
            Box::new(self.requests.clone()),
            Box::new(self.inflight.clone()),
            Box::new(self.duration.clone()),
            Box::new(self.ttft.clone()),
            Box::new(self.prompt_tokens.clone()),
            Box::new(self.cached_tokens.clone()),
            Box::new(self.model_prompt_tokens.clone()),
            Box::new(self.model_cached_tokens.clone()),
            Box::new(self.cache_requests.clone()),
            Box::new(self.cache_ttft.clone()),
            Box::new(self.completion_tokens.clone()),
            Box::new(self.model_completion_tokens.clone()),
            Box::new(self.model_requests.clone()),
            Box::new(self.model_request_outcomes.clone()),
            Box::new(self.context_size.clone()),
            Box::new(self.output_size.clone()),
            Box::new(self.decode_tps.clone()),
            Box::new(self.tpot.clone()),
            Box::new(self.request_bytes.clone()),
            Box::new(self.response_bytes.clone()),
            Box::new(self.parse_failures.clone()),
            Box::new(self.finish_reasons.clone()),
            Box::new(self.upstream_up.clone()),
            Box::new(self.upstream_info.clone()),
            Box::new(self.upstream_warmup_ready.clone()),
            Box::new(self.upstream_warmup_admission.clone()),
            Box::new(self.idle_drain_state.clone()),
            Box::new(self.idle_drain_desired_running.clone()),
            Box::new(self.idle_drain_safe_to_stop.clone()),
            Box::new(self.idle_drain_transitions.clone()),
            Box::new(self.idle_drain_fleet_idle.clone()),
            Box::new(self.idle_drain_load_per_replica.clone()),
            Box::new(self.engine_park_state.clone()),
            Box::new(self.engine_park_actions.clone()),
            Box::new(self.engine_park_action_seconds.clone()),
            Box::new(self.upstream_probe_time.clone()),
            Box::new(self.upstream_probe_errors.clone()),
            Box::new(self.upstream_probe_suppressed.clone()),
            Box::new(self.route_fail_open.clone()),
            Box::new(self.route_fail_open_dispatches.clone()),
            Box::new(self.upstream_compatibility_admitted.clone()),
            Box::new(self.upstream_admission_checks.clone()),
            Box::new(self.dspark_guard_state.clone()),
            Box::new(self.dspark_guard_windows.clone()),
            Box::new(self.dspark_guard_quarantines.clone()),
            Box::new(self.dspark_guard_persistence_failures.clone()),
            Box::new(self.dspark_guard_measurement_available.clone()),
            Box::new(self.dspark_guard_strict_acceptance.clone()),
            Box::new(self.dspark_guard_effective_tokens_per_step.clone()),
            Box::new(self.dspark_guard_position_acceptance.clone()),
            Box::new(self.upstream_errors.clone()),
            Box::new(self.upstream_failovers.clone()),
            Box::new(self.client_disconnects.clone()),
            Box::new(self.last_upstream_success.clone()),
            Box::new(self.upstream_requests.clone()),
            Box::new(self.route_decisions.clone()),
            Box::new(self.route_overlap.clone()),
            Box::new(self.route_affinity.clone()),
            Box::new(self.route_speculation_profile.clone()),
            Box::new(self.route_prefix_single_flight.clone()),
            Box::new(self.route_long_prompt.clone()),
            Box::new(self.route_long_prompt_short.clone()),
            Box::new(self.route_long_session.clone()),
            Box::new(self.route_long_session_resident_tokens.clone()),
            Box::new(self.route_affinity_horizon.clone()),
            Box::new(self.route_affinity_horizon_seconds.clone()),
            Box::new(self.route_stale_overlap.clone()),
            Box::new(self.session_affinity.clone()),
            Box::new(self.upstream_inflight.clone()),
            Box::new(self.upstream_load_units.clone()),
            Box::new(self.tokenizer_shadow.clone()),
            Box::new(self.tokenizer_duration.clone()),
            Box::new(self.tokenizer_tokens.clone()),
            Box::new(self.tokenizer_queue_depth.clone()),
            Box::new(self.exact_route_shadow.clone()),
            Box::new(self.exact_route_preroute.clone()),
            Box::new(self.exact_route_placement.clone()),
            Box::new(self.exact_route_canary.clone()),
            Box::new(self.exact_route_preroute_duration.clone()),
            Box::new(self.exact_route_overlap.clone()),
            Box::new(self.exact_route_gain.clone()),
            Box::new(self.exact_route_residency_delta.clone()),
            Box::new(self.exact_route_projected_balance.clone()),
            Box::new(self.exact_route_projected_residency_delta.clone()),
            Box::new(self.shadow_soak_enabled.clone()),
            Box::new(self.shadow_soak_phase.clone()),
            Box::new(self.shadow_soak_sources.clone()),
            Box::new(self.shadow_soak_source_token_bytes.clone()),
            Box::new(self.shadow_soak_attempts.clone()),
            Box::new(self.shadow_soak_comparisons.clone()),
            Box::new(self.shadow_soak_source_comparisons.clone()),
            Box::new(self.shadow_soak_source_attempts.clone()),
            Box::new(self.shadow_soak_placement.clone()),
            Box::new(self.shadow_soak_projected_balance.clone()),
            Box::new(self.shadow_soak_overlap.clone()),
            Box::new(self.shadow_soak_gain.clone()),
            Box::new(self.shadow_soak_source_overlap.clone()),
            Box::new(self.shadow_soak_source_gain.clone()),
            Box::new(self.shadow_soak_complete.clone()),
            Box::new(self.shadow_soak_duration.clone()),
            Box::new(self.compat_attested.clone()),
            Box::new(self.compat_attestation_checks.clone()),
            Box::new(self.kv_event_up.clone()),
            Box::new(self.kv_event_trusted.clone()),
            Box::new(self.kv_event_generation.clone()),
            Box::new(self.kv_event_index_entries.clone()),
            Box::new(self.kv_event_batches.clone()),
            Box::new(self.kv_event_blocks.clone()),
            Box::new(self.kv_event_clears.clone()),
            Box::new(self.kv_event_filtered.clone()),
            Box::new(self.kv_event_reconnects.clone()),
            Box::new(self.kv_event_replay_batches.clone()),
            Box::new(self.kv_event_replay_duration.clone()),
            Box::new(self.kv_event_replay_bytes.clone()),
            Box::new(self.kv_event_replay_progress.clone()),
            Box::new(self.snapshot_route_enabled.clone()),
            Box::new(self.snapshot_route_ready.clone()),
            Box::new(self.snapshot_route_attempts_active.clone()),
            Box::new(self.snapshot_route_connections_active.clone()),
            Box::new(self.snapshot_route_attempts.clone()),
            Box::new(self.snapshot_route_attempt_results.clone()),
            Box::new(self.cache_isolation_requests.clone()),
            Box::new(self.route_saturation.clone()),
            Box::new(self.upstream_prefill_tokens_inflight.clone()),
            Box::new(self.upstream_warmup_ramp_fraction.clone()),
            Box::new(self.route_p2c.clone()),
            Box::new(self.route_adaptive_cost.clone()),
            Box::new(self.upstream_ewma_error_rate.clone()),
            Box::new(self.upstream_probe_rtt_seconds.clone()),
            Box::new(self.upstream_marginal_cost_seconds.clone()),
            Box::new(self.shadow_eval.clone()),
            Box::new(self.shadow_eval_ttft.clone()),
            Box::new(self.model_compaction_routes.clone()),
        ]
    }
}

struct SnapshotRouteMetricsObserver {
    engine: String,
    ready: GaugeVec,
    attempts_active: GaugeVec,
    connections_active: GaugeVec,
    attempts: CounterVec,
    results: CounterVec,
}

impl SnapshotRouteMetricsObserver {
    fn initialize_series(&self) {
        self.ready.with_label_values(&[&self.engine]);
        self.attempts_active.with_label_values(&[&self.engine]);
        self.connections_active.with_label_values(&[&self.engine]);
        for kind in SnapshotReconnectAttemptKind::ALL {
            self.attempts
                .with_label_values(&[&self.engine, kind.label()]);
        }
        for result in SnapshotReconnectAttemptResult::ALL {
            self.results
                .with_label_values(&[&self.engine, result.label()]);
        }
    }
}

impl SnapshotReconnectObserver for SnapshotRouteMetricsObserver {
    fn observe(&self, event: SnapshotReconnectEvent) {
        match event {
            SnapshotReconnectEvent::AttemptStarted(kind) => {
                self.attempts_active
                    .with_label_values(&[&self.engine])
                    .inc();
                self.attempts
                    .with_label_values(&[&self.engine, kind.label()])
                    .inc();
            }
            SnapshotReconnectEvent::AttemptSetupFailed(result) => {
                self.results
                    .with_label_values(&[&self.engine, result.label()])
                    .inc();
            }
            SnapshotReconnectEvent::ConnectionOpened => {
                self.connections_active
                    .with_label_values(&[&self.engine])
                    .inc();
            }
            SnapshotReconnectEvent::ConnectionClosed => {
                self.connections_active
                    .with_label_values(&[&self.engine])
                    .dec();
            }
            SnapshotReconnectEvent::AttemptFinished(result) => {
                self.attempts_active
                    .with_label_values(&[&self.engine])
                    .dec();
                self.results
                    .with_label_values(&[&self.engine, result.label()])
                    .inc();
            }
            SnapshotReconnectEvent::Readiness(ready) => {
                self.ready
                    .with_label_values(&[&self.engine])
                    .set(f64::from(ready));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)] // One inventory for the complete public metric surface.
    fn registers_core_serving_tokenizer_and_exact_route_metrics() {
        let registry = Registry::new();
        let metrics = Metrics::new(&registry).unwrap();
        metrics.initialize_model_usage(["glm-5.3-flash"]);
        metrics
            .requests
            .with_label_values(&["chat", "200", "false"])
            .inc();
        metrics
            .upstream_up
            .with_label_values(&["upstream-0"])
            .set(1.0);
        metrics
            .upstream_info
            .with_label_values(&["upstream-0", "node-0"])
            .set(1.0);
        metrics
            .upstream_compatibility_admitted
            .with_label_values(&["upstream-0"])
            .set(1.0);
        metrics
            .upstream_admission_checks
            .with_label_values(&["upstream-0", "match"])
            .inc();
        metrics
            .dspark_guard_state
            .with_label_values(&["0", "healthy"])
            .set(1.0);
        metrics
            .dspark_guard_windows
            .with_label_values(&["0", "healthy"])
            .inc();
        metrics
            .dspark_guard_quarantines
            .with_label_values(&["0", "zero_acceptance"])
            .inc();
        metrics
            .dspark_guard_persistence_failures
            .with_label_values(&["0", "quarantine"])
            .inc();
        metrics
            .dspark_guard_measurement_available
            .with_label_values(&["0"])
            .set(1.0);
        metrics
            .dspark_guard_strict_acceptance
            .with_label_values(&["0"])
            .set(0.5);
        metrics
            .dspark_guard_effective_tokens_per_step
            .with_label_values(&["0"])
            .set(3.0);
        metrics
            .dspark_guard_position_acceptance
            .with_label_values(&["0", "0"])
            .set(0.8);
        metrics.prompt_tokens.with_label_values(&["chat"]).inc();
        metrics.cached_tokens.with_label_values(&["chat"]).inc();
        metrics
            .route_affinity_horizon
            .with_label_values(&["observe", "would_move"])
            .inc();
        metrics
            .route_long_prompt
            .with_label_values(&["http://glm53sm120-c:8000", "lane"])
            .inc();
        metrics
            .route_long_prompt_short
            .with_label_values(&["http://glm53sm120-c:8000", "excluded"])
            .inc();
        metrics
            .route_long_session
            .with_label_values(&["http://glm53sm120-c:8000", "moved"])
            .inc();
        metrics
            .route_long_session_resident_tokens
            .with_label_values(&["http://glm53sm120-c:8000"])
            .set(350_000.0);
        metrics
            .route_affinity_horizon_seconds
            .with_label_values(&["0"])
            .set(f64::INFINITY);
        metrics.route_stale_overlap.observe(3.0);
        metrics
            .cache_requests
            .with_label_values(&["chat", "partial"])
            .inc();
        metrics
            .cache_ttft
            .with_label_values(&["chat", "partial"])
            .observe(0.5);
        metrics.completion_tokens.with_label_values(&["chat"]).inc();
        metrics
            .tokenizer_shadow
            .with_label_values(&["fastokens", "chat", "match"])
            .inc();
        metrics
            .exact_route_preroute
            .with_label_values(&["chat", "agree"])
            .inc();
        metrics
            .exact_route_placement
            .with_label_values(&["placement", "chat", "moved"])
            .inc();
        metrics
            .exact_route_canary
            .with_label_values(&["chat", "treatment"])
            .inc();
        metrics
            .session_affinity
            .with_label_values(&["chat", "approximate_already_primary"])
            .inc();
        metrics
            .compat_attested
            .with_label_values(&["upstream-0"])
            .set(1.0);
        metrics
            .kv_event_trusted
            .with_label_values(&["upstream-0"])
            .set(1.0);
        metrics
            .kv_event_blocks
            .with_label_values(&["upstream-0", "live", "removed"])
            .inc();
        metrics
            .kv_event_clears
            .with_label_values(&["upstream-0", "live"])
            .inc();
        let names = registry
            .gather()
            .into_iter()
            .map(|family| family.name().to_owned())
            .collect::<std::collections::HashSet<_>>();
        for expected in [
            "ramjet_requests_total",
            "ramjet_upstream_up",
            "ramjet_upstream_info",
            "ramjet_upstream_compatibility_admitted",
            "ramjet_upstream_admission_checks_total",
            "ramjet_dspark_guard_state",
            "ramjet_dspark_guard_windows_total",
            "ramjet_dspark_guard_quarantines_total",
            "ramjet_dspark_guard_persistence_failures_total",
            "ramjet_dspark_guard_measurement_available",
            "ramjet_dspark_guard_strict_acceptance_ratio",
            "ramjet_dspark_guard_effective_tokens_per_step",
            "ramjet_dspark_guard_position_acceptance_ratio",
            "ramjet_prompt_tokens_total",
            "ramjet_cached_prompt_tokens_total",
            "ramjet_model_prompt_tokens_total",
            "ramjet_model_cached_prompt_tokens_total",
            "ramjet_cache_requests_total",
            "ramjet_cache_ttft_seconds",
            "ramjet_completion_tokens_total",
            "ramjet_model_completion_tokens_total",
            "ramjet_model_requests_total",
            "ramjet_model_request_outcomes_total",
            "ramjet_tokenizer_shadow_total",
            "ramjet_exact_route_preroute_total",
            "ramjet_exact_route_placement_total",
            "ramjet_exact_route_projected_balance_total",
            "ramjet_exact_route_canary_total",
            "ramjet_session_affinity_total",
            "ramjet_route_long_prompt_total",
            "ramjet_route_long_prompt_short_total",
            "ramjet_route_long_session_total",
            "ramjet_route_long_session_resident_tokens",
            "ramjet_shadow_soak_source_attempts_total",
            "ramjet_compat_attested",
            "ramjet_kv_event_trusted",
            "ramjet_kv_event_blocks_total",
            "ramjet_kv_event_clears_total",
        ] {
            assert!(names.contains(expected), "missing metric family {expected}");
        }
    }

    #[test]
    fn cache_scorecard_series_exist_before_the_first_request() {
        let registry = Registry::new();
        let metrics = Metrics::new(&registry).unwrap();
        metrics.initialize_model_usage(["qwen3.8-flash-next", "glm-5.3-flash"]);
        let text = prometheus::TextEncoder::new()
            .encode_to_string(&registry.gather())
            .unwrap();
        for expected in [
            r#"ramjet_prompt_tokens_total{endpoint="chat"} 0"#,
            r#"ramjet_cached_prompt_tokens_total{endpoint="chat"} 0"#,
            r#"ramjet_cache_requests_total{endpoint="chat",outcome="cold"} 0"#,
            r#"ramjet_cache_ttft_seconds_count{endpoint="chat",outcome="partial"} 0"#,
            r#"ramjet_model_prompt_tokens_total{model="glm-5.3-flash"} 0"#,
            r#"ramjet_model_completion_tokens_total{model="qwen3.8-flash-next"} 0"#,
            r#"ramjet_model_requests_total{model="glm-5.3-flash"} 0"#,
            r#"ramjet_model_request_outcomes_total{model="glm-5.3-flash",outcome="upstream_error"} 0"#,
        ] {
            assert!(text.contains(expected), "missing zero series: {expected}");
        }
        assert_eq!(
            text.lines()
                .filter(|line| { line.starts_with("ramjet_exact_route_projected_balance_total{") })
                .count(),
            5 * 5
        );
        for outcome in [
            "kept_selected",
            "would_balance",
            "kept_delta_gate",
            "kept_load_gate",
            "fallback",
        ] {
            assert!(text.contains(&format!(
                "ramjet_exact_route_projected_balance_total{{endpoint=\"chat\",outcome=\"{outcome}\"}} 0"
            )));
        }
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("ramjet_session_affinity_total{"))
                .count(),
            5 * SessionAffinityOutcome::ALL.len()
        );
        assert!(text.contains(
            "ramjet_session_affinity_total{endpoint=\"chat\",outcome=\"would_prefer_primary\"} 0"
        ));
    }

    #[test]
    fn snapshot_route_metrics_are_fixed_cardinality_and_balance_lifecycle() {
        let registry = Registry::new();
        let metrics = Metrics::new(&registry).unwrap();
        metrics.initialize_snapshot_route(2, true);
        let first = metrics.snapshot_route_observer(0);

        first.observe(SnapshotReconnectEvent::AttemptStarted(
            SnapshotReconnectAttemptKind::Initial,
        ));
        first.observe(SnapshotReconnectEvent::ConnectionOpened);
        first.observe(SnapshotReconnectEvent::Readiness(true));
        first.observe(SnapshotReconnectEvent::ConnectionClosed);
        first.observe(SnapshotReconnectEvent::AttemptFinished(
            SnapshotReconnectAttemptResult::Timeout,
        ));
        first.observe(SnapshotReconnectEvent::Readiness(false));

        let text = prometheus::TextEncoder::new()
            .encode_to_string(&registry.gather())
            .unwrap();
        for expected in [
            "ramjet_snapshot_route_enabled 1",
            r#"ramjet_snapshot_route_ready{engine="engine-0"} 0"#,
            r#"ramjet_snapshot_route_attempts_active{engine="engine-0"} 0"#,
            r#"ramjet_snapshot_route_connections_active{engine="engine-0"} 0"#,
            r#"ramjet_snapshot_route_attempts_total{engine="engine-0",kind="initial"} 1"#,
            r#"ramjet_snapshot_route_attempt_results_total{engine="engine-0",outcome="timeout"} 1"#,
            r#"ramjet_snapshot_route_attempt_results_total{engine="engine-1",outcome="random_failure"} 0"#,
        ] {
            assert!(text.contains(expected), "missing series: {expected}");
        }
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("ramjet_snapshot_route_attempts_total{"))
                .count(),
            2 * SnapshotReconnectAttemptKind::ALL.len()
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("ramjet_snapshot_route_attempt_results_total{"))
                .count(),
            2 * SnapshotReconnectAttemptResult::ALL.len()
        );
        assert!(!text.contains("http://"));
        assert!(!text.contains(".sock"));
    }
}
