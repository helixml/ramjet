use std::{future::IntoFuture, sync::Arc, time::Duration};

use anyhow::Context;
use axum::{
    Router,
    body::Body,
    extract::{Path, State},
    http::{HeaderMap, Response, StatusCode},
    routing::{any, get, post},
};
use prometheus::{Encoder, Registry, TextEncoder};
use ramjet::{
    accounting::{self, Accounting},
    adaptive::Adaptive,
    capture::{self, TrafficCapture},
    config::Config,
    kv_consumer::KvEventConsumers,
    machineview,
    metrics::Metrics,
    model_aliases::{self, ModelAliasStore},
    proxy::Proxy,
    router::{Router as LocalityRouter, RouterConfig, RouterExtensions},
    snapshot_route::SnapshotRouteConsumers,
    ui_auth::UiAuth,
};
use tokio::{net::TcpListener, sync::broadcast};
use tracing_subscriber::{EnvFilter, layer::SubscriberExt, util::SubscriberInitExt};

#[tokio::main]
#[allow(clippy::too_many_lines)]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .with(tracing_subscriber::fmt::layer().json())
        .init();

    let config = Config::from_env().context("invalid ramjet configuration")?;
    let registry = Arc::new(Registry::new());
    let metrics = Arc::new(Metrics::new(&registry).context("register metrics")?);
    let routing = Arc::new(LocalityRouter::with_extensions(
        RouterConfig {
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
            affinity_basis: config.route_affinity_basis,
            affinity_groups: config.route_affinity_groups(),
        },
        RouterExtensions {
            route_policy: config.route_policy,
            saturation: config.route_saturation.clone(),
            cold_picker: config.route_cold_picker,
            warmup_ramp_load_units: config.upstream_warmup_ramp_load_units,
            adaptive_cost_mode: config.route_latency_model.mode,
        },
    ));
    let client = ramjet::proxy::upstream_client(&config).context("build upstream client")?;
    let (shutdown_tx, _) = broadcast::channel::<()>(1);
    let snapshot_consumers = SnapshotRouteConsumers::start(&config, &metrics)
        .context("initialize snapshot route consumers")?;
    let kv_consumers = KvEventConsumers::start(&config, &metrics, &shutdown_tx);
    let exact_inventories =
        if config.snapshot_route_mode == ramjet::config::SnapshotRouteMode::Shadow {
            snapshot_consumers.inventories()
        } else {
            kv_consumers
                .inventories()
                .iter()
                .cloned()
                .map(ramjet::exact_route_inventory::ExactRouteInventory::direct)
                .collect()
        };
    let mut proxy = Proxy::new_with_exact_inventories(
        config.clone(),
        client.clone(),
        metrics.clone(),
        routing,
        exact_inventories,
    )
    .context("initialize ramjet proxy")?;
    let accounting_settings =
        accounting::Settings::from_env().context("invalid API token configuration")?;
    let accounting = Arc::new(
        Accounting::new(
            &accounting_settings,
            config.upstream_token.as_deref(),
            config
                .upstreams
                .iter()
                .map(|upstream| upstream.as_str().trim_end_matches('/').to_owned())
                .collect(),
            Some(&registry),
        )
        .context("initialize API token accounting")?,
    );
    proxy.install_accounting(Arc::clone(&accounting))?;
    let capture_settings =
        capture::Settings::from_env().context("invalid traffic capture configuration")?;
    let traffic_capture = Arc::new(
        TrafficCapture::new(capture_settings, Some(&registry))
            .context("initialize automated traffic capture")?,
    );
    proxy.install_traffic_capture(Arc::clone(&traffic_capture))?;
    if let Some(state_dir) = accounting_settings.state_dir.as_deref() {
        let model_aliases = Arc::new(
            ModelAliasStore::load(
                state_dir,
                config.upstream_models.iter().cloned(),
                config.model_aliases.clone(),
            )
            .context("initialize managed model aliases")?,
        );
        proxy.install_model_aliases(model_aliases)?;
    }
    let ui_auth = UiAuth::from_env().context("invalid UI authentication configuration")?;
    if accounting.tokens_enabled() {
        ui_auth
            .as_ref()
            .context("RJ_API_TOKENS_MODE=on requires RJ_UI_AUTH_TOKEN to manage tokens")?;
    }
    let adaptive = Adaptive::from_env(
        proxy.clone(),
        metrics.requests.clone(),
        metrics.prompt_tokens.clone(),
        metrics.completion_tokens.clone(),
    )
    .await
    .context("initialize adaptive topology controller")?;
    if adaptive.is_some() {
        ui_auth
            .as_ref()
            .context("adaptive control requires RJ_UI_AUTH_TOKEN")?;
    }
    let machineview_settings =
        machineview::Settings::from_env().context("invalid machineview configuration")?;
    machineview_settings
        .validate_upstream_count(config.upstreams.len())
        .context("invalid machineview topology")?;
    let machineview = machineview::MachineView::start(
        machineview_settings,
        registry.clone(),
        client,
        config.upstreams.clone(),
        &config.upstream_models,
        shutdown_tx.subscribe(),
    );

    let api = Router::new()
        .route("/health", get(Proxy::health))
        .fallback(any(Proxy::handle))
        .with_state(proxy.clone());
    let mut metrics_api = Router::new()
        .route("/metrics", get(prometheus_metrics))
        .route("/metrics/upstream/{index}", get(upstream_metrics))
        .route("/diagnostics/shadow-soak/start", post(shadow_soak_start))
        .with_state(MetricsState {
            proxy: proxy.clone(),
            registry,
        });
    if let Some(auth) = &ui_auth {
        metrics_api = metrics_api.merge(auth.router());
    }
    if let Some(view) = &machineview {
        metrics_api = if let Some(auth) = &ui_auth {
            metrics_api
                .merge(view.ui_router())
                .merge(auth.protect(view.api_router()))
        } else {
            metrics_api.merge(view.router())
        };
    }
    if let Some(controller) = &adaptive {
        let auth = ui_auth
            .as_ref()
            .expect("adaptive UI authority checked above");
        metrics_api = metrics_api.merge(auth.protect(controller.router()));
    }
    // Usage names tokens, so it shares the dashboard's gate when one exists.
    // Token management, model alias mutations, and capture mutations are only mounted behind it.
    let models_backend = Arc::new(proxy.clone());
    let configured_models = config.upstream_models.clone();
    metrics_api = if let Some(auth) = &ui_auth {
        metrics_api
            .merge(auth.protect(accounting.usage_router()))
            .merge(auth.protect(accounting.tokens_router()))
            .merge(auth.protect(model_aliases::read_router(
                Arc::clone(&models_backend) as Arc<dyn model_aliases::ModelsBackend>,
                true,
            )))
            .merge(auth.protect(model_aliases::manage_router(
                models_backend as Arc<dyn model_aliases::ModelsBackend>,
            )))
            .merge(auth.protect(capture::router(
                Arc::clone(&traffic_capture),
                Arc::clone(&accounting),
                configured_models,
            )))
    } else {
        metrics_api
            .merge(accounting.usage_router())
            .merge(model_aliases::read_router(
                models_backend as Arc<dyn model_aliases::ModelsBackend>,
                false,
            ))
            .merge(capture::read_router(
                Arc::clone(&traffic_capture),
                Arc::clone(&accounting),
                configured_models,
            ))
    };
    let api_listener = TcpListener::bind(config.api_addr)
        .await
        .context("bind API listener")?;
    let metrics_listener = TcpListener::bind(config.metrics_addr)
        .await
        .context("bind metrics listener")?;

    log_startup(&config);
    tracing::info!(
        api_tokens = accounting.tokens_enabled(),
        usage_persisted = accounting_settings.state_dir.is_some(),
        usage_retention_days = accounting_settings.ledger.hour_retention_days,
        "API token accounting configured"
    );

    let probe = tokio::spawn(proxy.clone().probe_loop());
    let dspark_guard = tokio::spawn(proxy.clone().dspark_guard_loop());
    let idle_drain = tokio::spawn(proxy.clone().idle_drain_loop());
    let adaptive_task = adaptive
        .clone()
        .map(|controller| tokio::spawn(controller.run()));
    let mut accounting_task = tokio::spawn(Arc::clone(&accounting).run(shutdown_tx.subscribe()));
    let mut api_shutdown = shutdown_tx.subscribe();
    let mut metrics_shutdown = shutdown_tx.subscribe();
    let api_server = axum::serve(api_listener, api).with_graceful_shutdown(async move {
        let _ = api_shutdown.recv().await;
    });
    let metrics_server =
        axum::serve(metrics_listener, metrics_api).with_graceful_shutdown(async move {
            let _ = metrics_shutdown.recv().await;
        });
    let mut api_task = tokio::spawn(api_server.into_future());
    let mut metrics_task = tokio::spawn(metrics_server.into_future());
    let exit = tokio::select! {
        result = &mut api_task => Exit::Api(result),
        result = &mut metrics_task => Exit::Metrics(result),
        () = shutdown_signal() => Exit::Signal,
    };
    let _ = shutdown_tx.send(());
    snapshot_consumers.request_shutdown();
    match exit {
        Exit::Api(result) => {
            result.context("join API server")?.context("API server")?;
            await_shutdown(&mut metrics_task, "metrics").await?;
        }
        Exit::Metrics(result) => {
            result
                .context("join metrics server")?
                .context("metrics server")?;
            await_shutdown(&mut api_task, "API").await?;
        }
        Exit::Signal => {
            await_shutdown(&mut api_task, "API").await?;
            await_shutdown(&mut metrics_task, "metrics").await?;
        }
    }
    probe.abort();
    dspark_guard.abort();
    idle_drain.abort();
    if let Some(task) = adaptive_task {
        task.abort();
    }
    if let Some(view) = machineview {
        view.shutdown().await;
    }
    if tokio::time::timeout(Duration::from_secs(10), &mut accounting_task)
        .await
        .is_err()
    {
        tracing::warn!("usage accounting final flush timed out");
        accounting_task.abort();
    }
    kv_consumers.shutdown().await;
    snapshot_consumers.shutdown().await;
    Ok(())
}

fn log_startup(config: &Config) {
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        upstreams = ?config.upstreams,
        api_addr = %config.api_addr,
        metrics_addr = %config.metrics_addr,
        multi_model = !config.upstream_models.is_empty(),
        api_profile = config.api_profile.label(),
        decision_state_affinity_capacity = config.decision_state_affinity_capacity,
        upstream_admission_mode = ?config.upstream_admission_mode,
        upstream_admission_timeout_ms = config.upstream_admission_timeout_ms,
        upstream_warmup_mode = ?config.upstream_warmup_mode,
        upstream_warmup_consecutive_successes = config.upstream_warmup_consecutive_successes,
        upstream_warmup_stable_seconds = config.upstream_warmup_stable_seconds,
        dspark_guard_mode = ?config.dspark_guard_mode,
        dspark_guard_interval_ms = config.dspark_guard_interval_ms,
        dspark_guard_consecutive_windows = config.dspark_guard_consecutive_windows,
        dspark_guard_min_proposed_tokens = config.dspark_guard_min_proposed_tokens,
        dspark_guard_expected_positions = config.dspark_guard_expected_positions,
        affinity = ?config.affinity,
        alpha = config.route_alpha,
        max_prefix_bytes = config.route_max_prefix_bytes,
        max_overlap_blocks = config.route_max_overlap_blocks,
        load_unit_bytes = config.route_load_unit_bytes,
        max_load_units = config.route_max_load_units,
        phase_aware_load = config.route_phase_aware_load,
        decode_load_unit_tokens = config.route_decode_load_unit_tokens,
        decode_max_load_units = config.route_decode_max_load_units,
        projected_load = config.route_projected_load,
        route_speculation_mode = config.route_speculation_mode.label(),
        route_speculation_profiles = ?config.route_speculation_profiles,
        prefix_single_flight_mode = ?config.route_prefix_single_flight_mode,
        prefix_single_flight_min_blocks = config.route_prefix_single_flight_min_blocks,
        prefix_single_flight_capacity = config.route_prefix_single_flight_capacity,
        prefix_single_flight_max_load_delta = config.route_prefix_single_flight_max_load_delta,
        long_prompt_bytes = config.route_long_prompt_bytes,
        long_prompt_upstreams = ?config.route_long_prompt_upstreams,
        session_affinity_mode = ?config.session_affinity_mode,
        session_affinity_bonus_blocks = config.session_affinity_bonus_blocks,
        session_affinity_max_load_delta = config.session_affinity_max_load_delta,
        journal = config.route_journal,
        tokenizer_mode = ?config.tokenizer_mode,
        tokenizer_profile = ?config.tokenizer_profile,
        tokenizer_min_bytes = config.tokenizer_min_bytes,
        tokenizer_max_bytes = config.tokenizer_max_bytes,
        tokenizer_workers = config.tokenizer_workers,
        tokenizer_queue_capacity = config.tokenizer_queue_capacity,
        exact_route_mode = ?config.exact_route_mode,
        exact_route_workers = config.exact_route_workers,
        exact_route_timeout_ms = config.exact_route_timeout_ms,
        exact_route_min_gain_tokens = config.exact_route_min_gain_tokens,
        exact_route_max_load_delta = config.exact_route_max_load_delta,
        exact_route_canary_bps = config.exact_route_canary_bps,
        shadow_soak_mode = ?config.shadow_soak_mode,
        shadow_soak_source_target = config.shadow_soak_source_target,
        shadow_soak_comparison_target = config.shadow_soak_comparison_target,
        shadow_soak_attempt_limit = config.shadow_soak_attempt_limit,
        shadow_soak_max_token_bytes = config.shadow_soak_max_token_bytes,
        shadow_soak_timeout_ms = config.shadow_soak_timeout_ms,
        exact_route_manifest = config.exact_route_manifest_path.is_some(),
        serving_runtime_manifest = config.serving_runtime_manifest_path.is_some(),
        kv_event_mode = ?config.kv_event_mode,
        kv_event_sources = config.kv_event_sources.len(),
        kv_event_replay_limit = config.kv_event_replay_limit,
        snapshot_route_mode = ?config.snapshot_route_mode,
        snapshot_route_sources = config.snapshot_route_sources.len(),
        snapshot_route_attestation_refresh_ms = config.snapshot_route_attestation_refresh_ms,
        idle_drain_mode = config.idle_drain.mode.label(),
        idle_drain_idle_after_seconds = config.idle_drain.idle_after.as_secs(),
        idle_drain_min_warm = config.idle_drain.min_warm,
        idle_drain_cooldown_seconds = config.idle_drain.cooldown.as_secs(),
        idle_drain_grace_seconds = config.idle_drain.drain_grace.as_secs(),
        idle_drain_interval_seconds = config.idle_drain_interval_seconds,
        "ramjet up: API {}, metrics {}",
        config.api_addr,
        config.metrics_addr
    );
}

enum Exit {
    Api(Result<Result<(), std::io::Error>, tokio::task::JoinError>),
    Metrics(Result<Result<(), std::io::Error>, tokio::task::JoinError>),
    Signal,
}

async fn await_shutdown(
    task: &mut tokio::task::JoinHandle<Result<(), std::io::Error>>,
    name: &str,
) -> anyhow::Result<()> {
    if let Ok(result) = tokio::time::timeout(Duration::from_secs(15), task).await {
        result
            .with_context(|| format!("join {name} server"))?
            .with_context(|| format!("{name} server"))
    } else {
        tracing::warn!(server = name, "graceful shutdown timed out");
        Ok(())
    }
}

#[derive(Clone)]
struct MetricsState {
    proxy: Proxy,
    registry: Arc<Registry>,
}

async fn prometheus_metrics(State(state): State<MetricsState>) -> Response<Body> {
    let mut output = Vec::new();
    let encoder = TextEncoder::new();
    if encoder
        .encode(&state.registry.gather(), &mut output)
        .is_err()
    {
        return Response::builder()
            .status(StatusCode::INTERNAL_SERVER_ERROR)
            .body(Body::from("metrics encoding failed"))
            .expect("valid metrics error");
    }
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", encoder.format_type())
        .body(Body::from(output))
        .expect("valid metrics response")
}

async fn upstream_metrics(
    State(state): State<MetricsState>,
    Path(index): Path<usize>,
) -> Response<Body> {
    Proxy::upstream_metrics(State(state.proxy), Path(index)).await
}

async fn shadow_soak_start(
    State(state): State<MetricsState>,
    headers: HeaderMap,
) -> Response<Body> {
    state.proxy.start_shadow_soak(&headers)
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("install SIGTERM handler");
        tokio::select! {
            result = tokio::signal::ctrl_c() => { let _ = result; },
            _ = terminate.recv() => {},
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
