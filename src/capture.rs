//! Automated, non-blocking, secret-redacted traffic capture for adapter/drafter training.
//!
//! Disabled by default unless `RJ_CAPTURE_DIR` is set. On the request path, capture
//! only performs a bounded `try_send` to a dedicated background writer thread so slow
//! disks or full queues can never block or degrade inference serving.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, bail};
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use parking_lot::{Mutex, RwLock};
use prometheus::{IntCounter, IntCounterVec, Opts, Registry};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::{
    accounting::{Accounting, PRINCIPAL_ANONYMOUS, PRINCIPAL_MASTER},
    api_tokens::write_private_atomic,
    shims::Endpoint,
    usage::Accumulator,
};

const DEFAULT_MAX_BYTES_PER_DAY: u64 = 2 * 1024 * 1024 * 1024;
const DEFAULT_MAX_REQUEST_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_RESPONSE_BYTES: usize = 256 * 1024;
const DEFAULT_QUEUE_CAPACITY: usize = 256;
const FILE_MODE_OWNER_RW: u32 = 0o600;
const DIR_MODE_OWNER_RWX: u32 = 0o700;
const CONFIG_FILE_NAME: &str = "capture-config.json";
const MAX_FILTER_ENTRIES: usize = 256;
const MAX_FILTER_ITEM_BYTES: usize = 256;

fn default_sample_rate() -> f64 {
    1.0
}

fn default_max_bytes_per_day() -> u64 {
    DEFAULT_MAX_BYTES_PER_DAY
}

/// Runtime-mutable traffic capture configuration persisted to `<capture_dir>/capture-config.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeCaptureConfig {
    /// Whether live capture is currently active.
    pub enabled: bool,
    /// Allowlist of canonical model IDs to capture. Empty captures all models.
    #[serde(default)]
    pub models: BTreeSet<String>,
    /// Allowlist of principals (minted token IDs or `master`/`anonymous`). Empty captures all.
    #[serde(default)]
    pub principals: BTreeSet<String>,
    /// Fraction of eligible completed requests to capture (`0.0..=1.0`).
    #[serde(default = "default_sample_rate")]
    pub sample_rate: f64,
    /// Maximum bytes written per UTC day before dropping further records until rotation.
    #[serde(default = "default_max_bytes_per_day")]
    pub max_bytes_per_day: u64,
}

impl Default for RuntimeCaptureConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            models: BTreeSet::new(),
            principals: BTreeSet::new(),
            sample_rate: 1.0,
            max_bytes_per_day: DEFAULT_MAX_BYTES_PER_DAY,
        }
    }
}

/// Breakdown of dropped capture records by reason.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct DroppedStats {
    pub total: u64,
    pub queue_full: u64,
    pub daily_budget_exceeded: u64,
    pub request_too_large: u64,
    pub invalid_json: u64,
    pub io_error: u64,
}

/// Live in-memory capture statistics exposed to the Admin API and Dashboard UI.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CaptureStatsSnapshot {
    pub written_total: u64,
    pub bytes_total: u64,
    pub redactions_total: u64,
    pub dropped_total: DroppedStats,
    pub bytes_today: u64,
    pub current_file: Option<String>,
    pub by_model: BTreeMap<String, u64>,
    pub by_principal: BTreeMap<String, u64>,
}

/// Errors returned when updating runtime capture configuration.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("traffic capture is not configured (set RJ_CAPTURE_DIR)")]
    Unconfigured,
    #[error("{0}")]
    Invalid(String),
    #[error("failed to persist capture configuration: {0}")]
    Persist(String),
}

/// Configuration for automated traffic capture.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Directory where daily rotated `capture-YYYY-MM-DD.jsonl` files are written.
    /// `None` disables capture completely.
    pub dir: Option<PathBuf>,
    /// Initial enabled state when no persisted `capture-config.json` exists yet.
    pub enabled: bool,
    /// Allowlist of canonical model IDs to capture. Empty captures all models.
    pub models: BTreeSet<String>,
    /// Allowlist of principals to capture. Empty captures all principals.
    pub principals: BTreeSet<String>,
    /// Fraction of eligible completed requests to capture (`0.0..=1.0`).
    pub sample_rate: f64,
    /// Maximum bytes written per UTC day before dropping further records until rotation.
    pub max_bytes_per_day: u64,
    /// Maximum raw request body bytes eligible for capture.
    pub max_request_bytes: usize,
    /// Maximum response payload bytes buffered per captured request.
    pub max_response_bytes: usize,
    /// Bounded channel capacity between proxy relay tasks and the background writer.
    pub queue_capacity: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            dir: None,
            enabled: true,
            models: BTreeSet::new(),
            principals: BTreeSet::new(),
            sample_rate: 1.0,
            max_bytes_per_day: DEFAULT_MAX_BYTES_PER_DAY,
            max_request_bytes: DEFAULT_MAX_REQUEST_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            queue_capacity: DEFAULT_QUEUE_CAPACITY,
        }
    }
}

impl Settings {
    /// Parse capture settings from process environment variables.
    ///
    /// # Errors
    ///
    /// Returns an error if any configured `RJ_CAPTURE_*` variable has an invalid value.
    pub fn from_env() -> anyhow::Result<Self> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Parse capture settings from an arbitrary key lookup (used in unit tests).
    ///
    /// # Errors
    ///
    /// Returns an error if any configured `RJ_CAPTURE_*` variable has an invalid value.
    pub fn from_lookup<F>(mut lookup: F) -> anyhow::Result<Self>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut settings = Self::default();
        if let Some(dir) = lookup("RJ_CAPTURE_DIR") {
            let trimmed = dir.trim();
            if !trimmed.is_empty() {
                settings.dir = Some(PathBuf::from(trimmed));
            }
        }
        if let Some(raw) = lookup("RJ_CAPTURE_ENABLED") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                settings.enabled = match trimmed.to_ascii_lowercase().as_str() {
                    "1" | "true" | "on" | "yes" => true,
                    "0" | "false" | "off" | "no" => false,
                    _ => bail!("invalid RJ_CAPTURE_ENABLED: {trimmed}"),
                };
            }
        }
        if let Some(models) = lookup("RJ_CAPTURE_MODELS") {
            for model in models.split(',').map(str::trim).filter(|m| !m.is_empty()) {
                settings.models.insert(model.to_owned());
            }
        }
        if let Some(principals) = lookup("RJ_CAPTURE_PRINCIPALS") {
            for principal in principals
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                settings.principals.insert(principal.to_owned());
            }
        }
        if let Some(raw) = lookup("RJ_CAPTURE_SAMPLE_RATE") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let rate: f64 = trimmed
                    .parse()
                    .with_context(|| format!("invalid RJ_CAPTURE_SAMPLE_RATE: {trimmed}"))?;
                if !rate.is_finite() || !(0.0..=1.0).contains(&rate) {
                    bail!("RJ_CAPTURE_SAMPLE_RATE must be in 0.0..=1.0, got {rate}");
                }
                settings.sample_rate = rate;
            }
        }
        if let Some(raw) = lookup("RJ_CAPTURE_MAX_BYTES_PER_DAY") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let bytes: u64 = trimmed
                    .parse()
                    .with_context(|| format!("invalid RJ_CAPTURE_MAX_BYTES_PER_DAY: {trimmed}"))?;
                if bytes == 0 {
                    bail!("RJ_CAPTURE_MAX_BYTES_PER_DAY must be > 0");
                }
                settings.max_bytes_per_day = bytes;
            }
        }
        if let Some(raw) = lookup("RJ_CAPTURE_MAX_REQUEST_BYTES") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let bytes: usize = trimmed
                    .parse()
                    .with_context(|| format!("invalid RJ_CAPTURE_MAX_REQUEST_BYTES: {trimmed}"))?;
                if bytes == 0 {
                    bail!("RJ_CAPTURE_MAX_REQUEST_BYTES must be > 0");
                }
                settings.max_request_bytes = bytes;
            }
        }
        if let Some(raw) = lookup("RJ_CAPTURE_MAX_RESPONSE_BYTES") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let bytes: usize = trimmed
                    .parse()
                    .with_context(|| format!("invalid RJ_CAPTURE_MAX_RESPONSE_BYTES: {trimmed}"))?;
                if bytes == 0 {
                    bail!("RJ_CAPTURE_MAX_RESPONSE_BYTES must be > 0");
                }
                settings.max_response_bytes = bytes;
            }
        }
        if let Some(raw) = lookup("RJ_CAPTURE_QUEUE_CAPACITY") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let cap: usize = trimmed
                    .parse()
                    .with_context(|| format!("invalid RJ_CAPTURE_QUEUE_CAPACITY: {trimmed}"))?;
                if cap == 0 {
                    bail!("RJ_CAPTURE_QUEUE_CAPACITY must be > 0");
                }
                settings.queue_capacity = cap;
            }
        }
        Ok(settings)
    }

    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.dir.is_some() && self.enabled && self.sample_rate > 0.0
    }
}

#[derive(Clone)]
struct CaptureMetrics {
    written: IntCounter,
    bytes: IntCounter,
    redactions: IntCounter,
    dropped: IntCounterVec,
}

impl CaptureMetrics {
    fn new(registry: Option<&Registry>) -> anyhow::Result<Self> {
        let written = IntCounter::with_opts(Opts::new(
            "ramjet_capture_written_total",
            "Completed requests written to the redacted traffic capture log",
        ))?;
        let bytes = IntCounter::with_opts(Opts::new(
            "ramjet_capture_bytes_total",
            "Total JSONL bytes written to the redacted traffic capture log",
        ))?;
        let redactions = IntCounter::with_opts(Opts::new(
            "ramjet_capture_redactions_total",
            "Secret spans redacted from captured traffic",
        ))?;
        let dropped = IntCounterVec::new(
            Opts::new(
                "ramjet_capture_dropped_total",
                "Capture records dropped by reason",
            ),
            &["reason"],
        )?;
        if let Some(reg) = registry {
            reg.register(Box::new(written.clone()))?;
            reg.register(Box::new(bytes.clone()))?;
            reg.register(Box::new(redactions.clone()))?;
            reg.register(Box::new(dropped.clone()))?;
        }
        Ok(Self {
            written,
            bytes,
            redactions,
            dropped,
        })
    }

    fn record_drop(&self, stats: &Mutex<CaptureStatsSnapshot>, reason: &str) {
        self.dropped.with_label_values(&[reason]).inc();
        let mut s = stats.lock();
        s.dropped_total.total = s.dropped_total.total.saturating_add(1);
        match reason {
            "queue_full" => {
                s.dropped_total.queue_full = s.dropped_total.queue_full.saturating_add(1);
            }
            "daily_budget_exceeded" => {
                s.dropped_total.daily_budget_exceeded =
                    s.dropped_total.daily_budget_exceeded.saturating_add(1);
            }
            "request_too_large" => {
                s.dropped_total.request_too_large =
                    s.dropped_total.request_too_large.saturating_add(1);
            }
            "invalid_json" => {
                s.dropped_total.invalid_json = s.dropped_total.invalid_json.saturating_add(1);
            }
            "io_error" => s.dropped_total.io_error = s.dropped_total.io_error.saturating_add(1),
            _ => {}
        }
    }
}

fn validate_runtime_config(config: RuntimeCaptureConfig) -> Result<RuntimeCaptureConfig, String> {
    if !config.sample_rate.is_finite() || !(0.0..=1.0).contains(&config.sample_rate) {
        return Err(format!(
            "sample_rate must be a finite number in 0.0..=1.0, got {}",
            config.sample_rate
        ));
    }
    if config.max_bytes_per_day == 0 {
        return Err("max_bytes_per_day must be > 0".to_owned());
    }
    let models = normalize_filter_set(config.models, "models")?;
    let principals = normalize_filter_set(config.principals, "principals")?;
    Ok(RuntimeCaptureConfig {
        enabled: config.enabled,
        models,
        principals,
        sample_rate: config.sample_rate,
        max_bytes_per_day: config.max_bytes_per_day,
    })
}

fn normalize_filter_set(items: BTreeSet<String>, field: &str) -> Result<BTreeSet<String>, String> {
    let mut normalized = BTreeSet::new();
    for raw in items {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() > MAX_FILTER_ITEM_BYTES {
            return Err(format!(
                "{field} entry exceeds {MAX_FILTER_ITEM_BYTES} bytes"
            ));
        }
        if trimmed.chars().any(char::is_control) {
            return Err(format!("{field} entry contains control characters"));
        }
        normalized.insert(trimmed.to_owned());
        if normalized.len() > MAX_FILTER_ENTRIES {
            return Err(format!(
                "{field} may contain at most {MAX_FILTER_ENTRIES} entries"
            ));
        }
    }
    Ok(normalized)
}

fn load_persisted_config(dir: &Path) -> anyhow::Result<Option<RuntimeCaptureConfig>> {
    let path = dir.join(CONFIG_FILE_NAME);
    if !path.exists() {
        return Ok(None);
    }
    let raw = fs::read(&path).with_context(|| format!("read capture config {}", path.display()))?;
    let parsed: RuntimeCaptureConfig = serde_json::from_slice(&raw)
        .with_context(|| format!("parse capture config {}", path.display()))?;
    let validated = validate_runtime_config(parsed)
        .map_err(|msg| anyhow::anyhow!("invalid capture config {}: {msg}", path.display()))?;
    Ok(Some(validated))
}

/// Non-blocking handle installed on `Proxy` for automated traffic capture.
pub struct TrafficCapture {
    settings: Settings,
    runtime_config: Arc<RwLock<RuntimeCaptureConfig>>,
    stats: Arc<Mutex<CaptureStatsSnapshot>>,
    tx: Option<mpsc::Sender<PendingCapture>>,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
    sample_seq: AtomicU64,
    metrics: CaptureMetrics,
}

impl Drop for TrafficCapture {
    fn drop(&mut self) {
        // Close the channel first so the background writer drains remaining items and exits.
        drop(self.tx.take());
        if let Some(handle) = self.writer.get_mut().take() {
            let _ = handle.join();
        }
    }
}

impl TrafficCapture {
    /// Create a disabled no-op capture instance.
    ///
    /// # Panics
    ///
    /// Panics only if Prometheus metric constructors fail for valid static names.
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            settings: Settings::default(),
            runtime_config: Arc::new(RwLock::new(RuntimeCaptureConfig::default())),
            stats: Arc::new(Mutex::new(CaptureStatsSnapshot::default())),
            tx: None,
            writer: Mutex::new(None),
            sample_seq: AtomicU64::new(0),
            metrics: CaptureMetrics::new(None).expect("unregistered capture metrics"),
        }
    }

    /// Initialize capture from settings, spawning a dedicated background writer thread
    /// whenever `settings.dir` is set so capture can be toggled live without restarting.
    ///
    /// # Errors
    ///
    /// Returns an error if the capture directory cannot be created, persisted config is
    /// invalid, or metrics fail to register.
    pub fn new(settings: Settings, registry: Option<&Registry>) -> anyhow::Result<Self> {
        let metrics = CaptureMetrics::new(registry)?;
        let Some(dir) = settings.dir.clone() else {
            return Ok(Self {
                settings,
                runtime_config: Arc::new(RwLock::new(RuntimeCaptureConfig::default())),
                stats: Arc::new(Mutex::new(CaptureStatsSnapshot::default())),
                tx: None,
                writer: Mutex::new(None),
                sample_seq: AtomicU64::new(0),
                metrics,
            });
        };
        ensure_private_dir(&dir)?;

        let initial_config = match load_persisted_config(&dir)? {
            Some(persisted) => persisted,
            None => validate_runtime_config(RuntimeCaptureConfig {
                enabled: settings.enabled,
                models: settings.models.clone(),
                principals: settings.principals.clone(),
                sample_rate: settings.sample_rate,
                max_bytes_per_day: settings.max_bytes_per_day,
            })
            .map_err(anyhow::Error::msg)?,
        };

        let today = utc_day_string(unix_ms());
        let today_file = format!("capture-{today}.jsonl");
        let existing_bytes_today = fs::metadata(dir.join(&today_file)).map_or(0, |m| m.len());
        let initial_stats = CaptureStatsSnapshot {
            bytes_today: existing_bytes_today,
            current_file: (existing_bytes_today > 0).then_some(today_file),
            ..CaptureStatsSnapshot::default()
        };

        let runtime_config = Arc::new(RwLock::new(initial_config.clone()));
        let stats = Arc::new(Mutex::new(initial_stats));

        let (tx, rx) = mpsc::channel::<PendingCapture>(settings.queue_capacity);
        let writer_dir = dir.clone();
        let writer_config = Arc::clone(&runtime_config);
        let writer_stats = Arc::clone(&stats);
        let writer_metrics = metrics.clone();
        let handle = std::thread::Builder::new()
            .name("ramjet-capture".to_owned())
            .spawn(move || {
                run_writer_loop(
                    rx,
                    &writer_dir,
                    &writer_config,
                    &writer_stats,
                    &writer_metrics,
                );
            })
            .context("spawn ramjet-capture writer thread")?;

        tracing::info!(
            dir = %dir.display(),
            enabled = initial_config.enabled,
            models = ?initial_config.models,
            principals = ?initial_config.principals,
            sample_rate = initial_config.sample_rate,
            max_bytes_per_day = initial_config.max_bytes_per_day,
            "automated traffic capture initialized"
        );

        Ok(Self {
            settings,
            runtime_config,
            stats,
            tx: Some(tx),
            writer: Mutex::new(Some(handle)),
            sample_seq: AtomicU64::new(0),
            metrics,
        })
    }

    /// Whether a capture directory is configured (and live toggling is available).
    #[must_use]
    pub fn is_configured(&self) -> bool {
        self.tx.is_some()
    }

    /// Whether capture is currently active.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        if self.tx.is_none() {
            return false;
        }
        let cfg = self.runtime_config.read();
        cfg.enabled && cfg.sample_rate > 0.0
    }

    /// Configured capture directory, if any.
    #[must_use]
    pub fn capture_dir(&self) -> Option<&Path> {
        self.settings.dir.as_deref()
    }

    /// Current runtime capture configuration snapshot.
    #[must_use]
    pub fn runtime_config(&self) -> RuntimeCaptureConfig {
        self.runtime_config.read().clone()
    }

    /// Current in-memory capture statistics snapshot.
    #[must_use]
    pub fn stats_snapshot(&self) -> CaptureStatsSnapshot {
        self.stats.lock().clone()
    }

    /// Validate, atomically persist to `<capture_dir>/capture-config.json` (mode `0600`),
    /// and apply updated runtime capture settings.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Unconfigured`] if `RJ_CAPTURE_DIR` is not set,
    /// [`ConfigError::Invalid`] if validation fails, or [`ConfigError::Persist`] on I/O error.
    pub fn update_config(
        &self,
        next: RuntimeCaptureConfig,
    ) -> Result<RuntimeCaptureConfig, ConfigError> {
        let Some(dir) = self.settings.dir.as_deref() else {
            return Err(ConfigError::Unconfigured);
        };
        let validated = validate_runtime_config(next).map_err(ConfigError::Invalid)?;
        let bytes = serde_json::to_vec_pretty(&validated)
            .map_err(|err| ConfigError::Persist(err.to_string()))?;
        let config_path = dir.join(CONFIG_FILE_NAME);
        write_private_atomic(&config_path, &bytes)
            .map_err(|err| ConfigError::Persist(err.to_string()))?;
        *self.runtime_config.write() = validated.clone();
        tracing::info!(
            enabled = validated.enabled,
            models = ?validated.models,
            principals = ?validated.principals,
            sample_rate = validated.sample_rate,
            max_bytes_per_day = validated.max_bytes_per_day,
            "updated runtime traffic capture configuration"
        );
        Ok(validated)
    }

    /// Begin capturing a request if it matches endpoint, model, principal, size, and sample rate.
    /// Returns `None` with zero heap allocation when disabled or not selected.
    #[must_use]
    pub fn begin_request(
        &self,
        endpoint: Endpoint,
        model: Option<&str>,
        principal: &str,
        request_body: &Bytes,
        streaming: bool,
    ) -> Option<CaptureCollector> {
        self.tx.as_ref()?;
        if !matches!(endpoint, Endpoint::Chat | Endpoint::Responses) {
            return None;
        }
        let sample_rate = {
            let cfg = self.runtime_config.read();
            if !cfg.enabled || cfg.sample_rate <= 0.0 {
                return None;
            }
            if !cfg.models.is_empty() {
                let m = model?;
                if !cfg.models.contains(m) {
                    return None;
                }
            }
            if !cfg.principals.is_empty() && !cfg.principals.contains(principal) {
                return None;
            }
            cfg.sample_rate
        };
        if request_body.len() > self.settings.max_request_bytes {
            self.metrics.record_drop(&self.stats, "request_too_large");
            return None;
        }
        if !self.should_sample(sample_rate) {
            return None;
        }
        Some(CaptureCollector::new(
            endpoint,
            model.map(str::to_owned),
            principal.to_owned(),
            request_body.clone(),
            streaming,
            self.settings.max_response_bytes,
        ))
    }

    /// Enqueue a completed request for background redaction and JSONL persistence.
    /// Never blocks the caller.
    pub fn finish_request(
        &self,
        collector: CaptureCollector,
        request_id: Option<String>,
        upstream: usize,
        usage: &Accumulator,
    ) {
        let Some(tx) = &self.tx else {
            return;
        };
        let ts_ms = unix_ms();
        let pending = collector.into_pending(ts_ms, request_id, upstream, usage);
        if let Err(err) = tx.try_send(pending) {
            match err {
                mpsc::error::TrySendError::Full(_) => {
                    self.metrics.record_drop(&self.stats, "queue_full");
                }
                mpsc::error::TrySendError::Closed(_) => {
                    self.metrics.record_drop(&self.stats, "writer_closed");
                }
            }
        }
    }

    fn should_sample(&self, sample_rate: f64) -> bool {
        if sample_rate >= 1.0 {
            return true;
        }
        if sample_rate <= 0.0 {
            return false;
        }
        // Deterministic golden-ratio Weyl sequence for uniform, lock-free sampling.
        #[allow(clippy::cast_precision_loss)]
        let frac = {
            let seq = self.sample_seq.fetch_add(1, Ordering::Relaxed);
            (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64 / ((1_u64 << 53) as f64)
        };
        frac < sample_rate
    }
}

/// Per-request response accumulator for SSE streams and non-streaming JSON responses.
pub struct CaptureCollector {
    endpoint: Endpoint,
    model: Option<String>,
    principal: String,
    request_body: Bytes,
    streaming: bool,
    max_response_bytes: usize,
    // Non-streaming raw JSON buffer.
    raw_response: Vec<u8>,
    // Streaming incremental assembly.
    sse_line_buf: Vec<u8>,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<ToolCallBuilder>,
    finish_reason: Option<String>,
    responses_completed: Option<Value>,
    collected_bytes: usize,
    truncated: bool,
}

#[derive(Default)]
struct ToolCallBuilder {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

impl CaptureCollector {
    fn new(
        endpoint: Endpoint,
        model: Option<String>,
        principal: String,
        request_body: Bytes,
        streaming: bool,
        max_response_bytes: usize,
    ) -> Self {
        Self {
            endpoint,
            model,
            principal,
            request_body,
            streaming,
            max_response_bytes,
            raw_response: Vec::new(),
            sse_line_buf: Vec::new(),
            content: String::new(),
            reasoning_content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: None,
            responses_completed: None,
            collected_bytes: 0,
            truncated: false,
        }
    }

    /// Feed a response chunk as it is relayed to the client.
    pub fn feed_chunk(&mut self, chunk: &[u8]) {
        if self.streaming {
            self.feed_sse_chunk(chunk);
        } else if !self.truncated {
            if self.raw_response.len().saturating_add(chunk.len()) <= self.max_response_bytes {
                self.raw_response.extend_from_slice(chunk);
            } else {
                self.raw_response.clear();
                self.truncated = true;
            }
        }
    }

    /// Flush any trailing partial SSE line at stream completion.
    pub fn finish_stream(&mut self) {
        if self.streaming && !self.sse_line_buf.is_empty() {
            let line = std::mem::take(&mut self.sse_line_buf);
            self.process_sse_line(&line);
        }
    }

    fn feed_sse_chunk(&mut self, chunk: &[u8]) {
        for &byte in chunk {
            if byte == b'\n' {
                let line = std::mem::take(&mut self.sse_line_buf);
                self.process_sse_line(&line);
            } else if self.sse_line_buf.len() < self.max_response_bytes {
                self.sse_line_buf.push(byte);
            }
        }
    }

    fn process_sse_line(&mut self, line: &[u8]) {
        let trimmed = trim_ascii_whitespace(line);
        let Some(rest) = trimmed.strip_prefix(b"data:") else {
            return;
        };
        let payload = trim_ascii_whitespace(rest);
        if payload.is_empty() || payload == b"[DONE]" {
            return;
        }
        let Ok(val) = serde_json::from_slice::<Value>(payload) else {
            return;
        };

        // OpenAI Chat Completions SSE chunk.
        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
        {
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(reason.to_owned());
            }
            if let Some(delta) = choice.get("delta") {
                self.append_chat_delta(delta);
            }
            return;
        }

        // OpenAI Responses API SSE event (`response.completed` carries full output).
        if val.get("type").and_then(Value::as_str) == Some("response.completed")
            && let Some(resp) = val.get("response")
            && !self.truncated
        {
            let serialized_len = payload.len();
            if serialized_len <= self.max_response_bytes {
                self.responses_completed = Some(resp.clone());
            } else {
                self.truncated = true;
            }
        }
    }

    fn append_chat_delta(&mut self, delta: &Value) {
        if let Some(text) = delta.get("content").and_then(Value::as_str) {
            append_bounded(
                &mut self.content,
                text,
                &mut self.collected_bytes,
                self.max_response_bytes,
                &mut self.truncated,
            );
        }
        let reasoning = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str);
        if let Some(text) = reasoning {
            append_bounded(
                &mut self.reasoning_content,
                text,
                &mut self.collected_bytes,
                self.max_response_bytes,
                &mut self.truncated,
            );
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let idx = tc
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(0);
                if idx >= 64 {
                    continue;
                }
                if self.tool_calls.len() <= idx {
                    self.tool_calls
                        .resize_with(idx + 1, ToolCallBuilder::default);
                }
                let entry = &mut self.tool_calls[idx];
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    append_bounded(
                        &mut entry.id,
                        id,
                        &mut self.collected_bytes,
                        self.max_response_bytes,
                        &mut self.truncated,
                    );
                }
                if let Some(kind) = tc.get("type").and_then(Value::as_str)
                    && entry.kind.is_empty()
                {
                    kind.clone_into(&mut entry.kind);
                }
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        append_bounded(
                            &mut entry.name,
                            name,
                            &mut self.collected_bytes,
                            self.max_response_bytes,
                            &mut self.truncated,
                        );
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        append_bounded(
                            &mut entry.arguments,
                            args,
                            &mut self.collected_bytes,
                            self.max_response_bytes,
                            &mut self.truncated,
                        );
                    }
                }
            }
        }
    }

    fn into_pending(
        mut self,
        ts_ms: u64,
        request_id: Option<String>,
        upstream: usize,
        usage: &Accumulator,
    ) -> PendingCapture {
        self.finish_stream();
        let streamed_assistant = if self.streaming {
            if let Some(resp) = self.responses_completed {
                CapturedResponse::ResponsesJson(resp)
            } else {
                let mut msg = Map::new();
                msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
                msg.insert("content".to_owned(), Value::String(self.content));
                if !self.reasoning_content.is_empty() {
                    msg.insert(
                        "reasoning_content".to_owned(),
                        Value::String(self.reasoning_content),
                    );
                }
                if !self.tool_calls.is_empty() {
                    let calls: Vec<Value> = self
                        .tool_calls
                        .into_iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": if tc.kind.is_empty() { "function" } else { tc.kind.as_str() },
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            })
                        })
                        .collect();
                    msg.insert("tool_calls".to_owned(), Value::Array(calls));
                }
                CapturedResponse::AssistantMessage {
                    message: Value::Object(msg),
                    finish_reason: self.finish_reason,
                }
            }
        } else {
            CapturedResponse::RawJson(self.raw_response)
        };

        PendingCapture {
            ts_ms,
            request_id,
            endpoint: self.endpoint,
            model: self.model,
            principal: self.principal,
            upstream,
            streaming: self.streaming,
            prompt_tokens: f64_to_u64(usage.prompt),
            completion_tokens: f64_to_u64(usage.completion),
            cached_tokens: f64_to_u64(usage.cached),
            request_body: self.request_body,
            response: streamed_assistant,
            truncated: self.truncated,
        }
    }
}

fn append_bounded(
    dst: &mut String,
    src: &str,
    used: &mut usize,
    limit: usize,
    truncated: &mut bool,
) {
    if *truncated || src.is_empty() {
        return;
    }
    if used.saturating_add(src.len()) <= limit {
        dst.push_str(src);
        *used += src.len();
    } else {
        *truncated = true;
    }
}

enum CapturedResponse {
    AssistantMessage {
        message: Value,
        finish_reason: Option<String>,
    },
    ResponsesJson(Value),
    RawJson(Vec<u8>),
}

struct PendingCapture {
    ts_ms: u64,
    request_id: Option<String>,
    endpoint: Endpoint,
    model: Option<String>,
    principal: String,
    upstream: usize,
    streaming: bool,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    request_body: Bytes,
    response: CapturedResponse,
    truncated: bool,
}

struct DailyWriter {
    dir: PathBuf,
    current_day: String,
    current_file: Option<String>,
    bytes_today: u64,
    writer: Option<BufWriter<File>>,
}

impl DailyWriter {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            current_day: String::new(),
            current_file: None,
            bytes_today: 0,
            writer: None,
        }
    }

    fn write_line(
        &mut self,
        day: &str,
        line: &[u8],
        max_bytes_per_day: u64,
    ) -> anyhow::Result<bool> {
        if self.current_day != day {
            if let Some(mut old) = self.writer.take() {
                let _ = old.flush();
            }
            let file_name = format!("capture-{day}.jsonl");
            let path = self.dir.join(&file_name);
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .mode(FILE_MODE_OWNER_RW)
                .open(&path)
                .with_context(|| format!("open capture file {}", path.display()))?;
            let existing_len = file.metadata().map_or(0, |m| m.len());
            day.clone_into(&mut self.current_day);
            self.current_file = Some(file_name);
            self.bytes_today = existing_len;
            self.writer = Some(BufWriter::new(file));
        }

        let needed = u64::try_from(line.len().saturating_add(1)).unwrap_or(u64::MAX);
        if self.bytes_today.saturating_add(needed) > max_bytes_per_day {
            return Ok(false);
        }
        if let Some(writer) = &mut self.writer {
            writer.write_all(line)?;
            writer.write_all(b"\n")?;
            writer.flush()?;
            self.bytes_today = self.bytes_today.saturating_add(needed);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

fn run_writer_loop(
    mut rx: mpsc::Receiver<PendingCapture>,
    dir: &Path,
    runtime_config: &RwLock<RuntimeCaptureConfig>,
    stats: &Mutex<CaptureStatsSnapshot>,
    metrics: &CaptureMetrics,
) {
    let mut daily = DailyWriter::new(dir);
    while let Some(pending) = rx.blocking_recv() {
        let Some((record, redactions, model_label, principal_label)) =
            build_redacted_record(pending)
        else {
            metrics.record_drop(stats, "invalid_json");
            continue;
        };
        let Ok(line) = serde_json::to_vec(&record) else {
            metrics.record_drop(stats, "serialize_error");
            continue;
        };
        let max_bytes_per_day = runtime_config.read().max_bytes_per_day;
        let day = utc_day_string(unix_ms());
        match daily.write_line(&day, &line, max_bytes_per_day) {
            Ok(true) => {
                let written_bytes = u64::try_from(line.len().saturating_add(1)).unwrap_or(0);
                metrics.written.inc();
                metrics.bytes.inc_by(written_bytes);
                if redactions > 0 {
                    metrics.redactions.inc_by(redactions);
                }
                let mut s = stats.lock();
                s.written_total = s.written_total.saturating_add(1);
                s.bytes_total = s.bytes_total.saturating_add(written_bytes);
                s.redactions_total = s.redactions_total.saturating_add(redactions);
                s.bytes_today = daily.bytes_today;
                s.current_file.clone_from(&daily.current_file);
                if !model_label.is_empty() {
                    let count = s.by_model.entry(model_label).or_insert(0);
                    *count = count.saturating_add(1);
                }
                if !principal_label.is_empty() {
                    let count = s.by_principal.entry(principal_label).or_insert(0);
                    *count = count.saturating_add(1);
                }
            }
            Ok(false) => {
                metrics.record_drop(stats, "daily_budget_exceeded");
                let mut s = stats.lock();
                s.bytes_today = daily.bytes_today;
                if daily.current_file.is_some() {
                    s.current_file.clone_from(&daily.current_file);
                }
            }
            Err(err) => {
                metrics.record_drop(stats, "io_error");
                tracing::warn!(error = %err, "failed writing traffic capture record");
            }
        }
    }
    if let Some(mut writer) = daily.writer.take() {
        let _ = writer.flush();
    }
}

fn build_redacted_record(pending: PendingCapture) -> Option<(Value, u64, String, String)> {
    let req_json: Value = serde_json::from_slice(&pending.request_body).ok()?;
    let req_obj = req_json.as_object()?;

    let mut out = Map::new();
    out.insert("ts_ms".to_owned(), json!(pending.ts_ms));
    if let Some(rid) = pending.request_id {
        out.insert("request_id".to_owned(), Value::String(rid));
    }
    out.insert(
        "endpoint".to_owned(),
        Value::String(pending.endpoint.label().to_owned()),
    );
    let model = pending
        .model
        .or_else(|| {
            req_obj
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_default();
    let principal = pending.principal;
    out.insert("model".to_owned(), Value::String(model.clone()));
    out.insert("principal".to_owned(), Value::String(principal.clone()));
    out.insert("upstream".to_owned(), json!(pending.upstream));
    out.insert("stream".to_owned(), json!(pending.streaming));
    if let Some(pt) = pending.prompt_tokens {
        out.insert("prompt_tokens".to_owned(), json!(pt));
    }
    if let Some(ct) = pending.completion_tokens {
        out.insert("completion_tokens".to_owned(), json!(ct));
    }
    if let Some(cached) = pending.cached_tokens {
        out.insert("cached_tokens".to_owned(), json!(cached));
    }
    if pending.truncated {
        out.insert("truncated".to_owned(), json!(true));
    }

    // Preserve training-relevant request parameters.
    for key in [
        "messages",
        "tools",
        "tool_choice",
        "input",
        "instructions",
        "reasoning_effort",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "chat_template_kwargs",
    ] {
        if let Some(v) = req_obj.get(key) {
            out.insert(key.to_owned(), v.clone());
        }
    }

    // Attach assistant response.
    match pending.response {
        CapturedResponse::AssistantMessage {
            message,
            finish_reason,
        } => {
            out.insert("assistant".to_owned(), message);
            if let Some(reason) = finish_reason {
                out.insert("finish_reason".to_owned(), Value::String(reason));
            }
        }
        CapturedResponse::ResponsesJson(resp) => {
            if let Some(output) = resp.get("output") {
                out.insert("output".to_owned(), output.clone());
            }
        }
        CapturedResponse::RawJson(raw) => {
            if let Ok(resp_json) = serde_json::from_slice::<Value>(&raw) {
                if let Some(choice) = resp_json
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                {
                    if let Some(msg) = choice.get("message") {
                        out.insert("assistant".to_owned(), msg.clone());
                    }
                    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                        out.insert("finish_reason".to_owned(), Value::String(reason.to_owned()));
                    }
                } else if let Some(output) = resp_json.get("output") {
                    out.insert("output".to_owned(), output.clone());
                }
            }
        }
    }

    let mut value = Value::Object(out);
    let redactions = redact_json_value(&mut value);
    if let Value::Object(ref mut map) = value {
        map.insert("redactions".to_owned(), json!(redactions));
    }
    Some((value, redactions, model, principal))
}

// ---------------------------------------------------------------- Admin API

/// Principal choice advertised to the capture filter editor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CapturePrincipalOption {
    pub key: String,
    pub name: String,
    pub kind: &'static str,
}

/// JSON payload returned by `GET /api/capture` and `PUT /api/capture`.
#[derive(Clone, Debug, Serialize)]
pub struct CaptureStatusResponse {
    pub configured: bool,
    pub writable: bool,
    pub capture_dir: Option<String>,
    pub config: RuntimeCaptureConfig,
    pub stats: CaptureStatsSnapshot,
    pub available_models: Vec<String>,
    pub available_principals: Vec<CapturePrincipalOption>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateCaptureRequest {
    enabled: bool,
    #[serde(default)]
    models: BTreeSet<String>,
    #[serde(default)]
    principals: BTreeSet<String>,
    sample_rate: f64,
    max_bytes_per_day: u64,
}

#[derive(Clone)]
struct CaptureApiState {
    capture: Arc<TrafficCapture>,
    accounting: Arc<Accounting>,
    configured_models: Arc<Vec<String>>,
    writable: bool,
}

/// Full read+write Admin API router for traffic capture (`/api/capture`).
/// Mount behind `UiAuth::protect`.
pub fn router(
    capture: Arc<TrafficCapture>,
    accounting: Arc<Accounting>,
    configured_models: Vec<String>,
) -> Router {
    let state = CaptureApiState {
        capture,
        accounting,
        configured_models: Arc::new(configured_models),
        writable: true,
    };
    Router::new()
        .route(
            "/api/capture",
            get(get_capture_status).put(put_capture_config),
        )
        .with_state(state)
}

/// Read-only Admin API router for unauthenticated deployments (`GET /api/capture`).
pub fn read_router(
    capture: Arc<TrafficCapture>,
    accounting: Arc<Accounting>,
    configured_models: Vec<String>,
) -> Router {
    let state = CaptureApiState {
        capture,
        accounting,
        configured_models: Arc::new(configured_models),
        writable: false,
    };
    Router::new()
        .route("/api/capture", get(get_capture_status))
        .with_state(state)
}

fn json_no_store<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let mut response = (status, Json(value)).into_response();
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn error_response(status: StatusCode, message: impl Into<String>) -> Response {
    json_no_store(status, &json!({ "error": message.into() }))
}

fn build_status_response(state: &CaptureApiState) -> CaptureStatusResponse {
    let config = state.capture.runtime_config();
    let snapshot = state.capture.stats_snapshot();

    let mut models = BTreeSet::new();
    for m in state.configured_models.iter() {
        if !m.trim().is_empty() {
            models.insert(m.clone());
        }
    }
    for m in &config.models {
        models.insert(m.clone());
    }
    for m in snapshot.by_model.keys() {
        models.insert(m.clone());
    }

    let mut principals: BTreeMap<String, (String, &'static str)> = BTreeMap::new();
    principals.insert(
        PRINCIPAL_MASTER.to_owned(),
        ("master token".to_owned(), "master"),
    );
    if !state.accounting.tokens_enabled() {
        principals.insert(
            PRINCIPAL_ANONYMOUS.to_owned(),
            ("anonymous".to_owned(), "anonymous"),
        );
    }
    for token in state.accounting.list_tokens() {
        principals.insert(token.id, (token.name, "token"));
    }
    for p in config.principals.iter().chain(snapshot.by_principal.keys()) {
        principals
            .entry(p.clone())
            .or_insert_with(|| match p.as_str() {
                PRINCIPAL_MASTER => ("master token".to_owned(), "master"),
                PRINCIPAL_ANONYMOUS => ("anonymous".to_owned(), "anonymous"),
                _ => (p.clone(), "token"),
            });
    }

    CaptureStatusResponse {
        configured: state.capture.is_configured(),
        writable: state.writable,
        capture_dir: state.capture.capture_dir().map(|p| p.display().to_string()),
        config,
        stats: snapshot,
        available_models: models.into_iter().collect(),
        available_principals: principals
            .into_iter()
            .map(|(key, (name, kind))| CapturePrincipalOption { key, name, kind })
            .collect(),
    }
}

#[allow(clippy::unused_async)]
async fn get_capture_status(State(state): State<CaptureApiState>) -> Response {
    let payload = build_status_response(&state);
    json_no_store(StatusCode::OK, &payload)
}

async fn put_capture_config(
    State(state): State<CaptureApiState>,
    Json(body): Json<UpdateCaptureRequest>,
) -> Response {
    let capture = Arc::clone(&state.capture);
    let next = RuntimeCaptureConfig {
        enabled: body.enabled,
        models: body.models,
        principals: body.principals,
        sample_rate: body.sample_rate,
        max_bytes_per_day: body.max_bytes_per_day,
    };
    let result = tokio::task::spawn_blocking(move || capture.update_config(next)).await;
    match result {
        Ok(Ok(_)) => {
            let payload = build_status_response(&state);
            json_no_store(StatusCode::OK, &payload)
        }
        Ok(Err(ConfigError::Unconfigured)) => {
            error_response(StatusCode::CONFLICT, ConfigError::Unconfigured.to_string())
        }
        Ok(Err(ConfigError::Invalid(msg))) => error_response(StatusCode::BAD_REQUEST, msg),
        Ok(Err(ConfigError::Persist(msg))) => {
            tracing::error!(error = %msg, "failed persisting traffic capture config");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("failed to persist capture configuration: {msg}"),
            )
        }
        Err(_) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "capture configuration task failed",
        ),
    }
}

/// Recursively redact secrets from every string in a JSON value.
/// Returns the total number of secret spans replaced.
pub fn redact_json_value(value: &mut Value) -> u64 {
    match value {
        Value::String(s) => {
            let (redacted, count) = redact_secrets(s);
            if count > 0 {
                *s = redacted;
            }
            count
        }
        Value::Array(items) => items.iter_mut().map(redact_json_value).sum(),
        Value::Object(map) => map.values_mut().map(redact_json_value).sum(),
        Value::Null | Value::Bool(_) | Value::Number(_) => 0,
    }
}

/// Linear-time, ReDoS-proof secret redaction for captured prompts and completions.
/// Returns `(redacted_text, redaction_count)`.
#[must_use]
pub fn redact_secrets(input: &str) -> (String, u64) {
    let mut text = input.to_owned();
    let mut total = 0_u64;

    // 1. PEM private keys.
    let (next, n) = redact_pem_blocks(&text);
    if n > 0 {
        text = next;
        total += n;
    }

    // 2. Bearer tokens (`Bearer <token>`).
    let (next, n) = redact_bearer_tokens(&text);
    if n > 0 {
        text = next;
        total += n;
    }

    // 3. Known high-signal API key / token prefixes.
    let (next, n) = redact_prefixed_tokens(&text);
    if n > 0 {
        text = next;
        total += n;
    }

    // 4. JWTs (`eyJ<b64>.<b64>.<b64>`).
    let (next, n) = redact_jwts(&text);
    if n > 0 {
        text = next;
        total += n;
    }

    // 5. Key-value secret assignments (`api_key=...`, `password=...`, etc.).
    let (next, n) = redact_kv_secrets(&text);
    if n > 0 {
        text = next;
        total += n;
    }

    (text, total)
}

fn redact_pem_blocks(input: &str) -> (String, u64) {
    const BEGIN_PREFIX: &str = "-----BEGIN ";
    const PRIV_KEY_MARKER: &str = "PRIVATE KEY-----";
    const END_PREFIX: &str = "-----END ";

    let mut out = String::with_capacity(input.len());
    let mut cursor = 0;
    let mut count = 0;
    while let Some(rel) = input[cursor..].find(BEGIN_PREFIX) {
        let start = cursor + rel;
        let header_end = input[start..].find('\n').map_or(input.len(), |i| start + i);
        if input[start..header_end].contains(PRIV_KEY_MARKER) {
            out.push_str(&input[cursor..start]);
            out.push_str("[REDACTED_PRIVATE_KEY]");
            count += 1;
            if let Some(end_rel) = input[header_end..].find(END_PREFIX) {
                let end_line_start = header_end + end_rel;
                let end_pos = input[end_line_start..]
                    .find("-----")
                    .and_then(|_| input[end_line_start + END_PREFIX.len()..].find("-----"))
                    .map_or(input.len(), |i| end_line_start + END_PREFIX.len() + i + 5);
                cursor = end_pos;
            } else {
                cursor = input.len();
            }
        } else {
            out.push_str(&input[cursor..=start]);
            cursor = start + 1;
        }
    }
    out.push_str(&input[cursor..]);
    (out, count)
}

fn redact_bearer_tokens(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        if bytes[i..].len() >= 7
            && bytes[i..i + 7].eq_ignore_ascii_case(b"bearer ")
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric())
        {
            let mut tok_start = i + 7;
            while tok_start < bytes.len() && bytes[tok_start] == b' ' {
                tok_start += 1;
            }
            let tok_end = scan_token_end(bytes, tok_start);
            let tok_len = tok_end - tok_start;
            if tok_len >= 12 && !input[tok_start..tok_end].starts_with("[REDACTED") {
                out.push_str(&input[i..tok_start]);
                out.push_str("[REDACTED]");
                count += 1;
                i = tok_end;
                continue;
            }
        }
        let ch = input[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, count)
}

const SECRET_PREFIXES: &[(&str, usize)] = &[
    ("github_pat_", 20),
    ("sk-proj-", 20),
    ("sk-ant-", 20),
    ("sk_live_", 16),
    ("sk_test_", 16),
    ("rk_live_", 16),
    ("rk_test_", 16),
    ("glpat-", 16),
    ("xoxb-", 16),
    ("xoxp-", 16),
    ("xoxa-", 16),
    ("xoxr-", 16),
    ("xoxs-", 16),
    ("ghp_", 20),
    ("gho_", 20),
    ("ghu_", 20),
    ("ghs_", 20),
    ("ghr_", 20),
    ("pypi-", 20),
    ("npm_", 20),
    ("AIza", 24),
    ("AKIA", 16),
    ("ASIA", 16),
    ("hf_", 20),
    ("sk-", 20),
    ("rjk_", 20),
    ("rj_", 20),
];

fn redact_prefixed_tokens(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        let prev_ok = i == 0 || !is_token_boundary_blocker(bytes[i - 1]);
        if prev_ok {
            let mut matched_end = None;
            for &(prefix, min_total_len) in SECRET_PREFIXES {
                if input[i..].starts_with(prefix) {
                    let end = scan_token_end(bytes, i);
                    if end - i >= min_total_len {
                        matched_end = Some(end);
                        break;
                    }
                }
            }
            if let Some(end) = matched_end {
                out.push_str("[REDACTED]");
                count += 1;
                i = end;
                continue;
            }
        }
        let ch = input[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, count)
}

fn redact_jwts(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        let prev_ok = i == 0 || !is_token_boundary_blocker(bytes[i - 1]);
        if prev_ok && input[i..].starts_with("eyJ") {
            let end = scan_jwt_end(bytes, i);
            let candidate = &input[i..end];
            if candidate.len() >= 30 && is_jwt_shape(candidate) {
                out.push_str("[REDACTED_JWT]");
                count += 1;
                i = end;
                continue;
            }
        }
        let ch = input[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, count)
}

const KV_SECRET_KEYS: &[&str] = &[
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "auth_token",
    "client_secret",
    "private_key",
    "secret_key",
    "password",
    "passwd",
];

fn redact_kv_secrets(input: &str) -> (String, u64) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if prev_ok {
            let mut matched = None;
            for &key in KV_SECRET_KEYS {
                let klen = key.len();
                if i + klen < bytes.len() && bytes[i..i + klen].eq_ignore_ascii_case(key.as_bytes())
                {
                    let mut p = i + klen;
                    // Optional closing quote for JSON keys like `"api_key": "..."`.
                    if p < bytes.len() && (bytes[p] == b'"' || bytes[p] == b'\'') {
                        p += 1;
                    }
                    while p < bytes.len() && bytes[p] == b' ' {
                        p += 1;
                    }
                    if p < bytes.len() && (bytes[p] == b'=' || bytes[p] == b':') {
                        p += 1;
                        while p < bytes.len() && bytes[p] == b' ' {
                            p += 1;
                        }
                        let quote = if p < bytes.len() && (bytes[p] == b'"' || bytes[p] == b'\'') {
                            let q = bytes[p];
                            p += 1;
                            Some(q)
                        } else {
                            None
                        };
                        let val_start = p;
                        let val_end = if let Some(q) = quote {
                            let mut e = val_start;
                            while e < bytes.len() && bytes[e] != q && bytes[e] != b'\n' {
                                e += 1;
                            }
                            e
                        } else {
                            scan_token_end(bytes, val_start)
                        };
                        let val = &input[val_start..val_end];
                        if val.len() >= 8
                            && !val.starts_with("[REDACTED")
                            && !val.contains(' ')
                            && !val.starts_with('$')
                        {
                            matched = Some((val_start, val_end));
                            break;
                        }
                    }
                }
            }
            if let Some((val_start, val_end)) = matched {
                out.push_str(&input[i..val_start]);
                out.push_str("[REDACTED]");
                count += 1;
                i = val_end;
                continue;
            }
        }
        let ch = input[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, count)
}

fn is_token_boundary_blocker(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn scan_token_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'/' | b'=') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn scan_jwt_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn is_jwt_shape(s: &str) -> bool {
    let mut parts = s.split('.');
    let (Some(h), Some(p), Some(sig), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    h.len() >= 8 && p.len() >= 8 && sig.len() >= 8
}

fn trim_ascii_whitespace(mut slice: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = slice.split_first() {
        if first.is_ascii_whitespace() {
            slice = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = slice.split_last() {
        if last.is_ascii_whitespace() {
            slice = rest;
        } else {
            break;
        }
    }
    slice
}

fn ensure_private_dir(dir: &Path) -> anyhow::Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("create capture directory {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(DIR_MODE_OWNER_RWX);
        fs::set_permissions(dir, perms)
            .with_context(|| format!("chmod capture directory {}", dir.display()))?;
    }
    Ok(())
}

fn unix_ms() -> u64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
}

fn utc_day_string(ts_ms: u64) -> String {
    let secs = i64::try_from(ts_ms / 1000).unwrap_or(0);
    DateTime::<Utc>::from_timestamp(secs, 0)
        .unwrap_or_default()
        .format("%Y-%m-%d")
        .to_string()
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_u64(v: Option<f64>) -> Option<u64> {
    v.filter(|x| x.is_finite() && *x >= 0.0).map(|x| x as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_disabled_by_default() {
        let s = Settings::from_lookup(|_| None).unwrap();
        assert!(!s.is_enabled());
        assert!(s.dir.is_none());
        assert!((s.sample_rate - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn settings_parse_and_validate() {
        let s = Settings::from_lookup(|k| match k {
            "RJ_CAPTURE_DIR" => Some("/tmp/ramjet-cap".to_owned()),
            "RJ_CAPTURE_MODELS" => Some("deepseek-v4.1-flash, glm-5.3-flash ".to_owned()),
            "RJ_CAPTURE_SAMPLE_RATE" => Some("0.5".to_owned()),
            "RJ_CAPTURE_MAX_BYTES_PER_DAY" => Some("1048576".to_owned()),
            _ => None,
        })
        .unwrap();
        assert!(s.is_enabled());
        assert_eq!(s.models.len(), 2);
        assert!(s.models.contains("deepseek-v4.1-flash"));
        assert!((s.sample_rate - 0.5).abs() < f64::EPSILON);
        assert_eq!(s.max_bytes_per_day, 1_048_576);

        let err = Settings::from_lookup(|k| match k {
            "RJ_CAPTURE_SAMPLE_RATE" => Some("1.5".to_owned()),
            _ => None,
        });
        assert!(err.is_err());
    }

    #[test]
    fn redacts_keys_jwts_pem_bearer_and_kv() {
        let sample = concat!(
            "Authorization: Bearer abcdef1234567890xyz\n",
            "openai sk-proj-1234567890abcdefghijklmnop\n",
            "github ghp_1234567890abcdefghijklmnop123456\n",
            "ramjet rj_1234567890abcdefghijklmnop\n",
            "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.signature12345678\n",
            "api_key=\"super_secret_value_123\"\n",
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----\n",
            "safe text: normal_var = 42, $ENV_VAR"
        );
        let (redacted, count) = redact_secrets(sample);
        assert!(
            count >= 7,
            "expected >=7 redactions, got {count}: {redacted}"
        );
        assert!(!redacted.contains("abcdef1234567890xyz"));
        assert!(!redacted.contains("sk-proj-1234567890"));
        assert!(!redacted.contains("ghp_1234567890"));
        assert!(!redacted.contains("rj_1234567890"));
        assert!(!redacted.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!redacted.contains("super_secret_value_123"));
        assert!(!redacted.contains("MIIEowIBAAKCAQEA"));
        assert!(redacted.contains("safe text: normal_var = 42, $ENV_VAR"));
    }

    #[test]
    fn end_to_end_streaming_capture_writes_redacted_jsonl() {
        let dir = std::env::temp_dir().join(format!("ramjet-capture-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let settings = Settings {
            dir: Some(dir.clone()),
            models: BTreeSet::from(["deepseek-v4.1-flash".to_owned()]),
            sample_rate: 1.0,
            max_bytes_per_day: 1_000_000,
            ..Settings::default()
        };
        let capture = TrafficCapture::new(settings, None).unwrap();

        let req = Bytes::from_static(
            br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"use key sk-proj-99999999999999999999999"}]}"#,
        );
        // Non-matching model is skipped.
        assert!(
            capture
                .begin_request(Endpoint::Chat, Some("other-model"), "master", &req, true)
                .is_none()
        );

        let mut collector = capture
            .begin_request(
                Endpoint::Chat,
                Some("deepseek-v4.1-flash"),
                "tok_abc123",
                &req,
                true,
            )
            .expect("selected");
        collector.feed_chunk(
            b"data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think \",\"content\":\"hi \"}}]}\n\n",
        );
        collector.feed_chunk(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"there\"},\"finish_reason\":\"stop\"}]}\n\n",
        );
        collector.feed_chunk(b"data: [DONE]\n\n");

        let usage = Accumulator {
            prompt: Some(12.0),
            completion: Some(4.0),
            cached: Some(8.0),
            ..Accumulator::default()
        };
        capture.finish_request(collector, Some("req-1".to_owned()), 0, &usage);
        // Drop capture to flush & join background writer cleanly.
        drop(capture);

        let day = utc_day_string(unix_ms());
        let file_path = dir.join(format!("capture-{day}.jsonl"));
        let contents = fs::read_to_string(&file_path).expect("capture file written");
        let parsed: Value = serde_json::from_str(contents.trim()).expect("valid jsonl");
        assert_eq!(parsed["model"], "deepseek-v4.1-flash");
        assert_eq!(parsed["principal"], "tok_abc123");
        assert_eq!(parsed["prompt_tokens"], 12);
        assert_eq!(parsed["completion_tokens"], 4);
        assert_eq!(parsed["cached_tokens"], 8);
        assert_eq!(parsed["assistant"]["content"], "hi there");
        assert_eq!(parsed["assistant"]["reasoning_content"], "think ");
        assert_eq!(parsed["finish_reason"], "stop");
        assert!(parsed["redactions"].as_u64().unwrap() >= 1);
        assert!(!contents.contains("sk-proj-99999999999999999999999"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daily_budget_caps_writes_and_non_streaming_captures_assistant() {
        let dir =
            std::env::temp_dir().join(format!("ramjet-capture-budget-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let settings = Settings {
            dir: Some(dir.clone()),
            models: BTreeSet::new(),
            sample_rate: 1.0,
            max_bytes_per_day: 400,
            ..Settings::default()
        };
        let capture = TrafficCapture::new(settings, None).unwrap();
        let req = Bytes::from_static(
            br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hello"}]}"#,
        );
        let resp = br#"{"choices":[{"message":{"role":"assistant","content":"world"},"finish_reason":"stop"}]}"#;
        let usage = Accumulator::default();

        for idx in 0..5 {
            let mut collector = capture
                .begin_request(
                    Endpoint::Chat,
                    Some("deepseek-v4.1-flash"),
                    "master",
                    &req,
                    false,
                )
                .expect("selected");
            collector.feed_chunk(resp);
            capture.finish_request(collector, Some(format!("req-{idx}")), 0, &usage);
        }
        drop(capture);

        let day = utc_day_string(unix_ms());
        let file_path = dir.join(format!("capture-{day}.jsonl"));
        let contents = fs::read_to_string(&file_path).expect("capture file written");
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 1, "daily 400B cap should allow only 1 record");
        let parsed: Value = serde_json::from_str(lines[0]).expect("valid json");
        assert_eq!(parsed["assistant"]["content"], "world");
        assert_eq!(parsed["principal"], "master");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_toggle_and_principal_filtering() {
        let dir =
            std::env::temp_dir().join(format!("ramjet-capture-toggle-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let settings = Settings {
            dir: Some(dir.clone()),
            enabled: false,
            ..Settings::default()
        };
        let capture = TrafficCapture::new(settings, None).unwrap();
        assert!(capture.is_configured());
        assert!(!capture.is_enabled());

        let req = Bytes::from_static(
            br#"{"model":"glm-5.3-flash","messages":[{"role":"user","content":"ping"}]}"#,
        );
        // Disabled initially -> nothing captured.
        assert!(
            capture
                .begin_request(Endpoint::Chat, Some("glm-5.3-flash"), "master", &req, false)
                .is_none()
        );

        // Enable live and restrict to principal "tok_allowed".
        capture
            .update_config(RuntimeCaptureConfig {
                enabled: true,
                models: BTreeSet::new(),
                principals: BTreeSet::from(["tok_allowed".to_owned()]),
                sample_rate: 1.0,
                max_bytes_per_day: 1_000_000,
            })
            .unwrap();
        assert!(capture.is_enabled());

        // Non-matching principal is skipped.
        assert!(
            capture
                .begin_request(Endpoint::Chat, Some("glm-5.3-flash"), "master", &req, false)
                .is_none()
        );

        // Matching principal is captured and recorded.
        let mut collector = capture
            .begin_request(
                Endpoint::Chat,
                Some("glm-5.3-flash"),
                "tok_allowed",
                &req,
                false,
            )
            .expect("matching principal selected");
        collector.feed_chunk(
            br#"{"choices":[{"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}"#,
        );
        capture.finish_request(
            collector,
            Some("req-toggle".to_owned()),
            0,
            &Accumulator::default(),
        );

        // Wait briefly for background writer to process the single record.
        for _ in 0..50 {
            if capture.stats_snapshot().written_total == 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let stats = capture.stats_snapshot();
        assert_eq!(stats.written_total, 1);
        assert!(stats.bytes_total > 0);
        assert_eq!(stats.bytes_today, stats.bytes_total);
        assert!(stats.current_file.is_some());
        assert_eq!(stats.by_model.get("glm-5.3-flash"), Some(&1));
        assert_eq!(stats.by_principal.get("tok_allowed"), Some(&1));

        drop(capture);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_persistence_round_trip_overrides_env_defaults() {
        let dir = std::env::temp_dir().join(format!(
            "ramjet-capture-persist-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);

        let initial = Settings {
            dir: Some(dir.clone()),
            enabled: false,
            models: BTreeSet::from(["env-model".to_owned()]),
            sample_rate: 1.0,
            max_bytes_per_day: 2_000_000,
            ..Settings::default()
        };
        let capture = TrafficCapture::new(initial.clone(), None).unwrap();
        let updated = RuntimeCaptureConfig {
            enabled: true,
            models: BTreeSet::from(["qwen4-35b".to_owned()]),
            principals: BTreeSet::from(["master".to_owned(), "tok_1".to_owned()]),
            sample_rate: 0.25,
            max_bytes_per_day: 512_000,
        };
        capture.update_config(updated.clone()).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir.join(CONFIG_FILE_NAME))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        drop(capture);

        // Reload with original env defaults — persisted file must win.
        let reloaded = TrafficCapture::new(initial, None).unwrap();
        assert_eq!(reloaded.runtime_config(), updated);
        assert!(reloaded.is_enabled());
        drop(reloaded);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn admin_api_get_and_put_routes() {
        let dir =
            std::env::temp_dir().join(format!("ramjet-capture-api-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let settings = Settings {
            dir: Some(dir.clone()),
            enabled: false,
            ..Settings::default()
        };
        let capture = Arc::new(TrafficCapture::new(settings, None).unwrap());
        let accounting = Arc::new(Accounting::passive(Some("secret-master"), Vec::new()));
        let app = router(
            Arc::clone(&capture),
            accounting,
            vec!["glm-5.3-flash".to_owned(), "qwen4-35b".to_owned()],
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/api/capture");

        // GET initial status.
        let resp = client.get(&url).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
        assert_eq!(body["configured"], true);
        assert_eq!(body["writable"], true);
        assert_eq!(body["config"]["enabled"], false);
        assert_eq!(
            body["available_models"],
            json!(["glm-5.3-flash", "qwen4-35b"])
        );
        assert!(
            body["available_principals"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["key"] == "master")
        );

        // PUT valid update.
        let resp = client
            .put(&url)
            .header(header::CONTENT_TYPE, "application/json")
            .body(
                serde_json::to_vec(&json!({
                    "enabled": true,
                    "models": ["glm-5.3-flash"],
                    "principals": ["master"],
                    "sample_rate": 0.5,
                    "max_bytes_per_day": 1_048_576
                }))
                .unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let updated: Value = serde_json::from_slice(&resp.bytes().await.unwrap()).unwrap();
        assert_eq!(updated["config"]["enabled"], true);
        assert_eq!(updated["config"]["models"], json!(["glm-5.3-flash"]));
        assert_eq!(updated["config"]["principals"], json!(["master"]));
        assert_eq!(updated["config"]["sample_rate"], 0.5);
        assert_eq!(updated["config"]["max_bytes_per_day"], 1_048_576);
        assert!(capture.is_enabled());

        // PUT invalid sample_rate -> 400.
        let bad = client
            .put(&url)
            .header(header::CONTENT_TYPE, "application/json")
            .body(
                serde_json::to_vec(&json!({
                    "enabled": true,
                    "models": [],
                    "principals": [],
                    "sample_rate": 1.5,
                    "max_bytes_per_day": 1_048_576
                }))
                .unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        server.abort();
        drop(capture);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn admin_api_unconfigured_returns_conflict_on_put() {
        let capture = Arc::new(TrafficCapture::disabled());
        let accounting = Arc::new(Accounting::passive(None, Vec::new()));
        let app = router(capture, accounting, Vec::new());

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/api/capture");

        let get_resp = client.get(&url).send().await.unwrap();
        assert_eq!(get_resp.status(), StatusCode::OK);
        let get_body: Value = serde_json::from_slice(&get_resp.bytes().await.unwrap()).unwrap();
        assert_eq!(get_body["configured"], false);

        let put_resp = client
            .put(&url)
            .header(header::CONTENT_TYPE, "application/json")
            .body(
                serde_json::to_vec(&json!({
                    "enabled": true,
                    "models": [],
                    "principals": [],
                    "sample_rate": 1.0,
                    "max_bytes_per_day": 1_048_576
                }))
                .unwrap(),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(put_resp.status(), StatusCode::CONFLICT);

        server.abort();
    }
}
