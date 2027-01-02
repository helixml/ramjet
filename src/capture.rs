//! Automated, non-blocking, secret-redacted traffic capture for adapter/drafter training.
//!
//! Disabled by default unless `RJ_CAPTURE_DIR` is set. On the request path, capture
//! only performs a bounded `try_send` to a dedicated background writer thread so slow
//! disks or full queues can never block or degrade inference serving.

use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, bail};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use prometheus::{IntCounter, IntCounterVec, Opts, Registry};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::{shims::Endpoint, usage::Accumulator};

const DEFAULT_MAX_BYTES_PER_DAY: u64 = 2 * 1024 * 1024 * 1024;
const DEFAULT_MAX_REQUEST_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_RESPONSE_BYTES: usize = 256 * 1024;
const DEFAULT_QUEUE_CAPACITY: usize = 256;
const FILE_MODE_OWNER_RW: u32 = 0o600;
const DIR_MODE_OWNER_RWX: u32 = 0o700;

/// Configuration for automated traffic capture.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Directory where daily rotated `capture-YYYY-MM-DD.jsonl` files are written.
    /// `None` disables capture completely.
    pub dir: Option<PathBuf>,
    /// Allowlist of canonical model IDs to capture. Empty captures all models.
    pub models: BTreeSet<String>,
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
            models: BTreeSet::new(),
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
        if let Some(models) = lookup("RJ_CAPTURE_MODELS") {
            for model in models.split(',').map(str::trim).filter(|m| !m.is_empty()) {
                settings.models.insert(model.to_owned());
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
        self.dir.is_some() && self.sample_rate > 0.0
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

    fn record_drop(&self, reason: &str) {
        self.dropped.with_label_values(&[reason]).inc();
    }
}

/// Non-blocking handle installed on `Proxy` for automated traffic capture.
pub struct TrafficCapture {
    settings: Settings,
    tx: Option<mpsc::Sender<PendingCapture>>,
    writer: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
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
            tx: None,
            writer: parking_lot::Mutex::new(None),
            sample_seq: AtomicU64::new(0),
            metrics: CaptureMetrics::new(None).expect("unregistered capture metrics"),
        }
    }

    /// Initialize capture from settings, spawning a dedicated background writer thread
    /// when `settings.dir` is set.
    ///
    /// # Errors
    ///
    /// Returns an error if the capture directory cannot be created or metrics fail to register.
    ///
    /// # Panics
    ///
    /// Panics only if `settings.is_enabled()` is true while `settings.dir` is `None`.
    pub fn new(settings: Settings, registry: Option<&Registry>) -> anyhow::Result<Self> {
        let metrics = CaptureMetrics::new(registry)?;
        if !settings.is_enabled() {
            return Ok(Self {
                settings,
                tx: None,
                writer: parking_lot::Mutex::new(None),
                sample_seq: AtomicU64::new(0),
                metrics,
            });
        }
        let dir = settings.dir.clone().expect("enabled capture has dir");
        ensure_private_dir(&dir)?;

        let (tx, rx) = mpsc::channel::<PendingCapture>(settings.queue_capacity);
        let writer_dir = dir;
        let max_bytes_per_day = settings.max_bytes_per_day;
        let writer_metrics = metrics.clone();
        let handle = std::thread::Builder::new()
            .name("ramjet-capture".to_owned())
            .spawn(move || {
                run_writer_loop(rx, &writer_dir, max_bytes_per_day, &writer_metrics);
            })
            .context("spawn ramjet-capture writer thread")?;

        tracing::info!(
            dir = %settings.dir.as_ref().expect("dir").display(),
            models = ?settings.models,
            sample_rate = settings.sample_rate,
            max_bytes_per_day = settings.max_bytes_per_day,
            "automated traffic capture enabled"
        );

        Ok(Self {
            settings,
            tx: Some(tx),
            writer: parking_lot::Mutex::new(Some(handle)),
            sample_seq: AtomicU64::new(0),
            metrics,
        })
    }

    /// Whether capture is active.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.tx.is_some()
    }

    /// Begin capturing a request if it matches endpoint, model, size, and sample rate.
    /// Returns `None` with zero heap allocation when disabled or not selected.
    #[must_use]
    pub fn begin_request(
        &self,
        endpoint: Endpoint,
        model: Option<&str>,
        request_body: &Bytes,
        streaming: bool,
    ) -> Option<CaptureCollector> {
        self.tx.as_ref()?;
        if !matches!(endpoint, Endpoint::Chat | Endpoint::Responses) {
            return None;
        }
        if !self.settings.models.is_empty() {
            let m = model?;
            if !self.settings.models.contains(m) {
                return None;
            }
        }
        if request_body.len() > self.settings.max_request_bytes {
            self.metrics.record_drop("request_too_large");
            return None;
        }
        if !self.should_sample() {
            return None;
        }
        Some(CaptureCollector::new(
            endpoint,
            model.map(str::to_owned),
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
                mpsc::error::TrySendError::Full(_) => self.metrics.record_drop("queue_full"),
                mpsc::error::TrySendError::Closed(_) => self.metrics.record_drop("writer_closed"),
            }
        }
    }

    fn should_sample(&self) -> bool {
        if self.settings.sample_rate >= 1.0 {
            return true;
        }
        if self.settings.sample_rate <= 0.0 {
            return false;
        }
        // Deterministic golden-ratio Weyl sequence for uniform, lock-free sampling.
        #[allow(clippy::cast_precision_loss)]
        let frac = {
            let seq = self.sample_seq.fetch_add(1, Ordering::Relaxed);
            (seq.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64 / ((1_u64 << 53) as f64)
        };
        frac < self.settings.sample_rate
    }
}

/// Per-request response accumulator for SSE streams and non-streaming JSON responses.
pub struct CaptureCollector {
    endpoint: Endpoint,
    model: Option<String>,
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
        request_body: Bytes,
        streaming: bool,
        max_response_bytes: usize,
    ) -> Self {
        Self {
            endpoint,
            model,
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
    max_bytes_per_day: u64,
    current_day: String,
    bytes_today: u64,
    writer: Option<BufWriter<File>>,
}

impl DailyWriter {
    fn new(dir: &Path, max_bytes_per_day: u64) -> Self {
        Self {
            dir: dir.to_path_buf(),
            max_bytes_per_day,
            current_day: String::new(),
            bytes_today: 0,
            writer: None,
        }
    }

    fn write_line(&mut self, day: &str, line: &[u8]) -> anyhow::Result<bool> {
        if self.current_day != day {
            if let Some(mut old) = self.writer.take() {
                let _ = old.flush();
            }
            let path = self.dir.join(format!("capture-{day}.jsonl"));
            let file = OpenOptions::new()
                .create(true)
                .append(true)
                .mode(FILE_MODE_OWNER_RW)
                .open(&path)
                .with_context(|| format!("open capture file {}", path.display()))?;
            let existing_len = file.metadata().map_or(0, |m| m.len());
            day.clone_into(&mut self.current_day);
            self.bytes_today = existing_len;
            self.writer = Some(BufWriter::new(file));
        }

        let needed = u64::try_from(line.len().saturating_add(1)).unwrap_or(u64::MAX);
        if self.bytes_today.saturating_add(needed) > self.max_bytes_per_day {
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
    max_bytes_per_day: u64,
    metrics: &CaptureMetrics,
) {
    let mut daily = DailyWriter::new(dir, max_bytes_per_day);
    while let Some(pending) = rx.blocking_recv() {
        let Some((record, redactions)) = build_redacted_record(pending) else {
            metrics.record_drop("invalid_json");
            continue;
        };
        let Ok(line) = serde_json::to_vec(&record) else {
            metrics.record_drop("serialize_error");
            continue;
        };
        let day = utc_day_string(unix_ms());
        match daily.write_line(&day, &line) {
            Ok(true) => {
                metrics.written.inc();
                metrics
                    .bytes
                    .inc_by(u64::try_from(line.len().saturating_add(1)).unwrap_or(0));
                if redactions > 0 {
                    metrics.redactions.inc_by(redactions);
                }
            }
            Ok(false) => {
                metrics.record_drop("daily_budget_exceeded");
            }
            Err(err) => {
                metrics.record_drop("io_error");
                tracing::warn!(error = %err, "failed writing traffic capture record");
            }
        }
    }
    if let Some(mut writer) = daily.writer.take() {
        let _ = writer.flush();
    }
}

fn build_redacted_record(pending: PendingCapture) -> Option<(Value, u64)> {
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
    out.insert("model".to_owned(), Value::String(model));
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
    Some((value, redactions))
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
                .begin_request(Endpoint::Chat, Some("other-model"), &req, true)
                .is_none()
        );

        let mut collector = capture
            .begin_request(Endpoint::Chat, Some("deepseek-v4.1-flash"), &req, true)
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
                .begin_request(Endpoint::Chat, Some("deepseek-v4.1-flash"), &req, false)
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
        let _ = fs::remove_dir_all(&dir);
    }
}
