//! Runtime-managed model aliases and outage routing fallbacks.
//!
//! Static aliases from `RJ_MODEL_ALIASES` are combined with dynamically managed
//! rules persisted in `RJ_API_STATE_DIR/model-aliases.json`. Each rule is
//! either:
//! - `always`: unconditionally rewrites and routes `alias` to `target` (used
//!   for legacy/unserved model IDs or forced manual redirects of a served model)
//! - `on_outage`: automatic fallback for a configured served model that only
//!   activates when zero upstreams for `alias` are healthy and undrained.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::Context;
use axum::{
    Json, Router,
    extract::{Path as AxumPath, State},
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, patch, post},
};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::api_tokens::write_private_atomic;

pub const STATE_FILE: &str = "model-aliases.json";
pub const MAX_MANAGED_ALIASES: usize = 256;
pub const MAX_ALIAS_BYTES: usize = 256;
pub const MAX_DESCRIPTION_CHARS: usize = 512;
const STATE_VERSION: u32 = 1;
const MAX_RESOLUTION_HOPS: usize = 16;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AliasMode {
    #[default]
    Always,
    OnOutage,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AliasSource {
    Static,
    Managed,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
struct StoredAlias {
    alias: String,
    target: String,
    #[serde(default)]
    mode: AliasMode,
    #[serde(default)]
    description: String,
    created_at_ms: u64,
    updated_at_ms: u64,
}

#[derive(Deserialize, Serialize)]
struct PersistedAliases {
    version: u32,
    aliases: Vec<StoredAlias>,
}

/// Public API representation of a static or managed model alias / fallback.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct AliasView {
    pub alias: String,
    pub target: String,
    pub effective_target: String,
    pub mode: AliasMode,
    pub source: AliasSource,
    pub description: String,
    /// Whether this rule is currently redirecting traffic.
    pub active: bool,
    /// Whether `alias` matches a configured canonical served model.
    pub overrides_model: bool,
    pub created_at_ms: Option<u64>,
    pub updated_at_ms: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct NewAlias {
    pub alias: String,
    pub target: String,
    pub mode: AliasMode,
    pub description: String,
}

#[derive(Debug, Default, Clone)]
pub struct AliasPatch {
    pub target: Option<String>,
    pub mode: Option<AliasMode>,
    pub description: Option<String>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum AliasError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Conflict(String),
    #[error("alias not found")]
    NotFound,
    #[error("managed alias limit of {MAX_MANAGED_ALIASES} reached")]
    Full,
    #[error("persisting model aliases failed: {0}")]
    Persist(String),
}

pub struct ModelAliasStore {
    canonical_models: BTreeSet<String>,
    static_aliases: BTreeMap<String, String>,
    managed: RwLock<BTreeMap<String, StoredAlias>>,
    path: Option<PathBuf>,
    persist: parking_lot::Mutex<()>,
}

impl ModelAliasStore {
    /// Unpersisted store for tests and deployments without `RJ_API_STATE_DIR`.
    #[must_use]
    pub fn in_memory(
        canonical_models: impl IntoIterator<Item = String>,
        static_aliases: BTreeMap<String, String>,
    ) -> Self {
        Self {
            canonical_models: canonical_models.into_iter().collect(),
            static_aliases,
            managed: RwLock::new(BTreeMap::new()),
            path: None,
            persist: parking_lot::Mutex::new(()),
        }
    }

    /// Loads managed aliases from `state_dir/model-aliases.json`.
    ///
    /// A missing file starts empty; a corrupt file or unsupported schema
    /// version fails startup closed. Persisted aliases whose target is no
    /// longer in `canonical_models` (for example after a topology change) are
    /// logged and skipped rather than blocking startup.
    ///
    /// # Errors
    ///
    /// Returns an error if reading or parsing an existing state file fails.
    pub fn load(
        state_dir: &Path,
        canonical_models: impl IntoIterator<Item = String>,
        static_aliases: BTreeMap<String, String>,
    ) -> anyhow::Result<Self> {
        let canonical: BTreeSet<String> = canonical_models.into_iter().collect();
        let path = state_dir.join(STATE_FILE);
        let mut managed = BTreeMap::new();
        match fs::read(&path) {
            Ok(bytes) => {
                let parsed: PersistedAliases = serde_json::from_slice(&bytes)
                    .with_context(|| format!("parse {}", path.display()))?;
                if parsed.version != STATE_VERSION {
                    anyhow::bail!(
                        "unsupported {} schema version {}",
                        path.display(),
                        parsed.version
                    );
                }
                for entry in parsed.aliases {
                    if managed.len() >= MAX_MANAGED_ALIASES {
                        tracing::warn!(
                            alias = %entry.alias,
                            "skipping persisted model alias beyond limit"
                        );
                        continue;
                    }
                    if static_aliases.contains_key(&entry.alias) {
                        tracing::warn!(
                            alias = %entry.alias,
                            "skipping persisted model alias shadowed by RJ_MODEL_ALIASES"
                        );
                        continue;
                    }
                    if !canonical.contains(&entry.target) || entry.alias == entry.target {
                        tracing::warn!(
                            alias = %entry.alias,
                            target = %entry.target,
                            "skipping persisted model alias targeting unconfigured model"
                        );
                        continue;
                    }
                    if entry.mode == AliasMode::OnOutage && !canonical.contains(&entry.alias) {
                        tracing::warn!(
                            alias = %entry.alias,
                            "skipping persisted on_outage alias for unconfigured model"
                        );
                        continue;
                    }
                    if would_create_cycle(&static_aliases, &managed, &entry.alias, &entry.target) {
                        tracing::warn!(
                            alias = %entry.alias,
                            target = %entry.target,
                            "skipping persisted model alias that would create a cycle"
                        );
                        continue;
                    }
                    managed.insert(entry.alias.clone(), entry);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error).with_context(|| format!("read {}", path.display()));
            }
        }
        Ok(Self {
            canonical_models: canonical,
            static_aliases,
            managed: RwLock::new(managed),
            path: Some(path),
            persist: parking_lot::Mutex::new(()),
        })
    }

    #[must_use]
    pub fn persisted(&self) -> bool {
        self.path.is_some()
    }

    /// Resolves `requested` through static and managed rules given live model
    /// health. Returns `Some(target)` when rewritten, or `None` when the
    /// requested model should be routed as-is.
    #[must_use]
    pub fn resolve_model<F>(&self, requested: &str, is_model_healthy: F) -> Option<String>
    where
        F: Fn(&str) -> bool,
    {
        let managed = self.managed.read();
        resolve_in_maps(requested, &self.static_aliases, &managed, &is_model_healthy)
    }

    /// Returns the active redirect for a canonical served model, if any.
    #[must_use]
    pub fn active_redirect_for<F>(
        &self,
        model: &str,
        is_model_healthy: F,
    ) -> Option<(String, AliasMode)>
    where
        F: Fn(&str) -> bool,
    {
        let managed = self.managed.read();
        let entry = managed.get(model)?;
        let active = match entry.mode {
            AliasMode::Always => true,
            AliasMode::OnOutage => !is_model_healthy(model),
        };
        if !active {
            return None;
        }
        let effective = resolve_in_maps(model, &self.static_aliases, &managed, &is_model_healthy)
            .unwrap_or_else(|| entry.target.clone());
        Some((effective, entry.mode))
    }

    /// Computes effective aliases for `/v1/models` discovery given the set of
    /// canonical models that responded to upstream discovery.
    #[must_use]
    pub fn effective_aliases_for_discovery(
        &self,
        discovered_models: &BTreeSet<String>,
    ) -> BTreeMap<String, String> {
        let managed = self.managed.read();
        let is_healthy = |model: &str| discovered_models.contains(model);
        let mut effective = BTreeMap::new();
        for alias in self.static_aliases.keys().chain(managed.keys()) {
            if let Some(target) =
                resolve_in_maps(alias, &self.static_aliases, &managed, &is_healthy)
                && discovered_models.contains(&target)
            {
                effective.insert(alias.clone(), target);
            }
        }
        effective
    }

    /// Lists all static and managed aliases with live active/effective state.
    #[must_use]
    pub fn list<F>(&self, is_model_healthy: F) -> Vec<AliasView>
    where
        F: Fn(&str) -> bool,
    {
        let managed = self.managed.read();
        let mut views = Vec::with_capacity(self.static_aliases.len() + managed.len());
        for (alias, target) in &self.static_aliases {
            let effective_target =
                resolve_in_maps(alias, &self.static_aliases, &managed, &is_model_healthy)
                    .unwrap_or_else(|| target.clone());
            views.push(AliasView {
                alias: alias.clone(),
                target: target.clone(),
                effective_target,
                mode: AliasMode::Always,
                source: AliasSource::Static,
                description: String::new(),
                active: true,
                overrides_model: self.canonical_models.contains(alias),
                created_at_ms: None,
                updated_at_ms: None,
            });
        }
        for entry in managed.values() {
            views.push(self.build_managed_view(entry, &managed, &is_model_healthy));
        }
        views.sort_by(|left, right| left.alias.cmp(&right.alias));
        views
    }

    /// Creates a new managed alias or outage fallback.
    ///
    /// # Errors
    ///
    /// Returns [`AliasError`] on validation, conflict, cycle, limit, or disk failure.
    pub fn create<F>(
        &self,
        input: &NewAlias,
        now_ms: u64,
        is_model_healthy: F,
    ) -> Result<AliasView, AliasError>
    where
        F: Fn(&str) -> bool,
    {
        if self.canonical_models.is_empty() {
            return Err(AliasError::Invalid(
                "model aliases require multi-model routing (RJ_UPSTREAM_MODELS)".to_owned(),
            ));
        }
        let alias = validate_model_id(&input.alias, "alias")?;
        let target = validate_model_id(&input.target, "target")?;
        let description = validate_description(&input.description)?;
        if !self.canonical_models.contains(&target) {
            return Err(AliasError::Invalid(format!(
                "target model '{target}' is not a configured served model"
            )));
        }
        if alias == target {
            return Err(AliasError::Invalid(
                "alias and target model must be different".to_owned(),
            ));
        }
        if input.mode == AliasMode::OnOutage && !self.canonical_models.contains(&alias) {
            return Err(AliasError::Invalid(format!(
                "on_outage fallback requires '{alias}' to be a configured served model; use always for legacy aliases"
            )));
        }
        if self.static_aliases.contains_key(&alias) {
            return Err(AliasError::Conflict(format!(
                "'{alias}' is statically configured via RJ_MODEL_ALIASES"
            )));
        }

        let _persist = self.persist.lock();
        let (stored, next) = {
            let managed = self.managed.read();
            if managed.contains_key(&alias) {
                return Err(AliasError::Conflict(format!(
                    "alias '{alias}' already exists"
                )));
            }
            if managed.len() >= MAX_MANAGED_ALIASES {
                return Err(AliasError::Full);
            }
            if would_create_cycle(&self.static_aliases, &managed, &alias, &target) {
                return Err(AliasError::Invalid(format!(
                    "routing '{alias}' to '{target}' would create a cycle"
                )));
            }
            let stored = StoredAlias {
                alias: alias.clone(),
                target,
                mode: input.mode,
                description,
                created_at_ms: now_ms,
                updated_at_ms: now_ms,
            };
            let mut next = managed.clone();
            next.insert(alias, stored.clone());
            (stored, next)
        };
        self.write_snapshot(&next)?;
        let mut managed = self.managed.write();
        *managed = next;
        Ok(self.build_managed_view(&stored, &managed, &is_model_healthy))
    }

    /// Updates an existing managed alias or outage fallback.
    ///
    /// # Errors
    ///
    /// Returns [`AliasError`] if not found, static, invalid, cyclic, or disk write fails.
    pub fn update<F>(
        &self,
        alias: &str,
        patch: AliasPatch,
        now_ms: u64,
        is_model_healthy: F,
    ) -> Result<AliasView, AliasError>
    where
        F: Fn(&str) -> bool,
    {
        if self.static_aliases.contains_key(alias) {
            return Err(AliasError::Conflict(format!(
                "'{alias}' is statically configured via RJ_MODEL_ALIASES and cannot be edited"
            )));
        }
        let _persist = self.persist.lock();
        let (updated, next) = {
            let managed = self.managed.read();
            let existing = managed.get(alias).ok_or(AliasError::NotFound)?.clone();
            let target = match patch.target {
                Some(target) => validate_model_id(&target, "target")?,
                None => existing.target.clone(),
            };
            let mode = patch.mode.unwrap_or(existing.mode);
            let description = match patch.description {
                Some(description) => validate_description(&description)?,
                None => existing.description.clone(),
            };
            if !self.canonical_models.contains(&target) {
                return Err(AliasError::Invalid(format!(
                    "target model '{target}' is not a configured served model"
                )));
            }
            if alias == target {
                return Err(AliasError::Invalid(
                    "alias and target model must be different".to_owned(),
                ));
            }
            if mode == AliasMode::OnOutage && !self.canonical_models.contains(alias) {
                return Err(AliasError::Invalid(format!(
                    "on_outage fallback requires '{alias}' to be a configured served model; use always for legacy aliases"
                )));
            }
            if would_create_cycle(&self.static_aliases, &managed, alias, &target) {
                return Err(AliasError::Invalid(format!(
                    "routing '{alias}' to '{target}' would create a cycle"
                )));
            }
            let updated = StoredAlias {
                alias: existing.alias,
                target,
                mode,
                description,
                created_at_ms: existing.created_at_ms,
                updated_at_ms: now_ms,
            };
            let mut next = managed.clone();
            next.insert(alias.to_owned(), updated.clone());
            (updated, next)
        };
        self.write_snapshot(&next)?;
        let mut managed = self.managed.write();
        *managed = next;
        Ok(self.build_managed_view(&updated, &managed, &is_model_healthy))
    }

    /// Deletes a managed alias or outage fallback.
    ///
    /// # Errors
    ///
    /// Returns [`AliasError`] if not found, static, or disk write fails.
    pub fn delete(&self, alias: &str) -> Result<(), AliasError> {
        if self.static_aliases.contains_key(alias) {
            return Err(AliasError::Conflict(format!(
                "'{alias}' is statically configured via RJ_MODEL_ALIASES and cannot be deleted"
            )));
        }
        let _persist = self.persist.lock();
        let next = {
            let managed = self.managed.read();
            if !managed.contains_key(alias) {
                return Err(AliasError::NotFound);
            }
            let mut next = managed.clone();
            next.remove(alias);
            next
        };
        self.write_snapshot(&next)?;
        *self.managed.write() = next;
        Ok(())
    }

    fn build_managed_view<F>(
        &self,
        entry: &StoredAlias,
        managed: &BTreeMap<String, StoredAlias>,
        is_model_healthy: &F,
    ) -> AliasView
    where
        F: Fn(&str) -> bool,
    {
        let active = match entry.mode {
            AliasMode::Always => true,
            AliasMode::OnOutage => !is_model_healthy(&entry.alias),
        };
        let effective_target = if active {
            resolve_in_maps(
                &entry.alias,
                &self.static_aliases,
                managed,
                is_model_healthy,
            )
            .unwrap_or_else(|| entry.target.clone())
        } else {
            entry.target.clone()
        };
        AliasView {
            alias: entry.alias.clone(),
            target: entry.target.clone(),
            effective_target,
            mode: entry.mode,
            source: AliasSource::Managed,
            description: entry.description.clone(),
            active,
            overrides_model: self.canonical_models.contains(&entry.alias),
            created_at_ms: Some(entry.created_at_ms),
            updated_at_ms: Some(entry.updated_at_ms),
        }
    }

    fn write_snapshot(&self, managed: &BTreeMap<String, StoredAlias>) -> Result<(), AliasError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let payload = PersistedAliases {
            version: STATE_VERSION,
            aliases: managed.values().cloned().collect(),
        };
        let bytes = serde_json::to_vec_pretty(&payload)
            .map_err(|error| AliasError::Persist(error.to_string()))?;
        write_private_atomic(path, &bytes).map_err(|error| AliasError::Persist(error.to_string()))
    }
}

fn resolve_in_maps<F>(
    requested: &str,
    static_aliases: &BTreeMap<String, String>,
    managed: &BTreeMap<String, StoredAlias>,
    is_model_healthy: &F,
) -> Option<String>
where
    F: Fn(&str) -> bool,
{
    let mut current = requested;
    let mut rewrote = false;
    for _ in 0..MAX_RESOLUTION_HOPS {
        if let Some(entry) = managed.get(current) {
            let active = match entry.mode {
                AliasMode::Always => true,
                AliasMode::OnOutage => !is_model_healthy(current),
            };
            if active {
                current = entry.target.as_str();
                rewrote = true;
                continue;
            }
            break;
        }
        if let Some(target) = static_aliases.get(current) {
            current = target.as_str();
            rewrote = true;
            continue;
        }
        break;
    }
    rewrote.then(|| current.to_owned())
}

fn would_create_cycle(
    static_aliases: &BTreeMap<String, String>,
    managed: &BTreeMap<String, StoredAlias>,
    alias: &str,
    target: &str,
) -> bool {
    let mut cursor = target;
    let mut seen = BTreeSet::new();
    seen.insert(alias);
    for _ in 0..=MAX_MANAGED_ALIASES + 64 {
        if !seen.insert(cursor) {
            return true;
        }
        if let Some(entry) = managed.get(cursor) {
            cursor = entry.target.as_str();
        } else if let Some(next) = static_aliases.get(cursor) {
            cursor = next.as_str();
        } else {
            return false;
        }
    }
    true
}

fn validate_model_id(raw: &str, field: &str) -> Result<String, AliasError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_ALIAS_BYTES {
        return Err(AliasError::Invalid(format!(
            "{field} must be 1-{MAX_ALIAS_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(AliasError::Invalid(format!(
            "{field} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_description(raw: &str) -> Result<String, AliasError> {
    let trimmed = raw.trim();
    if trimmed.chars().count() > MAX_DESCRIPTION_CHARS {
        return Err(AliasError::Invalid(format!(
            "description must be at most {MAX_DESCRIPTION_CHARS} characters"
        )));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() && character != '\n')
    {
        return Err(AliasError::Invalid(
            "description must not contain control characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

// ---------------------------------------------------------------------------
// HTTP API for /api/models and /api/models/aliases
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize)]
pub struct ModelUpstreamView {
    pub index: usize,
    pub endpoint: String,
    pub healthy: bool,
    pub drained: bool,
    pub inflight: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ActiveRedirectView {
    pub target: String,
    pub mode: AliasMode,
}

#[derive(Clone, Debug, Serialize)]
pub struct ServedModelView {
    pub id: String,
    pub replicas: usize,
    pub healthy_replicas: usize,
    pub drained_replicas: usize,
    pub inflight: usize,
    pub status: &'static str,
    pub upstreams: Vec<ModelUpstreamView>,
    pub active_redirect: Option<ActiveRedirectView>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelsOverviewResponse {
    pub multi_model: bool,
    pub persisted: bool,
    pub can_manage: bool,
    pub models: Vec<ServedModelView>,
    pub aliases: Vec<AliasView>,
}

/// Callback interface implemented by `Proxy` so HTTP handlers stay decoupled
/// from proxy internals and easy to test.
pub trait ModelsBackend: Send + Sync + 'static {
    fn store(&self) -> &Arc<ModelAliasStore>;
    fn overview(&self, can_manage: bool) -> ModelsOverviewResponse;
    fn is_model_healthy(&self, model: &str) -> bool;
}

#[derive(Clone)]
struct ReadState {
    backend: Arc<dyn ModelsBackend>,
    can_manage: bool,
}

#[derive(Clone)]
struct ManageState {
    backend: Arc<dyn ModelsBackend>,
}

#[derive(Deserialize)]
struct CreateAliasBody {
    alias: String,
    target: String,
    #[serde(default)]
    mode: AliasMode,
    #[serde(default)]
    description: String,
}

#[derive(Deserialize)]
struct PatchAliasBody {
    target: Option<String>,
    mode: Option<AliasMode>,
    description: Option<String>,
}

/// Read-only route: `GET /api/models`.
pub fn read_router(backend: Arc<dyn ModelsBackend>, can_manage: bool) -> Router {
    Router::new()
        .route("/api/models", get(get_models_overview))
        .with_state(ReadState {
            backend,
            can_manage,
        })
}

/// Mutating routes: `POST /api/models/aliases`,
/// `PATCH/DELETE /api/models/aliases/{*alias}`.
/// Mount behind the dashboard session gate.
pub fn manage_router(backend: Arc<dyn ModelsBackend>) -> Router {
    Router::new()
        .route("/api/models/aliases", post(create_alias))
        .route(
            "/api/models/aliases/{*alias}",
            patch(update_alias).delete(delete_alias),
        )
        .with_state(ManageState { backend })
}

async fn get_models_overview(State(state): State<ReadState>) -> Response {
    json_no_store(StatusCode::OK, &state.backend.overview(state.can_manage))
}

async fn create_alias(
    State(state): State<ManageState>,
    Json(body): Json<CreateAliasBody>,
) -> Response {
    let input = NewAlias {
        alias: body.alias,
        target: body.target,
        mode: body.mode,
        description: body.description,
    };
    match state
        .backend
        .store()
        .create(&input, now_ms(), |m| state.backend.is_model_healthy(m))
    {
        Ok(alias) => json_no_store(StatusCode::CREATED, &serde_json::json!({ "alias": alias })),
        Err(error) => alias_error_response(&error),
    }
}

async fn update_alias(
    State(state): State<ManageState>,
    AxumPath(alias): AxumPath<String>,
    Json(body): Json<PatchAliasBody>,
) -> Response {
    let patch = AliasPatch {
        target: body.target,
        mode: body.mode,
        description: body.description,
    };
    match state.backend.store().update(&alias, patch, now_ms(), |m| {
        state.backend.is_model_healthy(m)
    }) {
        Ok(alias) => json_no_store(StatusCode::OK, &serde_json::json!({ "alias": alias })),
        Err(error) => alias_error_response(&error),
    }
}

async fn delete_alias(
    State(state): State<ManageState>,
    AxumPath(alias): AxumPath<String>,
) -> Response {
    match state.backend.store().delete(&alias) {
        Ok(()) => {
            let mut response = StatusCode::NO_CONTENT.into_response();
            response
                .headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            response
        }
        Err(error) => alias_error_response(&error),
    }
}

fn alias_error_response(error: &AliasError) -> Response {
    let status = match error {
        AliasError::Invalid(_) | AliasError::Full => StatusCode::BAD_REQUEST,
        AliasError::Conflict(_) => StatusCode::CONFLICT,
        AliasError::NotFound => StatusCode::NOT_FOUND,
        AliasError::Persist(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    json_no_store(status, &serde_json::json!({ "error": error.to_string() }))
}

fn json_no_store<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let mut response = (status, Json(value)).into_response();
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_760_000_000_000;

    fn sample_store() -> ModelAliasStore {
        ModelAliasStore::in_memory(
            [
                "glm-5.3-flash".to_owned(),
                "qwen4-35b-a3b".to_owned(),
                "cyber-frost-35b".to_owned(),
            ],
            BTreeMap::from([(
                "glm-5.3-flash-uncensored".to_owned(),
                "glm-5.3-flash".to_owned(),
            )]),
        )
    }

    #[test]
    fn legacy_alias_and_outage_fallback_resolve_cleanly() {
        let store = sample_store();
        let all_healthy = |_: &str| true;
        let cyber_down = |model: &str| model != "cyber-frost-35b";
        let glm_down = |model: &str| model != "glm-5.3-flash";

        // Legacy alias always resolves.
        let legacy = store
            .create(
                &NewAlias {
                    alias: "gpt-4o".to_owned(),
                    target: "qwen4-35b-a3b".to_owned(),
                    mode: AliasMode::Always,
                    description: "legacy client compat".to_owned(),
                },
                NOW,
                all_healthy,
            )
            .unwrap();
        assert!(legacy.active);
        assert!(!legacy.overrides_model);
        assert_eq!(
            store.resolve_model("gpt-4o", all_healthy).as_deref(),
            Some("qwen4-35b-a3b")
        );

        // Outage fallback is standby while model is healthy, active when down.
        let fallback = store
            .create(
                &NewAlias {
                    alias: "cyber-frost-35b".to_owned(),
                    target: "glm-5.3-flash".to_owned(),
                    mode: AliasMode::OnOutage,
                    description: "cover GPU 2-3 maintenance".to_owned(),
                },
                NOW,
                all_healthy,
            )
            .unwrap();
        assert!(!fallback.active);
        assert!(fallback.overrides_model);
        assert_eq!(store.resolve_model("cyber-frost-35b", all_healthy), None);
        assert_eq!(
            store
                .resolve_model("cyber-frost-35b", cyber_down)
                .as_deref(),
            Some("glm-5.3-flash")
        );

        // Static alias chains through an active outage fallback on its target.
        store
            .create(
                &NewAlias {
                    alias: "glm-5.3-flash".to_owned(),
                    target: "qwen4-35b-a3b".to_owned(),
                    mode: AliasMode::OnOutage,
                    description: String::new(),
                },
                NOW,
                all_healthy,
            )
            .unwrap();
        assert_eq!(
            store
                .resolve_model("glm-5.3-flash-uncensored", all_healthy)
                .as_deref(),
            Some("glm-5.3-flash")
        );
        assert_eq!(
            store
                .resolve_model("glm-5.3-flash-uncensored", glm_down)
                .as_deref(),
            Some("qwen4-35b-a3b")
        );
    }

    #[test]
    fn validation_forbids_cycles_invalid_targets_and_static_collisions() {
        let store = sample_store();
        let healthy = |_: &str| true;

        // Unknown target.
        assert!(matches!(
            store.create(
                &NewAlias {
                    alias: "legacy".to_owned(),
                    target: "missing".to_owned(),
                    mode: AliasMode::Always,
                    description: String::new(),
                },
                NOW,
                healthy,
            ),
            Err(AliasError::Invalid(_))
        ));

        // Self-target.
        assert!(matches!(
            store.create(
                &NewAlias {
                    alias: "glm-5.3-flash".to_owned(),
                    target: "glm-5.3-flash".to_owned(),
                    mode: AliasMode::Always,
                    description: String::new(),
                },
                NOW,
                healthy,
            ),
            Err(AliasError::Invalid(_))
        ));

        // OnOutage on unserved model.
        assert!(matches!(
            store.create(
                &NewAlias {
                    alias: "gpt-4o".to_owned(),
                    target: "glm-5.3-flash".to_owned(),
                    mode: AliasMode::OnOutage,
                    description: String::new(),
                },
                NOW,
                healthy,
            ),
            Err(AliasError::Invalid(_))
        ));

        // Static collision.
        assert!(matches!(
            store.create(
                &NewAlias {
                    alias: "glm-5.3-flash-uncensored".to_owned(),
                    target: "qwen4-35b-a3b".to_owned(),
                    mode: AliasMode::Always,
                    description: String::new(),
                },
                NOW,
                healthy,
            ),
            Err(AliasError::Conflict(_))
        ));

        // 2-cycle rejected.
        store
            .create(
                &NewAlias {
                    alias: "cyber-frost-35b".to_owned(),
                    target: "glm-5.3-flash".to_owned(),
                    mode: AliasMode::OnOutage,
                    description: String::new(),
                },
                NOW,
                healthy,
            )
            .unwrap();
        assert!(matches!(
            store.create(
                &NewAlias {
                    alias: "glm-5.3-flash".to_owned(),
                    target: "cyber-frost-35b".to_owned(),
                    mode: AliasMode::OnOutage,
                    description: String::new(),
                },
                NOW,
                healthy,
            ),
            Err(AliasError::Invalid(_))
        ));
    }

    #[test]
    fn persists_atomically_and_reloads_safely() {
        let dir = std::env::temp_dir().join(format!(
            "ramjet-model-aliases-test-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        let models = ["glm-5.3-flash".to_owned(), "qwen4-35b-a3b".to_owned()];
        let store = ModelAliasStore::load(&dir, models.clone(), BTreeMap::new()).unwrap();
        assert!(store.persisted());
        store
            .create(
                &NewAlias {
                    alias: "openai/gpt-4o".to_owned(),
                    target: "qwen4-35b-a3b".to_owned(),
                    mode: AliasMode::Always,
                    description: "slash test".to_owned(),
                },
                NOW,
                |_| true,
            )
            .unwrap();

        let reloaded = ModelAliasStore::load(&dir, models, BTreeMap::new()).unwrap();
        assert_eq!(
            reloaded.resolve_model("openai/gpt-4o", |_| true).as_deref(),
            Some("qwen4-35b-a3b")
        );

        // Reloading after a topology change that removed qwen4-35b-a3b skips
        // the stale alias instead of failing startup.
        let narrowed =
            ModelAliasStore::load(&dir, ["glm-5.3-flash".to_owned()], BTreeMap::new()).unwrap();
        assert!(narrowed.list(|_| true).is_empty());

        // Corrupt JSON fails closed.
        fs::write(dir.join(STATE_FILE), b"{not valid json").unwrap();
        assert!(
            ModelAliasStore::load(&dir, ["glm-5.3-flash".to_owned()], BTreeMap::new()).is_err()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    struct StubBackend {
        store: Arc<ModelAliasStore>,
    }

    impl ModelsBackend for StubBackend {
        fn store(&self) -> &Arc<ModelAliasStore> {
            &self.store
        }

        fn overview(&self, can_manage: bool) -> ModelsOverviewResponse {
            ModelsOverviewResponse {
                multi_model: true,
                persisted: self.store.persisted(),
                can_manage,
                models: vec![],
                aliases: self.store.list(|_| true),
            }
        }

        fn is_model_healthy(&self, _model: &str) -> bool {
            true
        }
    }

    async fn serve(router: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        format!("http://{address}")
    }

    async fn call(base: &str, method: &str, path: &str, body: &str) -> (StatusCode, String) {
        let response = reqwest::Client::new()
            .request(method.parse().unwrap(), format!("{base}{path}"))
            .header("content-type", "application/json")
            .body(body.to_owned())
            .send()
            .await
            .unwrap();
        let status = StatusCode::from_u16(response.status().as_u16()).unwrap();
        (status, response.text().await.unwrap())
    }

    #[tokio::test]
    async fn http_crud_supports_slashed_aliases() {
        let backend = Arc::new(StubBackend {
            store: Arc::new(sample_store()),
        });
        let base = serve(read_router(backend.clone(), true).merge(manage_router(backend))).await;

        let (status, body) = call(
            &base,
            "POST",
            "/api/models/aliases",
            r#"{"alias":"openai/gpt-4o","target":"qwen4-35b-a3b","mode":"always","description":"legacy"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");

        let (status, body) = call(
            &base,
            "PATCH",
            "/api/models/aliases/openai/gpt-4o",
            r#"{"target":"glm-5.3-flash","description":"updated"}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains("glm-5.3-flash"), "{body}");

        let (status, body) = call(&base, "GET", "/api/models", "").await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.contains("openai/gpt-4o"), "{body}");

        let (status, _) = call(&base, "DELETE", "/api/models/aliases/openai/gpt-4o", "").await;
        assert_eq!(status, StatusCode::NO_CONTENT);
    }
}
