use std::collections::BTreeMap;

use bytes::Bytes;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::{
    affinity_horizon::AffinityHorizonObservation,
    latency_model::AdaptivePenalties,
    router::{Decision, RouteExtras, Router, SpeculationPreference, SpeculationRouteObservation},
    shims::{Endpoint, sanitize_object},
};

/// The immutable result of the request preparation boundary.
///
/// JSON is parsed at most once. The same post-shim object produces both the
/// upstream wire body and the approximate route fingerprints.
#[derive(Debug)]
pub struct PreparedRequest {
    pub body: Bytes,
    pub fingerprints: Vec<u64>,
    pub tokenizer_body: Option<Bytes>,
    pub output_limit: OutputLimitObservation,
    pub(crate) requested_model: RequestedModel,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum RequestedModel {
    Missing,
    Invalid,
    Named(String),
}

const OUTPUT_LIMIT_POLICY_VERSION: u8 = 1;
const MAX_REQUESTED_MODEL_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum OutputLimitBucket {
    #[serde(rename = "unset")]
    Unset,
    #[serde(rename = "invalid")]
    Invalid,
    #[serde(rename = "1_64")]
    OneTo64,
    #[serde(rename = "65_256")]
    SixtyFiveTo256,
    #[serde(rename = "257_1024")]
    TwoFiftySevenTo1024,
    #[serde(rename = "1025_4096")]
    OneThousandTwentyFiveTo4096,
    #[serde(rename = "4097_plus")]
    FourThousandNinetySevenPlus,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputLimitSource {
    None,
    MaxTokens,
    MaxCompletionTokens,
    MaxOutputTokens,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputLimitMutation {
    Unchanged,
    MaxTokensStripped,
    MaxCompletionTokensStripped,
    BothStripped,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamMode {
    Unset,
    NonStreaming,
    Streaming,
    Invalid,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct OutputLimitObservation {
    policy_version: u8,
    requested_bucket: OutputLimitBucket,
    requested_source: OutputLimitSource,
    effective_bucket: OutputLimitBucket,
    effective_source: OutputLimitSource,
    mutation: OutputLimitMutation,
    stream_mode: StreamMode,
}

impl OutputLimitObservation {
    pub(crate) fn unparseable() -> Self {
        Self {
            policy_version: OUTPUT_LIMIT_POLICY_VERSION,
            requested_bucket: OutputLimitBucket::Invalid,
            requested_source: OutputLimitSource::None,
            effective_bucket: OutputLimitBucket::Invalid,
            effective_source: OutputLimitSource::None,
            mutation: OutputLimitMutation::Unchanged,
            stream_mode: StreamMode::Invalid,
        }
    }

    fn from_object(
        endpoint: Endpoint,
        requested: (OutputLimitSource, OutputLimitBucket),
        object: &Map<String, Value>,
        had_max_tokens: bool,
        had_max_completion_tokens: bool,
        stream_mode: StreamMode,
    ) -> Self {
        let effective = output_limit(endpoint, object);
        let stripped_max_tokens = had_max_tokens && !object.contains_key("max_tokens");
        let stripped_max_completion_tokens =
            had_max_completion_tokens && !object.contains_key("max_completion_tokens");
        let mutation = match (stripped_max_tokens, stripped_max_completion_tokens) {
            (false, false) => OutputLimitMutation::Unchanged,
            (true, false) => OutputLimitMutation::MaxTokensStripped,
            (false, true) => OutputLimitMutation::MaxCompletionTokensStripped,
            (true, true) => OutputLimitMutation::BothStripped,
        };
        Self {
            policy_version: OUTPUT_LIMIT_POLICY_VERSION,
            requested_source: requested.0,
            requested_bucket: requested.1,
            effective_source: effective.0,
            effective_bucket: effective.1,
            mutation,
            stream_mode,
        }
    }

    /// Convert the privacy-bounded effective output bucket into a bounded
    /// decode reservation. Zero token quantum is the instant off switch and
    /// preserves the established single-unit decode accounting.
    #[must_use]
    pub(crate) fn decode_load_units(
        self,
        endpoint: Endpoint,
        unit_tokens: usize,
        max_units: usize,
    ) -> usize {
        if unit_tokens == 0
            || matches!(
                endpoint,
                Endpoint::Other | Endpoint::States | Endpoint::Decisions
            )
        {
            return 1;
        }
        assert!(max_units > 0, "decode load cap must be positive");
        let upper_bound: usize = match self.effective_bucket {
            OutputLimitBucket::OneTo64 => 64,
            OutputLimitBucket::SixtyFiveTo256 => 256,
            OutputLimitBucket::TwoFiftySevenTo1024 => 1_024,
            OutputLimitBucket::OneThousandTwentyFiveTo4096 => 4_096,
            OutputLimitBucket::FourThousandNinetySevenPlus
            | OutputLimitBucket::Unset
            | OutputLimitBucket::Invalid => return max_units,
        };
        upper_bound.div_ceil(unit_tokens).clamp(1, max_units)
    }

    /// Classify only the effective, privacy-bounded output bucket. The
    /// measured Qwen crossover favors MTP through 256 requested tokens and
    /// the standard profile above that boundary. Missing or malformed limits
    /// conservatively prefer the standard profile.
    pub(crate) fn speculation_preference(self, endpoint: Endpoint) -> SpeculationPreference {
        if matches!(
            endpoint,
            Endpoint::Other | Endpoint::States | Endpoint::Decisions
        ) {
            return SpeculationPreference::Neutral;
        }
        match self.effective_bucket {
            OutputLimitBucket::OneTo64 | OutputLimitBucket::SixtyFiveTo256 => {
                SpeculationPreference::Mtp
            }
            OutputLimitBucket::Unset
            | OutputLimitBucket::Invalid
            | OutputLimitBucket::TwoFiftySevenTo1024
            | OutputLimitBucket::OneThousandTwentyFiveTo4096
            | OutputLimitBucket::FourThousandNinetySevenPlus => SpeculationPreference::Standard,
        }
    }
}

fn output_limit(
    endpoint: Endpoint,
    object: &Map<String, Value>,
) -> (OutputLimitSource, OutputLimitBucket) {
    let present = |field: &str| object.get(field).is_some_and(|value| !value.is_null());
    let (source, field) = match endpoint {
        Endpoint::Chat if present("max_completion_tokens") => (
            OutputLimitSource::MaxCompletionTokens,
            "max_completion_tokens",
        ),
        Endpoint::Chat | Endpoint::Completions if present("max_tokens") => {
            (OutputLimitSource::MaxTokens, "max_tokens")
        }
        Endpoint::Messages if object.contains_key("max_tokens") => {
            (OutputLimitSource::MaxTokens, "max_tokens")
        }
        Endpoint::Responses if present("max_output_tokens") => {
            (OutputLimitSource::MaxOutputTokens, "max_output_tokens")
        }
        _ => return (OutputLimitSource::None, OutputLimitBucket::Unset),
    };
    let bucket = object
        .get(field)
        .and_then(Value::as_u64)
        .map_or(OutputLimitBucket::Invalid, output_limit_bucket);
    (source, bucket)
}

fn output_limit_bucket(value: u64) -> OutputLimitBucket {
    match value {
        1..=64 => OutputLimitBucket::OneTo64,
        65..=256 => OutputLimitBucket::SixtyFiveTo256,
        257..=1024 => OutputLimitBucket::TwoFiftySevenTo1024,
        1025..=4096 => OutputLimitBucket::OneThousandTwentyFiveTo4096,
        4097.. => OutputLimitBucket::FourThousandNinetySevenPlus,
        0 => OutputLimitBucket::Invalid,
    }
}

fn stream_mode(object: &Map<String, Value>) -> StreamMode {
    match object.get("stream") {
        None => StreamMode::Unset,
        Some(Value::Bool(false) | Value::Null) => StreamMode::NonStreaming,
        Some(Value::Bool(true)) => StreamMode::Streaming,
        Some(_) => StreamMode::Invalid,
    }
}

impl PreparedRequest {
    #[must_use]
    pub fn new(endpoint: Endpoint, raw: &[u8], threshold: i64, router: &Router) -> Self {
        Self::with_tokenizer(endpoint, raw, threshold, router, false)
    }

    #[must_use]
    pub fn with_tokenizer(
        endpoint: Endpoint,
        raw: &[u8],
        threshold: i64,
        router: &Router,
        prepare_tokenizer_body: bool,
    ) -> Self {
        Self::with_model_aliases(
            endpoint,
            Bytes::copy_from_slice(raw),
            threshold,
            router,
            prepare_tokenizer_body,
            &BTreeMap::new(),
        )
    }

    pub(crate) fn with_model_aliases(
        endpoint: Endpoint,
        raw: Bytes,
        threshold: i64,
        router: &Router,
        prepare_tokenizer_body: bool,
        aliases: &BTreeMap<String, String>,
    ) -> Self {
        Self::with_options(
            endpoint,
            raw,
            threshold,
            router,
            prepare_tokenizer_body,
            |model| aliases.get(model).cloned(),
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_options<F>(
        endpoint: Endpoint,
        raw: Bytes,
        threshold: i64,
        router: &Router,
        prepare_tokenizer_body: bool,
        resolve_model: F,
        cache_salt: Option<&str>,
        inject_cache_salt: bool,
    ) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let parsed = serde_json::from_slice::<Value>(&raw).ok();
        let (body, object, output_limit, requested_model) = match parsed {
            Some(Value::Object(mut object)) => {
                let alias_target = object
                    .get("model")
                    .and_then(Value::as_str)
                    .and_then(&resolve_model);
                let alias_changed = alias_target.is_some();
                if let Some(target) = alias_target {
                    object.insert("model".to_owned(), Value::String(target));
                }
                let mut salt_changed = false;
                if inject_cache_salt
                    && matches!(
                        endpoint,
                        Endpoint::Chat | Endpoint::Completions | Endpoint::Responses
                    )
                    && let Some(salt) = cache_salt
                {
                    object.insert("cache_salt".to_owned(), Value::String(salt.to_owned()));
                    salt_changed = true;
                }
                let requested_model = match object.get("model") {
                    None | Some(Value::Null) => RequestedModel::Missing,
                    Some(Value::String(model))
                        if !model.is_empty()
                            && model.len() <= MAX_REQUESTED_MODEL_BYTES
                            && !model.chars().any(char::is_control) =>
                    {
                        RequestedModel::Named(model.clone())
                    }
                    Some(_) => RequestedModel::Invalid,
                };
                let requested = output_limit(endpoint, &object);
                let had_max_tokens = object.contains_key("max_tokens");
                let had_max_completion_tokens = object.contains_key("max_completion_tokens");
                let stream_mode = stream_mode(&object);
                let changed = sanitize_object(endpoint, &mut object, threshold);
                let output_limit = OutputLimitObservation::from_object(
                    endpoint,
                    requested,
                    &object,
                    had_max_tokens,
                    had_max_completion_tokens,
                    stream_mode,
                );
                let body = if changed || alias_changed || salt_changed {
                    serde_json::to_vec(&object).map(Bytes::from).unwrap_or(raw)
                } else {
                    raw
                };
                (body, Some(object), output_limit, requested_model)
            }
            _ => (
                raw,
                None,
                OutputLimitObservation::unparseable(),
                RequestedModel::Invalid,
            ),
        };
        let fingerprints = router.fingerprints_preparsed_with_salt(
            &body,
            object.as_ref(),
            cache_salt.map(str::as_bytes),
        );
        let tokenizer_body = prepare_tokenizer_body
            .then(|| object.and_then(|object| tokenization_body(endpoint, object)))
            .flatten()
            .map(Bytes::from);
        Self {
            body,
            fingerprints,
            tokenizer_body,
            output_limit,
            requested_model,
        }
    }

    #[must_use]
    pub fn route(&self, router: &Router) -> Decision {
        router.route_prepared(self.body.len(), &self.fingerprints)
    }

    #[must_use]
    pub(crate) fn route_profiled_with_runtime(
        &self,
        router: &Router,
        endpoint: Endpoint,
        load_floor: usize,
        eligible: &[bool],
        ramp_fractions: &[f64],
        adaptive: Option<&AdaptivePenalties>,
    ) -> (
        Decision,
        SpeculationRouteObservation,
        AffinityHorizonObservation,
        RouteExtras,
    ) {
        router.route_eligible_with_runtime(
            self.body.len(),
            &self.fingerprints,
            load_floor,
            self.output_limit.speculation_preference(endpoint),
            eligible,
            ramp_fractions,
            adaptive,
            std::time::Instant::now(),
        )
    }
}

/// Rewrites the top-level `"model"` field in a JSON request body (used by
/// compaction-boundary model routing and dark-launch shadow evaluation).
#[must_use]
pub(crate) fn rewrite_model_in_body(raw: &Bytes, target_model: &str) -> Option<Bytes> {
    let Value::Object(mut object) = serde_json::from_slice::<Value>(raw).ok()? else {
        return None;
    };
    object.insert("model".to_owned(), Value::String(target_model.to_owned()));
    serde_json::to_vec(&object).ok().map(Bytes::from)
}

fn tokenization_body(endpoint: Endpoint, object: Map<String, Value>) -> Option<Vec<u8>> {
    match endpoint {
        Endpoint::Chat if object.get("messages").is_some_and(Value::is_array) => {
            let mut request = object;
            let continue_final = request
                .get("continue_final_message")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            request
                .entry("add_generation_prompt")
                .or_insert(Value::Bool(!continue_final));
            request.insert("return_token_strs".to_owned(), Value::Bool(false));
            let mut template_kwargs = request
                .get("chat_template_kwargs")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            // Mirror top-level template inputs into the kwargs only where the
            // caller left them unset. Overwriting would hide a conflicting
            // `chat_template_kwargs` value from the local request classifier,
            // which defers such requests to the engine.
            for key in ["documents", "reasoning_effort"] {
                if let Some(value) = request
                    .get(key)
                    .filter(|value| !value.is_null() && value.as_str() != Some("auto"))
                {
                    template_kwargs
                        .entry(key.to_owned())
                        .or_insert_with(|| value.clone());
                }
            }
            // An explicit effort implies thinking, unless the caller already
            // set either thinking switch (an explicit `thinking: false` must
            // stay off). `none` and `off` are not translated into
            // `enable_thinking: false`: whether a model can disable thinking,
            // and what those levels mean to it, is the model profile's
            // decision, and a synthesized switch would let an unsupported
            // effort pass its validation or contradict `reasoning_effort: off`.
            if let Some(effort) = request.get("reasoning_effort").and_then(Value::as_str)
                && !matches!(effort, "none" | "off")
                && !template_kwargs.contains_key("enable_thinking")
                && !template_kwargs.contains_key("thinking")
            {
                template_kwargs.insert("enable_thinking".to_owned(), Value::Bool(true));
            }
            if !template_kwargs.is_empty() {
                request.insert(
                    "chat_template_kwargs".to_owned(),
                    Value::Object(template_kwargs),
                );
            }
            serde_json::to_vec(&request).ok()
        }
        Endpoint::Completions if object.get("prompt").is_some_and(Value::is_string) => {
            let mut request = object;
            request.insert("return_token_strs".to_owned(), Value::Bool(false));
            serde_json::to_vec(&request).ok()
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use url::Url;

    use super::*;
    use crate::{config::Affinity, router::RouterConfig, shims::sanitize_request};

    fn router() -> Router {
        Router::new(RouterConfig {
            upstreams: vec![Url::parse("http://engine:8000").unwrap()],
            alpha: 4.0,
            chunk_bytes: 64,
            max_prefix_bytes: 2 << 20,
            max_overlap_blocks: 32,
            index_capacity: 100_000,
            load_unit_bytes: 32 << 10,
            max_load_units: 8,
            projected_load: false,
            speculation_mode: crate::config::SpeculationRouteMode::Off,
            speculation_profiles: vec![crate::config::SpeculationProfile::Standard],
            affinity: Affinity::Prefix,
            affinity_horizon: crate::affinity_horizon::AffinityHorizonConfig::off(),
            affinity_basis: crate::config::AffinityBasis::Absolute,
            affinity_groups: Vec::new(),
        })
    }

    #[test]
    fn matches_sequential_sanitize_and_fingerprint_contract() {
        let router = router();
        let cases: &[(Endpoint, &[u8])] = &[
            (
                Endpoint::Chat,
                br#"{"messages":[{"role":"assistant","content":[{"text":"hello"}]}],"max_tokens":100000,"reasoning_effort":"none"}"#,
            ),
            (
                Endpoint::Messages,
                br#"{"system":"system","messages":[{"role":"user","content":"hello"}]}"#,
            ),
            (Endpoint::Chat, br#"{"messages":"malformed"}"#),
            (Endpoint::Other, b"not-json"),
        ];
        for (endpoint, raw) in cases {
            let expected_body = sanitize_request(*endpoint, raw, 100_000);
            let expected_fingerprints = router.fingerprints(&expected_body);
            let prepared = PreparedRequest::new(*endpoint, raw, 100_000, &router);
            assert_eq!(prepared.body, expected_body);
            assert_eq!(prepared.fingerprints, expected_fingerprints);
            assert_eq!(
                prepared.route(&router).total_blocks,
                expected_fingerprints.len()
            );
        }
    }

    #[test]
    fn unchanged_wire_body_is_preserved_byte_for_byte() {
        let router = router();
        let raw = br#"{ "messages": [ { "role": "user", "content": "hello" } ] }"#;
        let body = Bytes::copy_from_slice(raw);
        let prepared = PreparedRequest::with_model_aliases(
            Endpoint::Chat,
            body.clone(),
            100_000,
            &router,
            false,
            &BTreeMap::new(),
        );
        assert_eq!(body.as_ptr(), prepared.body.as_ptr());
        assert_eq!(
            PreparedRequest::new(Endpoint::Chat, raw, 100_000, &router).body,
            raw.as_slice()
        );
    }

    #[test]
    fn model_alias_prepares_canonical_wire_fingerprints_and_tokenizer_input() {
        let router = router();
        let aliases = BTreeMap::from([("qwen".to_owned(), "glm".to_owned())]);
        let raw = br#"{"model":"qwen","messages":[{"role":"user","content":"qwen"}],"stream":true,"max_tokens":8}"#;
        let canonical = br#"{"model":"glm","messages":[{"role":"user","content":"qwen"}],"stream":true,"max_tokens":8}"#;
        let actual = PreparedRequest::with_model_aliases(
            Endpoint::Chat,
            Bytes::from_static(raw),
            100_000,
            &router,
            true,
            &aliases,
        );
        let expected =
            PreparedRequest::with_tokenizer(Endpoint::Chat, canonical, 100_000, &router, true);
        assert_eq!(actual.requested_model, expected.requested_model);
        assert_eq!(actual.fingerprints, expected.fingerprints);
        assert_eq!(actual.tokenizer_body, expected.tokenizer_body);
        assert_eq!(
            serde_json::from_slice::<Value>(&actual.body).unwrap(),
            serde_json::from_slice::<Value>(canonical).unwrap()
        );
        assert_eq!(
            PreparedRequest::with_model_aliases(
                Endpoint::Chat,
                Bytes::from_static(canonical),
                100_000,
                &router,
                false,
                &aliases
            )
            .body,
            canonical.as_slice()
        );
    }

    #[test]
    fn extracts_model_ownership_from_the_single_request_parse() {
        let router = router();
        for (body, expected) in [
            (
                br#"{"model":"glm-5.3-flash","messages":[]}"#.as_slice(),
                RequestedModel::Named("glm-5.3-flash".to_owned()),
            ),
            (br#"{"messages":[]}"#.as_slice(), RequestedModel::Missing),
            (br#"{"model":null}"#.as_slice(), RequestedModel::Missing),
            (br#"{"model":""}"#.as_slice(), RequestedModel::Invalid),
            (br#"{"model":7}"#.as_slice(), RequestedModel::Invalid),
            (b"not-json".as_slice(), RequestedModel::Invalid),
        ] {
            assert_eq!(
                PreparedRequest::new(Endpoint::Chat, body, 100_000, &router).requested_model,
                expected
            );
        }
    }

    #[test]
    fn derives_tokenizer_payload_from_the_sanitized_parse() {
        let router = router();
        let raw = br#"{"model":"model","messages":[{"role":"user","content":"hello"}],"max_tokens":100000,"continue_final_message":true,"reasoning_effort":"none","chat_template_kwargs":{"custom":7}}"#;
        let prepared = PreparedRequest::with_tokenizer(Endpoint::Chat, raw, 100_000, &router, true);
        let body: Value =
            serde_json::from_slice(prepared.tokenizer_body.as_ref().unwrap()).unwrap();
        assert!(body.get("max_tokens").is_none());
        assert_eq!(body["add_generation_prompt"], false);
        assert_eq!(body["return_token_strs"], false);
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body["chat_template_kwargs"]["reasoning_effort"], "none");
        assert!(
            body["chat_template_kwargs"]
                .get("enable_thinking")
                .is_none(),
            "`none` must not be translated into a thinking switch"
        );
        assert_eq!(body["chat_template_kwargs"]["custom"], 7);
    }

    #[test]
    fn tokenizer_payload_is_selective_by_endpoint_and_flag() {
        let router = router();
        let chat = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        assert!(
            PreparedRequest::new(Endpoint::Chat, chat, 100_000, &router)
                .tokenizer_body
                .is_none()
        );
        assert!(
            PreparedRequest::with_tokenizer(Endpoint::Messages, chat, 100_000, &router, true)
                .tokenizer_body
                .is_none()
        );
    }

    #[test]
    fn output_limit_buckets_have_exact_closed_boundaries() {
        let cases = [
            (0, OutputLimitBucket::Invalid),
            (1, OutputLimitBucket::OneTo64),
            (64, OutputLimitBucket::OneTo64),
            (65, OutputLimitBucket::SixtyFiveTo256),
            (256, OutputLimitBucket::SixtyFiveTo256),
            (257, OutputLimitBucket::TwoFiftySevenTo1024),
            (1024, OutputLimitBucket::TwoFiftySevenTo1024),
            (1025, OutputLimitBucket::OneThousandTwentyFiveTo4096),
            (4096, OutputLimitBucket::OneThousandTwentyFiveTo4096),
            (4097, OutputLimitBucket::FourThousandNinetySevenPlus),
            (u64::MAX, OutputLimitBucket::FourThousandNinetySevenPlus),
        ];
        for (value, expected) in cases {
            assert_eq!(output_limit_bucket(value), expected);
        }
    }

    #[test]
    fn decode_load_uses_only_bounded_effective_buckets_and_has_an_instant_off_switch() {
        let router = router();
        let observation =
            |body: &[u8]| PreparedRequest::new(Endpoint::Chat, body, 0, &router).output_limit;
        assert_eq!(
            observation(br#"{"messages":[],"max_tokens":64}"#).decode_load_units(
                Endpoint::Chat,
                256,
                4,
            ),
            1
        );
        assert_eq!(
            observation(br#"{"messages":[],"max_tokens":257}"#).decode_load_units(
                Endpoint::Chat,
                256,
                4,
            ),
            4
        );
        assert_eq!(
            observation(br#"{"messages":[]}"#).decode_load_units(Endpoint::Chat, 256, 4),
            4
        );
        assert_eq!(
            observation(br#"{"messages":[],"max_tokens":4097}"#).decode_load_units(
                Endpoint::Chat,
                256,
                4,
            ),
            4
        );
        assert_eq!(
            observation(br#"{"messages":[],"max_tokens":4097}"#).decode_load_units(
                Endpoint::Chat,
                0,
                4,
            ),
            1
        );
        assert_eq!(
            observation(br#"{"messages":[]}"#).decode_load_units(Endpoint::Other, 256, 4),
            1
        );
    }

    #[test]
    fn speculation_preference_uses_the_effective_256_token_crossover() {
        let observe = |endpoint, body: &[u8]| {
            PreparedRequest::new(endpoint, body, 100_000, &router())
                .output_limit
                .speculation_preference(endpoint)
        };
        assert_eq!(
            observe(Endpoint::Chat, br#"{"messages":[],"max_tokens":256}"#),
            SpeculationPreference::Mtp
        );
        assert_eq!(
            observe(Endpoint::Chat, br#"{"messages":[],"max_tokens":257}"#),
            SpeculationPreference::Standard
        );
        assert_eq!(
            observe(Endpoint::Chat, br#"{"messages":[]}"#),
            SpeculationPreference::Standard
        );
        assert_eq!(
            observe(Endpoint::Other, br#"{"max_tokens":64}"#),
            SpeculationPreference::Neutral
        );
    }

    #[test]
    fn output_limit_precedence_records_requested_effective_and_strip_action() {
        let prepared = PreparedRequest::new(
            Endpoint::Chat,
            br#"{"messages":[],"max_tokens":64,"max_completion_tokens":100000,"stream":true}"#,
            100_000,
            &router(),
        );
        assert_eq!(
            prepared.output_limit,
            OutputLimitObservation {
                policy_version: 1,
                requested_bucket: OutputLimitBucket::FourThousandNinetySevenPlus,
                requested_source: OutputLimitSource::MaxCompletionTokens,
                effective_bucket: OutputLimitBucket::OneTo64,
                effective_source: OutputLimitSource::MaxTokens,
                mutation: OutputLimitMutation::MaxCompletionTokensStripped,
                stream_mode: StreamMode::Streaming,
            }
        );
        let wire: Value = serde_json::from_slice(&prepared.body).unwrap();
        assert_eq!(wire["max_tokens"], 64);
        assert!(wire.get("max_completion_tokens").is_none());

        let both = PreparedRequest::new(
            Endpoint::Chat,
            br#"{"messages":[],"max_tokens":100001,"max_completion_tokens":100000}"#,
            100_000,
            &router(),
        );
        assert_eq!(both.output_limit.effective_bucket, OutputLimitBucket::Unset);
        assert_eq!(both.output_limit.effective_source, OutputLimitSource::None);
        assert_eq!(
            both.output_limit.mutation,
            OutputLimitMutation::BothStripped
        );

        let null_preferred = PreparedRequest::new(
            Endpoint::Chat,
            br#"{"messages":[],"max_completion_tokens":null,"max_tokens":64,"stream":null}"#,
            100_000,
            &router(),
        );
        assert_eq!(
            null_preferred.output_limit.requested_source,
            OutputLimitSource::MaxTokens
        );
        assert_eq!(
            null_preferred.output_limit.requested_bucket,
            OutputLimitBucket::OneTo64
        );
        assert_eq!(
            null_preferred.output_limit.stream_mode,
            StreamMode::NonStreaming
        );

        let both_null = PreparedRequest::new(
            Endpoint::Chat,
            br#"{"messages":[],"max_completion_tokens":null,"max_tokens":null}"#,
            100_000,
            &router(),
        );
        assert_eq!(
            both_null.output_limit.requested_source,
            OutputLimitSource::None
        );
        assert_eq!(
            both_null.output_limit.requested_bucket,
            OutputLimitBucket::Unset
        );

        let invalid_preferred = PreparedRequest::new(
            Endpoint::Chat,
            br#"{"messages":[],"max_completion_tokens":"invalid","max_tokens":64}"#,
            100_000,
            &router(),
        );
        assert_eq!(
            invalid_preferred.output_limit.requested_source,
            OutputLimitSource::MaxCompletionTokens
        );
        assert_eq!(
            invalid_preferred.output_limit.requested_bucket,
            OutputLimitBucket::Invalid
        );
    }

    #[test]
    fn output_limit_fields_are_endpoint_specific_and_never_mutate_other_apis() {
        let cases = [
            (
                Endpoint::Messages,
                br#"{"max_tokens":1025,"stream":false}"#.as_slice(),
                OutputLimitSource::MaxTokens,
                OutputLimitBucket::OneThousandTwentyFiveTo4096,
                StreamMode::NonStreaming,
            ),
            (
                Endpoint::Responses,
                br#"{"max_output_tokens":257}"#.as_slice(),
                OutputLimitSource::MaxOutputTokens,
                OutputLimitBucket::TwoFiftySevenTo1024,
                StreamMode::Unset,
            ),
            (
                Endpoint::Responses,
                br#"{"max_output_tokens":null,"stream":null}"#.as_slice(),
                OutputLimitSource::None,
                OutputLimitBucket::Unset,
                StreamMode::NonStreaming,
            ),
            (
                Endpoint::Messages,
                br#"{"max_tokens":null,"stream":null}"#.as_slice(),
                OutputLimitSource::MaxTokens,
                OutputLimitBucket::Invalid,
                StreamMode::NonStreaming,
            ),
            (
                Endpoint::Completions,
                br#"{"prompt":"x","max_tokens":65}"#.as_slice(),
                OutputLimitSource::MaxTokens,
                OutputLimitBucket::SixtyFiveTo256,
                StreamMode::Unset,
            ),
            (
                Endpoint::Completions,
                br#"{"prompt":"x","max_tokens":65,"stream":null}"#.as_slice(),
                OutputLimitSource::MaxTokens,
                OutputLimitBucket::SixtyFiveTo256,
                StreamMode::NonStreaming,
            ),
            (
                Endpoint::Completions,
                br#"{"prompt":"x","max_tokens":null}"#.as_slice(),
                OutputLimitSource::None,
                OutputLimitBucket::Unset,
                StreamMode::Unset,
            ),
        ];
        for (endpoint, raw, source, bucket, expected_stream) in cases {
            let prepared = PreparedRequest::new(endpoint, raw, 100_000, &router());
            assert_eq!(prepared.body, raw);
            assert_eq!(prepared.output_limit.requested_source, source);
            assert_eq!(prepared.output_limit.requested_bucket, bucket);
            assert_eq!(prepared.output_limit.effective_source, source);
            assert_eq!(prepared.output_limit.effective_bucket, bucket);
            assert_eq!(
                prepared.output_limit.mutation,
                OutputLimitMutation::Unchanged
            );
            assert_eq!(prepared.output_limit.stream_mode, expected_stream);
        }
    }

    #[test]
    fn malformed_limits_and_json_are_bounded_invalid_observations() {
        for raw in [
            br#"{"messages":[],"max_tokens":0}"#.as_slice(),
            br#"{"messages":[],"max_tokens":true}"#.as_slice(),
            br#"{"messages":[],"max_tokens":-1}"#.as_slice(),
        ] {
            let prepared = PreparedRequest::new(Endpoint::Chat, raw, 100_000, &router());
            assert_eq!(
                prepared.output_limit.requested_source,
                OutputLimitSource::MaxTokens
            );
            assert_eq!(
                prepared.output_limit.requested_bucket,
                OutputLimitBucket::Invalid
            );
            assert_eq!(
                prepared.output_limit.effective_bucket,
                OutputLimitBucket::Invalid
            );
        }

        let invalid = PreparedRequest::new(Endpoint::Responses, b"not-json", 100_000, &router());
        assert_eq!(invalid.output_limit, OutputLimitObservation::unparseable());
    }

    fn tokenizer_payload(raw: &[u8]) -> Map<String, Value> {
        let router = router();
        let prepared = PreparedRequest::with_tokenizer(Endpoint::Chat, raw, 100_000, &router, true);
        serde_json::from_slice::<Value>(prepared.tokenizer_body.as_ref().unwrap())
            .unwrap()
            .as_object()
            .unwrap()
            .clone()
    }

    fn template_args(payload: &Map<String, Value>) -> std::collections::HashMap<String, Value> {
        payload["chat_template_kwargs"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    fn qwen() -> &'static dyn crate::model::ModelProfile {
        crate::model::profile_for("qwen3.8-flash-next").unwrap()
    }

    #[test]
    fn tokenizer_payload_keeps_a_conflicting_template_effort_visible() {
        let payload = tokenizer_payload(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"medium"}}"#,
        );
        assert_eq!(payload["reasoning_effort"], "low");
        assert_eq!(
            payload["chat_template_kwargs"]["reasoning_effort"], "medium",
            "the caller's kwarg is not overwritten"
        );
        // The classifier still sees the conflict and defers to the engine.
        assert!(crate::model::request_class(qwen(), &payload).is_err());

        // Without a conflict the top-level effort is still mirrored.
        let payload = tokenizer_payload(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}"#,
        );
        assert_eq!(payload["chat_template_kwargs"]["reasoning_effort"], "low");
        assert_eq!(payload["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(
            crate::model::request_class(qwen(), &payload).ok(),
            Some("reasoning_low")
        );
    }

    #[test]
    fn tokenizer_payload_respects_an_explicit_thinking_false() {
        let payload = tokenizer_payload(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","chat_template_kwargs":{"thinking":false}}"#,
        );
        let args = payload["chat_template_kwargs"].as_object().unwrap();
        assert!(
            !args.contains_key("enable_thinking"),
            "a synthesized enable_thinking would outrank the caller's thinking: false"
        );
        assert_eq!(args["thinking"], false);
        let mut args = template_args(&payload);
        qwen().apply_reasoning(&mut args).unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&Value::Bool(false)));

        // An explicit enable_thinking is never replaced either.
        let payload = tokenizer_payload(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":false}}"#,
        );
        assert_eq!(payload["chat_template_kwargs"]["enable_thinking"], false);
    }

    #[test]
    fn tokenizer_payload_does_not_turn_effort_none_into_a_thinking_switch() {
        let payload = tokenizer_payload(
            br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"}"#,
        );
        let args = payload["chat_template_kwargs"].as_object().unwrap();
        assert_eq!(args["reasoning_effort"], "none");
        assert!(!args.contains_key("enable_thinking"));
        // Qwen3.8 has no `none` effort: local tokenization must defer to the
        // engine rather than render a non-thinking prompt it was never asked
        // for.
        let mut args = template_args(&payload);
        assert!(qwen().apply_reasoning(&mut args).is_err());
        assert!(crate::model::request_class(qwen(), &payload).is_err());
    }

    #[test]
    fn tokenizer_payload_does_not_turn_effort_off_into_a_thinking_switch() {
        let payload = tokenizer_payload(
            br#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off"}"#,
        );
        let args = payload["chat_template_kwargs"].as_object().unwrap();
        assert_eq!(args["reasoning_effort"], "off");
        assert!(!args.contains_key("enable_thinking"));
        let qwen4 = crate::model::profile_for("qwen4-35b-a3b").unwrap();
        let mut args = template_args(&payload);
        qwen4.apply_reasoning(&mut args).unwrap();
        assert_eq!(args["reasoning_effort"], "off");
        assert_eq!(
            crate::model::request_class(qwen4, &payload).unwrap(),
            "thinking_disabled"
        );
    }

    #[test]
    fn cache_salt_injection_overrides_client_salt_and_isolates_fingerprints() {
        let router = router();
        let raw = Bytes::from_static(
            br#"{"model":"m","cache_salt":"attacker","messages":[{"role":"user","content":"hello world prefix"}]}"#,
        );
        let a = PreparedRequest::with_options(
            Endpoint::Chat,
            raw.clone(),
            100_000,
            &router,
            false,
            |_| None,
            Some("derived-salt-a"),
            true,
        );
        let b = PreparedRequest::with_options(
            Endpoint::Chat,
            raw,
            100_000,
            &router,
            false,
            |_| None,
            Some("derived-salt-b"),
            true,
        );
        let parsed_a: Value = serde_json::from_slice(&a.body).unwrap();
        assert_eq!(parsed_a["cache_salt"], "derived-salt-a");
        assert_ne!(a.fingerprints, b.fingerprints);
    }

    #[test]
    fn rewrite_model_in_body_updates_model_cleanly() {
        let raw =
            Bytes::from_static(br#"{"model":"small","messages":[{"role":"user","content":"hi"}]}"#);
        let rewritten = rewrite_model_in_body(&raw, "large").unwrap();
        let parsed: Value = serde_json::from_slice(&rewritten).unwrap();
        assert_eq!(parsed["model"], "large");
    }
}
