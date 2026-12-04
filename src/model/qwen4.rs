//! The Qwen4 family.
//!
//! `Qwen/Qwen4-35B-A3B` (and its FP8 / NVFP4 checkpoints) is a multimodal
//! hybrid `MoE` model with Per-Layer N-gram Embedding (PLE). Its native chat
//! encoder (`encoding_qwen4.py`) accepts `reasoning_effort` in
//! `{"off", "low", "high", "xhigh"}` with default `"high"` and maps
//! `enable_thinking: false` onto `"off"`, rejecting conflicting pairs such as
//! `(enable_thinking=false, reasoning_effort="high")` or
//! `(enable_thinking=true, reasoning_effort="off")`.
//!
//! Because Qwen4's native `Qwen4Tokenizer` encodes protocol scaffolding with
//! `allow_special=true` and user text with `allow_special=false`, the shipped
//! `tokenizer-compat/tokenizer_config.json` Jinja template cannot reproduce
//! identical token IDs when control-token strings appear in message bodies.
//! Production deployments should keep `RJ_TOKENIZER_MODE=off` and rely on
//! Ramjet's byte-level prefix router (`RJ_AFFINITY=prefix`) unless a specific
//! compatibility manifest is attested.

use std::collections::HashMap;

use serde_json::Value;

use super::{FormatterSource, Modality, ModelProfile};
use crate::tokenizer::LocalFailure;

/// `Qwen/Qwen4-35B-A3B` — hybrid GDN+QSA `MoE` with PLE, multimodal, thinking optional.
pub static QWEN4_35B_A3B: Qwen4 = Qwen4 {
    label: "qwen4-35b-a3b",
    modality: Modality::Multimodal,
};

pub struct Qwen4 {
    label: &'static str,
    modality: Modality,
}

impl ModelProfile for Qwen4 {
    fn label(&self) -> &'static str {
        self.label
    }

    fn family(&self) -> &'static str {
        "qwen4"
    }

    fn formatter_source(&self) -> FormatterSource {
        FormatterSource::HfChatTemplate
    }

    fn modality(&self) -> Modality {
        self.modality
    }

    fn template_kwarg_keys(&self) -> &'static [&'static str] {
        &[
            "enable_thinking",
            "thinking",
            "reasoning_effort",
            "preserve_thinking",
        ]
    }

    /// Mirrors `Qwen4ChatEncoder.THINKING_MAPPING` in `encoding_qwen4.py`:
    ///
    /// - `(None, None)` -> `"high"`
    /// - `(None, effort)` -> `effort` for `off | low | high | xhigh`
    /// - `(Some(false), None | Some("off"))` -> `"off"` (thinking disabled)
    /// - `(Some(true), None)` -> `"high"`
    /// - `(Some(true), Some("low" | "high" | "xhigh"))` -> `effort`
    /// - Conflicting pairs or foreign efforts defer to the remote authority.
    fn apply_reasoning(&self, args: &mut HashMap<String, Value>) -> Result<(), LocalFailure> {
        let parse_bool = |key: &str| -> Result<Option<bool>, LocalFailure> {
            match args.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Bool(value)) => Ok(Some(*value)),
                Some(_) => Err(LocalFailure::Unsupported),
            }
        };
        let thinking = match (parse_bool("enable_thinking")?, parse_bool("thinking")?) {
            (Some(a), Some(b)) if a != b => return Err(LocalFailure::Unsupported),
            (Some(a), _) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let raw_effort = match args.get("reasoning_effort") {
            None | Some(Value::Null) => None,
            Some(Value::String(effort)) => Some(effort.as_str()),
            Some(_) => return Err(LocalFailure::Unsupported),
        };
        let effective: &'static str = match (thinking, raw_effort) {
            (None | Some(true), None) => DEFAULT_EFFORT,
            (None | Some(false), Some("off")) | (Some(false), None) => "off",
            (None | Some(true), Some("low")) => "low",
            (None | Some(true), Some("high")) => "high",
            (None | Some(true), Some("xhigh")) => "xhigh",
            _ => return Err(LocalFailure::Unsupported),
        };
        args.remove("thinking");
        args.insert(
            "enable_thinking".to_owned(),
            Value::Bool(effective != "off"),
        );
        args.insert(
            "reasoning_effort".to_owned(),
            Value::String(effective.to_owned()),
        );
        Ok(())
    }

    fn reasoning_class(&self, effort: &str) -> Option<&'static str> {
        match effort {
            "off" => Some("thinking_disabled"),
            "low" => Some("reasoning_low"),
            "high" => Some("reasoning_high"),
            "xhigh" => Some("reasoning_xhigh"),
            _ => None,
        }
    }

    fn thinking_can_be_disabled(&self) -> bool {
        true
    }
}

/// `high` is Qwen4's documented default reasoning effort.
const DEFAULT_EFFORT: &str = "high";

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn args(value: &Value) -> HashMap<String, Value> {
        value
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    #[test]
    fn native_efforts_pass_through_with_matching_thinking_flag() {
        for (effort, expected_thinking) in [
            ("off", false),
            ("low", true),
            ("high", true),
            ("xhigh", true),
        ] {
            let mut mapped = args(&json!({ "reasoning_effort": effort }));
            QWEN4_35B_A3B.apply_reasoning(&mut mapped).unwrap();
            assert_eq!(
                mapped.get("reasoning_effort").and_then(Value::as_str),
                Some(effort)
            );
            assert_eq!(
                mapped.get("enable_thinking"),
                Some(&Value::Bool(expected_thinking))
            );
        }
    }

    #[test]
    fn defaults_to_high_reasoning_effort() {
        let mut mapped = args(&json!({}));
        QWEN4_35B_A3B.apply_reasoning(&mut mapped).unwrap();
        assert_eq!(
            mapped.get("reasoning_effort").and_then(Value::as_str),
            Some("high")
        );
        assert_eq!(mapped.get("enable_thinking"), Some(&Value::Bool(true)));
    }

    #[test]
    fn enable_thinking_false_maps_to_off() {
        for input in [
            json!({ "enable_thinking": false }),
            json!({ "thinking": false }),
            json!({ "enable_thinking": null, "thinking": false }),
            json!({ "enable_thinking": false, "reasoning_effort": "off" }),
        ] {
            let mut mapped = args(&input);
            QWEN4_35B_A3B.apply_reasoning(&mut mapped).unwrap();
            assert_eq!(
                mapped.get("reasoning_effort").and_then(Value::as_str),
                Some("off")
            );
            assert_eq!(mapped.get("enable_thinking"), Some(&Value::Bool(false)));
            assert!(!mapped.contains_key("thinking"));
        }
    }

    #[test]
    fn conflicting_and_foreign_efforts_defer() {
        for input in [
            json!({ "reasoning_effort": "none" }),
            json!({ "reasoning_effort": "minimal" }),
            json!({ "reasoning_effort": "medium" }),
            json!({ "reasoning_effort": "max" }),
            json!({ "enable_thinking": false, "reasoning_effort": "high" }),
            json!({ "enable_thinking": true, "reasoning_effort": "off" }),
            json!({ "enable_thinking": true, "thinking": false }),
            json!({ "enable_thinking": "false" }),
            json!({ "thinking": 0 }),
        ] {
            let mut mapped = args(&input);
            assert!(
                QWEN4_35B_A3B.apply_reasoning(&mut mapped).is_err(),
                "input {input} must defer to the engine"
            );
        }
    }
}
