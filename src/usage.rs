use serde::{Deserialize, de::IgnoredAny};
use serde_json::Value;

pub const INSPECTION_LIMIT: usize = 4 << 20;

#[derive(Default, Deserialize)]
#[serde(default)]
struct Usage {
    prompt_tokens: Option<f64>,
    completion_tokens: Option<f64>,
    cached_tokens: Option<f64>,
    input_tokens: Option<f64>,
    output_tokens: Option<f64>,
    cache_read_input_tokens: Option<f64>,
    cache_creation_input_tokens: Option<f64>,
    prompt_tokens_details: Option<Details>,
    input_tokens_details: Option<Details>,
}
#[derive(Deserialize)]
struct Details {
    cached_tokens: Option<f64>,
}
#[derive(Default, Deserialize)]
struct Envelope {
    usage: Option<Usage>,
    status: Option<String>,
}

/// Count textual output directly from the decoder. Structured message content
/// contributes no text delta, but can accompany independently valid usage.
#[derive(Default)]
struct TextChars(usize);

impl<'de> Deserialize<'de> for TextChars {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = TextChars;
            fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                fmt.write_str("text or structured content")
            }
            fn visit_str<E>(self, text: &str) -> Result<TextChars, E> {
                Ok(TextChars(text.chars().count()))
            }
            fn visit_seq<S: serde::de::SeqAccess<'de>>(
                self,
                mut seq: S,
            ) -> Result<TextChars, S::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(TextChars(0))
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<TextChars, M::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(TextChars(0))
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

#[derive(Default, Deserialize)]
struct Delta {
    content: Option<TextChars>,
    reasoning: Option<TextChars>,
    reasoning_content: Option<TextChars>,
    tool_calls: Option<Vec<IgnoredAny>>,
    text: Option<TextChars>,
    thinking: Option<TextChars>,
    partial_json: Option<TextChars>,
    stop_reason: Option<String>,
}
#[derive(Deserialize)]
struct Choice {
    delta: Option<Delta>,
    message: Option<Delta>,
    finish_reason: Option<String>,
}
enum EventDelta {
    Text(bool),
    Fields(Delta),
}

impl<'de> Deserialize<'de> for EventDelta {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = EventDelta;
            fn expecting(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                fmt.write_str("a text delta or a delta object")
            }
            fn visit_str<E>(self, text: &str) -> Result<EventDelta, E> {
                Ok(EventDelta::Text(!text.is_empty()))
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                map: M,
            ) -> Result<EventDelta, M::Error> {
                Delta::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(EventDelta::Fields)
            }
        }
        deserializer.deserialize_any(Visitor)
    }
}

#[derive(Deserialize)]
struct Event {
    choices: Option<Vec<Choice>>,
    stop_reason: Option<String>,
    status: Option<String>,
    delta: Option<EventDelta>,
    usage: Option<Usage>,
    message: Option<Envelope>,
    response: Option<Envelope>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Accumulator {
    pub prompt: Option<f64>,
    pub cached: Option<f64>,
    pub completion: Option<f64>,
    pub finish_reason: String,
    pub content_chars: usize,
    pub reasoning_chars: usize,
    pub tool_call_deltas: usize,
    pub generated: bool,
}

impl Accumulator {
    /// Classifies cache reuse using only the upstream's response usage.
    ///
    /// The labels are deliberately few and exact: `full` means the reported
    /// cached count covers the complete reported prompt, not an inferred warm
    /// threshold. Missing or nonsensical usage stays `unknown`.
    #[must_use]
    pub fn cache_outcome(&self) -> &'static str {
        match (self.prompt, self.cached) {
            (Some(prompt), Some(cached)) if prompt > 0.0 && cached >= prompt => "full",
            (Some(prompt), Some(cached)) if prompt > 0.0 && cached > 0.0 => "partial",
            (Some(prompt), Some(cached)) if prompt > 0.0 && cached == 0.0 => "cold",
            _ => "unknown",
        }
    }

    pub fn feed_json(&mut self, data: &[u8]) {
        if let Ok(value) = serde_json::from_slice(data) {
            self.feed_event(value);
        }
    }

    pub fn feed_sse_line(&mut self, line: &[u8]) {
        let line = trim_ascii(line);
        let Some(payload) = line.strip_prefix(b"data:") else {
            return;
        };
        let payload = trim_ascii(payload);
        if !payload.is_empty() && payload != b"[DONE]" {
            self.feed_json(payload);
        }
    }

    pub fn feed_value(&mut self, object: &Value) {
        if let Ok(event) = Event::deserialize(object) {
            self.feed_event(event);
        }
    }

    fn feed_event(&mut self, event: Event) {
        if let Some(choices) = event.choices {
            for (i, choice) in choices.into_iter().enumerate() {
                if i == 0
                    && let Some(reason) = choice.finish_reason
                {
                    self.finish_reason = reason;
                }
                if let Some(node) = choice.delta.or(choice.message) {
                    if let Some(text) = node.content {
                        self.content_chars += text.0;
                        self.generated |= text.0 > 0;
                    }
                    for text in [node.reasoning, node.reasoning_content]
                        .into_iter()
                        .flatten()
                    {
                        self.reasoning_chars += text.0;
                        self.generated |= text.0 > 0;
                    }
                    if node.tool_calls.is_some_and(|calls| !calls.is_empty()) {
                        self.tool_call_deltas += 1;
                        self.generated = true;
                    }
                }
            }
        }
        match event.delta {
            Some(EventDelta::Text(generated)) => self.generated |= generated,
            Some(EventDelta::Fields(delta)) => {
                self.generated |= [
                    delta.text,
                    delta.thinking,
                    delta.reasoning,
                    delta.partial_json,
                ]
                .into_iter()
                .flatten()
                .any(|text| text.0 > 0);
                if let Some(reason) = delta.stop_reason {
                    self.finish_reason = reason;
                }
            }
            None => {}
        }
        if let Some(reason) = event.stop_reason {
            self.finish_reason = reason;
        }
        let response = event.response.unwrap_or_default();
        if let Some(status) = response
            .status
            .or(event.status)
            .filter(|s| matches!(s.as_str(), "completed" | "incomplete" | "cancelled"))
        {
            self.finish_reason = status;
        }
        let Some(usage) = response
            .usage
            .or_else(|| event.message.and_then(|m| m.usage))
            .or(event.usage)
        else {
            return;
        };
        self.prompt = usage
            .input_tokens
            .map(|n| {
                n + usage.cache_read_input_tokens.unwrap_or_default()
                    + usage.cache_creation_input_tokens.unwrap_or_default()
            })
            .or(usage.prompt_tokens)
            .or(self.prompt);
        self.cached = usage
            .cache_read_input_tokens
            .or_else(|| usage.input_tokens_details.and_then(|d| d.cached_tokens))
            .or_else(|| usage.prompt_tokens_details.and_then(|d| d.cached_tokens))
            .or(usage.cached_tokens)
            .or(self.cached);
        self.completion = usage
            .output_tokens
            .or(usage.completion_tokens)
            .or(self.completion);
    }
}

pub fn feed_sse_chunk(accumulator: &mut Accumulator, tail: &mut Vec<u8>, chunk: &[u8]) {
    // A line starting with NUL can never be a data field. Keep just this byte
    // for an oversized partial line so its suffix is ignored even across calls.
    const DISCARDED: &[u8] = b"\0";
    for part in chunk.split_inclusive(|byte| *byte == b'\n') {
        let line = part.strip_suffix(b"\n");
        let data = line.unwrap_or(part);
        if tail == DISCARDED || data.len() > INSPECTION_LIMIT.saturating_sub(tail.len()) {
            tail.clear();
            if line.is_none() {
                tail.extend_from_slice(DISCARDED);
            }
        } else if tail.is_empty() && line.is_some() {
            accumulator.feed_sse_line(data);
        } else {
            tail.extend_from_slice(data);
            if line.is_some() {
                accumulator.feed_sse_line(tail);
                tail.clear();
            }
        }
    }
}

fn trim_ascii(mut value: &[u8]) -> &[u8] {
    while value.first().is_some_and(u8::is_ascii_whitespace) {
        value = &value[1..];
    }
    while value.last().is_some_and(u8::is_ascii_whitespace) {
        value = &value[..value.len() - 1];
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_response_reports_nested_status_and_cached_input() {
        let mut usage = Accumulator::default();
        usage.feed_sse_line(br#"data: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":18,"output_tokens":2,"input_tokens_details":{"cached_tokens":12}}}}"#);
        usage.feed_json(br#"{"usage":{"prompt_tokens":18}}"#);
        assert_eq!(
            (usage.prompt, usage.cached, usage.completion),
            (Some(18.), Some(12.), Some(2.))
        );
        assert_eq!(usage.finish_reason, "completed");
    }

    #[test]
    fn oversized_sse_line_is_skipped_through_next_newline() {
        let mut usage = Accumulator::default();
        let mut buffer = Vec::new();
        feed_sse_chunk(&mut usage, &mut buffer, &vec![b'x'; INSPECTION_LIMIT + 1]);
        feed_sse_chunk(&mut usage, &mut buffer, b"data: {\"delta\":\"ignored\"}\n");
        assert!(!usage.generated);
        feed_sse_chunk(&mut usage, &mut buffer, b"data: {\"delta\":\"ok\"}\n");
        assert!(usage.generated);
        assert!(buffer.capacity() < INSPECTION_LIMIT);
    }

    #[test]
    fn structured_content_still_reports_usage() {
        let mut usage = Accumulator::default();
        usage.feed_json(br#"{"choices":[{"message":{"content":[{"text":"part"}]}}],"usage":{"prompt_tokens":3}}"#);
        assert_eq!(usage.prompt, Some(3.));
        assert_eq!(usage.content_chars, 0);
    }

    #[test]
    fn extracts_openai_usage_and_true_output() {
        let mut usage = Accumulator::default();
        usage.feed_json(br#"{"choices":[{"message":{"content":"hi","reasoning_content":"thinking"},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":90}}}"#);
        assert_eq!(usage.prompt, Some(100.0));
        assert_eq!(usage.cached, Some(90.0));
        assert_eq!(usage.completion, Some(5.0));
        assert_eq!(usage.content_chars, 2);
        assert_eq!(usage.reasoning_chars, 8);
        assert!(usage.generated);
    }

    #[test]
    fn reassembles_split_sse_lines() {
        let mut usage = Accumulator::default();
        let mut tail = Vec::new();
        feed_sse_chunk(
            &mut usage,
            &mut tail,
            b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\ndata: {\"usage\":{\"prompt_t",
        );
        feed_sse_chunk(
            &mut usage,
            &mut tail,
            b"okens\":10,\"completion_tokens\":3}}\n",
        );
        assert!(tail.is_empty());
        assert_eq!(usage.prompt, Some(10.0));
        assert_eq!(usage.completion, Some(3.0));
    }

    #[test]
    fn ignores_role_only_but_detects_tool_delta() {
        let mut usage = Accumulator::default();
        usage.feed_json(br#"{"choices":[{"delta":{"role":"assistant","content":""}}]}"#);
        assert!(!usage.generated);
        usage.feed_json(br#"{"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}"#);
        assert!(usage.generated);
    }

    #[test]
    fn extracts_anthropic_usage_cache_and_thinking() {
        let mut usage = Accumulator::default();
        usage.feed_json(br#"{"delta":{"thinking":"reason"},"message":{"usage":{"input_tokens":120,"cache_read_input_tokens":96,"cache_creation_input_tokens":4,"output_tokens":7}},"stop_reason":"end_turn"}"#);
        assert_eq!(usage.prompt, Some(220.0));
        assert_eq!(usage.cached, Some(96.0));
        assert_eq!(usage.completion, Some(7.0));
        assert_eq!(usage.finish_reason, "end_turn");
        assert!(usage.generated);
    }

    #[test]
    fn extracts_responses_status_delta_and_usage() {
        let mut usage = Accumulator::default();
        usage.feed_json(br#"{"status":"completed","delta":"answer","usage":{"input_tokens":40,"output_tokens":9}}"#);
        assert_eq!(usage.prompt, Some(40.0));
        assert_eq!(usage.completion, Some(9.0));
        assert_eq!(usage.finish_reason, "completed");
        assert!(usage.generated);
    }

    #[test]
    fn malformed_usage_is_ignored_without_erasing_prior_values() {
        let mut usage = Accumulator::default();
        usage.feed_json(br#"{"usage":{"prompt_tokens":10,"completion_tokens":2}}"#);
        usage.feed_json(b"not-json");
        usage.feed_json(br#"{"usage":{"prompt_tokens":"bad","completion_tokens":null}}"#);
        assert_eq!(usage.prompt, Some(10.0));
        assert_eq!(usage.completion, Some(2.0));
    }

    #[test]
    fn classifies_response_reported_cache_outcomes() {
        for (prompt, cached, expected) in [
            (None, None, "unknown"),
            (Some(100.0), None, "unknown"),
            (Some(0.0), Some(0.0), "unknown"),
            (Some(100.0), Some(0.0), "cold"),
            (Some(100.0), Some(64.0), "partial"),
            (Some(100.0), Some(100.0), "full"),
            (Some(100.0), Some(128.0), "full"),
            (Some(100.0), Some(-1.0), "unknown"),
        ] {
            let usage = Accumulator {
                prompt,
                cached,
                ..Accumulator::default()
            };
            assert_eq!(usage.cache_outcome(), expected);
        }
    }
}
