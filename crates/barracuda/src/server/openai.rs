//! The shapes of the OpenAI API.
//!
//! The endpoint of the product speaks the dialect of the OpenAI API: the
//! requests it reads and the bodies it writes have the names and the fields
//! of that API, so a client that already knows it needs nothing new.
//!
//! A number the server did not measure is `null`, never a zero pretending to
//! be a measurement.

use qwen_sm89_runner::json::JsonValue;

use crate::chat::{Message, Role, Timings};

/// The request of a chat completion.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    /// The model the client asked for.
    pub model: Option<String>,
    /// The turns of the conversation.
    pub messages: Vec<Message>,
    /// How many tokens the reply may hold.
    pub max_tokens: Option<usize>,
    /// The temperature of the sampler.
    pub temperature: Option<f32>,
    /// The top-p of the sampler.
    pub top_p: Option<f32>,
    /// The top-k of the sampler.
    pub top_k: Option<u32>,
    /// The seed of the sampler.
    pub seed: Option<u64>,
    /// Whether the reply is streamed.
    pub stream: bool,
}

/// The request of a completion: the prompt form.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionRequest {
    /// The model the client asked for.
    pub model: Option<String>,
    /// The prompt of the completion.
    pub prompt: String,
    /// How many tokens the reply may hold.
    pub max_tokens: Option<usize>,
    /// The temperature of the sampler.
    pub temperature: Option<f32>,
    /// The top-p of the sampler.
    pub top_p: Option<f32>,
    /// The top-k of the sampler.
    pub top_k: Option<u32>,
    /// The seed of the sampler.
    pub seed: Option<u64>,
    /// Whether the reply is streamed.
    pub stream: bool,
}

/// Reads the request of a chat completion.
pub fn parse_chat_request(body: &str) -> Result<ChatRequest, String> {
    let value = parse_body(body)?;
    let messages = match value.get("messages") {
        Some(JsonValue::Array(items)) => items.clone(),
        Some(_) => return Err("the messages of the request are not a list".to_string()),
        None => return Err("the request has no messages".to_string()),
    };
    if messages.is_empty() {
        return Err("the request has no messages".to_string());
    }
    let mut turns = Vec::with_capacity(messages.len());
    for item in &messages {
        let Some(role) = item.get("role").and_then(|role| role.as_str()) else {
            return Err("a message of the request has no role".to_string());
        };
        let Some(role) = Role::parse(role) else {
            return Err(format!("the role {role:?} is not one the product knows"));
        };
        let Some(content) = item.get("content") else {
            return Err("a message of the request has no content".to_string());
        };
        let Some(content) = content.as_str() else {
            return Err("the content of a message of the request is not a string".to_string());
        };
        turns.push(Message::new(role, content));
    }

    Ok(ChatRequest {
        model: optional_string(&value, "model")?,
        messages: turns,
        max_tokens: optional_budget(&value, "max_tokens")?,
        temperature: optional_f32(&value, "temperature")?,
        top_p: optional_f32(&value, "top_p")?,
        top_k: optional_u32(&value, "top_k")?,
        seed: optional_u64(&value, "seed")?,
        stream: optional_bool(&value, "stream")?.unwrap_or(false),
    })
}

/// Reads the request of a completion: the prompt form.
pub fn parse_completion_request(body: &str) -> Result<CompletionRequest, String> {
    let value = parse_body(body)?;
    let Some(prompt) = value.get("prompt") else {
        return Err("the request has no prompt".to_string());
    };
    let Some(prompt) = prompt.as_str() else {
        return Err("the prompt of the request is not a string".to_string());
    };
    if prompt.is_empty() {
        return Err("the prompt of the request is empty".to_string());
    }
    Ok(CompletionRequest {
        model: optional_string(&value, "model")?,
        prompt: prompt.to_string(),
        max_tokens: optional_budget(&value, "max_tokens")?,
        temperature: optional_f32(&value, "temperature")?,
        top_p: optional_f32(&value, "top_p")?,
        top_k: optional_u32(&value, "top_k")?,
        seed: optional_u64(&value, "seed")?,
        stream: optional_bool(&value, "stream")?.unwrap_or(false),
    })
}

/// The body of a chat completion.
///
/// `content` is the answer and `reasoning` is what the model thought before
/// it, which the other servers carry in `reasoning_content` beside `content`:
/// llama.cpp's `deepseek` reasoning format and vLLM's reasoning parsers both
/// answer with that field, so a client that knows how to read it from them
/// reads it from the product the same way. A reply with no reasoning has no
/// such field at all, rather than an empty one that says nothing.
pub fn chat_completion(
    id: &str,
    created: u64,
    model: &str,
    content: &str,
    reasoning: &str,
    finish_reason: &str,
    timings: &Timings,
) -> String {
    let mut message = vec![
        (
            "role".to_string(),
            JsonValue::String("assistant".to_string()),
        ),
        (
            "content".to_string(),
            JsonValue::String(content.to_string()),
        ),
    ];
    if !reasoning.is_empty() {
        message.push((
            "reasoning_content".to_string(),
            JsonValue::String(reasoning.to_string()),
        ));
    }
    JsonValue::Object(vec![
        ("id".to_string(), JsonValue::String(id.to_string())),
        (
            "object".to_string(),
            JsonValue::String("chat.completion".to_string()),
        ),
        ("created".to_string(), JsonValue::Number(created as f64)),
        ("model".to_string(), JsonValue::String(model.to_string())),
        (
            "choices".to_string(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("index".to_string(), JsonValue::Number(0.0)),
                ("message".to_string(), JsonValue::Object(message)),
                (
                    "finish_reason".to_string(),
                    JsonValue::String(finish_reason.to_string()),
                ),
            ])]),
        ),
        ("usage".to_string(), usage(timings)),
        ("timings".to_string(), timings_object(timings)),
    ])
    .write()
}

/// The body of a completion: the prompt form.
pub fn completion(
    id: &str,
    created: u64,
    model: &str,
    text: &str,
    finish_reason: &str,
    timings: &Timings,
) -> String {
    JsonValue::Object(vec![
        ("id".to_string(), JsonValue::String(id.to_string())),
        (
            "object".to_string(),
            JsonValue::String("text_completion".to_string()),
        ),
        ("created".to_string(), JsonValue::Number(created as f64)),
        ("model".to_string(), JsonValue::String(model.to_string())),
        (
            "choices".to_string(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("index".to_string(), JsonValue::Number(0.0)),
                ("text".to_string(), JsonValue::String(text.to_string())),
                (
                    "finish_reason".to_string(),
                    JsonValue::String(finish_reason.to_string()),
                ),
            ])]),
        ),
        ("usage".to_string(), usage(timings)),
        ("timings".to_string(), timings_object(timings)),
    ])
    .write()
}

/// One chunk of a streamed chat completion.
///
/// The last chunk of a stream carries the finish reason and the numbers of
/// the reply, so that a client that reads the whole stream knows everything
/// the non-streaming answer holds.
///
/// A chunk carries what the model added to its reasoning, what it added to its
/// answer, or nothing at all when it only ends the stream. The reasoning is in
/// `reasoning_content` and never in `content`, the way llama.cpp and vLLM
/// stream it.
pub fn chat_chunk(
    id: &str,
    created: u64,
    model: &str,
    content: Option<&str>,
    reasoning: Option<&str>,
    finish_reason: Option<&str>,
    timings: Option<&Timings>,
) -> String {
    let mut choice = vec![("index".to_string(), JsonValue::Number(0.0))];
    let mut delta = Vec::new();
    if let Some(text) = content {
        if !text.is_empty() {
            delta.push((
                "content".to_string(),
                JsonValue::String(text.to_string()),
            ));
        }
    }
    if let Some(text) = reasoning {
        if !text.is_empty() {
            delta.push((
                "reasoning_content".to_string(),
                JsonValue::String(text.to_string()),
            ));
        }
    }
    choice.push(("delta".to_string(), JsonValue::Object(delta)));
    choice.push((
        "finish_reason".to_string(),
        match finish_reason {
            Some(reason) => JsonValue::String(reason.to_string()),
            None => JsonValue::Null,
        },
    ));

    let mut members = vec![
        ("id".to_string(), JsonValue::String(id.to_string())),
        (
            "object".to_string(),
            JsonValue::String("chat.completion.chunk".to_string()),
        ),
        ("created".to_string(), JsonValue::Number(created as f64)),
        ("model".to_string(), JsonValue::String(model.to_string())),
        ("choices".to_string(), JsonValue::Array(vec![JsonValue::Object(choice)])),
    ];
    if let Some(timings) = timings {
        members.push(("usage".to_string(), usage(timings)));
        members.push(("timings".to_string(), timings_object(timings)));
    }
    JsonValue::Object(members).write()
}

/// One chunk of a streamed completion: the prompt form.
pub fn completion_chunk(
    id: &str,
    created: u64,
    model: &str,
    text: Option<&str>,
    finish_reason: Option<&str>,
    timings: Option<&Timings>,
) -> String {
    let mut members = vec![
        ("id".to_string(), JsonValue::String(id.to_string())),
        (
            "object".to_string(),
            JsonValue::String("text_completion".to_string()),
        ),
        ("created".to_string(), JsonValue::Number(created as f64)),
        ("model".to_string(), JsonValue::String(model.to_string())),
        (
            "choices".to_string(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("index".to_string(), JsonValue::Number(0.0)),
                (
                    "text".to_string(),
                    JsonValue::String(text.unwrap_or("").to_string()),
                ),
                (
                    "finish_reason".to_string(),
                    match finish_reason {
                        Some(reason) => JsonValue::String(reason.to_string()),
                        None => JsonValue::Null,
                    },
                ),
            ])]),
        ),
    ];
    if let Some(timings) = timings {
        members.push(("usage".to_string(), usage(timings)));
        members.push(("timings".to_string(), timings_object(timings)));
    }
    JsonValue::Object(members).write()
}

/// The usage of a reply.
pub fn usage(timings: &Timings) -> JsonValue {
    JsonValue::Object(vec![
        (
            "prompt_tokens".to_string(),
            count(timings.prompt_tokens),
        ),
        (
            "completion_tokens".to_string(),
            count(timings.completion_tokens),
        ),
        ("total_tokens".to_string(), count(timings.total_tokens)),
    ])
}

/// The measurements of a reply.
pub fn timings_object(timings: &Timings) -> JsonValue {
    JsonValue::Object(vec![
        ("prefill_ms".to_string(), measure(timings.prefill_ms)),
        (
            "prefill_tokens_per_second".to_string(),
            measure(timings.prefill_tokens_per_second),
        ),
        ("decode_ms".to_string(), measure(timings.decode_ms)),
        (
            "decode_tokens_per_second".to_string(),
            measure(timings.decode_tokens_per_second),
        ),
        ("total_ms".to_string(), measure(timings.total_ms)),
    ])
}

/// A count that was measured, or `null`.
fn count(value: Option<u32>) -> JsonValue {
    match value {
        Some(value) => JsonValue::Number(value as f64),
        None => JsonValue::Null,
    }
}

/// A measurement that was taken, or `null`.
fn measure(value: Option<f64>) -> JsonValue {
    match value {
        Some(value) if value.is_finite() => JsonValue::Number(value),
        _ => JsonValue::Null,
    }
}

/// The body of a request, as a JSON value.
fn parse_body(body: &str) -> Result<JsonValue, String> {
    if body.trim().is_empty() {
        return Err("the request has no body".to_string());
    }
    qwen_sm89_runner::json::parse(body)
        .map_err(|e| format!("the body of the request is not valid JSON: {e}"))
}

/// A member of an object, when it is a string.
fn optional_string(value: &JsonValue, key: &str) -> Result<Option<String>, String> {
    match value.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(format!("the member {key:?} of the request is not a string")),
    }
}

/// A member of an object, when it is a number.
fn optional_f64(value: &JsonValue, key: &str) -> Result<Option<f64>, String> {
    match value.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Number(number)) => Ok(Some(*number)),
        Some(_) => Err(format!("the member {key:?} of the request is not a number")),
    }
}

/// A member of an object, when it is a number the sampler takes.
fn optional_f32(value: &JsonValue, key: &str) -> Result<Option<f32>, String> {
    Ok(optional_f64(value, key)?.map(|number| number as f32))
}

/// A member of an object, when it is a budget of tokens.
///
/// A whole number is a budget; -1 is no cap but the context window, as
/// llama.cpp writes it. Anything else is refused: a budget is a count of
/// tokens, and the only budget that is not a count is -1.
fn optional_budget(value: &JsonValue, key: &str) -> Result<Option<usize>, String> {
    let Some(number) = optional_f64(value, key)? else {
        return Ok(None);
    };
    if !number.is_finite() || number.fract() != 0.0 {
        return Err(format!(
            "the member {key:?} of the request is not a whole number of tokens"
        ));
    }
    if number == -1.0 {
        return Ok(Some(crate::runtime::UNTIL_CONTEXT_FULL));
    }
    if number < 0.0 {
        return Err(format!(
            "the member {key:?} of the request is negative, and -1 is the only budget that is \
             not a count"
        ));
    }
    if number > usize::MAX as f64 {
        return Err(format!(
            "the member {key:?} of the request is more tokens than this machine can count"
        ));
    }
    Ok(Some(number as usize))
}

/// A member of an object, when it is a whole number.
fn optional_u32(value: &JsonValue, key: &str) -> Result<Option<u32>, String> {
    match optional_f64(value, key)? {
        None => Ok(None),
        Some(number) if number < 0.0 => {
            Err(format!("the member {key:?} of the request is negative"))
        }
        Some(number) => Ok(Some(number as u32)),
    }
}

/// A member of an object, when it is a whole number.
fn optional_u64(value: &JsonValue, key: &str) -> Result<Option<u64>, String> {
    match optional_f64(value, key)? {
        None => Ok(None),
        Some(number) if number < 0.0 => {
            Err(format!("the member {key:?} of the request is negative"))
        }
        Some(number) => Ok(Some(number as u64)),
    }
}

/// A member of an object, when it is a boolean.
fn optional_bool(value: &JsonValue, key: &str) -> Result<Option<bool>, String> {
    match value.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(format!("the member {key:?} of the request is not a boolean")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chat_request_is_read() {
        let request = parse_chat_request(
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":8,
                "temperature":0.5,"top_p":0.9,"top_k":20,"seed":7,"stream":true}"#,
        )
        .expect("the request is read");
        assert_eq!(request.model.as_deref(), Some("m"));
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].role, Role::User);
        assert_eq!(request.messages[0].content, "hi");
        assert_eq!(request.max_tokens, Some(8));
        assert_eq!(request.temperature, Some(0.5));
        assert_eq!(request.top_p, Some(0.9));
        assert_eq!(request.top_k, Some(20));
        assert_eq!(request.seed, Some(7));
        assert!(request.stream);
    }

    #[test]
    fn a_request_without_messages_is_refused() {
        assert!(parse_chat_request(r#"{"model":"m"}"#).is_err());
        assert!(parse_chat_request(r#"{"messages":[]}"#).is_err());
        assert!(parse_chat_request(r#"{"messages":[{"content":"hi"}]}"#).is_err());
        assert!(parse_chat_request(r#"{"messages":[{"role":"user"}]}"#).is_err());
        assert!(parse_chat_request(r#"{"messages":[{"role":"tool","content":"x"}]}"#).is_err());
    }

    #[test]
    fn a_body_that_is_not_json_is_refused() {
        assert!(parse_chat_request("{not json").is_err());
        assert!(parse_chat_request("").is_err());
    }

    #[test]
    fn a_request_may_ask_for_no_cap_but_the_context_window() {
        let request = parse_chat_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}"#,
        )
        .expect("the request is read");
        assert_eq!(request.max_tokens, Some(crate::runtime::UNTIL_CONTEXT_FULL));

        let request =
            parse_completion_request(r#"{"prompt":"hi","max_tokens":-1}"#).expect("the request");
        assert_eq!(request.max_tokens, Some(crate::runtime::UNTIL_CONTEXT_FULL));
    }

    #[test]
    fn a_budget_that_is_not_a_whole_number_or_not_minus_one_is_refused() {
        for body in [
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-2}"#,
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":1.5}"#,
        ] {
            assert!(parse_chat_request(body).is_err(), "{body}");
        }
    }

    #[test]
    fn a_member_of_the_wrong_type_is_refused() {
        assert!(parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":"8"}"#).is_err());
        assert!(parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"stream":"yes"}"#).is_err());
        assert!(parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"model":7}"#).is_err());
    }

    #[test]
    fn a_number_that_was_not_measured_is_null() {
        let timings = Timings::default();
        let body = chat_completion("id", 1, "m", "hi", "", "stop", &timings);
        let value = qwen_sm89_runner::json::parse(&body).expect("the body is JSON");
        let usage = value.get("usage").expect("the body holds a usage");
        assert_eq!(usage.get("prompt_tokens"), Some(&JsonValue::Null));
        assert_eq!(
            usage.get("completion_tokens"),
            Some(&JsonValue::Null)
        );
        let timings = value.get("timings").expect("the body holds the timings");
        assert_eq!(timings.get("prefill_ms"), Some(&JsonValue::Null));
        assert_eq!(
            timings.get("decode_tokens_per_second"),
            Some(&JsonValue::Null)
        );
    }

    #[test]
    fn the_reasoning_of_a_reply_is_beside_the_content_and_never_inside_it() {
        let timings = Timings::default();
        let body = chat_completion(
            "id",
            1,
            "m",
            "Hello!",
            "the user greeted me",
            "stop",
            &timings,
        );
        let value = qwen_sm89_runner::json::parse(&body).expect("the body is JSON");
        let message = value
            .get("choices")
            .and_then(|choices| choices.as_array())
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("message"))
            .expect("the body holds the message");
        assert_eq!(message.get("content").and_then(|c| c.as_str()), Some("Hello!"));
        assert_eq!(
            message.get("reasoning_content").and_then(|c| c.as_str()),
            Some("the user greeted me"),
            "the reasoning is the field the other servers use"
        );
    }

    #[test]
    fn a_reply_without_reasoning_has_no_such_field() {
        let timings = Timings::default();
        let body = chat_completion("id", 1, "m", "Hello!", "", "stop", &timings);
        let value = qwen_sm89_runner::json::parse(&body).expect("the body is JSON");
        let message = value
            .get("choices")
            .and_then(|choices| choices.as_array())
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("message"))
            .expect("the body holds the message");
        assert_eq!(
            message.get("reasoning_content"),
            None,
            "a field that says nothing is not written"
        );
    }

    #[test]
    fn a_chunk_carries_the_reasoning_and_the_answer_apart() {
        let chunk = chat_chunk("id", 1, "m", Some("Hi"), Some("thinking"), None, None);
        let value = qwen_sm89_runner::json::parse(&chunk).expect("the chunk is JSON");
        let delta = value
            .get("choices")
            .and_then(|choices| choices.as_array())
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("delta"))
            .expect("the chunk holds a delta");
        assert_eq!(delta.get("content").and_then(|c| c.as_str()), Some("Hi"));
        assert_eq!(
            delta.get("reasoning_content").and_then(|c| c.as_str()),
            Some("thinking")
        );

        // A chunk that only reasons carries no content at all.
        let chunk = chat_chunk("id", 1, "m", Some(""), Some("more"), None, None);
        let value = qwen_sm89_runner::json::parse(&chunk).expect("the chunk is JSON");
        let delta = value
            .get("choices")
            .and_then(|choices| choices.as_array())
            .and_then(|choices| choices.first())
            .and_then(|choice| choice.get("delta"))
            .expect("the chunk holds a delta");
        assert_eq!(delta.get("content"), None, "no empty content is written");
        assert_eq!(
            delta.get("reasoning_content").and_then(|c| c.as_str()),
            Some("more")
        );
    }

    #[test]
    fn the_last_chunk_of_a_stream_carries_the_numbers() {
        let timings = Timings {
            prompt_tokens: Some(4),
            completion_tokens: Some(2),
            total_tokens: Some(6),
            ..Timings::default()
        };
        let chunk = chat_chunk("id", 1, "m", None, None, Some("stop"), Some(&timings));
        let value = qwen_sm89_runner::json::parse(&chunk).expect("the chunk is JSON");
        assert_eq!(
            value
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|c| c.first())
                .and_then(|c| c.get("finish_reason"))
                .and_then(|f| f.as_str()),
            Some("stop")
        );
        let usage = value.get("usage").expect("the chunk holds a usage");
        assert_eq!(usage.get("total_tokens").and_then(|t| t.as_f64()), Some(6.0));
    }
}
