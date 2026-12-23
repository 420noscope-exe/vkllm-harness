// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Per-model request options for `/api/chat`: the sampling values each
//! model's vendor recommends, and a context size large enough for long
//! sessions with tool results.

use serde_json::{Map, Value};

/// Context window, in tokens, asked for on every request. The server
/// otherwise loads models with 32,768, which long tool loops outgrow.
pub const CONTEXT_TOKENS: u64 = 131_072;

/// The vendor-recommended sampling options for `model`, or an empty map
/// when the model isn't one we know (the server's defaults then apply).
///
/// Sources:
/// - Gemma 4: temperature 1.0, top_p 0.95, top_k 64, from the Gemma 4 model
///   card (ai.google.dev/gemma/docs/core/model_card_4).
/// - Nemotron 3.5: temperature 1.0, top_p 0.95, from the NVIDIA Nemotron 3.5
///   Lightning model card on Hugging Face.
/// - Qwen4: temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty
///   0, the thinking-mode values from the Qwen/Qwen4-35B-A3B model card on
///   Hugging Face (the harness leaves thinking on).
pub fn sampling_options(model: &str) -> Map<String, Value> {
    let name = model.to_lowercase();
    let name = name.rsplit('/').next().unwrap_or(&name);
    let family = name.split(':').next().unwrap_or(name);
    let values: &[(&str, f64)] = if family.starts_with("gemma4") {
        &[("temperature", 1.0), ("top_p", 0.95), ("top_k", 64.0)]
    } else if family.starts_with("nemotron-3.5") || family.contains("nemotron") {
        &[("temperature", 1.0), ("top_p", 0.95)]
    } else if family.starts_with("qwen4") {
        &[
            ("temperature", 1.0),
            ("top_p", 0.95),
            ("top_k", 20.0),
            ("min_p", 0.0),
            ("presence_penalty", 0.0),
        ]
    } else {
        &[]
    };
    values
        .iter()
        .map(|&(key, value)| {
            // top_k is an integer on the server; send it as one.
            let value = if key == "top_k" { Value::from(value as u64) } else { Value::from(value) };
            (key.to_string(), value)
        })
        .collect()
}

/// The full `options` object for a request: sampling values, the
/// context size and, with tools on, the stop string that ends Gemma's
/// made-up tool results.
pub fn request_options(model: &str, tools: bool) -> Value {
    let mut options = sampling_options(model);
    options.insert("num_ctx".into(), CONTEXT_TOKENS.into());
    if tools {
        options.insert("stop".into(), serde_json::json!(["<|tool_response>"]));
    }
    Value::Object(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn gemma4_gets_its_card_values() {
        assert_eq!(
            request_options("gemma4:26b", false),
            json!({ "temperature": 1.0, "top_p": 0.95, "top_k": 64, "num_ctx": CONTEXT_TOKENS })
        );
    }

    #[test]
    fn nemotron_gets_its_card_values() {
        let expected = json!({ "temperature": 1.0, "top_p": 0.95, "num_ctx": CONTEXT_TOKENS });
        assert_eq!(request_options("nemotron-3.5-lightning", false), expected);
        assert_eq!(request_options("nemotron-3.5-lightning:latest", false), expected);
    }

    #[test]
    fn qwen4_gets_thinking_mode_values() {
        assert_eq!(
            request_options("qwen4:35b-a3b", false),
            json!({
                "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 0.0, "num_ctx": CONTEXT_TOKENS
            })
        );
    }

    #[test]
    fn unknown_models_only_get_the_context_size() {
        assert_eq!(request_options("llama3:8b", false), json!({ "num_ctx": CONTEXT_TOKENS }));
        assert!(sampling_options("qwen3.6:35b").is_empty());
    }

    #[test]
    fn namespace_and_case_are_ignored() {
        assert_eq!(sampling_options("someone/Gemma4:E4B"), sampling_options("gemma4:26b"));
    }

    #[test]
    fn stop_is_merged_when_tools_are_on() {
        let options = request_options("gemma4:26b", true);
        assert_eq!(options["stop"], json!(["<|tool_response>"]));
        assert_eq!(options["top_k"], json!(64));
        assert_eq!(options["num_ctx"], json!(CONTEXT_TOKENS));
        assert!(request_options("gemma4:26b", false).get("stop").is_none());
    }
}
