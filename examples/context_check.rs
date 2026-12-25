// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Checks the context meter and auto-compact against a real server, without
//! the UI: what the server says about a model's context window, the token
//! counts it reports after a reply, and a compaction summary.
//!
//! cargo run --example context_check -- [address] [text model]

use futures::StreamExt;
use std::time::Instant;
use vkllm_harness::api::{ReplyEvent, SessionMessage, Client, ModelKind};
use vkllm_harness::context;
use vkllm_harness::tools::{FunctionCall, ToolCall};

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let address = args.first().cloned().unwrap_or_else(|| "localhost:11434".into());
    let client = Client::new(&address);
    let model = match args.get(1) {
        Some(model) => model.clone(),
        None => {
            let models = client.list_models().await.expect("list models");
            models.into_iter().find(|m| m.kind == ModelKind::Text).expect("a text model").name
        }
    };
    let base = vkllm_harness::api::normalize_address(&address);
    let http = reqwest::Client::new();

    println!("== What the server says about {model}");
    let show: serde_json::Value =
        http.post(format!("{base}/api/show")).json(&serde_json::json!({ "model": model })).send().await.unwrap().json().await.unwrap_or_default();
    println!("  /api/show parameters: {:?}", show.get("parameters"));
    if let Some(info) = show.get("model_info").and_then(|i| i.as_object()) {
        for (key, value) in info.iter().filter(|(k, _)| k.contains("context")) {
            println!("  /api/show model_info {key}: {value}");
        }
    }
    println!("  context length before loading: {:?}", client.context_length(&model).await);

    println!("\n== Token counts after a reply");
    let mut history = vec![SessionMessage::user("Name three rivers in Europe, one line each.", vec![])];
    let (reply, usage) = session(&client, &model, history.clone()).await;
    println!("  reply: {}", reply.trim().replace('\n', " | "));
    println!("  usage: {usage:?}  (estimate for the request: {})", context::estimate_messages(&history));
    history.push(SessionMessage::assistant(reply));
    history.push(SessionMessage::user("Now one more river.", vec![]));
    let (_, usage) = session(&client, &model, history.clone()).await;
    println!(
        "  follow-up usage: {usage:?}  (estimate: {}; a prompt count far below it means the server left out cached tokens)",
        context::estimate_messages(&history)
    );
    let ps: serde_json::Value = http.get(format!("{base}/api/ps")).send().await.unwrap().json().await.unwrap_or_default();
    println!("  /api/ps: {ps}");
    println!("  context length while loaded: {:?}", client.context_length(&model).await);

    println!("\n== Compaction summary");
    let messages = agent_run();
    let length = client.context_length(&model).await.unwrap_or(8192);
    let upto = context::plan(&messages, None, length.min(4096)).expect("something to compact");
    let request = context::summary_request(&messages, None, upto, length as usize * 3 / 2);
    println!("  summarizing messages 1..{upto} of {}", messages.len());
    let started = Instant::now();
    match client.complete(&model, &request, client.context_length(&model).await).await {
        Ok(summary) => {
            let summary = context::clean_summary(&summary);
            println!("  ({:.1}s)\n{summary}", started.elapsed().as_secs_f32());
            let wire = context::wire_history(&messages, Some(&context::Compaction { summary, upto }));
            println!(
                "\n  wire history: {} messages instead of {}, about {} tokens instead of {}",
                wire.len(),
                messages.len(),
                context::estimate_messages(&wire),
                context::estimate_messages(&messages)
            );
        }
        Err(e) => println!("  error: {e}"),
    }
}

/// A made-up agent run: one request, then rounds of tool calls.
fn agent_run() -> Vec<SessionMessage> {
    let mut messages = vec![SessionMessage::user(
        "Convert the Vulkan tutorial's 'Drawing a triangle' chapter to Rust with the ash crate, in the folder \
         triangle/, and make sure it builds.",
        vec![],
    )];
    let steps = [
        ("cargo", "[\"new\", \"triangle\"]", "Created binary (application) `triangle` package"),
        ("cargo", "[\"add\", \"ash@0.38\", \"winit@0.30\"]", "Adding ash v0.38.0 to dependencies\nAdding winit v0.30.12"),
        ("cargo", "[\"build\"]", "error[E0432]: unresolved import `ash::extensions`\n --> src/main.rs:3:10"),
        ("cargo", "[\"build\"]", "warning: unused variable: `surface`\n    Finished `dev` profile in 41.2s"),
        ("cargo", "[\"run\"]", "Validation layers on. Window opened; drew 120 frames; exited cleanly."),
    ];
    for (i, (program, args, output)) in steps.iter().enumerate() {
        let mut call = SessionMessage::assistant(format!("Step {}: running {program} {args}.", i + 1));
        call.tool_calls.push(ToolCall {
            function: FunctionCall {
                name: "run_command".into(),
                arguments: serde_json::json!({ "program": program, "args": serde_json::from_str::<serde_json::Value>(args).unwrap() }),
            },
        });
        messages.push(call);
        messages.push(SessionMessage::tool_result("run_command", format!("{output}\n{}", "(build log) ".repeat(150))));
    }
    messages.push(SessionMessage::assistant("The triangle renders. Next I'll write the HTML pages."));
    messages
}

async fn session(client: &Client, model: &str, history: Vec<SessionMessage>) -> (String, Option<(u32, u32)>) {
    let mut text = String::new();
    let mut usage = None;
    let mut stream = Box::pin(client.stream_reply(model.to_string(), history, None));
    while let Some(event) = stream.next().await {
        match event {
            ReplyEvent::Delta(d) => text.push_str(&d),
            ReplyEvent::Usage { prompt, reply } => usage = Some((prompt, reply)),
            ReplyEvent::Error(e) => text.push_str(&format!("[error: {e}]")),
            _ => {}
        }
    }
    (text, usage)
}
