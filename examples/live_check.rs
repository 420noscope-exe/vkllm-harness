// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Checks the harness's server code against a real vkllm server, without
//! the UI: model list, a streamed reply, the tool loop in a temporary folder,
//! web fetching and image generation.
//!
//! cargo run --example live_check -- [address] [text model] [image model]

use futures::StreamExt;
use std::time::Instant;
use vkllm_harness::api::{ReplyEvent, SessionMessage, Client, ImageOptions, ModelKind};
use vkllm_harness::tools::{self, Abilities, Sandbox};
use vkllm_harness::{search, web};

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let address = args.first().cloned().unwrap_or_else(|| "localhost:11434".into());
    let client = Client::new(&address);

    println!("== Models at {address}");
    let models = client.list_models().await.expect("list models");
    for m in &models {
        println!("  {:?}\t{}", m.kind, m.name);
    }
    let text_model = args.get(1).cloned().unwrap_or_else(|| {
        models.iter().find(|m| m.kind == ModelKind::Text).expect("a text model").name.clone()
    });
    // "none" skips the image step.
    let image_model = match args.get(2).map(String::as_str) {
        Some("none") => None,
        Some(name) => Some(name.to_string()),
        None => models.iter().find(|m| m.kind == ModelKind::Image).map(|m| m.name.clone()),
    };

    println!("\n== Streamed reply with {text_model}");
    let started = Instant::now();
    let (reply, _) = run(&client, &text_model, vec![SessionMessage::user("Reply with a markdown list of three fruits.", vec![])], None).await;
    println!("{reply}\n  ({:.1}s)", started.elapsed().as_secs_f32());

    println!("\n== Tool loop with {text_model}");
    let folder = std::env::temp_dir().join(format!("vkllm-live-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("hello.txt"), "The secret word is pineapple.\n").unwrap();
    let folders = vec![folder.clone()];
    let sandbox = Sandbox::new(&folders);
    tool_loop(
        &client,
        &text_model,
        "List the files in the folder, read hello.txt, then run the program `echo` with the argument `tools work` \
         and finally tell me the secret word and what the command printed.",
        Abilities { folders: true, ..Abilities::NONE },
        &folders,
        &sandbox,
    )
    .await;

    println!("\n== Commands with {text_model}");
    tool_loop(
        &client,
        &text_model,
        "Make a new Rust project called tic_tac_toe here with cargo, show me cargo's version, then list the folder \
         with ls -F and tell me what is in it.",
        Abilities { folders: true, ..Abilities::NONE },
        &folders,
        &sandbox,
    )
    .await;

    println!("\n== Web fetch with {text_model}");
    tool_loop(
        &client,
        &text_model,
        "Use fetch_url to read https://example.com and tell me the page's main heading.",
        Abilities { web: true, ..Abilities::NONE },
        &[],
        &sandbox,
    )
    .await;
    let fetch = |url: &str| {
        let call = tools::ToolCall {
            function: tools::FunctionCall { name: "fetch_url".into(), arguments: serde_json::json!({ "url": url }) },
        };
        async move { tools::fetch_url(&call).await }
    };
    for url in ["http://192.168.0.10:11434/api/tags", "http://localhost:11434/"] {
        println!("  model fetch {url} -> {}", fetch(url).await.lines().next().unwrap_or(""));
    }
    match web::fetch("https://www.rust-lang.org", web::Requester::User).await {
        Ok(page) => println!(
            "  user fetch rust-lang.org -> title {:?}, {} chars of Markdown, starts: {}",
            page.title,
            page.text.len(),
            page.text.lines().find(|l| !l.trim().is_empty()).unwrap_or("")
        ),
        Err(e) => println!("  user fetch rust-lang.org -> error: {e}"),
    }

    let searcher = searcher();
    println!("\n== Sift at {} ({:?} reads)", searcher.address(), searcher.read_mode());
    match searcher.health().await {
        Ok(version) => {
            println!("  Sift {version} answered");
            for query in ["iced text_editor", "ash vkCreateInstance", "iced markdown"] {
                match searcher.search(query, 3).await {
                    Ok(r) => println!("  search {query:?} -> {} hit(s): {}", r.total, r.results.iter().map(|h| h.url.as_str()).collect::<Vec<_>>().join(", ")),
                    Err(e) => println!("  search {query:?} -> error: {e}"),
                }
            }
            tool_loop(
                &client,
                &text_model,
                "Using web_search, find out how to create a read-only text editor in iced 0.14 and which docs page \
                 describes it. Answer briefly and give the URL.",
                Abilities { search: true, ..Abilities::NONE },
                &[],
                &sandbox,
            )
            .await;
        }
        Err(e) => println!("  skipped: {e}"),
    }

    println!("\n== Guard checks");
    let check = |name: &str, args: serde_json::Value| {
        let call = tools::ToolCall { function: tools::FunctionCall { name: name.into(), arguments: args } };
        println!("  {} -> {}", call.summary(), tools::execute(&call, &sandbox).lines().next().unwrap_or(""));
    };
    check("run_command", serde_json::json!({"program": "sudo", "args": ["ls"]}));
    check("run_command", serde_json::json!({"program": "sh", "args": ["-c", "sudo id"]}));
    check("read_file", serde_json::json!({"path": "/etc/hostname"}));
    check("run_command", serde_json::json!({"program": "ls", "working_dir": "/"}));
    check("run_command", serde_json::json!({"program": "id", "args": ["-u"]}));
    let _ = std::fs::remove_dir_all(&folder);

    if let Some(image_model) = image_model {
        println!("\n== Image with {image_model} (512x512, 4 steps)");
        let started = Instant::now();
        let options = ImageOptions { width: Some(512), height: Some(512), steps: Some(4) };
        let mut stream = Box::pin(client.generate_image(image_model, "a lighthouse at dusk".into(), options));
        while let Some(event) = stream.next().await {
            match event {
                ReplyEvent::ImageProgress { completed, total } => println!("  step {completed}/{total}"),
                ReplyEvent::Image(data) => {
                    use base64::Engine;
                    let bytes = base64::engine::general_purpose::STANDARD.decode(data).unwrap();
                    std::fs::write("target/live_check.png", &bytes).unwrap();
                    println!("  saved target/live_check.png ({} bytes)", bytes.len());
                }
                ReplyEvent::Error(e) => println!("  error: {e}"),
                ReplyEvent::Done => println!("  done ({:.1}s)", started.elapsed().as_secs_f32()),
                _ => {}
            }
        }
    }
}

/// The Sift client: $LSEARCH_ADDRESS (else the default address), reading
/// live pages when $LSEARCH_READ is "live".
fn searcher() -> search::Client {
    let address = std::env::var("LSEARCH_ADDRESS").unwrap_or_else(|_| search::DEFAULT_ADDRESS.to_string());
    let mode = match std::env::var("LSEARCH_READ").as_deref() {
        Ok("live") => search::ReadMode::Live,
        _ => search::ReadMode::Stored,
    };
    let domains = std::env::var("LSEARCH_LOCAL").unwrap_or_else(|_| web::DEFAULT_LOCAL_DOMAINS.join(","));
    search::Client::new(&address).with_read_mode(mode).with_local_domains(web::parse_domains(&domains))
}

async fn tool_loop(
    client: &Client,
    text_model: &str,
    prompt: &str,
    abilities: Abilities,
    folders: &[std::path::PathBuf],
    sandbox: &Sandbox,
) {
    let mut history = vec![SessionMessage::user(prompt, vec![])];
    for round in 1..=10 {
        let tools_spec = Some((tools::system_prompt(folders, abilities.web, abilities.search), tools::definitions(abilities)));
        let (reply, mut calls) = run(client, text_model, history.clone(), tools_spec).await;
        let mut reply = reply;
        if tools::has_gemma_markers(&reply) {
            let (text, mut parsed, cut) = tools::parse_gemma_reply(&reply);
            println!("  (recovered {} Gemma-style tool call(s), made-up results cut: {cut})", parsed.len());
            parsed.append(&mut calls);
            reply = text;
            calls = parsed;
        } else if calls.is_empty() && tools::has_text_tool_calls(&reply) {
            let (text, parsed) = tools::parse_text_tool_calls(&reply);
            println!("  (recovered {} tool call(s) written as text)", parsed.len());
            reply = text;
            calls = parsed;
        }
        let mut assistant = SessionMessage::assistant(reply.clone());
        assistant.tool_calls = calls.clone();
        history.push(assistant);
        if calls.is_empty() {
            println!("  final answer (round {round}): {reply}");
            break;
        }
        for call in calls {
            let output = if call.function.name == "fetch_url" {
                tools::fetch_url(&call).await
            } else if matches!(call.function.name.as_str(), "web_search" | "read_search_result") {
                tools::search(&call, &searcher()).await
            } else {
                tools::execute(&call, sandbox)
            };
            println!("  {} -> {}", call.summary(), output.lines().take(4).collect::<Vec<_>>().join(" | "));
            history.push(SessionMessage::tool_result(call.function.name.clone(), output));
        }
    }

}

async fn run(
    client: &Client,
    model: &str,
    history: Vec<SessionMessage>,
    tools: Option<(String, serde_json::Value)>,
) -> (String, Vec<tools::ToolCall>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut stream = Box::pin(client.stream_reply(model.to_string(), history, tools));
    while let Some(event) = stream.next().await {
        match event {
            ReplyEvent::Delta(d) => text.push_str(&d),
            ReplyEvent::ToolCalls(c) => calls.extend(c),
            ReplyEvent::Error(e) => {
                text.push_str(&format!("[error: {e}]"));
            }
            _ => {}
        }
    }
    (text, calls)
}
