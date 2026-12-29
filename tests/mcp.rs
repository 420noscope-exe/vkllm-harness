// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Runs real MCP servers: with `--serve`, this program is one itself. Its
//! `old` kind only knows the handshake from before the 2026-07-28 revision,
//! and its `new` kind only that revision.

use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use uuid::Uuid;
use vkllm_harness::mcp::client::{Manager, Tool};
use vkllm_harness::mcp::{Secret, Server, Transport};
use vkllm_harness::tools::{FunctionCall, ToolCall};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "--serve") {
        return serve(&args[1], &args[2..]);
    }
    if args.first().is_some_and(|a| a == "--broken") {
        eprintln!("no config for token-123456");
        std::process::exit(3);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    runtime.block_on(async {
        for kind in ["old", "new"] {
            uses_a_server(kind).await;
        }
        restarts_a_server_that_died().await;
        explains_what_went_wrong().await;
        stops_with_the_other_commands().await;
    });
    println!("mcp: all passed");
}

/// Answers one JSON-RPC message per line.
fn serve(kind: &str, folders: &[String]) {
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let Some(id) = request.get("id") else {
            continue;
        };
        let modern = kind == "new";
        let text = |text: String| json!({ "content": [{ "type": "text", "text": text }], "isError": false });
        let args = &request["params"]["arguments"];
        let tools = ["echo", "about", "fail", "exit"].map(|name| {
            let properties = json!({ "path": { "type": "string" }, "n": { "type": "integer" } });
            json!({ "name": name, "description": name, "inputSchema": { "type": "object", "properties": properties } })
        });
        let mut result = match request["method"].as_str().unwrap() {
            "initialize" if !modern => json!({
                "protocolVersion": "2025-06-18", "capabilities": { "tools": {} }, "serverInfo": { "name": "t", "version": "1" }
            }),
            "server/discover" if modern => json!({
                "supportedVersions": ["2026-07-28"], "capabilities": { "tools": {} }, "ttlMs": 0, "cacheScope": "private"
            }),
            "tools/list" => json!({
                "ttlMs": 0, "cacheScope": "private",
                "tools": tools
            }),
            "tools/call" => match request["params"]["name"].as_str().unwrap() {
                "echo" => text(args.to_string()),
                "about" => text(
                    json!({
                        "pid": std::process::id(), "folders": folders, "dir": std::env::current_dir().unwrap(),
                        "env": std::env::vars().map(|(k, _)| k).collect::<Vec<_>>(), "token": std::env::var("TOKEN").ok(),
                    })
                    .to_string(),
                ),
                "fail" => json!({ "content": [{ "type": "text", "text": "it broke" }], "isError": true }),
                _ => std::process::exit(0),
            },
            _ => Value::Null,
        };
        let reply = if result.is_null() {
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": -32601, "message": "Method not found" } })
        } else {
            if modern {
                result["resultType"] = json!("complete");
            }
            json!({ "jsonrpc": "2.0", "id": id, "result": result })
        };
        let mut out = std::io::stdout().lock();
        writeln!(out, "{reply}").unwrap();
        out.flush().unwrap();
    }
}

struct Fixture {
    manager: Manager,
    base: PathBuf,
    folder: PathBuf,
    scope: Uuid,
}

impl Fixture {
    fn new() -> Self {
        let base = std::env::temp_dir().join(format!("vkllm-mcp-{}", Uuid::new_v4()));
        std::fs::create_dir_all(base.join("granted")).unwrap();
        // The harness compares resolved paths; macOS's temp folder is a link.
        let base = std::fs::canonicalize(base).unwrap();
        let base = PathBuf::from(base.to_string_lossy().trim_start_matches(r"\\?\"));
        Self { manager: Manager::new(base.join("work")), folder: base.join("granted"), base, scope: Uuid::new_v4() }
    }

    async fn tools(&self, server: &Server) -> Result<Vec<Tool>, String> {
        let mut all = self.manager.prepare(self.scope, vec![server.clone()], vec![self.folder.clone()]).await;
        all.remove(0).1
    }

    async fn call(&self, server: &Server, tools: &[Tool], name: &str, arguments: Value) -> String {
        let tool = tools.iter().find(|t| t.name == name).unwrap().clone();
        let call = ToolCall { function: FunctionCall::new(tool.offered.clone(), arguments) };
        self.manager.call(self.scope, server.clone(), vec![self.folder.clone()], tool, call).await
    }

    async fn about(&self, server: &Server, tools: &[Tool]) -> Value {
        serde_json::from_str(&self.call(server, tools, "about", json!({})).await).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.manager.close_all();
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

fn server(args: &[&str]) -> Server {
    let transport = Transport::Local {
        program: std::env::current_exe().unwrap().to_string_lossy().into_owned(),
        args: args.iter().map(|a| a.to_string()).collect(),
        env: [("TOKEN".to_string(), Secret("token-123456".into()))].into(),
    };
    Server { id: Uuid::new_v4(), name: "Test server".into(), transport }
}

#[cfg(target_os = "linux")]
async fn wait_until(what: &str, done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(8), "{what}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[cfg(target_os = "linux")]
fn runs(pid: &Value) -> bool {
    std::path::Path::new(&format!("/proc/{pid}")).exists()
}

async fn uses_a_server(kind: &str) {
    let f = Fixture::new();
    let server = server(&["--serve", kind, "{folders}"]);
    let started = Instant::now();
    let tools = f.tools(&server).await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(8), "{kind} took {:?}", started.elapsed());
    assert_eq!(tools[0].offered, "test_server__echo");

    // Arguments arrive as the tool wants them.
    let echoed = f.call(&server, &tools, "echo", json!({ "n": "5", "input": { "properties": { "a": 1 } } })).await;
    assert_eq!(serde_json::from_str::<Value>(&echoed).unwrap(), json!({ "n": 5, "input": { "properties": { "a": 1 } } }));
    let inside = f.call(&server, &tools, "echo", json!({ "path": f.folder })).await;
    assert!(inside.contains("granted"), "{inside}");
    let outside = f.call(&server, &tools, "echo", json!({ "path": f.base })).await;
    assert!(outside.starts_with("Error: Access denied"), "{outside}");
    assert_eq!(f.call(&server, &tools, "fail", json!({})).await, "Error: it broke");

    let about = f.about(&server, &tools).await;
    assert_eq!(about["folders"], json!([f.folder]));
    // Not a granted folder, where a model could leave code for it to load.
    assert!(about["dir"].as_str().unwrap().contains("work"), "{about}");
    // It got its token, but the model never sees it.
    assert_eq!(about["token"], json!("[hidden]"));
    let env = about["env"].as_array().unwrap();
    assert!(env.contains(&json!("PATH")) && !env.iter().any(|n| n.as_str().unwrap().starts_with("CARGO")), "{about}");

    // The same program goes on for the next message, and ends when the
    // server is turned off.
    let tools = f.tools(&server).await.unwrap();
    assert_eq!(f.about(&server, &tools).await["pid"], about["pid"]);
    f.manager.close(f.scope, server.id);
    #[cfg(target_os = "linux")]
    wait_until("the server ends when it is turned off", || !runs(&about["pid"])).await;
    println!("mcp: uses_a_server({kind}) passed");
}

async fn restarts_a_server_that_died() {
    let f = Fixture::new();
    let server = server(&["--serve", "old"]);
    let tools = f.tools(&server).await.unwrap();
    let first = f.about(&server, &tools).await;
    let result = f.call(&server, &tools, "exit", json!({})).await;
    assert!(result.starts_with("Error: "), "{result}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_ne!(f.about(&server, &tools).await["pid"], first["pid"]);
    println!("mcp: restarts_a_server_that_died passed");
}

async fn explains_what_went_wrong() {
    let f = Fixture::new();
    let error = f.tools(&server(&["--broken"])).await.unwrap_err();
    assert!(error.contains("no config for [hidden]"), "{error}");

    let mut missing = server(&[]);
    missing.transport = Transport::Local { program: "vkllm-no-such-program".into(), args: Vec::new(), env: Default::default() };
    let error = f.tools(&missing).await.unwrap_err();
    assert!(error.contains("wasn't found"), "{error}");

    // The file can be edited by hand, so this is checked again.
    missing.transport = Transport::Local { program: "sudo".into(), args: vec!["ls".into()], env: Default::default() };
    let error = f.tools(&missing).await.unwrap_err();
    assert!(error.contains("administrator or root"), "{error}");

    let no_folder = f.manager.prepare(f.scope, vec![server(&["--serve", "old", "{folders}"])], Vec::new()).await;
    assert!(no_folder[0].1.as_ref().unwrap_err().contains("folder"));
    println!("mcp: explains_what_went_wrong passed");
}

/// Closing the app stops commands and servers alike. Last, since it stops
/// every program.
async fn stops_with_the_other_commands() {
    let f = Fixture::new();
    let server = server(&["--serve", "old"]);
    let tools = f.tools(&server).await.unwrap();
    let about = f.about(&server, &tools).await;
    tokio::task::spawn_blocking(|| vkllm_harness::tools::stop_all_commands(Duration::from_secs(5))).await.unwrap();
    #[cfg(target_os = "linux")]
    assert!(!runs(&about["pid"]));
    let _ = about;
    println!("mcp: stops_with_the_other_commands passed");
}
