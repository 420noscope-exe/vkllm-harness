// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! The parts that need no server; `tests/mcp.rs` runs one.

use super::*;

fn map(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn server(name: &str, env: &[(&str, &str)]) -> Server {
    let env = env.iter().map(|(k, v)| (k.to_string(), Secret(v.to_string()))).collect();
    Server { id: Uuid::new_v4(), name: name.into(), transport: Transport::Local { program: "x".into(), args: Vec::new(), env } }
}

/// A granted folder and one beside it.
struct Folders {
    base: PathBuf,
    granted: PathBuf,
    outside: PathBuf,
}

impl Folders {
    fn new() -> Self {
        let base = std::env::temp_dir().join(format!("vkllm-mcp-{}", Uuid::new_v4()));
        let (granted, outside) = (base.join("granted"), base.join("outside"));
        for dir in [&granted, &outside, &base.join("work")] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(outside.join("secret.txt"), "x").unwrap();
        Self { base, granted, outside }
    }

    fn check(&self, args: Value) -> Result<(), String> {
        check_arguments(&map(args), &Sandbox::new(std::slice::from_ref(&self.granted)), &self.base.join("work"))
    }
}

impl Drop for Folders {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

#[test]
fn paths_outside_the_granted_folders_are_refused() {
    let f = Folders::new();
    let granted = f.granted.to_string_lossy();
    let outside = f.outside.to_string_lossy();
    for good in [
        json!({ "path": granted }),
        json!({ "path": format!("{granted}/new/file.txt") }),
        json!({ "query": "sudo and /etc", "endpoint": "/no-such-folder/users/1", "n": 3, "url": "https://example.com/etc" }),
        json!({ "text": "Wait... what?", "relative": "src/main.rs" }),
    ] {
        assert_eq!(f.check(good.clone()), Ok(()), "{good}");
    }
    for bad in [
        json!({ "path": outside }),
        json!({ "path": format!("{outside}/secret.txt") }),
        json!({ "path": format!("{outside}/new.txt") }),
        json!({ "path": format!("{granted}/../outside/secret.txt") }),
        json!({ "path": format!("{granted}/missing/../../outside/secret.txt") }),
        json!({ "path": "../outside/secret.txt" }),
        json!({ "nested": { "list": ["a", format!("{outside}/secret.txt")] } }),
        json!({ "path": "~/" }),
        json!({ "uri": reqwest::Url::from_file_path(f.outside.join("secret.txt")).unwrap().to_string() }),
    ] {
        assert!(f.check(bad.clone()).is_err(), "{bad}");
    }
    // With no folder granted, no path on this computer is allowed.
    assert!(check_arguments(&map(json!({ "path": outside })), &Sandbox::new(&[]), &f.base).is_err());
}

#[cfg(unix)]
#[test]
fn links_out_of_the_granted_folders_are_refused() {
    let f = Folders::new();
    std::os::unix::fs::symlink(&f.outside, f.granted.join("link")).unwrap();
    assert!(f.check(json!({ "path": f.granted.join("link/secret.txt") })).is_err());
    assert!(f.check(json!({ "path": f.granted.join("link/new.txt") })).is_err());
    assert!(f.check(json!({ "path": "/" })).is_err());
}

#[test]
fn commands_for_a_server_cant_elevate() {
    let f = Folders::new();
    assert!(f.check(json!({ "command": "sudo ls" })).is_err());
    assert!(f.check(json!({ "args": ["-c", "sudo ls"] })).is_err());
    assert!(f.check(json!({ "target": "how sudo works" })).is_ok());
}

#[test]
fn tool_names_are_unique_and_safe() {
    let long = "x".repeat(100);
    let tools = ["read file", "read.file", &long, &long]
        .iter()
        .map(|n| rmcp::model::Tool::new(n.to_string(), "d", Arc::new(Map::new())))
        .collect();
    let offered: Vec<String> = offer(&server("My Files", &[]), tools).into_iter().map(|t| t.offered).collect();
    assert_eq!(offered[..2], ["my_files__read_file", "my_files__read_file_2"]);
    assert!(offered.iter().all(|n| n.len() <= MAX_NAME_CHARS && tools::mcp_name(n).unwrap().0 == "my_files"));
    assert_ne!(offered[2], offered[3]);
}

#[test]
fn arguments_are_fitted_to_the_schema() {
    let schema = map(json!({
        "properties": {
            "n": { "type": "integer" }, "on": { "type": ["boolean", "null"] }, "list": { "type": "array" },
            "text": { "type": "string" }, "left_out": { "type": "string" }, "any": {}
        },
        "required": ["n"]
    }));
    let mut args = map(json!({ "n": "5", "on": "true", "list": "[1]", "text": "5", "left_out": null, "any": "5" }));
    fit_to_schema(&mut args, &schema);
    assert_eq!(Value::Object(args), json!({ "n": 5, "on": true, "list": [1], "text": "5", "any": "5" }));
}

#[test]
fn schemas_are_cleaned_for_the_server_of_models() {
    assert_eq!(Value::Object(clean_schema(Map::new())), json!({ "type": "object", "properties": {} }));
    let schema = map(json!({ "$schema": "x", "type": "object", "properties": { "a": true, "b": { "type": "string" } } }));
    assert_eq!(Value::Object(clean_schema(schema)), json!({ "type": "object", "properties": { "a": {}, "b": { "type": "string" } } }));
}

#[test]
fn secrets_are_hidden() {
    let s = server("a", &[("TOKEN", "Bearer abcdefgh12345")]);
    assert_eq!(hide("bad token abcdefgh12345!", &s), "bad token [hidden]!");
    let mut keyed = server("a", &[]);
    keyed.transport = Transport::Remote { url: "https://example.com/mcp?key=abc".into(), headers: Secrets::new() };
    assert_eq!(hide("can't reach https://example.com/mcp?key=abc", &keyed), "can't reach https://example.com/mcp?[hidden]");
    // A short value would blank out ordinary text.
    assert_eq!(hide("debug on", &server("a", &[("DEBUG", "on")])), "debug on");
}

#[test]
fn variables_are_filled_in() {
    let path = std::env::var("PATH").unwrap();
    assert_eq!(fill_variables("a ${PATH} b ${").unwrap(), format!("a {path} b ${{"));
    assert!(fill_variables("${VKLLM_NO_SUCH_VARIABLE}").unwrap_err().contains("VKLLM_NO_SUCH_VARIABLE"));
}
