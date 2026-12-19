// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! `stop_all_commands` stops every running command, so it gets a test
//! process of its own.

#![cfg(unix)]

use serde_json::json;
use std::time::{Duration, Instant};
use vkllm_harness::tools::{self, FunctionCall, Sandbox, ToolCall};

fn running(pattern: &str) -> bool {
    std::process::Command::new("pgrep").args(["-x", "-f", pattern]).output().is_ok_and(|o| o.status.success())
}

/// Waits up to a second for no process to match; orphans are reaped by
/// init a moment after they die.
fn gone(pattern: &str) -> bool {
    let started = Instant::now();
    while running(pattern) {
        if started.elapsed() > Duration::from_secs(1) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    true
}

#[test]
fn stop_all_commands_stops_running_ones() {
    let dir = std::env::temp_dir().join(format!("vkllm-stop-all-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sandbox = Sandbox::new(std::slice::from_ref(&dir));
    let worker = std::thread::spawn(move || {
        let call = ToolCall {
            function: FunctionCall {
                name: "run_command".into(),
                arguments: json!({"program": "sh", "args": ["-c", "sleep 306.731 & sleep 307.731"]}),
            },
        };
        tools::execute(&call, &sandbox)
    });
    let started = Instant::now();
    while !running("sleep 307.731") && started.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(20));
    }
    tools::stop_all_commands(Duration::from_secs(5));
    assert!(started.elapsed() < Duration::from_secs(8));
    let out = worker.join().unwrap();
    assert!(out.starts_with("Stopped by the user"), "{out}");
    assert!(gone("sleep 306.731") && gone("sleep 307.731"));
    let _ = std::fs::remove_dir_all(dir);
}
