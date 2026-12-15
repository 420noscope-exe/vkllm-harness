// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! A command must not outlive the harness, even when the harness is killed
//! with SIGKILL and gets no chance to clean up.

#![cfg(unix)]

use serde_json::json;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use vkllm_harness::tools::{self, FunctionCall, Sandbox, ToolCall};

const HELPER: &str = "VKLLM_PARENT_DEATH_HELPER";

fn running(pattern: &str) -> bool {
    Command::new("pgrep").args(["-x", "-f", pattern]).output().is_ok_and(|o| o.status.success())
}

fn wait_until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    while !done() {
        if started.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    true
}

#[test]
fn commands_die_with_the_harness() {
    if let Some(dir) = std::env::var_os(HELPER) {
        // The stand-in harness: run a shell whose children outlive it.
        let sandbox = Sandbox::new(&[dir.into()]);
        let call = ToolCall {
            function: FunctionCall {
                name: "run_command".into(),
                arguments: json!({"program": "sh", "args": ["-c", "sleep 308.731 & sleep 309.731"]}),
            },
        };
        tools::execute(&call, &sandbox);
        return;
    }

    let dir = std::env::temp_dir().join(format!("vkllm-parent-death-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut helper = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "commands_die_with_the_harness", "--nocapture"])
        .env(HELPER, &dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert!(
        wait_until(Duration::from_secs(10), || running("sleep 308.731") && running("sleep 309.731")),
        "the helper never started its command"
    );
    helper.kill().unwrap(); // SIGKILL: no cleanup runs in the helper.
    helper.wait().unwrap();
    let gone = wait_until(Duration::from_secs(5), || !running("sleep 308.731") && !running("sleep 309.731"));
    if !gone {
        let _ = Command::new("pkill").args(["-x", "-f", "sleep 30[89].731"]).status();
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(gone, "processes the command started outlived the harness");
}
