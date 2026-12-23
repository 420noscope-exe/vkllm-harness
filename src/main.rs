// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
// Hide the console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! vkllm harness: a desktop chat client for a vkllm (Ollama-compatible) server.

mod composer;
mod app;
mod selectable;

fn main() -> iced::Result {
    iced::application(app::App::boot, app::App::update, app::App::view)
        .title(app::App::title)
        .theme(app::App::theme)
        .subscription(app::App::subscription)
        .window_size(iced::Size::new(1200.0, 800.0))
        // App::update handles closing, so running commands are stopped first.
        .exit_on_close_request(false)
        .run()
}
