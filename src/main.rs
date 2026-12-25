// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
// Hide the console window on Windows release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! vkllm harness: a desktop app for working with models on a vkllm (Ollama-compatible) server.

mod composer;
mod app;
mod selectable;
mod theme;

fn main() -> iced::Result {
    let app = iced::application(app::App::boot, app::App::update, app::App::view);
    theme::FONT_FILES
        .into_iter()
        .fold(app, |app, font| app.font(font))
        .default_font(theme::SANS)
        .title(app::App::title)
        .theme(app::App::theme)
        .subscription(app::App::subscription)
        .window_size(iced::Size::new(1200.0, 800.0))
        // App::update handles closing, so running commands are stopped first.
        .exit_on_close_request(false)
        .run()
}
