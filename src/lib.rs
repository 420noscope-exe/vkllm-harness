// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! The parts of the vkllm harness that don't depend on the UI: the server
//! client, saved sessions, attachments, the model's tools and web fetching.

pub mod api;
pub mod attach;
pub mod sampling;
pub mod context;
pub mod mcp;
pub mod project;
pub mod store;
pub mod tools;
pub mod search;
pub mod web;
