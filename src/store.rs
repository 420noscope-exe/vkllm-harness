// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Saving settings and chats to disk as JSON.
//!
//! Settings live in the platform config dir and each chat is one file in the
//! platform data dir (on Linux, `~/.config/vkllm-harness` and
//! `~/.local/share/vkllm-harness/sessions`).

use crate::api::ChatMessage;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use uuid::Uuid;

pub const DEFAULT_ADDRESS: &str = "http://localhost:11434";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub server_address: String,
    /// The local-search (`lsearch`) server used by the `web_search` tool.
    #[serde(default = "default_search_address")]
    pub search_address: String,
    /// Whether `read_search_result` reads lsearch's stored copy or the live
    /// page.
    #[serde(default)]
    pub search_read: crate::search::ReadMode,
    /// Domains on the user's network: indexed pages there may be read live.
    #[serde(default = "default_local_domains")]
    pub local_domains: Vec<String>,
    /// Most model-tool-model rounds one message may trigger; `None` means
    /// no limit.
    #[serde(default = "default_tool_round_limit")]
    pub tool_round_limit: Option<u32>,
}

/// The tool round limit new settings start with.
pub const DEFAULT_TOOL_ROUND_LIMIT: u32 = 25;

fn default_tool_round_limit() -> Option<u32> {
    Some(DEFAULT_TOOL_ROUND_LIMIT)
}

fn default_local_domains() -> Vec<String> {
    crate::web::DEFAULT_LOCAL_DOMAINS.iter().map(|d| d.to_string()).collect()
}

fn default_search_address() -> String {
    crate::search::DEFAULT_ADDRESS.to_string()
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            server_address: DEFAULT_ADDRESS.to_string(),
            search_address: default_search_address(),
            search_read: Default::default(),
            local_domains: default_local_domains(),
            tool_round_limit: default_tool_round_limit(),
        }
    }
}

/// A saved chat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: Uuid,
    pub title: String,
    pub model: String,
    pub created: DateTime<Utc>,
    pub updated: DateTime<Utc>,
    pub messages: Vec<ChatMessage>,
    /// Folders this chat may work in. Granted folders stay until removed in
    /// the chat settings pane; `tools::Sandbox` enforces them.
    #[serde(default)]
    pub allowed_folders: Vec<PathBuf>,
    /// Ask the user before the model runs a command or writes a file.
    #[serde(default = "yes")]
    pub ask_before_running: bool,
    /// Let the model fetch public web pages. Off for new chats.
    #[serde(default)]
    pub web_access: bool,
    /// Let the model search the local index. On for new chats: searches only
    /// go to the search server in Settings.
    #[serde(default = "yes")]
    pub search_access: bool,
    /// Width and height for image models; `None` uses the server default.
    #[serde(default)]
    pub image_size: Option<(u32, u32)>,
    /// Step count for image models; `None` uses the server default.
    #[serde(default)]
    pub image_steps: Option<u32>,
    /// Older messages the model now sees only as a summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<crate::context::Compaction>,
    /// The server's token count after the last reply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_usage: Option<crate::context::Usage>,
    /// The model's context window, last time the server reported it. The
    /// server only reports it while the model is loaded, so it is kept for
    /// the next time the chat is opened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
}

fn yes() -> bool {
    true
}

impl Session {
    pub fn new(model: String, first_prompt: &str) -> Self {
        let now = Utc::now();
        Self {
            id: Uuid::new_v4(),
            title: title_from(first_prompt),
            model,
            created: now,
            updated: now,
            messages: Vec::new(),
            allowed_folders: Vec::new(),
            ask_before_running: true,
            web_access: false,
            search_access: true,
            image_size: None,
            image_steps: None,
            compaction: None,
            context_usage: None,
            context_window: None,
        }
    }
}

fn title_from(prompt: &str) -> String {
    let line = prompt.lines().find(|l| !l.trim().is_empty()).unwrap_or("New chat").trim();
    let mut title: String = line.chars().take(40).collect();
    if line.chars().count() > 40 {
        title.push('…');
    }
    title
}

#[derive(Debug, Clone)]
pub struct Store {
    config_dir: PathBuf,
    sessions_dir: PathBuf,
}

impl Store {
    /// Uses the platform directories, or `VKLLM_HARNESS_HOME` when set (handy
    /// for testing).
    pub fn open() -> Self {
        if let Some(home) = std::env::var_os("VKLLM_HARNESS_HOME") {
            let home = PathBuf::from(home);
            return Self::at(home.join("config"), home.join("sessions"));
        }
        match directories::ProjectDirs::from("", "", "vkllm-harness") {
            Some(dirs) => Self::at(dirs.config_dir().to_path_buf(), dirs.data_dir().join("sessions")),
            None => Self::at(PathBuf::from(".vkllm-harness"), PathBuf::from(".vkllm-harness/sessions")),
        }
    }

    pub fn at(config_dir: PathBuf, sessions_dir: PathBuf) -> Self {
        Self { config_dir, sessions_dir }
    }

    pub fn load_settings(&self) -> Settings {
        std::fs::read_to_string(self.config_dir.join("settings.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_settings(&self, settings: &Settings) -> Result<(), String> {
        write_json(&self.config_dir.join("settings.json"), settings)
    }

    /// Loads every saved chat, newest first. Unreadable files are skipped.
    pub fn load_sessions(&self) -> Vec<Session> {
        let Ok(entries) = std::fs::read_dir(&self.sessions_dir) else {
            return Vec::new();
        };
        let mut sessions: Vec<Session> = entries
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| std::fs::read_to_string(e.path()).ok())
            .filter_map(|s| serde_json::from_str(&s).ok())
            .collect();
        sessions.sort_by_key(|s: &Session| std::cmp::Reverse(s.updated));
        sessions
    }

    pub fn save_session(&self, session: &Session) -> Result<(), String> {
        write_json(&self.session_path(session.id), session)
    }

    pub fn delete_session(&self, id: Uuid) -> Result<(), String> {
        match std::fs::remove_file(self.session_path(id)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        }
    }

    fn session_path(&self, id: Uuid) -> PathBuf {
        self.sessions_dir.join(format!("{id}.json"))
    }
}

/// Writes to a temp file and renames it, so a crash never leaves half a file.
fn write_json<T: Serialize>(path: &PathBuf, value: &T) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    }
    let json = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("Could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("Could not save {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_round_trip() {
        let dir = std::env::temp_dir().join(format!("vkllm-test-{}", Uuid::new_v4()));
        let store = Store::at(dir.join("c"), dir.join("s"));
        let mut session = Session::new("llama3".into(), "Hello there\nsecond line");
        session.messages.push(ChatMessage::user("Hello there", Vec::new()));
        store.save_session(&session).unwrap();
        let loaded = store.load_sessions();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].title, "Hello there");
        assert_eq!(loaded[0].messages.len(), 1);
        store.delete_session(session.id).unwrap();
        assert!(store.load_sessions().is_empty());

        store.save_settings(&Settings { server_address: "box:1".into(), ..Settings::default() }).unwrap();
        assert_eq!(store.load_settings().server_address, "box:1");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn long_titles_are_cut() {
        let title = title_from(&"x".repeat(100));
        assert_eq!(title.chars().count(), 41);
    }
}
