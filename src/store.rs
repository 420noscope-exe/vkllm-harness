// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Saving settings and sessions to disk as JSON.
//!
//! Settings live in the platform config dir and each session is one file in the
//! platform data dir (on Linux, `~/.config/vkllm-harness` and
//! `~/.local/share/vkllm-harness/sessions`). Each project is a folder in
//! `projects` beside that, holding `project.json`, `project_memory.md` and a
//! `sessions` folder with the orchestrator's and the agents' sessions.

use crate::api::SessionMessage;
use crate::project::{Link, Project};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use uuid::Uuid;

pub const DEFAULT_ADDRESS: &str = "http://localhost:11434";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub server_address: String,
    /// The Sift server used by the `web_search` tool.
    #[serde(default = "default_search_address")]
    pub search_address: String,
    /// Whether `read_search_result` reads Sift's stored copy or the live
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

/// A saved session.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: Uuid,
    pub title: String,
    pub model: String,
    pub created: DateTime<Utc>,
    pub updated: DateTime<Utc>,
    pub messages: Vec<SessionMessage>,
    /// Folders this session may work in. Granted folders stay until removed in
    /// the session settings pane; `tools::Sandbox` enforces them.
    #[serde(default)]
    pub allowed_folders: Vec<PathBuf>,
    /// Ask the user before the model runs a command or writes a file.
    #[serde(default = "yes")]
    pub ask_before_running: bool,
    /// Let the model fetch public web pages. Off for new sessions.
    #[serde(default)]
    pub web_access: bool,
    /// Let the model search the Sift index. On for new sessions: searches only
    /// go to the Sift server in Settings.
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
    /// the next time the session is opened.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    /// The project this session belongs to; `None` for an Agent Session. In a
    /// project, the model, folders and permissions above are copies of the
    /// project's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<Link>,
    /// Messages waiting until the model can read them: sent while it was
    /// busy, or reports that came in while the project was paused.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inbox: Vec<SessionMessage>,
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
            project: None,
            inbox: Vec::new(),
        }
    }
}

fn title_from(prompt: &str) -> String {
    let line = prompt.lines().find(|l| !l.trim().is_empty()).unwrap_or("New session").trim();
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
    projects_dir: PathBuf,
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
        // Beside the sessions rather than among them: versions without projects
        // would list a project's sessions as ordinary ones.
        let projects_dir = sessions_dir.with_file_name("projects");
        Self { config_dir, sessions_dir, projects_dir }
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

    /// Loads every saved session, newest first. Unreadable files are skipped.
    pub fn load_sessions(&self) -> Vec<Session> {
        load_sessions_in(&self.sessions_dir)
    }

    /// Loads every project, newest first, each with its sessions.
    pub fn load_projects(&self) -> Vec<(Project, Vec<Session>)> {
        let Ok(entries) = std::fs::read_dir(&self.projects_dir) else {
            return Vec::new();
        };
        let mut projects: Vec<(Project, Vec<Session>)> = entries
            .filter_map(Result::ok)
            .filter_map(|e| std::fs::read_to_string(e.path().join("project.json")).ok())
            .filter_map(|s| serde_json::from_str::<Project>(&s).ok())
            .map(|p| {
                let sessions = load_sessions_in(&self.project_dir(p.id).join("sessions"));
                (p, sessions)
            })
            .collect();
        projects.sort_by_key(|(p, _)| std::cmp::Reverse(p.updated));
        projects
    }

    pub fn save_project(&self, project: &Project) -> Result<(), String> {
        write_json(&self.project_dir(project.id).join("project.json"), project)
    }

    /// Deletes a project with its memory and all of its sessions.
    pub fn delete_project(&self, id: Uuid) -> Result<(), String> {
        match std::fs::remove_dir_all(self.project_dir(id)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        }
    }

    /// Where a project's memory is kept, a Markdown file the user can also
    /// open in any editor.
    pub fn memory_path(&self, project: Uuid) -> PathBuf {
        self.project_dir(project).join("project_memory.md")
    }

    /// The project's memory; empty when nothing was written yet.
    pub fn read_memory(&self, project: Uuid) -> Result<String, String> {
        match std::fs::read_to_string(self.memory_path(project)) {
            Ok(text) => Ok(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
            Err(e) => Err(format!("Could not read project_memory.md: {e}")),
        }
    }

    pub fn write_memory(&self, project: Uuid, text: &str) -> Result<(), String> {
        write_file(&self.memory_path(project), text)
    }

    fn project_dir(&self, id: Uuid) -> PathBuf {
        self.projects_dir.join(id.to_string())
    }
}

fn load_sessions_in(dir: &Path) -> Vec<Session> {
    let Ok(entries) = std::fs::read_dir(dir) else {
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

impl Store {
    pub fn save_session(&self, session: &Session) -> Result<(), String> {
        write_json(&self.session_path(session), session)
    }

    pub fn delete_session(&self, session: &Session) -> Result<(), String> {
        match std::fs::remove_file(self.session_path(session)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        }
    }

    fn session_path(&self, session: &Session) -> PathBuf {
        let dir = match &session.project {
            Some(link) => self.project_dir(link.project).join("sessions"),
            None => self.sessions_dir.clone(),
        };
        dir.join(format!("{}.json", session.id))
    }
}

/// Writes to a temp file and renames it, so a crash never leaves half a file.
fn write_file(path: &Path, text: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("Could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("Could not save {}: {e}", path.display()))
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    write_file(path, &serde_json::to_string_pretty(value).map_err(|e| e.to_string())?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sessions_round_trip() {
        let dir = std::env::temp_dir().join(format!("vkllm-test-{}", Uuid::new_v4()));
        let store = Store::at(dir.join("c"), dir.join("s"));
        let mut session = Session::new("llama3".into(), "Hello there\nsecond line");
        session.messages.push(SessionMessage::user("Hello there", Vec::new()));
        store.save_session(&session).unwrap();
        let loaded = store.load_sessions();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].title, "Hello there");
        assert_eq!(loaded[0].messages.len(), 1);
        store.delete_session(&session).unwrap();
        assert!(store.load_sessions().is_empty());

        store.save_settings(&Settings { server_address: "box:1".into(), ..Settings::default() }).unwrap();
        assert_eq!(store.load_settings().server_address, "box:1");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn projects_keep_their_sessions_apart() {
        let dir = std::env::temp_dir().join(format!("vkllm-test-{}", Uuid::new_v4()));
        let store = Store::at(dir.join("c"), dir.join("s"));
        let (project, orchestrator) = Project::new("Game", "Make a game", "big", "small");
        store.save_project(&project).unwrap();
        store.save_session(&orchestrator).unwrap();
        assert!(store.load_sessions().is_empty());
        let loaded = store.load_projects();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].0.name, "Game");
        assert_eq!(loaded[0].1[0].id, project.orchestrator);

        assert_eq!(store.read_memory(project.id).unwrap(), "");
        store.write_memory(project.id, "Uses Bevy.").unwrap();
        assert_eq!(store.read_memory(project.id).unwrap(), "Uses Bevy.");
        assert!(store.memory_path(project.id).ends_with("project_memory.md"));

        store.delete_project(project.id).unwrap();
        assert!(store.load_projects().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn long_titles_are_cut() {
        let title = title_from(&"x".repeat(100));
        assert_eq!(title.chars().count(), 41);
    }
}
