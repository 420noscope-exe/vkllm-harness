// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! MCP servers in sessions, with the models' and servers' replies played by
//! the test.

use super::mcp::{Event, Kind};
use super::*;
use serde_json::json;
use vkllm_harness::mcp::client::Tool;
use vkllm_harness::mcp::Secret;
use vkllm_harness::tools::FunctionCall;

/// An app with its own store and one MCP server, called Files.
struct Fixture {
    app: App,
    dir: PathBuf,
    server: Uuid,
}

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("vkllm-test-{}", Uuid::new_v4()));
        let (app, _) = App::with_store(Store::at(dir.join("c"), dir.join("s")));
        let mut f = Self { app, dir, server: Uuid::nil() };
        f.app.selected_model = Some("big".into());
        f.send(Event::AddClicked);
        f.fill("Files", "files-server {folders}");
        f.server = f.app.mcp.servers[0].id;
        f
    }

    fn update(&mut self, message: Message) {
        let _ = self.app.update(message);
    }

    fn send(&mut self, event: Event) {
        self.update(Message::Mcp(event));
    }

    fn fill(&mut self, name: &str, target: &str) {
        self.send(Event::NameChanged(name.into()));
        self.send(Event::TargetChanged(target.into()));
        self.send(Event::FormSaved);
    }

    /// Starts a session with the server on, up to where the server starts.
    fn start(&mut self) -> Uuid {
        self.update(Message::NewSessionClicked);
        self.send(Event::Toggled(self.server, true));
        self.app.new_prompt = text_editor::Content::with_text("go");
        self.update(Message::StartSession);
        self.app.open_session().unwrap()
    }

    fn prepared(&mut self, id: Uuid, result: Result<Vec<Tool>, String>) {
        let run = self.app.turns[&id].run;
        self.send(Event::Prepared(id, run, vec![(self.server, result)]));
    }

    fn tool(&self) -> Tool {
        Tool {
            server: self.server,
            name: "read".into(),
            offered: "files__read".into(),
            description: "Reads".into(),
            schema: Default::default(),
        }
    }

    fn call(&mut self, id: Uuid) {
        let run = self.app.turns[&id].run;
        let call = ToolCall { function: FunctionCall::new("files__read", json!({ "path": "a" })) };
        self.update(Message::Stream(id, run, ReplyEvent::ToolCalls(vec![call])));
        self.update(Message::Stream(id, run, ReplyEvent::Done));
    }

    fn finish_tool(&mut self, id: Uuid) {
        let run = self.app.turns[&id].run;
        self.update(Message::ToolFinished(id, run, "text".into()));
    }

    fn phase(&self, id: Uuid) -> &Phase {
        &self.app.turns[&id].phase
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn servers_are_off_until_turned_on() {
    let mut f = Fixture::new();
    f.app.new_prompt = text_editor::Content::with_text("go");
    f.update(Message::StartSession);
    let id = f.app.open_session().unwrap();
    assert!(f.app.session(id).unwrap().mcp_servers.is_empty());
    assert!(matches!(f.phase(id), Phase::Streaming(_)));
    // A model that makes the call up anyway gets nowhere.
    f.call(id);
    assert!(f.app.session(id).unwrap().messages.iter().any(|m| m.content.contains("isn't available in this session")));
    assert!(f.app.mcp.pending.is_empty());
}

#[test]
fn a_tool_asks_until_it_is_always_allowed() {
    let mut f = Fixture::new();
    let id = f.start();
    assert!(matches!(f.phase(id), Phase::Connecting(_)));
    f.prepared(id, Ok(vec![f.tool()]));
    assert!(matches!(f.phase(id), Phase::Streaming(_)));
    let (prompt, definitions) = f.app.with_mcp_tools(f.app.session(id).unwrap(), None).unwrap();
    assert!(prompt.contains("Files"));
    assert_eq!(definitions[0]["function"]["name"], "files__read");

    f.call(id);
    assert!(matches!(f.phase(id), Phase::Approval(0)));
    f.update(Message::ApproveTool { id, always: true });
    assert!(matches!(f.phase(id), Phase::Running(0, ..)));
    // Commands still ask.
    assert!(f.app.session(id).unwrap().ask_before_running);

    // The servers aren't started again within the turn.
    f.finish_tool(id);
    assert!(matches!(f.phase(id), Phase::Streaming(_)));
    f.call(id);
    assert!(matches!(f.phase(id), Phase::Running(0, ..)));

    f.send(Event::AskAgain(f.server));
    f.finish_tool(id);
    f.call(id);
    assert!(matches!(f.phase(id), Phase::Approval(0)));
}

#[test]
fn a_turn_goes_on_without_a_server_that_fails() {
    let mut f = Fixture::new();
    let id = f.start();
    f.prepared(id, Err("it wasn't found".into()));
    assert!(f.app.error.as_ref().unwrap().contains("Files isn't available: it wasn't found"));
    assert!(matches!(f.phase(id), Phase::Streaming(_)));
    let (prompt, definitions) = f.app.with_mcp_tools(f.app.session(id).unwrap(), None).unwrap();
    assert!(prompt.contains("couldn't be reached") && definitions.as_array().unwrap().is_empty());
}

#[test]
fn stopping_while_servers_start() {
    let mut f = Fixture::new();
    let id = f.start();
    let run = f.app.turns[&id].run;
    f.update(Message::StopStreaming(id));
    assert!(!f.app.is_streaming(id));
    f.send(Event::Prepared(id, run, Vec::new()));
    assert!(!f.app.is_streaming(id));
}

#[test]
fn turning_a_server_off_takes_its_tools_away() {
    let mut f = Fixture::new();
    let id = f.start();
    f.prepared(id, Ok(vec![f.tool()]));
    f.send(Event::Toggled(f.server, false));
    assert!(f.app.with_mcp_tools(f.app.session(id).unwrap(), None).is_none());
    f.call(id);
    assert!(f.app.session(id).unwrap().messages.iter().any(|m| m.content.contains("isn't available in this session")));
}

#[test]
fn a_changed_server_has_to_ask_again() {
    let mut f = Fixture::new();
    let id = f.start();
    f.prepared(id, Ok(vec![f.tool()]));
    f.call(id);
    f.update(Message::ApproveTool { id, always: true });
    f.update(Message::StopStreaming(id));

    // A new name changes nothing about what runs.
    f.send(Event::EditClicked(f.server));
    f.fill("My files", "files-server {folders}");
    assert_eq!(f.app.session(id).unwrap().mcp_allowed.len(), 1);
    f.send(Event::EditClicked(f.server));
    f.fill("My files", "other-server");
    let session = f.app.session(id).unwrap();
    assert!(session.mcp_allowed.is_empty() && session.mcp_servers == [f.server]);

    f.send(Event::Removed(f.server));
    assert!(f.app.session(id).unwrap().mcp_servers.is_empty());
    assert!(f.app.store.load_mcp_servers().unwrap().is_empty());
    assert!(f.app.store.load_sessions()[0].mcp_servers.is_empty());
}

#[test]
fn a_project_shares_its_servers() {
    let mut f = Fixture::new();
    for event in [
        projects::Event::TabSelected(projects::Tab::Projects),
        projects::Event::NameChanged("Game".into()),
        projects::Event::Create,
    ] {
        f.update(Message::Project(event));
    }
    f.send(Event::Toggled(f.server, true));
    let project = &f.app.projects.list[0];
    assert_eq!(project.mcp_servers, [f.server]);
    assert_eq!(project.new_agent("Art").mcp_servers, [f.server]);
}

#[test]
fn bad_servers_are_not_added() {
    let mut f = Fixture::new();
    f.send(Event::AddClicked);
    f.fill("Root", "sudo server");
    assert!(f.app.error.as_ref().unwrap().contains("administrator or root"));
    f.fill("files", "other");
    assert!(f.app.error.as_ref().unwrap().contains("already is"));
    f.send(Event::KindPicked(Kind::Remote));
    f.fill("Web", "https://example.com/mcp");
    assert_eq!((f.app.error.as_deref(), f.app.mcp.servers.len()), (None, 2));

    f.send(Event::Pasted(Some(Secret(r#"{"mcpServers": {"new": {"command": "npx"}}}"#.into()))));
    assert_eq!(f.app.mcp.servers.len(), 3);
    f.send(Event::Pasted(None));
    assert!(f.app.error.is_some());
    assert_eq!(f.app.store.load_mcp_servers().unwrap().len(), 3);
}
