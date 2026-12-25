// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Running a project, with the models' replies played by the test.

use super::projects::{Event, Pane, Tab};
use super::*;
use serde_json::{json, Value};
use vkllm_harness::project::MAX_WORKING_AGENTS;
use vkllm_harness::tools::FunctionCall;

/// An app with its own store and one project.
struct Fixture {
    app: App,
    dir: PathBuf,
    project: Uuid,
    orchestrator: Uuid,
}

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("vkllm-test-{}", Uuid::new_v4()));
        let (app, _) = App::with_store(Store::at(dir.join("c"), dir.join("s")));
        let mut f = Self { app, dir, project: Uuid::nil(), orchestrator: Uuid::nil() };
        f.app.models = Models::Loaded(
            [("big", ModelKind::Text), ("small", ModelKind::Text), ("paint", ModelKind::Image)]
                .map(|(name, kind)| ModelInfo { name: name.into(), kind })
                .to_vec(),
        );
        f.send(Event::TabSelected(Tab::Projects));
        f.send(Event::NameChanged("Game".into()));
        f.send(Event::OrchestratorModelPicked("big".into()));
        f.send(Event::AgentModelPicked("small".into()));
        f.send(Event::Create);
        f.project = f.app.projects.list[0].id;
        f.orchestrator = f.app.projects.list[0].orchestrator;
        f
    }

    fn update(&mut self, message: Message) {
        let _ = self.app.update(message);
    }

    fn send(&mut self, event: Event) {
        self.update(Message::Project(event));
    }

    /// The user writes to the orchestrator.
    fn say(&mut self, text: &str) {
        self.app.reply_input = text_editor::Content::with_text(text);
        self.update(Message::SendReply);
    }

    fn stream(&mut self, session: Uuid, event: ReplyEvent) {
        let run = self.app.turns[&session].run;
        self.update(Message::Stream(session, run, event));
    }

    /// The session's model replies with text and is done.
    fn reply(&mut self, session: Uuid, text: &str) {
        self.stream(session, ReplyEvent::Delta(text.into()));
        self.stream(session, ReplyEvent::Done);
    }

    /// The session's model calls tools.
    fn call(&mut self, session: Uuid, calls: &[(&str, Value)]) {
        let calls = calls.iter().map(|(n, a)| ToolCall { function: FunctionCall::new(*n, a.clone()) }).collect();
        self.stream(session, ReplyEvent::ToolCalls(calls));
        self.stream(session, ReplyEvent::Done);
    }

    /// Has the orchestrator start an agent and end its reply.
    fn start_agent(&mut self, name: &str) -> Uuid {
        self.say("go");
        self.call(self.orchestrator, &[("create_agent", json!({ "name": name, "task": "Do it" }))]);
        self.reply(self.orchestrator, "Started.");
        self.agent(name)
    }

    fn agent(&self, name: &str) -> Uuid {
        self.app.sessions.iter().find(|s| s.title == name).expect("the agent").id
    }

    fn busy(&self, session: Uuid) -> bool {
        self.app.is_streaming(session)
    }

    fn messages(&self, session: Uuid) -> &[SessionMessage] {
        &self.app.session(session).unwrap().messages
    }

    /// The last tool result in a session.
    fn result(&self, session: Uuid) -> &str {
        &self.messages(session).iter().rev().find(|m| m.role == Role::Tool).unwrap().content
    }

    /// The last message another session sent to a session.
    fn received(&self, session: Uuid) -> &str {
        &self.messages(session).iter().rev().find(|m| m.from.is_some()).unwrap().content
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn creating_a_project_opens_it() {
    let f = Fixture::new();
    assert!(f.app.screen == Screen::Project(f.project));
    assert_eq!(f.app.session(f.orchestrator).unwrap().model, "big");
    let saved = f.app.store.load_projects();
    assert_eq!((saved[0].0.name.as_str(), saved[0].1.len()), ("Game", 1));
    // Its sessions stay out of the Agents tab's files.
    assert!(f.app.store.load_sessions().is_empty());
}

#[test]
fn an_agent_reports_to_the_orchestrator() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    assert_eq!(f.app.session(agent).unwrap().model, "small");
    assert_eq!(f.received(agent), "Do it");
    assert!(f.busy(agent) && !f.busy(f.orchestrator));

    f.reply(agent, "Drew a cat.");
    assert!(!f.busy(agent) && f.busy(f.orchestrator));
    assert_eq!(f.received(f.orchestrator), "Drew a cat.");
    assert_eq!(f.app.rendered[&f.orchestrator].len(), f.messages(f.orchestrator).len());
}

#[test]
fn reports_wait_while_the_orchestrator_is_busy() {
    let mut f = Fixture::new();
    f.say("go");
    let tasks = ["A", "B"].map(|name| ("create_agent", json!({ "name": name, "task": "Do it" })));
    f.call(f.orchestrator, &tasks);
    f.reply(f.agent("A"), "A is done.");
    assert_eq!(f.app.session(f.orchestrator).unwrap().inbox.len(), 1);
    // It is read before the orchestrator's next step ...
    f.call(f.orchestrator, &[("check_agents", json!({}))]);
    assert_eq!(f.received(f.orchestrator), "A is done.");
    let result = f.messages(f.orchestrator).iter().rev().find(|m| m.role == Role::Tool).unwrap();
    assert!(result.content.contains("- A: Finished") && result.content.contains("- B: Working"), "{}", result.content);
    // ... or right after its reply.
    f.reply(f.agent("B"), "B is done.");
    f.reply(f.orchestrator, "One is done.");
    assert!(f.busy(f.orchestrator));
    assert_eq!(f.received(f.orchestrator), "B is done.");
}

#[test]
fn the_user_can_write_to_a_working_agent() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.app.projects.type_to_agent("Make it blue");
    f.send(Event::SendToAgent(agent));
    assert_eq!(f.app.session(agent).unwrap().inbox.len(), 1);
    f.reply(agent, "Drew it red.");
    // The agent goes on with the user's message; the orchestrator isn't
    // started until that is answered too.
    assert!(f.busy(agent) && !f.busy(f.orchestrator));
    f.reply(agent, "Now it is blue.");
    assert!(f.busy(f.orchestrator));
    assert_eq!(f.received(f.orchestrator), "(The user wrote to this agent: \"Make it blue\")\n\nNow it is blue.");
}

#[test]
fn the_orchestrator_can_message_check_and_stop_agents() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.reply(agent, "Which colour?");
    f.call(f.orchestrator, &[("message_agent", json!({ "agent": "art", "message": "Blue" }))]);
    assert!(f.busy(agent));
    assert_eq!(f.received(agent), "Blue");
    f.call(f.orchestrator, &[("check_agents", json!({ "agent": "Art" }))]);
    assert!(f.result(f.orchestrator).contains("Which colour?"), "{}", f.result(f.orchestrator));
    f.call(f.orchestrator, &[("stop_agent", json!({ "agent": "Art" }))]);
    assert!(!f.busy(agent));
    assert!(f.app.session(f.orchestrator).unwrap().inbox.is_empty());
    f.call(f.orchestrator, &[("message_agent", json!({ "agent": "Bob", "message": "Hi" }))]);
    assert!(f.result(f.orchestrator).contains("The agents are: \"Art\""));
}

#[test]
fn agents_cannot_manage_agents() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.call(agent, &[("create_agent", json!({ "name": "More", "task": "Do it" }))]);
    assert!(f.result(agent).contains("isn't available"));
    assert_eq!(f.app.sessions.len(), 2);
}

#[test]
fn only_so_many_agents_work_at_once() {
    let mut f = Fixture::new();
    f.say("go");
    let tasks = vec![("create_agent", json!({ "name": "A", "task": "Do it" })); MAX_WORKING_AGENTS + 1];
    f.call(f.orchestrator, &tasks);
    assert!(f.result(f.orchestrator).starts_with("Error"));
    assert_eq!(f.app.sessions.len(), 1 + MAX_WORKING_AGENTS);
}

#[test]
fn stopping_holds_reports_until_the_user_goes_on() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.say("hurry");
    f.update(Message::StopStreaming(f.orchestrator));
    f.reply(agent, "Done.");
    assert!(!f.busy(f.orchestrator));
    f.send(Event::Continue(f.project));
    assert!(f.busy(f.orchestrator));
    assert_eq!(f.received(f.orchestrator), "Done.");
}

#[test]
fn stop_all_stops_everything() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.say("hurry");
    f.send(Event::StopAll(f.project));
    assert!(!f.busy(agent) && !f.busy(f.orchestrator));
}

#[test]
fn late_events_of_a_stopped_reply_are_ignored() {
    let mut f = Fixture::new();
    f.say("one");
    let old = f.app.turns[&f.orchestrator].run;
    f.update(Message::StopStreaming(f.orchestrator));
    f.say("two");
    f.update(Message::Stream(f.orchestrator, old, ReplyEvent::Done));
    assert!(f.busy(f.orchestrator));
}

#[test]
fn an_orchestrator_does_not_run_on_forever() {
    let mut f = Fixture::new();
    f.app.settings.tool_round_limit = Some(2);
    let agent = f.start_agent("Art");
    for _ in 0..2 {
        f.reply(agent, "Again?");
        f.call(f.orchestrator, &[("message_agent", json!({ "agent": "Art", "message": "Again" }))]);
        f.reply(f.orchestrator, "Asked again.");
    }
    f.reply(agent, "Again?");
    assert!(!f.busy(f.orchestrator));
    assert!(f.app.error.as_ref().unwrap().contains("paused"));
}

#[test]
fn access_is_shared_by_all_sessions() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    let folder = f.dir.clone();
    std::fs::create_dir_all(&folder).unwrap();
    f.update(Message::FolderChosen(f.orchestrator, Some(folder)));
    f.update(Message::WebAccessToggled(true));
    f.send(Event::AgentModelChanged(f.project, "big".into()));
    f.update(Message::SessionModelSelected(f.orchestrator, "small".into()));
    let check = |app: &App| {
        let agent = app.session(agent).unwrap();
        assert!(agent.web_access && agent.allowed_folders.len() == 1);
        assert_eq!(agent.model, "big");
        assert_eq!(app.session(f.orchestrator).unwrap().model, "small");
    };
    check(&f.app);
    // And after a restart.
    let (app, _) = App::with_store(f.app.store.clone());
    check(&app);
}

#[test]
fn an_agents_command_waits_for_approval() {
    let mut f = Fixture::new();
    let agents = [f.start_agent("A"), f.start_agent("B")];
    std::fs::create_dir_all(&f.dir).unwrap();
    f.update(Message::FolderChosen(f.orchestrator, Some(f.dir.clone())));
    for agent in agents {
        f.call(agent, &[("run_command", json!({ "program": "true" }))]);
        assert!(f.app.awaiting_approval(agent).is_some());
    }
    f.update(Message::DenyTool(agents[0]));
    assert!(f.app.awaiting_approval(agents[0]).is_none());
    assert!(f.app.awaiting_approval(agents[1]).is_some());
    f.call(agents[0], &[("run_command", json!({ "program": "true" }))]);
    // "Always" covers the whole project, so both go on.
    f.update(Message::ApproveTool { id: agents[1], always: true });
    for agent in agents {
        assert!(matches!(f.app.turns[&agent].phase, Phase::Running(..)));
    }
    assert!(!f.app.project(f.project).unwrap().ask_before_running);
}

#[test]
fn models_write_the_memory() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.call(agent, &[("add_to_project_memory", json!({ "text": "Cats are blue." }))]);
    assert_eq!(f.app.store.read_memory(f.project).unwrap(), "Cats are blue.\n");
    f.reply(agent, "Noted.");
    f.call(f.orchestrator, &[("rewrite_project_memory", json!({ "text": "Cats are red." }))]);
    f.call(f.orchestrator, &[("read_project_memory", json!({}))]);
    assert_eq!(f.result(f.orchestrator), "Cats are red.\n");
}

#[test]
fn editing_the_memory_does_not_lose_a_models_note() {
    let mut f = Fixture::new();
    let agent = f.start_agent("Art");
    f.send(Event::PaneShown(Pane::Memory));
    f.send(Event::MemoryAction(text_editor::Action::Edit(text_editor::Edit::Insert('x'))));
    f.call(agent, &[("add_to_project_memory", json!({ "text": "Note." }))]);
    f.send(Event::MemorySaved(f.project));
    assert_eq!(f.app.store.read_memory(f.project).unwrap(), "Note.\n");
    assert!(f.app.error.is_some());
    // Saving again is the user's decision to replace it.
    f.send(Event::MemorySaved(f.project));
    assert_eq!(f.app.store.read_memory(f.project).unwrap().trim(), "x");
}

#[test]
fn closing_the_app_keeps_a_note_for_the_orchestrator() {
    let mut f = Fixture::new();
    f.start_agent("Art");
    f.app.stop_all_turns();
    let (app, _) = App::with_store(f.app.store.clone());
    let inbox = &app.session(f.orchestrator).unwrap().inbox;
    assert!(inbox[0].content.contains("app was closed"));
}

#[test]
fn deleting_a_project_removes_its_sessions() {
    let mut f = Fixture::new();
    f.start_agent("Art");
    f.send(Event::Delete(f.project));
    assert!(f.app.sessions.is_empty() && f.app.turns.is_empty() && f.app.projects.list.is_empty());
    assert!(f.app.store.load_projects().is_empty());
}

#[test]
fn tabs_return_to_where_they_were() {
    let mut f = Fixture::new();
    f.send(Event::TabSelected(Tab::Agents));
    assert!(f.app.screen == Screen::NewSession);
    f.update(Message::SettingsOpened);
    f.send(Event::TabSelected(Tab::Projects));
    assert!(f.app.screen == Screen::Project(f.project));
}

#[test]
fn one_on_one_sessions_run_side_by_side() {
    let mut f = Fixture::new();
    f.send(Event::TabSelected(Tab::Agents));
    f.app.selected_model = Some("big".into());
    let mut sessions = Vec::new();
    for prompt in ["one", "two"] {
        f.update(Message::NewSessionClicked);
        f.app.new_prompt = text_editor::Content::with_text(prompt);
        f.update(Message::StartSession);
        sessions.push(f.app.open_session().unwrap());
    }
    assert!(f.busy(sessions[0]) && f.busy(sessions[1]));
    f.reply(sessions[0], "Hi one");
    assert!(!f.busy(sessions[0]) && f.busy(sessions[1]));
    assert_eq!(f.messages(sessions[0]).last().unwrap().content, "Hi one");
}

#[test]
fn a_leftover_thinking_label_is_taken_off() {
    let mut f = Fixture::new();
    f.send(Event::AgentModelChanged(f.project, "gemma4:26b".into()));
    let agent = f.start_agent("Art");
    f.reply(agent, "thought\nDrew a cat.");
    assert_eq!(f.received(f.orchestrator), "Drew a cat.");
}

#[test]
fn an_orchestrator_that_only_checks_waits_for_the_report() {
    let mut f = Fixture::new();
    f.say("go");
    f.call(f.orchestrator, &[("create_agent", json!({ "name": "Art", "task": "Do it" }))]);
    let agent = f.agent("Art");
    f.call(f.orchestrator, &[("check_agents", json!({}))]);
    assert!(f.busy(f.orchestrator));
    f.call(f.orchestrator, &[("check_agents", json!({ "agent": "Art" }))]);
    assert!(!f.busy(f.orchestrator));
    f.reply(agent, "Drew a cat.");
    assert!(f.busy(f.orchestrator));
    assert_eq!(f.received(f.orchestrator), "Drew a cat.");
}

/// What llama3.2:1b sends: the schema instead of values, next to a call that
/// works but never changes.
fn useless_round(f: &mut Fixture) {
    let schema = json!({ "type": "object", "properties": { "task": { "type": "string" } }, "required": ["task"] });
    f.call(f.orchestrator, &[("create_agent", schema), ("read_project_memory", json!(""))]);
}

#[test]
fn a_model_that_gets_nowhere_is_stopped_without_a_round_limit() {
    let mut f = Fixture::new();
    f.app.settings.tool_round_limit = None;
    f.say("go");
    // The first round reads the memory, which is new.
    for _ in 0..MAX_STUCK_ROUNDS {
        useless_round(&mut f);
        assert!(f.busy(f.orchestrator));
    }
    useless_round(&mut f);
    assert!(!f.busy(f.orchestrator));
    let error = f.app.error.clone().unwrap();
    assert!(error.contains("The orchestrator big was stopped") && error.contains("not values"), "{error}");
    // The user can go on.
    f.say("again");
    assert!(f.busy(f.orchestrator));
}

#[test]
fn work_between_failures_keeps_a_model_going() {
    let mut f = Fixture::new();
    f.say("go");
    for i in 0..MAX_STUCK_ROUNDS * 3 {
        if i % 3 == 0 {
            f.call(f.orchestrator, &[("add_to_project_memory", json!({ "text": format!("Note {i}") }))]);
        } else {
            f.call(f.orchestrator, &[("message_agent", json!({ "agent": "Nobody", "message": "Hi" }))]);
        }
    }
    assert!(f.busy(f.orchestrator));
}

#[test]
fn agents_that_keep_failing_pause_the_orchestrator() {
    let mut f = Fixture::new();
    f.app.settings.tool_round_limit = None;
    let agent = f.start_agent("Art");
    for _ in 0..2 {
        f.stream(agent, ReplyEvent::Error("no".into()));
        assert!(f.busy(f.orchestrator));
        f.call(f.orchestrator, &[("message_agent", json!({ "agent": "Art", "message": "Again" }))]);
        f.reply(f.orchestrator, "Trying again.");
    }
    f.stream(agent, ReplyEvent::Error("no".into()));
    assert!(!f.busy(f.orchestrator));
    assert!(f.app.error.as_ref().unwrap().contains("paused"));
    f.send(Event::Continue(f.project));
    assert!(f.busy(f.orchestrator));
}
