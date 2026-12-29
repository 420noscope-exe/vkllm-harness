// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! The Projects tab: running an orchestrator and its agents, and the views
//! around them. The sessions themselves work like Agent Sessions (see
//! `app.rs`); this adds how they start, message and report to each other.

use super::*;
use iced::widget::{column, row};
use iced_aw::{TabBar, TabLabel};
use vkllm_harness::project::{Link, Project, Role as ProjectRole, MAX_WORKING_AGENTS};

/// How many agents in a row may fail before the orchestrator waits for the
/// user instead of trying again.
const MAX_FAILED_AGENTS: u32 = 3;
const PANE_WIDTH: f32 = 390.0;
/// Most characters of an agent's reply that are sent to the orchestrator.
const REPORT_MAX_CHARS: usize = 16_000;
/// Most characters of an agent's session that `check_agents` shows.
const CHECK_MAX_CHARS: usize = 8_000;
/// Ends what `check_agents` returns while agents work: some models would
/// otherwise keep checking until the agents are done.
const DO_NOT_POLL: &str = "\n\n(Their replies are sent to you when they finish. Don't check again now: go on with \
                           something else, or end your reply.)";
/// Who the orchestrator is in the messages it sends to agents.
const ORCHESTRATOR: &str = "the orchestrator";

/// The tabs above the left pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tab {
    Agents,
    Projects,
}

/// What the pane on the right of a project shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pane {
    Agents,
    Agent(Uuid),
    Memory,
    Settings,
}

/// How a session's turn ended.
pub enum Ended {
    Replied,
    Failed(String),
    RoundLimit(u32),
    /// Its tool calls got nowhere; the text says which model and why.
    Stuck(String),
    StoppedByUser,
    StoppedByOrchestrator,
    /// The user compacted the session; there was no reply.
    Compacted,
    AppClosed,
}

pub struct State {
    pub tab: Tab,
    /// What the tab that isn't shown goes back to.
    other_screen: Screen,
    pub list: Vec<Project>,
    /// The new project form.
    name: String,
    goal: text_editor::Content,
    orchestrator_model: Option<String>,
    agent_model: Option<String>,
    show_pane: bool,
    pane: Pane,
    agent_input: text_editor::Content,
    /// Name and goal as typed in the project settings.
    name_draft: String,
    goal_draft: text_editor::Content,
    memory: text_editor::Content,
    /// The memory file as last read, to notice when a model changed it.
    memory_read: String,
    memory_edited: bool,
    confirm_delete: bool,
    /// Projects whose orchestrator was stopped or failed: reports wait until
    /// the user writes or presses Continue.
    held: HashSet<Uuid>,
    /// How often each orchestrator started by itself, on agents' reports,
    /// since the user last wrote.
    unattended: HashMap<Uuid, u32>,
    /// How many agents of each project failed in a row.
    failures: HashMap<Uuid, u32>,
}

#[derive(Debug, Clone)]
pub enum Event {
    TabSelected(Tab),
    NewClicked,
    NameChanged(String),
    GoalAction(text_editor::Action),
    OrchestratorModelPicked(String),
    AgentModelPicked(String),
    Create,
    Opened(Uuid),
    PaneToggled,
    PaneShown(Pane),
    AgentInputAction(text_editor::Action),
    SendToAgent(Uuid),
    Continue(Uuid),
    StopAll(Uuid),
    DeleteAgent(Uuid),
    Renamed(Uuid, String),
    GoalEdited(Uuid, text_editor::Action),
    AgentModelChanged(Uuid, String),
    MemoryAction(text_editor::Action),
    MemorySaved(Uuid),
    MemoryReloaded(Uuid),
    DeleteAsked(bool),
    Delete(Uuid),
}

impl State {
    /// Loads the saved projects and adds their sessions to `sessions`.
    pub fn load(store: &Store, sessions: &mut Vec<Session>) -> Self {
        let mut list = Vec::new();
        for (project, saved) in store.load_projects() {
            // Without its orchestrator's session, a project can't be opened.
            if !saved.iter().any(|s| s.id == project.orchestrator) {
                let mut orchestrator = Session::new(project.orchestrator_model.clone(), &project.name);
                orchestrator.id = project.orchestrator;
                orchestrator.project = Some(Link { project: project.id, role: ProjectRole::Orchestrator });
                project.apply_to(&mut orchestrator);
                sessions.push(orchestrator);
            }
            sessions.extend(saved.into_iter().map(|mut session| {
                project.apply_to(&mut session);
                session
            }));
            list.push(project);
        }
        Self {
            tab: Tab::Agents,
            other_screen: Screen::NewProject,
            list,
            name: String::new(),
            goal: text_editor::Content::new(),
            orchestrator_model: None,
            agent_model: None,
            show_pane: true,
            pane: Pane::Agents,
            agent_input: text_editor::Content::new(),
            name_draft: String::new(),
            goal_draft: text_editor::Content::new(),
            memory: text_editor::Content::new(),
            memory_read: String::new(),
            memory_edited: false,
            confirm_delete: false,
            held: HashSet::new(),
            unattended: HashMap::new(),
            failures: HashMap::new(),
        }
    }

    #[cfg(test)]
    pub fn type_to_agent(&mut self, text: &str) {
        self.agent_input = text_editor::Content::with_text(text);
    }
}

/// How an agent is doing, for the agent list and `check_agents`.
struct AgentState {
    text: String,
    working: bool,
    needs_user: bool,
}

impl App {
    pub(super) fn project(&self, id: Uuid) -> Option<&Project> {
        self.projects.list.iter().find(|p| p.id == id)
    }

    fn project_mut(&mut self, id: Uuid) -> Option<&mut Project> {
        self.projects.list.iter_mut().find(|p| p.id == id)
    }

    fn link(&self, session_id: Uuid) -> Option<Link> {
        self.session(session_id)?.project
    }

    /// The project's agents, oldest first.
    fn agents(&self, project: Uuid) -> Vec<&Session> {
        let link = Link { project, role: ProjectRole::Agent };
        let mut agents: Vec<&Session> = self.sessions.iter().filter(|s| s.project == Some(link)).collect();
        agents.sort_by_key(|s| s.created);
        agents
    }

    /// The orchestrator's and the agents' sessions.
    fn project_sessions(&self, project: Uuid) -> Vec<Uuid> {
        self.sessions.iter().filter(|s| s.project.is_some_and(|l| l.project == project)).map(|s| s.id).collect()
    }

    fn working_agents(&self, project: Uuid) -> usize {
        self.agents(project).iter().filter(|s| self.is_streaming(s.id)).count()
    }

    /// Whether the user can write to the session now. Project sessions take
    /// messages while they work.
    pub(super) fn can_message(&self, session_id: Uuid) -> bool {
        !self.is_streaming(session_id) || self.link(session_id).is_some()
    }

    /// The screen the current tab starts on.
    pub(super) fn tab_home(&self) -> Screen {
        match self.projects.tab {
            Tab::Agents => Screen::NewSession,
            Tab::Projects => Screen::NewProject,
        }
    }

    fn save_project(&mut self, id: Uuid) {
        if let Some(project) = self.project(id)
            && let Err(e) = self.store.save_project(project)
        {
            self.error = Some(format!("Could not save project: {e}"));
        }
    }

    /// Changes a session's folders or permissions. A project's sessions share
    /// them, so there the change goes to the project and all of its sessions.
    pub(super) fn edit_access(&mut self, session_id: Uuid, change: impl FnOnce(&mut Session)) {
        let Some(session) = self.sessions.iter_mut().find(|s| s.id == session_id) else {
            return;
        };
        change(session);
        let Some(link) = session.project else {
            self.save(session_id);
            return;
        };
        if let Some(project) = self.projects.list.iter_mut().find(|p| p.id == link.project) {
            project.take_access_from(session);
        }
        self.share_settings(link.project);
    }

    /// Saves a project and passes its models, folders and permissions on to
    /// its sessions. The sessions' files aren't rewritten: they get these from the
    /// project again when they are loaded.
    fn share_settings(&mut self, id: Uuid) {
        if let Some(project) = self.projects.list.iter().find(|p| p.id == id) {
            for session in self.sessions.iter_mut().filter(|s| s.project.is_some_and(|l| l.project == id)) {
                project.apply_to(session);
            }
        }
        self.save_project(id);
    }

    /// Runs every tool of the project's sessions that waits for approval, after
    /// the user said not to ask any more.
    pub(super) fn run_waiting_tools(&mut self, session_id: Uuid) -> Task<Message> {
        let Some(link) = self.link(session_id) else {
            return Task::none();
        };
        let tasks: Vec<_> = self
            .project_sessions(link.project)
            .into_iter()
            .filter_map(|id| self.awaiting_approval(id).map(|(_, index)| (id, index)))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(id, index)| self.next_tool(id, index))
            .collect();
        Task::batch(tasks)
    }

    /// Adds the project's part to a session's system prompt and tools.
    pub(super) fn with_project_tools(
        &self,
        session: &Session,
        tools: Option<(String, serde_json::Value)>,
    ) -> Option<(String, serde_json::Value)> {
        let Some((link, project)) = session.project.and_then(|l| Some((l, self.project(l.project)?))) else {
            return tools;
        };
        let memory = self.store.read_memory(project.id).unwrap_or_default();
        let mut prompt = project::system_prompt(project, link.role, &session.title, &memory);
        let mut definitions = project::definitions(link.role);
        if let Some((text, serde_json::Value::Array(more))) = tools {
            prompt.push_str(&text);
            definitions.extend(more);
        }
        Some((prompt, serde_json::Value::Array(definitions)))
    }

    /// Keeps a message until the session's model can read it.
    pub(super) fn queue_message(&mut self, session_id: Uuid, message: SessionMessage) {
        if let Some(session) = self.session_mut(session_id) {
            session.inbox.push(message);
        }
        self.save(session_id);
    }

    /// Moves waiting messages into the session.
    pub(super) fn take_inbox(&mut self, session_id: Uuid) {
        let messages = self.session_mut(session_id).map(|s| std::mem::take(&mut s.inbox)).unwrap_or_default();
        if !messages.is_empty() {
            self.ensure_rendered(session_id);
        }
        for message in messages {
            self.push_message(session_id, message);
        }
    }

    /// The user wrote to a project's session, so its orchestrator may start on
    /// agents' reports again.
    pub(super) fn resume_project(&mut self, session_id: Uuid) {
        if let Some(link) = self.link(session_id) {
            self.projects.unattended.remove(&link.project);
            self.projects.failures.remove(&link.project);
            if link.role == ProjectRole::Orchestrator {
                self.projects.held.remove(&link.project);
            }
        }
    }

    /// Whether an orchestrator checked on working agents twice in a row and
    /// did nothing else. Some models go on like that until the agents are
    /// done, which slows the agents down; their reports start it again.
    pub(super) fn only_waits_for_agents(&self, session_id: Uuid) -> bool {
        let Some(session) = self.session(session_id) else {
            return false;
        };
        let working = session.project.map_or(0, |l| self.working_agents(l.project));
        if working == 0 || !session.inbox.is_empty() {
            return false;
        }
        let mut steps = session.messages.iter().rev().filter(|m| m.role != Role::Tool);
        let mut only_checks = || {
            steps.next().is_some_and(|m| {
                !m.tool_calls.is_empty() && m.tool_calls.iter().all(|c| c.function.name == "check_agents")
            })
        };
        only_checks() && only_checks()
    }

    /// Has the orchestrator read its waiting messages, unless it is busy (it
    /// reads them before its next step) or on hold.
    fn wake_orchestrator(&mut self, project: Uuid) -> Task<Message> {
        let Some(session_id) = self.project(project).map(|p| p.orchestrator) else {
            return Task::none();
        };
        let waiting = self.session(session_id).is_some_and(|s| !s.inbox.is_empty());
        if !waiting || self.is_streaming(session_id) || self.projects.held.contains(&project) {
            return Task::none();
        }
        let times = self.projects.unattended.entry(project).or_insert(0);
        if let Some(limit) = self.settings.tool_round_limit
            && *times >= limit
        {
            self.projects.held.insert(project);
            self.error = Some(format!(
                "The orchestrator has answered its agents {limit} times without you, so it is paused. \
                 Press Continue in the project, or raise the tool round limit in Settings."
            ));
            return Task::none();
        }
        *times += 1;
        self.start_turn(session_id)
    }

    /// Ends a session's turn. An agent's result goes to its orchestrator, and
    /// messages that came in meanwhile start the next turn.
    pub(super) fn end_turn(&mut self, session_id: Uuid, ended: Ended) -> Task<Message> {
        if !self.is_streaming(session_id) {
            return Task::none();
        }
        self.finish_turn(session_id);
        let limit_error = |limit: u32| {
            format!("Stopped after {limit} tool rounds. Send a message to continue, or raise the limit in Settings.")
        };
        let Some(link) = self.link(session_id) else {
            match ended {
                Ended::Failed(e) => self.error = Some(e),
                Ended::RoundLimit(limit) => self.error = Some(limit_error(limit)),
                Ended::Stuck(e) => {
                    self.error = Some(format!("{e} Send a message to go on, or pick a larger model in the session settings."));
                }
                _ => {}
            }
            return Task::none();
        };
        if link.role == ProjectRole::Orchestrator {
            match ended {
                Ended::Replied | Ended::Compacted => return self.wake_orchestrator(link.project),
                Ended::Failed(e) => self.error = Some(e),
                Ended::RoundLimit(limit) => self.error = Some(limit_error(limit)),
                Ended::Stuck(e) => {
                    self.error = Some(format!(
                        "The orchestrator {e} Small models often can't handle an orchestrator's tools: pick a larger one \
                         in the project settings, then send a message to go on."
                    ));
                }
                Ended::StoppedByUser | Ended::StoppedByOrchestrator | Ended::AppClosed => {}
            }
            self.projects.held.insert(link.project);
            return Task::none();
        }

        let more = self.session(session_id).is_some_and(|s| !s.inbox.is_empty());
        match ended {
            Ended::Replied => {
                self.projects.failures.remove(&link.project);
            }
            Ended::Failed(_) | Ended::RoundLimit(_) | Ended::Stuck(_) => {
                *self.projects.failures.entry(link.project).or_insert(0) += 1;
            }
            _ => {}
        }
        let (report, wake) = match ended {
            // The orchestrator asked for this, or nothing was said.
            Ended::StoppedByOrchestrator | Ended::Compacted => (None, false),
            Ended::Replied => (Some(String::new()), !more),
            Ended::Failed(e) => {
                let name = self.session(session_id).map(|s| s.title.clone()).unwrap_or_default();
                self.error = Some(format!("Agent \"{name}\" stopped: {e}"));
                (Some(format!("(The app: this agent stopped because of an error: {e})\n\n")), true)
            }
            Ended::Stuck(e) => {
                let name = self.session(session_id).map(|s| s.title.clone()).unwrap_or_default();
                self.error = Some(format!("Agent \"{name}\" {e}"));
                (Some(format!("(The app: this agent {e})\n\n")), true)
            }
            Ended::RoundLimit(limit) => (
                Some(format!(
                    "(The app: this agent was stopped after {limit} tool rounds and may not be finished. Send it a \
                     message to let it go on.)\n\n"
                )),
                true,
            ),
            Ended::StoppedByUser => (Some("(The app: the user stopped this agent before it finished.)\n\n".into()), false),
            Ended::AppClosed => {
                (Some("(The app: this agent was stopped because the app was closed. Send it a message to let it go on.)\n\n".into()), false)
            }
        };
        let continues = more && matches!(report.as_deref(), Some(""));
        if let Some(note) = report {
            self.report(link.project, session_id, &note);
        }
        let failures = self.projects.failures.get(&link.project).copied().unwrap_or(0);
        if wake && failures >= MAX_FAILED_AGENTS && self.projects.held.insert(link.project) {
            let last = self.error.take().map(|e| format!(" {e}")).unwrap_or_default();
            self.error = Some(format!(
                "Agents failed {failures} times in a row, so the orchestrator is paused. Press Continue in the project \
                 to let it try again, or pick another agents model in the project settings.{last}"
            ));
        }
        let agent = if continues { self.start_turn(session_id) } else { Task::none() };
        let orchestrator = if wake { self.wake_orchestrator(link.project) } else { Task::none() };
        Task::batch([agent, orchestrator])
    }

    /// Puts an agent's last reply in the orchestrator's inbox, after a note
    /// from the app.
    fn report(&mut self, project: Uuid, agent: Uuid, note: &str) {
        let Some(session) = self.session(agent) else {
            return;
        };
        let message = SessionMessage::from_session(format!("agent \"{}\"", session.title), report_text(session, note));
        if let Some(orchestrator) = self.project(project).map(|p| p.orchestrator) {
            self.queue_message(orchestrator, message);
        }
    }

    /// Ends every turn before the app closes.
    pub(super) fn stop_all_turns(&mut self) {
        for session_id in self.turns.keys().copied().collect::<Vec<_>>() {
            let _ = self.end_turn(session_id, Ended::AppClosed);
        }
    }

    fn agent_state(&self, session: &Session) -> AgentState {
        let Some(turn) = self.turns.get(&session.id) else {
            let finished = session.messages.last().is_some_and(|m| {
                m.role == Role::Assistant && m.tool_calls.is_empty() && !m.content.trim().is_empty()
            });
            let text = if finished { "Finished" } else { "Stopped" };
            return AgentState { text: text.into(), working: false, needs_user: false };
        };
        let call = |index: usize| {
            let call = session.messages.get(turn.assistant).and_then(|m| m.tool_calls.get(index));
            call.map(|c| one_line(&c.summary(), 80)).unwrap_or_default()
        };
        let (text, needs_user) = match turn.phase {
            Phase::Streaming(_) => ("Working".into(), false),
            Phase::Connecting(_) => ("Working (starting MCP servers)".into(), false),
            Phase::Compacting { .. } => ("Working (summarizing its session)".into(), false),
            Phase::Running(index, _, _) => (format!("Working ({})", call(index)), false),
            Phase::Approval(index) => (format!("Needs your approval ({})", call(index)), true),
        };
        AgentState { text, working: true, needs_user }
    }

    /// Runs one of the project's own tools. Returns its output and what it
    /// started.
    pub(super) fn run_project_tool(&mut self, session_id: Uuid, call: &ToolCall) -> (String, Task<Message>) {
        let error = |e: String| (format!("Error: {e}"), Task::none());
        if let Some(e) = tools::unreadable_error(call) {
            return (e, Task::none());
        }
        let Some(link) = self.link(session_id) else {
            return error("This session isn't part of a project.".into());
        };
        let id = link.project;
        let arg = |key: &str| {
            let value = call.function.arguments.get(key).and_then(serde_json::Value::as_str);
            value.map(str::trim).filter(|v| !v.is_empty())
        };
        let too_many = || {
            format!("{MAX_WORKING_AGENTS} agents are already working, which is the most at once. Wait for a report, then try again.")
        };
        match call.function.name.as_str() {
            "create_agent" => {
                let Some(task) = arg("task") else {
                    return error("Missing \"task\".".into());
                };
                if self.working_agents(id) >= MAX_WORKING_AGENTS {
                    return error(too_many());
                }
                let taken: Vec<&str> = self.agents(id).iter().map(|s| s.title.as_str()).collect();
                let name = project::agent_name(arg("name").unwrap_or_default(), &taken);
                let Some(agent) = self.project(id).map(|p| p.new_agent(&name)) else {
                    return error("The project no longer exists.".into());
                };
                let agent_id = agent.id;
                self.sessions.push(agent);
                let started = self.send_message(agent_id, SessionMessage::from_session(ORCHESTRATOR, task));
                (format!("Agent \"{name}\" is working. Its reply will be sent to you when it finishes."), started)
            }
            "message_agent" => {
                let Some(message) = arg("message") else {
                    return error("Missing \"message\".".into());
                };
                let agent = match self.find_agent(id, arg("agent")) {
                    Ok(agent) => agent,
                    Err(e) => return error(e),
                };
                let busy = self.is_streaming(agent);
                if !busy && self.working_agents(id) >= MAX_WORKING_AGENTS {
                    return error(too_many());
                }
                let started = self.send_message(agent, SessionMessage::from_session(ORCHESTRATOR, message));
                let output = if busy {
                    "The agent is still working and will read this before its next step."
                } else {
                    "Sent. The agent is working, and its reply will be sent to you when it finishes."
                };
                (output.into(), started)
            }
            "check_agents" => match arg("agent") {
                None => {
                    let agents = self.agents(id);
                    let lines = agents.iter().map(|s| format!("- {}: {}", s.title, self.agent_state(s).text));
                    let list = lines.collect::<Vec<_>>().join("\n");
                    let note = if self.working_agents(id) > 0 { DO_NOT_POLL } else { "" };
                    (if list.is_empty() { "There are no agents yet.".into() } else { list + note }, Task::none())
                }
                name => match self.find_agent(id, name).map(|agent| self.session(agent)) {
                    Ok(Some(s)) => {
                        let transcript = context::recent_transcript(&s.messages, CHECK_MAX_CHARS);
                        let state = self.agent_state(s);
                        let note = if state.working { DO_NOT_POLL } else { "" };
                        (format!("{}: {}\n\nThe latest part of its session:\n\n{transcript}{note}", s.title, state.text), Task::none())
                    }
                    Ok(None) => error("That agent no longer exists.".into()),
                    Err(e) => error(e),
                },
            },
            "stop_agent" => match self.find_agent(id, arg("agent")) {
                Ok(agent) if self.is_streaming(agent) => {
                    let task = self.end_turn(agent, Ended::StoppedByOrchestrator);
                    ("Stopped.".into(), task)
                }
                Ok(_) => ("It wasn't working.".into(), Task::none()),
                Err(e) => error(e),
            },
            "read_project_memory" => match self.store.read_memory(id) {
                Ok(text) if text.trim().is_empty() => ("The project memory is empty.".into(), Task::none()),
                Ok(text) => (text, Task::none()),
                Err(e) => error(e),
            },
            name @ ("add_to_project_memory" | "rewrite_project_memory") => {
                let Some(text) = arg("text") else {
                    return error("Missing \"text\".".into());
                };
                // Never replace a file that couldn't be read.
                let written = self.store.read_memory(id).and_then(|old| {
                    let new = if name == "add_to_project_memory" { project::with_note(&old, text) } else { format!("{text}\n") };
                    self.store.write_memory(id, &new)
                });
                if let Err(e) = written {
                    return error(e);
                }
                if self.screen == Screen::Project(id) && !self.projects.memory_edited {
                    self.load_memory(id);
                }
                ("Saved to project_memory.md.".into(), Task::none())
            }
            other => error(format!("Unknown tool \"{other}\".")),
        }
    }

    fn find_agent(&self, project: Uuid, name: Option<&str>) -> Result<Uuid, String> {
        let agents = self.agents(project);
        let names = || agents.iter().map(|s| format!("\"{}\"", s.title)).collect::<Vec<_>>().join(", ");
        if agents.is_empty() {
            return Err("There are no agents yet. Start one with create_agent.".into());
        }
        let Some(name) = name else {
            return Err(format!("Missing \"agent\". The agents are: {}.", names()));
        };
        let wanted = name.trim_matches('"').to_lowercase();
        let found = agents.iter().find(|s| s.title.to_lowercase() == wanted);
        found.map(|s| s.id).ok_or_else(|| format!("There is no agent \"{name}\". The agents are: {}.", names()))
    }

    fn load_memory(&mut self, project: Uuid) {
        match self.store.read_memory(project) {
            Ok(text) => {
                self.projects.memory = text_editor::Content::with_text(&text);
                self.projects.memory_read = text;
                self.projects.memory_edited = false;
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn save_memory(&mut self, project: Uuid) {
        let on_disk = match self.store.read_memory(project) {
            Ok(text) => text,
            Err(e) => {
                self.error = Some(e);
                return;
            }
        };
        if on_disk != self.projects.memory_read {
            self.projects.memory_read = on_disk;
            self.error = Some(
                "project_memory.md changed while you were editing. Press Save again to replace it with your text, \
                 or Reload to see the new version."
                    .into(),
            );
            return;
        }
        let text = self.projects.memory.text();
        match self.store.write_memory(project, &text) {
            Ok(()) => {
                self.projects.memory_read = text;
                self.projects.memory_edited = false;
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn open_project(&mut self, id: Uuid) -> Task<Message> {
        let Some(project) = self.project(id) else {
            return Task::none();
        };
        let (session_id, model) = (project.orchestrator, project.orchestrator_model.clone());
        let (name, goal) = (project.name.clone(), text_editor::Content::with_text(&project.goal));
        self.projects.name_draft = name;
        self.projects.goal_draft = goal;
        self.projects.pane = Pane::Agents;
        self.projects.confirm_delete = false;
        self.projects.agent_input = text_editor::Content::new();
        self.load_memory(id);
        self.show_summary = false;
        self.reply_input = text_editor::Content::new();
        self.ensure_rendered(session_id);
        self.screen = Screen::Project(id);
        self.load_context_length(&model)
    }

    /// The model a new project gets for one of its roles: the one picked in
    /// the form, else the one picked for new sessions.
    fn form_model(&self, picked: &Option<String>) -> Option<String> {
        let model = picked.clone().or_else(|| self.selected_model.clone())?;
        (self.model_kind(&model) == ModelKind::Text).then_some(model)
    }

    pub(super) fn update_project(&mut self, event: Event) -> Task<Message> {
        match event {
            Event::TabSelected(tab) => {
                if tab != self.projects.tab {
                    // Settings belongs to neither tab.
                    let current = if self.screen == Screen::Settings { self.tab_home() } else { self.screen };
                    self.projects.tab = tab;
                    self.screen = std::mem::replace(&mut self.projects.other_screen, current);
                    self.reply_input = text_editor::Content::new();
                } else if self.screen == Screen::Settings {
                    self.screen = self.tab_home();
                }
            }
            Event::NewClicked => {
                self.screen = Screen::NewProject;
            }
            Event::NameChanged(name) => self.projects.name = name,
            Event::GoalAction(action) => self.projects.goal.perform(action),
            Event::OrchestratorModelPicked(model) => self.projects.orchestrator_model = Some(model),
            Event::AgentModelPicked(model) => self.projects.agent_model = Some(model),
            Event::Create => {
                let orchestrator = self.form_model(&self.projects.orchestrator_model);
                let agent = self.form_model(&self.projects.agent_model);
                let (Some(orchestrator), Some(agent)) = (orchestrator, agent) else {
                    self.error = Some("Pick a text model for the orchestrator and for the agents first.".into());
                    return Task::none();
                };
                if self.projects.name.trim().is_empty() {
                    self.error = Some("Give the project a name first.".into());
                    return Task::none();
                }
                let (project, session) =
                    Project::new(&self.projects.name, &self.projects.goal.text(), &orchestrator, &agent);
                let (id, session_id) = (project.id, session.id);
                self.projects.list.insert(0, project);
                self.sessions.push(session);
                self.save_project(id);
                self.save(session_id);
                self.projects.name.clear();
                self.projects.goal = text_editor::Content::new();
                return self.open_project(id);
            }
            Event::Opened(id) => return self.open_project(id),
            Event::PaneToggled => self.projects.show_pane = !self.projects.show_pane,
            Event::PaneShown(pane) => {
                if let Pane::Agent(agent) = pane {
                    self.ensure_rendered(agent);
                    self.projects.agent_input = text_editor::Content::new();
                }
                if let (Pane::Memory, Screen::Project(id), false) = (pane, self.screen, self.projects.memory_edited) {
                    self.load_memory(id);
                }
                self.projects.confirm_delete = false;
                self.projects.show_pane = true;
                self.projects.pane = pane;
            }
            Event::AgentInputAction(action) => self.projects.agent_input.perform(action),
            Event::SendToAgent(agent) => {
                let text = self.projects.agent_input.text().trim().to_string();
                if text.is_empty() {
                    return Task::none();
                }
                self.projects.agent_input = text_editor::Content::new();
                self.resume_project(agent);
                return self.send_message(agent, SessionMessage::user(text, Vec::new()));
            }
            Event::Continue(project) => {
                self.projects.held.remove(&project);
                self.projects.unattended.remove(&project);
                self.projects.failures.remove(&project);
                return self.wake_orchestrator(project);
            }
            Event::StopAll(project) => {
                // The orchestrator first, so that it doesn't start on what
                // the agents report.
                let Some(orchestrator) = self.project(project).map(|p| p.orchestrator) else {
                    return Task::none();
                };
                self.projects.held.insert(project);
                let mut tasks = vec![self.end_turn(orchestrator, Ended::StoppedByUser)];
                for session_id in self.project_sessions(project) {
                    tasks.push(self.end_turn(session_id, Ended::StoppedByUser));
                }
                return Task::batch(tasks);
            }
            Event::DeleteAgent(agent) => {
                let Some(link) = self.link(agent) else {
                    return Task::none();
                };
                self.finish_turn(agent);
                let Some(session) = self.session(agent) else {
                    return Task::none();
                };
                let name = session.title.clone();
                if let Err(e) = self.store.delete_session(session) {
                    self.error = Some(format!("Could not delete agent: {e}"));
                    return Task::none();
                }
                self.sessions.retain(|s| s.id != agent);
                self.rendered.remove(&agent);
                self.projects.pane = Pane::Agents;
                if let Some(orchestrator) = self.project(link.project).map(|p| p.orchestrator) {
                    let note = format!("The user deleted the agent \"{name}\" and its session.");
                    self.queue_message(orchestrator, SessionMessage::from_session("the app", note));
                }
            }
            Event::Renamed(id, name) => {
                let trimmed = name.trim().to_string();
                self.projects.name_draft = name;
                if !trimmed.is_empty()
                    && let Some(project) = self.project_mut(id)
                {
                    project.name = trimmed;
                    self.save_project(id);
                }
            }
            Event::GoalEdited(id, action) => {
                let edited = action.is_edit();
                self.projects.goal_draft.perform(action);
                let goal = self.projects.goal_draft.text().trim().to_string();
                if edited && let Some(project) = self.project_mut(id) {
                    project.goal = goal;
                    self.save_project(id);
                }
            }
            Event::AgentModelChanged(id, model) => {
                if let Some(project) = self.project_mut(id) {
                    project.agent_model = model;
                }
                self.share_settings(id);
            }
            Event::MemoryAction(action) => {
                self.projects.memory_edited |= action.is_edit();
                self.projects.memory.perform(action);
            }
            Event::MemorySaved(id) => self.save_memory(id),
            Event::MemoryReloaded(id) => self.load_memory(id),
            Event::DeleteAsked(asked) => self.projects.confirm_delete = asked,
            Event::Delete(id) => {
                let sessions = self.project_sessions(id);
                for session_id in &sessions {
                    self.finish_turn(*session_id);
                }
                self.projects.confirm_delete = false;
                if let Err(e) = self.store.delete_project(id) {
                    self.error = Some(format!("Could not delete project: {e}"));
                    return Task::none();
                }
                self.sessions.retain(|s| !sessions.contains(&s.id));
                self.rendered.retain(|session_id, _| !sessions.contains(session_id));
                self.projects.list.retain(|p| p.id != id);
                self.mcp.close_scope(id);
                self.projects.held.remove(&id);
                self.projects.unattended.remove(&id);
                self.projects.failures.remove(&id);
                self.screen = Screen::NewProject;
            }
        }
        Task::none()
    }

    /// Changes the orchestrator's model from the project settings.
    pub(super) fn set_orchestrator_model(&mut self, project: Uuid, model: String) {
        if let Some(project) = self.project_mut(project) {
            project.orchestrator_model = model;
        }
        self.share_settings(project);
    }

    // Views.

    pub(super) fn view_tabs(&self) -> Element<'_, Message> {
        TabBar::new(|tab| Message::Project(Event::TabSelected(tab)))
            .push(Tab::Agents, TabLabel::Text("Agents".into()))
            .push(Tab::Projects, TabLabel::Text("Projects".into()))
            .set_active_tab(&self.projects.tab)
            .tab_width(Fill)
            .width(Fill)
            .text_size(14.0)
            .padding(3.0)
            .style(tab_style)
            .into()
    }

    pub(super) fn view_project_list(&self) -> Element<'_, Message> {
        let new_style = if self.screen == Screen::NewProject { button::primary } else { button::secondary };
        let mut list = column![
            button(text("New Project +").width(Fill))
                .style(new_style)
                .width(Fill)
                .padding([8, 12])
                .on_press(Message::Project(Event::NewClicked))
        ]
        .spacing(4);
        for project in &self.projects.list {
            let selected = self.screen == Screen::Project(project.id);
            let sessions = self.project_sessions(project.id);
            let label = if sessions.iter().any(|c| self.awaiting_approval(*c).is_some()) {
                format!("{} (needs approval)", project.name)
            } else if sessions.iter().any(|c| self.is_streaming(*c)) {
                format!("{} …", project.name)
            } else {
                project.name.clone()
            };
            list = list.push(
                button(text(label).size(14).width(Fill))
                    .style(if selected { button::primary } else { button::text })
                    .width(Fill)
                    .padding([6, 12])
                    .on_press(Message::Project(Event::Opened(project.id))),
            );
        }
        list.into()
    }

    /// A model choice for a role in a project. Image models can't use tools,
    /// so only text models are offered.
    fn role_model_picker<'a>(&self, current: Option<&str>, on_pick: impl Fn(String) -> Message + 'a) -> Element<'a, Message> {
        let mut models: Vec<String> =
            self.selectable_models().into_iter().filter(|m| m.kind == ModelKind::Text).map(|m| m.name).collect();
        let current = current.map(str::to_string);
        if let Some(current) = &current
            && !models.contains(current)
        {
            models.insert(0, current.clone());
        }
        pick_list(models, current, on_pick).placeholder("Choose a model").width(Fill).into()
    }

    pub(super) fn view_new_project(&self) -> Element<'_, Message> {
        let models: Element<'_, Message> = match &self.models {
            Models::Loaded(_) => {
                let orchestrator = self.form_model(&self.projects.orchestrator_model);
                let agent = self.form_model(&self.projects.agent_model);
                row![
                    column![
                        text("Orchestrator model"),
                        self.role_model_picker(orchestrator.as_deref(), |m| {
                            Message::Project(Event::OrchestratorModelPicked(m))
                        }),
                        text("The one you talk to. It plans the work and hands it out.").size(13).style(text::secondary),
                    ]
                    .spacing(6)
                    .width(Fill),
                    column![
                        text("Agents model"),
                        self.role_model_picker(agent.as_deref(), |m| Message::Project(Event::AgentModelPicked(m))),
                        text("Used by every agent the orchestrator starts.").size(13).style(text::secondary),
                    ]
                    .spacing(6)
                    .width(Fill),
                ]
                .spacing(16)
                .into()
            }
            _ => self.model_picker(),
        };
        let ready = !self.projects.name.trim().is_empty()
            && self.form_model(&self.projects.orchestrator_model).is_some()
            && self.form_model(&self.projects.agent_model).is_some();
        let create = Message::Project(Event::Create);
        let content = column![
            text("New project").size(34),
            text("Tell the orchestrator what you want to achieve. It starts agents to work on the parts.")
                .style(text::secondary),
            column![
                text("Name"),
                text_input("What to call the project", &self.projects.name)
                    .on_input(|name| Message::Project(Event::NameChanged(name)))
                    .padding(10),
            ]
            .spacing(6),
            column![
                text("Goal"),
                text_editor(&self.projects.goal)
                    .placeholder("What are you working towards? Every session in the project sees this.")
                    .on_action(|action| Message::Project(Event::GoalAction(action)))
                    .padding(10)
                    .height(140),
            ]
            .spacing(6),
            models,
            button(text("Create project")).padding([12, 20]).on_press_maybe(ready.then_some(create)),
        ]
        .spacing(18)
        .max_width(CONTENT_MAX_WIDTH);
        container(content).center(Fill).padding(24).into()
    }

    pub(super) fn view_project(&self, id: Uuid) -> Element<'_, Message> {
        match self.project(id) {
            Some(project) => self.view_session(project.orchestrator),
            None => container(text("This project no longer exists.")).center(Fill).into(),
        }
    }

    /// The button in the session header that shows or hides the project pane.
    pub(super) fn pane_toggle(&self, project: &Project) -> Element<'_, Message> {
        let label = match (self.projects.show_pane, self.agents(project.id).len()) {
            (true, _) => "Hide agents".to_string(),
            (false, 0) => "Agents".to_string(),
            (false, n) => format!("Agents ({n})"),
        };
        button(text(label).size(13)).style(button::secondary).on_press(Message::Project(Event::PaneToggled)).into()
    }

    /// What needs the user's attention, above the orchestrator's message box:
    /// agents waiting for approval, and messages that are waiting.
    pub(super) fn view_project_notices(&self, project: &Project) -> Option<Element<'_, Message>> {
        let mut notices = column![].spacing(8);
        let mut any = false;
        for agent in self.agents(project.id) {
            let call = self
                .awaiting_approval(agent.id)
                .and_then(|(message, index)| agent.messages.get(message)?.tool_calls.get(index));
            if let Some(call) = call {
                any = true;
                notices = notices.push(
                    container(
                        column![
                            row![
                                text(format!("Agent \"{}\" wants to:", agent.title)).size(13).width(Fill),
                                button(text("Open").size(12))
                                    .style(button::text)
                                    .padding([2, 6])
                                    .on_press(Message::Project(Event::PaneShown(Pane::Agent(agent.id)))),
                            ]
                            .align_y(Alignment::Center),
                            // In full: this is what the user agrees to.
                            text(call.summary()).font(theme::MONO).size(13),
                            approval_buttons(agent.id, call, true),
                        ]
                        .spacing(8),
                    )
                    .padding([8, 12])
                    .width(Fill)
                    .style(container::bordered_box),
                );
            }
        }
        let waiting = self.session(project.orchestrator).map_or(0, |s| s.inbox.len());
        if waiting > 0 {
            any = true;
            let busy = self.is_streaming(project.orchestrator);
            let messages = if waiting == 1 { "1 message".to_string() } else { format!("{waiting} messages") };
            let label = if busy {
                format!("{messages} waiting. The orchestrator reads them before its next step.")
            } else {
                format!("{messages} waiting for the orchestrator.")
            };
            let go_on = (!busy).then(|| {
                button(text("Continue").size(13)).on_press(Message::Project(Event::Continue(project.id)))
            });
            notices = notices.push(
                row![text(label).size(13)].push(go_on).spacing(10).align_y(Alignment::Center),
            );
        }
        any.then(|| scrollable(notices).height(Length::Shrink).into())
            .map(|notices: Element<'_, Message>| container(notices).max_height(260).into())
    }

    /// The pane beside an open project, if it is shown.
    pub(super) fn view_project_pane(&self) -> Option<Element<'_, Message>> {
        let Screen::Project(id) = self.screen else {
            return None;
        };
        let project = self.project(id).filter(|_| self.projects.show_pane)?;
        let pane = self.projects.pane;
        let tab = |label, target: Pane, active: bool| {
            button(text(label).size(13))
                .style(if active { button::primary } else { button::secondary })
                .on_press(Message::Project(Event::PaneShown(target)))
        };
        let top = row![
            tab("Agents", Pane::Agents, matches!(pane, Pane::Agents | Pane::Agent(_))),
            tab("Memory", Pane::Memory, pane == Pane::Memory),
            space().width(Fill),
            tab("Project settings", Pane::Settings, pane == Pane::Settings),
        ]
        .spacing(8)
        .padding([10, 12]);
        let agent = match pane {
            Pane::Agent(agent) => self.session(agent),
            _ => None,
        };
        let content = match (pane, agent) {
            (_, Some(agent)) => self.view_agent(agent),
            (Pane::Memory, _) => self.view_memory(project),
            (Pane::Settings, _) => self.view_project_settings(project),
            _ => self.view_agents(project),
        };
        Some(column![top, rule::horizontal(1), content].width(Length::Fixed(PANE_WIDTH)).height(Fill).into())
    }

    fn view_agents(&self, project: &Project) -> Element<'_, Message> {
        let agents = self.agents(project.id);
        if agents.is_empty() {
            let mut help = column![
                text("No agents yet.").size(14),
                text("The orchestrator starts agents when there is work to hand out. They show up here, and you can \
                      read along and write to them.")
                    .size(13)
                    .style(text::secondary),
            ]
            .spacing(10)
            .padding(16);
            if project.allowed_folders.is_empty() {
                help = help
                    .push(
                        text("The project has no folders yet. Add one to let the models read, write and run commands there.")
                            .size(13),
                    )
                    .push(
                        button(text("Add folder…").size(13))
                            .style(button::secondary)
                            .on_press(Message::AddFolderClicked(project.orchestrator)),
                    );
            }
            return help.into();
        }
        let rows = agents.into_iter().map(|agent| {
            let state = self.agent_state(agent);
            let last = agent.messages.iter().rev().find(|m| m.role == Role::Assistant && !m.content.trim().is_empty());
            button(
                column![
                    text(&agent.title).size(14),
                    text(state.text).size(12).style(if state.needs_user { text::warning } else if state.working { text::primary } else { text::secondary }),
                ]
                .push(last.map(|m| text(one_line(&m.content, 110)).size(12).style(text::secondary)))
                .spacing(3)
                .width(Fill),
            )
            .style(agent_row_style)
            .padding([8, 12])
            .width(Fill)
            .on_press(Message::Project(Event::PaneShown(Pane::Agent(agent.id))))
            .into()
        });
        let working = self.project_sessions(project.id).iter().any(|c| self.is_streaming(*c));
        let stop = working.then(|| {
            button(text("Stop orchestrator and agents").size(13))
                .style(button::danger)
                .on_press(Message::Project(Event::StopAll(project.id)))
        });
        column![scrollable(column(rows).spacing(6)).height(Fill)].push(stop).spacing(10).padding(12).into()
    }

    fn view_agent<'a>(&'a self, agent: &'a Session) -> Element<'a, Message> {
        let id = agent.id;
        let state = self.agent_state(agent);
        let end = if state.working {
            button(text("Stop").size(12)).style(button::danger).on_press(Message::StopStreaming(id))
        } else {
            button(text("Delete").size(12)).style(button::text).on_press(Message::Project(Event::DeleteAgent(id)))
        };
        let header = row![
            button(text("Back").size(12))
                .style(button::text)
                .on_press(Message::Project(Event::PaneShown(Pane::Agents))),
            column![
                text(&agent.title).size(15),
                text(state.text).size(12).style(if state.needs_user { text::warning } else { text::secondary }),
            ]
            .width(Fill),
            end,
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .padding([8, 12]);
        let send = (!self.projects.agent_input.text().trim().is_empty())
            .then_some(Message::Project(Event::SendToAgent(id)));
        let waiting = (!agent.inbox.is_empty()).then(|| {
            let label = if state.working { "Your message is read before the next step." } else { "A message is waiting; it is read with the next one." };
            text(label).size(12).style(text::secondary)
        });
        let input = row![
            composer(
                "Message this agent…",
                &self.projects.agent_input,
                |action| Message::Project(Event::AgentInputAction(action)),
                send.clone(),
            ),
            button(text("Send")).padding([12, 14]).on_press_maybe(send),
        ]
        .spacing(8)
        .align_y(Alignment::End);
        column![
            header,
            rule::horizontal(1),
            scrollable(selectable::area(id, self.view_messages(id, agent))).anchor_bottom().height(Fill).width(Fill),
            container(column![].push(waiting).push(input).spacing(6)).padding(12),
        ]
        .into()
    }

    fn view_memory(&self, project: &Project) -> Element<'_, Message> {
        let id = project.id;
        let edited = self.projects.memory_edited;
        column![
            text("project_memory.md").size(18),
            text("Notes every session in this project sees. The models add to it as they work, and you can edit it.")
                .size(13)
                .style(text::secondary),
            // Scrolls inside, so that a long file doesn't push the buttons out.
            text_editor(&self.projects.memory)
                .placeholder("Nothing here yet.")
                .on_action(|action| Message::Project(Event::MemoryAction(action)))
                .size(14)
                .padding(10)
                .height(Fill),
            row![
                button(text("Save").size(13)).on_press_maybe(edited.then_some(Message::Project(Event::MemorySaved(id)))),
                button(text("Reload").size(13))
                    .style(button::secondary)
                    .on_press(Message::Project(Event::MemoryReloaded(id))),
            ]
            .spacing(8),
            text(self.store.memory_path(id).display().to_string()).size(11).style(text::secondary),
        ]
        .spacing(10)
        .padding(16)
        .into()
    }

    fn view_project_settings(&self, project: &Project) -> Element<'_, Message> {
        let id = project.id;
        let orchestrator = project.orchestrator;
        let label = |s| text(s).size(13);
        let delete: Element<'_, Message> = if self.projects.confirm_delete {
            column![
                text("Delete the project, its memory and all of its sessions? Files in your folders stay.").size(13),
                row![
                    button(text("Delete project").size(13))
                        .style(button::danger)
                        .on_press(Message::Project(Event::Delete(id))),
                    button(text("Cancel").size(13))
                        .style(button::secondary)
                        .on_press(Message::Project(Event::DeleteAsked(false))),
                ]
                .spacing(8),
            ]
            .spacing(8)
            .into()
        } else {
            button(text("Delete project…").size(13))
                .style(button::danger)
                .on_press(Message::Project(Event::DeleteAsked(true)))
                .into()
        };
        let access = self.session(orchestrator).map(|session| self.view_access(orchestrator, session));
        let content = column![
            text("Project settings").size(18),
            label("Name"),
            text_input("Project name", &self.projects.name_draft)
                .on_input(move |name| Message::Project(Event::Renamed(id, name)))
                .padding(8),
            label("Goal"),
            text_editor(&self.projects.goal_draft)
                .placeholder("What are you working towards?")
                .on_action(move |action| Message::Project(Event::GoalEdited(id, action)))
                .size(14)
                .padding(8)
                .height(120),
            label("Orchestrator model"),
            self.role_model_picker(Some(&project.orchestrator_model), move |m| Message::SessionModelSelected(orchestrator, m)),
            label("Agents model"),
            self.role_model_picker(Some(&project.agent_model), move |m| {
                Message::Project(Event::AgentModelChanged(id, m))
            }),
        ]
        .push(access)
        .push(rule::horizontal(1))
        .push(text("Changes are saved as you make them and apply to the orchestrator and every agent.").size(12).style(text::secondary))
        .push(delete)
        .spacing(10)
        .padding(16);
        scrollable(content).height(Fill).into()
    }
}

/// An agent's report: the app's note, what the user told the agent directly
/// since its last reply, and its last reply.
fn report_text(session: &Session, note: &str) -> String {
    let is_reply =
        |m: &SessionMessage| m.role == Role::Assistant && m.tool_calls.is_empty() && !m.content.trim().is_empty();
    let messages = &session.messages;
    let end = if messages.last().is_some_and(is_reply) { messages.len() - 1 } else { messages.len() };
    let start = messages[..end].iter().rposition(is_reply).map_or(0, |i| i + 1);
    let turn = &messages[start..];
    let mut text = note.to_string();
    for message in turn.iter().filter(|m| m.role == Role::User && m.from.is_none()) {
        text.push_str(&format!("(The user wrote to this agent: \"{}\")\n\n", context::shorten(&message.content, 1_000)));
    }
    match turn.iter().rev().find(|m| m.role == Role::Assistant && !m.content.trim().is_empty()) {
        Some(reply) => text.push_str(&context::shorten(reply.content.trim(), REPORT_MAX_CHARS)),
        None => text.push_str("(The agent wrote nothing.)"),
    }
    text
}

/// A message that came from another session in the project, set apart from
/// what the user wrote.
pub(super) fn sent_message<'a>(from: &str, body: Element<'a, Message>) -> Element<'a, Message> {
    container(column![text(format!("From {from}")).size(12).style(text::secondary), body].spacing(6))
        .padding([10, 14])
        .width(Fill)
        .style(container::rounded_box)
        .into()
}

/// Text on one line, cut to `max` characters.
pub(super) fn one_line(text: &str, max: usize) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= max {
        return line;
    }
    line.chars().take(max).chain(['…']).collect()
}

fn tab_style(theme: &Theme, status: iced_aw::style::Status) -> iced_aw::style::tab_bar::Style {
    use iced_aw::style::Status;
    let palette = theme.extended_palette();
    let pair = match status {
        Status::Active => palette.primary.base,
        Status::Hovered => palette.background.strong,
        _ => palette.background.weak,
    };
    iced_aw::style::tab_bar::Style {
        tab_label_background: pair.color.into(),
        tab_label_border_width: 0.0,
        text_color: pair.text,
        tab_border_radius: 4.0.into(),
        ..Default::default()
    }
}

fn agent_row_style(theme: &Theme, status: button::Status) -> button::Style {
    let palette = theme.extended_palette();
    let pair = match status {
        button::Status::Hovered | button::Status::Pressed => palette.background.strong,
        _ => palette.background.weak,
    };
    button::Style {
        background: Some(pair.color.into()),
        text_color: pair.text,
        border: iced::border::rounded(6),
        ..Default::default()
    }
}
