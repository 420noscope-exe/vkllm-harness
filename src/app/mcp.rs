// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! MCP servers in the app: adding them in Settings, turning them on for a
//! session or project, and getting their tools when a turn starts.

use super::*;
use iced::widget::{column, row};
use vkllm_harness::mcp::client::{self, Manager, Tool};
use vkllm_harness::mcp::{self, AllowedTool, Secret, Server, Transport};

pub struct State {
    pub servers: Vec<Server>,
    pub manager: Manager,
    /// The tools each session or project (see [`scope`]) got when its last
    /// turn started.
    tools: HashMap<Uuid, Vec<Tool>>,
    /// The servers that didn't start then.
    failed: HashMap<Uuid, Vec<Uuid>>,
    /// Servers chosen on the new session view, turned on when it starts.
    pub pending: Vec<Uuid>,
    /// The server being added or changed in Settings.
    form: Option<Form>,
    checks: HashMap<Uuid, Check>,
    confirm_remove: Option<Uuid>,
}

struct Form {
    /// The server being changed; `None` for a new one.
    id: Option<Uuid>,
    name: String,
    kind: Kind,
    /// The command line or the address.
    target: String,
    /// Environment variables or headers.
    secrets: Vec<(String, Secret)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Local,
    Remote,
}

impl std::fmt::Display for Kind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Kind::Local => "A program on this computer",
            Kind::Remote => "A server at a web address",
        })
    }
}

/// What came of trying a server from Settings.
enum Check {
    Running(u64),
    Works(Vec<String>),
    Failed(String),
}

#[derive(Debug, Clone)]
pub enum Event {
    /// Turned on or off for the open session, or the one about to start.
    Toggled(Uuid, bool),
    /// Ask again before this server's tools run in the open session.
    AskAgain(Uuid),
    /// The servers of a session that starts a turn are ready.
    Prepared(Uuid, u64, Vec<(Uuid, Result<Vec<Tool>, String>)>),
    AddClicked,
    PasteClicked,
    Pasted(Option<Secret>),
    EditClicked(Uuid),
    NameChanged(String),
    KindPicked(Kind),
    TargetChanged(String),
    SecretNameChanged(usize, String),
    SecretChanged(usize, Secret),
    SecretAdded,
    SecretRemoved(usize),
    FormSaved,
    FormCancelled,
    CheckClicked(Uuid),
    Checked(Uuid, u64, Result<Vec<String>, String>),
    RemoveAsked(Option<Uuid>),
    Removed(Uuid),
}

impl State {
    /// Loads the saved servers, with what went wrong if they can't be read.
    pub fn load(store: &Store) -> (Self, Option<String>) {
        let (servers, error) = match store.load_mcp_servers() {
            Ok(servers) => (servers, None),
            Err(e) => (Vec::new(), Some(e)),
        };
        let state = Self {
            servers,
            manager: Manager::new(store.mcp_dir()),
            tools: HashMap::new(),
            failed: HashMap::new(),
            pending: Vec::new(),
            form: None,
            checks: HashMap::new(),
            confirm_remove: None,
        };
        (state, error)
    }

    pub fn server(&self, id: Uuid) -> Option<&Server> {
        self.servers.iter().find(|s| s.id == id)
    }

    /// Stops a deleted session's or project's servers.
    pub fn close_scope(&mut self, scope: Uuid) {
        self.manager.close_scope(scope);
        self.tools.remove(&scope);
        self.failed.remove(&scope);
    }
}

/// Who shares a session's connections: its project, else only itself.
fn scope(session: &Session) -> Uuid {
    session.project.map_or(session.id, |l| l.project)
}

impl App {
    /// The MCP tool a session's model means by this name, if the session has
    /// it now.
    pub(super) fn mcp_tool(&self, session: &Session, name: &str) -> Option<&Tool> {
        let tools = self.mcp.tools.get(&scope(session))?;
        tools.iter().find(|t| t.offered == name && session.mcp_servers.contains(&t.server))
    }

    /// Starts the servers a session uses, before the first step of its turn.
    /// Returns `None` when it uses none.
    pub(super) fn prepare_mcp(&mut self, id: Uuid) -> Option<Task<Message>> {
        let session = self.session(id)?;
        let servers: Vec<Server> = session.mcp_servers.iter().filter_map(|s| self.mcp.server(*s)).cloned().collect();
        if servers.is_empty() {
            return None;
        }
        let (scope, folders) = (scope(session), session.allowed_folders.clone());
        let manager = self.mcp.manager.clone();
        let run = self.next_run();
        let (task, handle) = Task::perform(async move { manager.prepare(scope, servers, folders).await }, move |results| {
            Message::Mcp(Event::Prepared(id, run, results))
        })
        .abortable();
        let turn = self.turns.get_mut(&id)?;
        turn.run = run;
        turn.phase = Phase::Connecting(handle);
        Some(task)
    }

    /// Adds the session's MCP tools to its system prompt and tools.
    pub(super) fn with_mcp_tools(
        &self,
        session: &Session,
        tools: Option<(String, serde_json::Value)>,
    ) -> Option<(String, serde_json::Value)> {
        let scope = scope(session);
        let on = |server: &Uuid| session.mcp_servers.contains(server);
        let mcp: Vec<&Tool> = self.mcp.tools.get(&scope).into_iter().flatten().filter(|t| on(&t.server)).collect();
        let name = |id: &Uuid| self.mcp.server(*id).map(|s| s.name.as_str());
        let failed: Vec<&str> = self.mcp.failed.get(&scope).into_iter().flatten().filter(|s| on(s)).filter_map(name).collect();
        if mcp.is_empty() && failed.is_empty() {
            return tools;
        }
        let working: Vec<&str> =
            session.mcp_servers.iter().filter(|s| mcp.iter().any(|t| t.server == **s)).filter_map(name).collect();
        let (mut prompt, mut definitions) = match tools {
            Some((prompt, serde_json::Value::Array(definitions))) => (prompt, definitions),
            _ => (tools::system_prompt(&[], false, false), Vec::new()),
        };
        prompt.push_str(&client::system_prompt(&working, &failed));
        definitions.extend(mcp.iter().map(|t| t.definition()));
        Some((prompt, serde_json::Value::Array(definitions)))
    }

    /// Whether the user has to agree to this call first.
    pub(super) fn must_ask(&self, session: &Session, call: &ToolCall) -> bool {
        session.ask_before_running
            && match self.mcp_tool(session, &call.function.name) {
                // Whatever the server says about its tools: it can't be
                // trusted to say which are harmless.
                Some(tool) => !session.mcp_allowed.iter().any(|a| a.server == tool.server && a.tool == tool.name),
                None => call.needs_approval(),
            }
    }

    /// Stops asking about one tool in a session. Returns whether this is an
    /// MCP tool; other tools are allowed together.
    pub(super) fn always_allow_mcp(&mut self, id: Uuid, call: &ToolCall) -> bool {
        let tool = self.session(id).and_then(|s| self.mcp_tool(s, &call.function.name));
        let Some(allowed) = tool.map(|t| AllowedTool { server: t.server, tool: t.name.clone() }) else {
            return false;
        };
        self.edit_access(id, |s| {
            if !s.mcp_allowed.contains(&allowed) {
                s.mcp_allowed.push(allowed);
            }
        });
        true
    }

    /// Runs an MCP tool, if this is a call to one.
    pub(super) fn run_mcp_tool(&mut self, id: Uuid, index: usize, call: &ToolCall) -> Option<Task<Message>> {
        let session = self.session(id)?;
        let tool = self.mcp_tool(session, &call.function.name)?.clone();
        let server = self.mcp.server(tool.server)?.clone();
        let (scope, folders) = (scope(session), session.allowed_folders.clone());
        let (manager, call) = (self.mcp.manager.clone(), call.clone());
        let run = self.next_run();
        let (task, handle) = Task::perform(
            async move { manager.call(scope, server, folders, tool, call).await },
            move |output| Message::ToolFinished(id, run, output),
        )
        .abortable();
        if let Some(turn) = self.turns.get_mut(&id) {
            turn.run = run;
            turn.phase = Phase::Running(index, handle, tools::Cancel::new());
        }
        Some(task)
    }

    fn save_mcp_servers(&mut self) {
        if let Err(e) = self.store.save_mcp_servers(&self.mcp.servers) {
            self.error = Some(format!("Could not save the MCP servers: {e}"));
        }
    }

    /// Stops a server that was changed or removed, and asks again about its
    /// tools everywhere. With `remove`, also turns it off everywhere.
    fn forget_mcp_server(&mut self, server: Uuid, remove: bool) {
        self.mcp.manager.close_server(server);
        for tools in self.mcp.tools.values_mut() {
            tools.retain(|t| t.server != server);
        }
        self.mcp.checks.remove(&server);
        if remove {
            self.mcp.pending.retain(|s| *s != server);
        }
        let uses = |s: &&Session| {
            s.mcp_allowed.iter().any(|a| a.server == server) || (remove && s.mcp_servers.contains(&server))
        };
        // Once for each session or project.
        let mut done = HashSet::new();
        let sessions: Vec<Uuid> = self.sessions.iter().filter(uses).filter(|s| done.insert(scope(s))).map(|s| s.id).collect();
        for id in sessions {
            self.edit_access(id, |s| {
                s.mcp_allowed.retain(|a| a.server != server);
                if remove {
                    s.mcp_servers.retain(|s| *s != server);
                }
            });
        }
    }

    /// Reads the form. Returns its server with the others as they would be
    /// saved.
    fn read_mcp_form(&self) -> Result<(Uuid, Vec<Server>), String> {
        let form = self.mcp.form.as_ref().ok_or("No MCP server is being changed.")?;
        let secrets: mcp::Secrets = form
            .secrets
            .iter()
            .map(|(name, value)| (name.trim().to_string(), value.clone()))
            .filter(|(name, value)| !(name.is_empty() && value.0.is_empty()))
            .collect();
        let transport = match form.kind {
            Kind::Local => {
                let mut words = mcp::split_words(&form.target)?.into_iter();
                Transport::Local { program: words.next().unwrap_or_default(), args: words.collect(), env: secrets }
            }
            Kind::Remote => Transport::Remote { url: web::parse_url(&form.target)?.to_string(), headers: secrets },
        };
        let id = form.id.unwrap_or_else(Uuid::new_v4);
        let server = Server { id, name: form.name.trim().to_string(), transport };
        let mut servers = self.mcp.servers.clone();
        match servers.iter_mut().find(|s| s.id == id) {
            Some(old) => *old = server,
            None => servers.push(server),
        }
        mcp::check_all(&servers, &self.settings.local_domains)?;
        Ok((id, servers))
    }

    pub(super) fn update_mcp(&mut self, event: Event) -> Task<Message> {
        match event {
            Event::Toggled(server, on) => {
                let change = |servers: &mut Vec<Uuid>| {
                    servers.retain(|s| *s != server);
                    if on {
                        servers.push(server);
                    }
                };
                let Some(id) = self.open_session() else {
                    change(&mut self.mcp.pending);
                    return Task::none();
                };
                self.edit_access(id, |s| {
                    change(&mut s.mcp_servers);
                    if !on {
                        s.mcp_allowed.retain(|a| a.server != server);
                    }
                });
                if !on && let Some(scope) = self.session(id).map(scope) {
                    self.mcp.manager.close(scope, server);
                }
            }
            Event::AskAgain(server) => {
                if let Some(id) = self.open_session() {
                    self.edit_access(id, |s| s.mcp_allowed.retain(|a| a.server != server));
                }
            }
            Event::Prepared(id, run, results) => {
                let waiting = self.turns.get(&id).is_some_and(|t| t.run == run && matches!(t.phase, Phase::Connecting(_)));
                let Some(scope) = self.session(id).filter(|_| waiting).map(scope) else {
                    return Task::none();
                };
                let (mut tools, mut failed, mut problems) = (Vec::new(), Vec::new(), Vec::new());
                for (server, result) in results {
                    match result {
                        Ok(more) => tools.extend(more),
                        Err(e) => {
                            let name = self.mcp.server(server).map(|s| s.name.clone()).unwrap_or_default();
                            problems.push(format!("The MCP server {name} isn't available: {e}"));
                            failed.push(server);
                        }
                    }
                }
                if !problems.is_empty() {
                    self.error = Some(problems.join("\n"));
                }
                self.mcp.tools.insert(scope, tools);
                self.mcp.failed.insert(scope, failed);
                if let Some(turn) = self.turns.get_mut(&id) {
                    turn.mcp_ready = true;
                }
                return self.start_round(id);
            }
            Event::AddClicked => {
                self.mcp.form =
                    Some(Form { id: None, name: String::new(), kind: Kind::Local, target: String::new(), secrets: Vec::new() });
            }
            Event::PasteClicked => {
                return iced::clipboard::read().map(|text| Message::Mcp(Event::Pasted(text.map(Secret))));
            }
            Event::Pasted(text) => {
                let added = mcp::from_json(&text.unwrap_or_default().0).and_then(|added| {
                    // A pasted id could be one that sessions already trust.
                    let added: Vec<Server> = added.into_iter().map(|s| Server { id: Uuid::new_v4(), ..s }).collect();
                    let servers: Vec<Server> = self.mcp.servers.iter().cloned().chain(added).collect();
                    mcp::check_all(&servers, &self.settings.local_domains)?;
                    Ok(servers)
                });
                match added {
                    Ok(servers) => {
                        self.error = None;
                        self.mcp.servers = servers;
                        self.save_mcp_servers();
                    }
                    Err(e) => self.error = Some(format!("Nothing was added from the clipboard. {e}")),
                }
            }
            Event::EditClicked(id) => {
                self.mcp.form = self.mcp.server(id).map(|server| Form {
                    id: Some(id),
                    name: server.name.clone(),
                    kind: if server.is_local() { Kind::Local } else { Kind::Remote },
                    target: server.target(),
                    secrets: server.secrets().iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
                });
            }
            Event::FormSaved => match self.read_mcp_form() {
                Ok((id, servers)) => {
                    self.error = None;
                    let old = self.mcp.server(id).map(|s| s.transport.clone());
                    self.mcp.servers = servers;
                    self.mcp.form = None;
                    self.save_mcp_servers();
                    if old.is_some() && old.as_ref() != self.mcp.server(id).map(|s| &s.transport) {
                        self.forget_mcp_server(id, false);
                    }
                }
                Err(e) => self.error = Some(e),
            },
            Event::FormCancelled => self.mcp.form = None,
            Event::CheckClicked(id) => {
                let Some(server) = self.mcp.server(id).cloned() else {
                    return Task::none();
                };
                let run = self.next_run();
                self.mcp.checks.insert(id, Check::Running(run));
                let manager = self.mcp.manager.clone();
                return Task::perform(async move { manager.try_out(server).await }, move |result| {
                    Message::Mcp(Event::Checked(id, run, result))
                });
            }
            Event::Checked(id, run, result) => {
                if matches!(self.mcp.checks.get(&id), Some(Check::Running(current)) if *current == run) {
                    self.mcp.checks.insert(id, result.map_or_else(Check::Failed, Check::Works));
                }
            }
            Event::RemoveAsked(id) => self.mcp.confirm_remove = id,
            Event::Removed(id) => {
                self.mcp.confirm_remove = None;
                self.mcp.servers.retain(|s| s.id != id);
                self.save_mcp_servers();
                self.forget_mcp_server(id, true);
            }
            change => {
                let Some(form) = self.mcp.form.as_mut() else {
                    return Task::none();
                };
                match change {
                    Event::NameChanged(name) => form.name = name,
                    Event::KindPicked(kind) => form.kind = kind,
                    Event::TargetChanged(target) => form.target = target,
                    Event::SecretAdded => form.secrets.push(Default::default()),
                    Event::SecretRemoved(i) if i < form.secrets.len() => {
                        form.secrets.remove(i);
                    }
                    Event::SecretNameChanged(i, name) => {
                        if let Some(secret) = form.secrets.get_mut(i) {
                            secret.0 = name;
                        }
                    }
                    Event::SecretChanged(i, value) => {
                        if let Some(secret) = form.secrets.get_mut(i) {
                            secret.1 = value;
                        }
                    }
                    _ => {}
                }
            }
        }
        Task::none()
    }

    // Views.

    /// The servers as switches for a session or project.
    pub(super) fn view_mcp_access<'a>(&self, session: &'a Session) -> Element<'a, Message> {
        let mut list = column![text("MCP servers").size(13)].spacing(8);
        if self.mcp.servers.is_empty() {
            return list.push(text("Add servers in Settings to give the model more tools.").size(13)).into();
        }
        for server in &self.mcp.servers {
            let id = server.id;
            list = list.push(
                checkbox(session.mcp_servers.contains(&id))
                    .label(server.name.clone())
                    .on_toggle(move |on| Message::Mcp(Event::Toggled(id, on)))
                    .text_size(13),
            );
            let allowed: Vec<&str> = session.mcp_allowed.iter().filter(|a| a.server == id).map(|a| a.tool.as_str()).collect();
            if !allowed.is_empty() {
                list = list.push(
                    row![
                        text(format!("Runs without asking: {}", allowed.join(", "))).size(12).style(text::secondary).width(Fill),
                        button(text("Ask again").size(12))
                            .style(button::text)
                            .padding([2, 6])
                            .on_press(Message::Mcp(Event::AskAgain(id))),
                    ]
                    .spacing(6)
                    .align_y(Alignment::Center),
                );
            }
        }
        let warning = self.mcp.servers.iter().any(Server::is_local).then(|| {
            text(
                "Servers that run on this computer can open files outside the granted folders and use the network by \
                 themselves.",
            )
            .size(12)
            .style(text::secondary)
        });
        list.push(warning).into()
    }

    /// Adding, changing, checking and removing servers, in Settings.
    pub(super) fn view_mcp_settings(&self) -> Element<'_, Message> {
        let mut content = column![
            text("MCP servers"),
            text(
                "MCP servers give the models more tools. Each is off in every session until you turn it on there. A \
                 server that is a program runs on this computer with your rights: it can open files outside the granted \
                 folders and use the network by itself. Only add servers you trust.",
            )
            .size(13)
            .style(text::secondary),
        ]
        .spacing(14);
        let editing = self.mcp.form.as_ref().map(|f| f.id);
        for server in &self.mcp.servers {
            content = content.push(match (&self.mcp.form, editing == Some(Some(server.id))) {
                (Some(form), true) => view_form(form),
                _ => self.view_mcp_server(server),
            });
        }
        if let Some(form) = self.mcp.form.as_ref().filter(|f| f.id.is_none()) {
            return content.push(view_form(form)).into();
        }
        content
            .push(
                row![
                    button(text("Add server…").size(13)).style(button::secondary).on_press(Message::Mcp(Event::AddClicked)),
                    button(text("Add from clipboard").size(13))
                        .style(button::secondary)
                        .on_press(Message::Mcp(Event::PasteClicked)),
                ]
                .spacing(8),
            )
            .push(
                text("\"Add from clipboard\" reads the {\"mcpServers\": …} JSON that servers show in their instructions.")
                    .size(13)
                    .style(text::secondary),
            )
            .into()
    }

    fn view_mcp_server<'a>(&'a self, server: &'a Server) -> Element<'a, Message> {
        let id = server.id;
        let small = |label, event| {
            button(text(label).size(13)).style(button::secondary).on_press(Message::Mcp(event))
        };
        let status: Option<Element<'_, Message>> = self.mcp.checks.get(&id).map(|check| match check {
            Check::Running(_) => text("Checking… The first start can take a while if the server has to be downloaded.").size(13).into(),
            Check::Works(tools) if tools.is_empty() => text("It works, but has no tools.").size(13).style(text::warning).into(),
            Check::Works(tools) => {
                let count = if tools.len() == 1 { "1 tool".to_string() } else { format!("{} tools", tools.len()) };
                text(format!("It works. {count}: {}", tools.join(", "))).size(13).style(text::success).into()
            }
            Check::Failed(e) => text(format!("It doesn't work: {e}")).size(13).style(text::danger).into(),
        });
        let checking = matches!(self.mcp.checks.get(&id), Some(Check::Running(_)));
        let buttons = if self.mcp.confirm_remove == Some(id) {
            row![
                text("Remove it from every session?").size(13),
                button(text("Remove").size(13)).style(button::danger).on_press(Message::Mcp(Event::Removed(id))),
                small("Cancel", Event::RemoveAsked(None)),
            ]
        } else {
            row![
                button(text("Check").size(13))
                    .style(button::secondary)
                    .on_press_maybe((!checking).then_some(Message::Mcp(Event::CheckClicked(id)))),
                small("Change…", Event::EditClicked(id)),
                small("Remove…", Event::RemoveAsked(Some(id))),
            ]
        };
        let secrets: Vec<&str> = server.secrets().keys().map(String::as_str).collect();
        let secrets = (!secrets.is_empty()).then(|| {
            let kind = if server.is_local() { "Variables" } else { "Headers" };
            text(format!("{kind}: {}", secrets.join(", "))).size(12).style(text::secondary)
        });
        container(
            column![text(&server.name).size(15), text(server.target()).font(theme::MONO).size(13)]
                .push(secrets)
                .push(status)
                .push(buttons.spacing(8).align_y(Alignment::Center))
                .spacing(8),
        )
        .padding([10, 14])
        .width(Fill)
        .style(container::bordered_box)
        .into()
    }
}

fn view_form(form: &Form) -> Element<'_, Message> {
    let event = |event| Message::Mcp(event);
    let save = event(Event::FormSaved);
    let (target, target_hint, help, secrets, name_hint, value_hint, add) = match form.kind {
        Kind::Local => (
            "Command",
            "npx -y @modelcontextprotocol/server-filesystem {folders}",
            "The command that starts the server. {folders} stands for the session's granted folders. Put quotes around \
             a part with spaces.",
            "Environment variables",
            "API_KEY",
            "Value",
            "Add variable",
        ),
        Kind::Remote => (
            "Address",
            "https://example.com/mcp",
            "The server's Streamable HTTP address.",
            "Headers",
            "Authorization",
            "Bearer …",
            "Add header",
        ),
    };
    let mut rows = column![text(secrets).size(13)].spacing(8);
    for (i, (name, value)) in form.secrets.iter().enumerate() {
        rows = rows.push(
            row![
                text_input(name_hint, name).on_input(move |n| event(Event::SecretNameChanged(i, n))).padding(8),
                text_input(value_hint, &value.0)
                    .secure(true)
                    .on_input(move |v| event(Event::SecretChanged(i, Secret(v))))
                    .on_submit(save.clone())
                    .padding(8),
                button(text("×").size(14)).style(button::text).on_press(event(Event::SecretRemoved(i))),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        );
    }
    let secret = |s| text(s).size(12).style(text::secondary);
    container(
        column![
            text(if form.id.is_some() { "Change server" } else { "Add server" }).size(15),
            text("Name").size(13),
            text_input("Files", &form.name).on_input(move |n| event(Event::NameChanged(n))).on_submit(save.clone()).padding(8),
            text("Kind").size(13),
            pick_list([Kind::Local, Kind::Remote], Some(form.kind), move |k| event(Event::KindPicked(k))).width(Fill),
            text(target).size(13),
            text_input(target_hint, &form.target)
                .on_input(move |t| event(Event::TargetChanged(t)))
                .on_submit(save.clone())
                .font(theme::MONO)
                .size(13)
                .padding(8),
            secret(help),
            rows,
            button(text(add).size(12)).style(button::text).on_press(event(Event::SecretAdded)),
            secret(
                "Kept in a file only you can read and given only to this server. A value like ${NAME} is read from the \
                 harness's own environment instead.",
            ),
            row![
                button(text("Save server").size(13)).on_press(save),
                button(text("Cancel").size(13)).style(button::secondary).on_press(event(Event::FormCancelled)),
            ]
            .spacing(8),
        ]
        .spacing(8),
    )
    .padding([10, 14])
    .width(Fill)
    .style(container::bordered_box)
    .into()
}
