// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Application state, update logic and views.

use vkllm_harness::api::{Attachment, ChatEvent, ChatMessage, Client, ImageOptions, ModelInfo, ModelKind, Role};
use vkllm_harness::attach;
use vkllm_harness::context::{self, Compaction};
use vkllm_harness::tools::{self, Abilities, Sandbox, ToolCall};
use vkllm_harness::{search, web};
use vkllm_harness::store::{Session, Settings, Store, DEFAULT_TOOL_ROUND_LIMIT};
use iced::widget::{
    button, checkbox, column, container, image, markdown, pick_list, progress_bar, row, rule, scrollable, space, text,
    text_editor, text_input, tooltip,
};
use iced::{event, task, window, Alignment, Element, Event, Fill, Length, Subscription, Task, Theme};
use iced_aw::menu::{Item, Menu, MenuBar};
use std::collections::HashMap;
use std::path::PathBuf;
use uuid::Uuid;

const SIDEBAR_WIDTH: f32 = 250.0;
const CHAT_SETTINGS_WIDTH: f32 = 280.0;
const CONTENT_MAX_WIDTH: f32 = 860.0;
/// How tall a message box grows before its text scrolls, about eight lines.
const COMPOSER_MAX_HEIGHT: f32 = 190.0;

/// What the main view is showing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Screen {
    NewSession,
    Chat(Uuid),
    Settings,
}

#[derive(Debug, Clone)]
enum Models {
    Loading,
    Loaded(Vec<ModelInfo>),
    Failed(String),
}

/// What the chat view needs to draw one message, prepared once.
struct Rendered {
    markdown: markdown::Content,
    images: Vec<image::Handle>,
}

impl Rendered {
    fn new(message: &ChatMessage) -> Self {
        Self {
            markdown: markdown::Content::parse(&message.content),
            images: message.attachments.iter().filter_map(attach::image_handle).collect(),
        }
    }
}

/// An attachment waiting in the composer, with its thumbnail if it's an image.
struct Pending {
    attachment: Attachment,
    thumbnail: Option<image::Handle>,
}

/// Image sizes offered for image models; `None` is the server default.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ImageSize(Option<(u32, u32)>);

impl std::fmt::Display for ImageSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            None => write!(f, "Server default"),
            Some((w, h)) => write!(f, "{w} × {h}"),
        }
    }
}

const IMAGE_SIZES: &[ImageSize] = &[
    ImageSize(None),
    ImageSize(Some((512, 512))),
    ImageSize(Some((768, 768))),
    ImageSize(Some((1024, 1024))),
    ImageSize(Some((1024, 768))),
    ImageSize(Some((768, 1024))),
];

/// Step counts offered for image models; `None` is the server default.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Steps(Option<u32>);

impl std::fmt::Display for Steps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            None => write!(f, "Server default"),
            Some(n) => write!(f, "{n} steps"),
        }
    }
}

const STEP_CHOICES: &[Steps] =
    &[Steps(None), Steps(Some(4)), Steps(Some(8)), Steps(Some(16)), Steps(Some(28)), Steps(Some(50))];

/// Most characters of a page the user adds to a message.
const ATTACHED_PAGE_MAX_CHARS: usize = 100_000;
const URL_INPUT_ID: &str = "url-input";

/// The chat that is busy answering, and what it is doing.
struct Turn {
    session: Uuid,
    /// Index of the assistant message whose tool calls are being handled.
    assistant: usize,
    phase: Phase,
    rounds: u32,
    /// Image generation progress: steps done and total.
    progress: Option<(u32, u32)>,
    /// Whether an empty reply after tool results was already asked again.
    retried: bool,
    /// The chat was compacted for the round about to start, so it isn't
    /// compacted again before that round's request.
    compacted: bool,
}

enum Phase {
    /// Streaming a reply; the handle stops it.
    Streaming(task::Handle),
    /// Waiting for the user to allow or deny tool call `n`.
    Approval(usize),
    /// Running tool call `n`; the handle stops waiting for it and the
    /// cancel flag stops a command it started.
    Running(usize, task::Handle, tools::Cancel),
    /// The model is summarizing older messages; the handle stops it. With
    /// `reply`, a reply is requested once the summary is in.
    Compacting { handle: task::Handle, reply: bool },
}

pub struct App {
    store: Store,
    settings: Settings,
    client: Client,
    screen: Screen,
    sessions: Vec<Session>,
    /// Parsed markdown for each message of each opened chat, kept in step
    /// with `Session::messages`.
    rendered: HashMap<Uuid, Vec<Rendered>>,
    /// Attachments for the next message sent from either composer.
    pending: Vec<Pending>,
    models: Models,
    selected_model: Option<String>,
    new_prompt: text_editor::Content,
    chat_input: text_editor::Content,
    address_draft: String,
    search_draft: String,
    search: search::Client,
    search_read_draft: search::ReadMode,
    local_domains_draft: String,
    limit_rounds_draft: bool,
    round_limit_draft: String,
    show_license: bool,
    /// What the search server said last time it was checked from Settings.
    search_status: Option<Result<String, String>>,
    turn: Option<Turn>,
    show_chat_settings: bool,
    /// Folders picked on the new session view, granted when it starts.
    pending_folders: Vec<PathBuf>,
    /// Web access chosen on the new session view, applied when it starts.
    pending_web: bool,
    /// Local search chosen on the new session view, applied when it starts.
    pending_search: bool,
    /// The web address being typed after "+ > Add web page…".
    url_input: Option<String>,
    /// A page the user added is being fetched.
    fetching_url: bool,
    /// Chat shown as selectable plain text, one editor per message.
    select_mode: Option<(Uuid, Vec<text_editor::Content>)>,
    /// Context window of each model, in tokens, as the server reported it.
    context_lengths: HashMap<String, u32>,
    /// The open chat's compaction summary is shown.
    show_summary: bool,
    error: Option<String>,
}

#[derive(Debug, Clone)]
pub enum Message {
    NewSessionClicked,
    SessionSelected(Uuid),
    SettingsOpened,
    AddressChanged(String),
    SearchAddressChanged(String),
    SearchReadSelected(search::ReadMode),
    LocalDomainsChanged(String),
    LimitRoundsToggled(bool),
    RoundLimitChanged(String),
    LicenseToggled,
    SearchChecked(Result<String, String>),
    SearchAccessToggled(bool),
    SettingsSaved,
    SettingsCancelled,
    RefreshModels,
    ModelsLoaded(Result<Vec<ModelInfo>, String>),
    ModelSelected(String),
    NewPromptAction(text_editor::Action),
    StartSession,
    ChatInputAction(text_editor::Action),
    SendChat,
    Stream(Uuid, ChatEvent),
    StopStreaming,
    ToolFinished(Uuid, String),
    ApproveTool { always: bool },
    DenyTool,
    AddFolderClicked(Uuid),
    FolderChosen(Uuid, Option<PathBuf>),
    RemoveFolder(Uuid, usize),
    AskBeforeRunning(Uuid, bool),
    ImageSizeSelected(Uuid, Option<(u32, u32)>),
    StepsSelected(Uuid, Option<u32>),
    SaveImage(Uuid, usize, usize),
    ImageSaved(Result<Option<PathBuf>, String>),
    LinkClicked(markdown::Uri),
    ToggleChatSettings,
    ChatModelSelected(Uuid, String),
    DeleteSession(Uuid),
    /// The window's close button: stop running commands, then quit.
    CloseRequested,
    DismissError,
    AttachClicked,
    PlusClicked,
    AddFolderFromComposer,
    NewSessionFolderChosen(Option<PathBuf>),
    RemovePendingFolder(usize),
    ToggleSelectMode,
    SelectAction(usize, text_editor::Action),
    CopyText(usize),
    FilesChosen(Vec<PathBuf>),
    AttachmentsLoaded(Vec<Result<Attachment, String>>),
    RemoveAttachment(usize),
    AddWebPageClicked,
    UrlInputChanged(String),
    UrlSubmitted,
    UrlCancelled,
    UrlFetched(Result<web::Page, String>),
    /// Web access for the open chat, or for the one about to start.
    WebAccessToggled(bool),
    /// The server said how big a model's context window is.
    ContextLengthLoaded(String, Option<u32>),
    /// Compact the chat now (from the context meter).
    CompactNow(Uuid),
    /// The model's summary of messages before the given index.
    Compacted(Uuid, usize, Result<String, String>),
    ToggleSummary,
}

impl App {
    pub fn boot() -> (Self, Task<Message>) {
        let store = Store::open();
        let settings = store.load_settings();
        let sessions = store.load_sessions();
        let client = Client::new(&settings.server_address);
        let app = Self {
            address_draft: settings.server_address.clone(),
            search_draft: settings.search_address.clone(),
            search: search_client(&settings),
            search_read_draft: settings.search_read,
            local_domains_draft: settings.local_domains.join(", "),
            limit_rounds_draft: settings.tool_round_limit.is_some(),
            round_limit_draft: round_limit_text(&settings),
            show_license: false,
            search_status: None,
            store,
            client,
            settings,
            screen: Screen::NewSession,
            sessions,
            rendered: HashMap::new(),
            pending: Vec::new(),
            models: Models::Loading,
            selected_model: None,
            new_prompt: text_editor::Content::new(),
            chat_input: text_editor::Content::new(),
            turn: None,
            show_chat_settings: false,
            pending_folders: Vec::new(),
            pending_web: false,
            pending_search: true,
            url_input: None,
            fetching_url: false,
            select_mode: None,
            context_lengths: HashMap::new(),
            show_summary: false,
            error: None,
        };
        // Files passed on the command line (or via "Open with") start out
        // attached to the first message.
        let files: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
        let attach_files = if files.is_empty() {
            Task::none()
        } else {
            Task::perform(attach::load(files), Message::AttachmentsLoaded)
        };
        let task = Task::batch([app.load_models(), attach_files]);
        (app, task)
    }

    pub fn title(&self) -> String {
        match self.screen {
            Screen::Chat(id) => match self.session(id) {
                Some(s) => format!("{} - vkllm harness", s.title),
                None => "vkllm harness".into(),
            },
            _ => "vkllm harness".into(),
        }
    }

    pub fn theme(&self) -> Theme {
        Theme::TokyoNight
    }

    fn check_search(&mut self) -> Task<Message> {
        self.search_status = None;
        let client = search::Client::new(&self.search_draft);
        Task::perform(async move { client.health().await }, Message::SearchChecked)
    }

    fn load_models(&self) -> Task<Message> {
        let client = self.client.clone();
        Task::perform(async move { client.list_models().await }, Message::ModelsLoaded)
    }

    fn session(&self, id: Uuid) -> Option<&Session> {
        self.sessions.iter().find(|s| s.id == id)
    }

    fn session_mut(&mut self, id: Uuid) -> Option<&mut Session> {
        self.sessions.iter_mut().find(|s| s.id == id)
    }

    fn is_streaming(&self, id: Uuid) -> bool {
        self.turn.as_ref().is_some_and(|t| t.session == id)
    }

    fn save(&mut self, id: Uuid) {
        if let Some(session) = self.session(id)
            && let Err(e) = self.store.save_session(session) {
                self.error = Some(format!("Could not save chat: {e}"));
            }
    }

    /// Makes sure the markdown cache exists for a chat.
    fn ensure_rendered(&mut self, id: Uuid) {
        if self.rendered.contains_key(&id) {
            return;
        }
        if let Some(session) = self.session(id) {
            let parsed = session.messages.iter().map(Rendered::new).collect();
            self.rendered.insert(id, parsed);
        }
    }

    /// Adds the user's prompt, then starts the model's reply.
    fn send(&mut self, id: Uuid, prompt: String) -> Task<Message> {
        if self.turn.is_some() {
            self.error = Some("Wait for the current reply to finish, or stop it first.".into());
            return Task::none();
        }
        self.ensure_rendered(id);
        let attachments: Vec<Attachment> = self.pending.drain(..).map(|p| p.attachment).collect();
        let user_message = ChatMessage::user(prompt, attachments);
        self.push_message(id, user_message);
        self.move_to_top(id);
        self.turn = Some(Turn {
            session: id,
            assistant: 0,
            phase: Phase::Approval(0),
            rounds: 0,
            progress: None,
            retried: false,
            compacted: false,
        });
        self.start_round(id)
    }

    fn push_message(&mut self, id: Uuid, message: ChatMessage) {
        let rendered = Rendered::new(&message);
        if let Some(session) = self.session_mut(id) {
            session.messages.push(message);
            session.updated = chrono::Utc::now();
        }
        self.rendered.entry(id).or_default().push(rendered);
        self.save(id);
    }

    /// Streams one assistant reply into a new, empty message. Tools are
    /// offered only when the chat has granted folders or web access.
    fn start_round(&mut self, id: Uuid) -> Task<Message> {
        let Some(session) = self.session(id) else {
            self.turn = None;
            return Task::none();
        };
        let model = session.model.clone();
        let is_image = self.model_kind(&model) == ModelKind::Image;
        let already_compacted = self.turn.as_ref().is_some_and(|t| t.compacted);
        if !is_image
            && !already_compacted
            && let Some(length) = self.context_window(session)
            && context::should_compact(self.context_used(session), length)
            && let Some(task) = self.start_compaction(id, true)
        {
            return task;
        }
        let Some(session) = self.session(id) else {
            self.turn = None;
            return Task::none();
        };
        let stream: futures::stream::BoxStream<'static, ChatEvent> = if self.model_kind(&model) == ModelKind::Image {
            // Image models take only the latest prompt.
            let prompt = session.messages.iter().rev().find(|m| m.role == Role::User).map(|m| m.content.clone());
            let options = ImageOptions {
                width: session.image_size.map(|(w, _)| w),
                height: session.image_size.map(|(_, h)| h),
                steps: session.image_steps,
            };
            Box::pin(self.client.generate_image(model, prompt.unwrap_or_default(), options))
        } else {
            let history = context::wire_history(&session.messages, session.compaction.as_ref());
            let abilities = Abilities {
                folders: !session.allowed_folders.is_empty(),
                web: session.web_access,
                search: session.search_access,
            };
            let tools = abilities.any().then(|| {
                (
                    tools::system_prompt(&session.allowed_folders, session.web_access, session.search_access),
                    tools::definitions(abilities),
                )
            });
            Box::pin(self.client.chat(model, history, tools))
        };
        self.push_message(id, ChatMessage::assistant(""));
        let assistant = self.session(id).map_or(0, |s| s.messages.len() - 1);

        let (task, handle) = Task::run(stream, move |event| Message::Stream(id, event)).abortable();
        if let Some(turn) = self.turn.as_mut() {
            turn.assistant = assistant;
            turn.phase = Phase::Streaming(handle);
            turn.compacted = false;
        }
        task
    }

    /// Tokens the chat uses, as the context meter shows them.
    fn context_used(&self, session: &Session) -> u32 {
        context::tokens_used(&session.messages, session.compaction.as_ref(), session.context_usage)
    }

    /// The chat model's context window: as the server last reported it, or
    /// as saved with the chat when the model isn't loaded now.
    fn context_window(&self, session: &Session) -> Option<u32> {
        self.context_lengths.get(&session.model).copied().or(session.context_window)
    }

    /// Asks the server how big the model's context window is.
    fn load_context_length(&self, model: &str) -> Task<Message> {
        if model.is_empty() || self.model_kind(model) == ModelKind::Image {
            return Task::none();
        }
        let client = self.client.clone();
        let model = model.to_string();
        Task::perform(
            async move {
                let length = client.context_length(&model).await;
                (model, length)
            },
            |(model, length)| Message::ContextLengthLoaded(model, length),
        )
    }

    /// Has the model summarize the chat's older messages. Returns `None`
    /// when there is nothing to compact. With `reply`, the turn goes on to
    /// the model's reply afterwards; without, a new turn is started for the
    /// compaction alone.
    fn start_compaction(&mut self, id: Uuid, reply: bool) -> Option<Task<Message>> {
        let session = self.session(id)?;
        let length = self.context_window(session)?;
        let upto = context::plan(&session.messages, session.compaction.as_ref(), length)?;
        // About three characters per token, leaving half the window for the
        // instructions and the summary.
        let max_chars = (length as usize).saturating_mul(3) / 2;
        let request = context::summary_request(&session.messages, session.compaction.as_ref(), upto, max_chars);
        let client = self.client.clone();
        let model = session.model.clone();
        let (task, handle) = Task::perform(
            async move { client.complete(&model, &request, Some(length)).await },
            move |result| Message::Compacted(id, upto, result),
        )
        .abortable();
        let phase = Phase::Compacting { handle, reply };
        match self.turn.as_mut() {
            Some(turn) => turn.phase = phase,
            None => {
                self.turn = Some(Turn { session: id, assistant: 0, phase, rounds: 0, progress: None, retried: false, compacted: false })
            }
        }
        Some(task)
    }

    /// Handles the assistant's tool calls from `index` on: asks for approval,
    /// runs them, and starts the next round once all have results.
    fn next_tool(&mut self, index: usize) -> Task<Message> {
        let Some(turn) = self.turn.as_ref() else {
            return Task::none();
        };
        let (id, assistant, rounds) = (turn.session, turn.assistant, turn.rounds);
        let Some(session) = self.session(id) else {
            self.turn = None;
            return Task::none();
        };
        let Some(call) = session.messages.get(assistant).and_then(|m| m.tool_calls.get(index)).cloned() else {
            // Every call has a result: let the model continue.
            if let Some(limit) = self.settings.tool_round_limit
                && rounds + 1 >= limit
            {
                self.error = Some(format!(
                    "Stopped after {limit} tool rounds. Send a message to continue, or raise the limit in Settings."
                ));
                self.finish_turn();
                return Task::none();
            }
            if let Some(turn) = self.turn.as_mut() {
                turn.rounds += 1;
            }
            return self.start_round(id);
        };
        let abilities = Abilities {
                folders: !session.allowed_folders.is_empty(),
                web: session.web_access,
                search: session.search_access,
            };
        if !tools::is_offered(&call.function.name, abilities) {
            let name = call.function.name.clone();
            return self.tool_done(index, format!("Error: The {name} tool isn't available in this chat."));
        }
        if call.needs_approval() && session.ask_before_running {
            if let Some(turn) = self.turn.as_mut() {
                turn.phase = Phase::Approval(index);
            }
            return Task::none();
        }
        self.run_tool(id, index, call)
    }

    fn run_tool(&mut self, id: Uuid, index: usize, call: ToolCall) -> Task<Message> {
        if matches!(call.function.name.as_str(), "web_search" | "read_search_result") {
            let client = self.search.clone();
            let (task, handle) = Task::perform(
                async move { tools::search(&call, &client).await },
                move |output| Message::ToolFinished(id, output),
            )
            .abortable();
            if let Some(turn) = self.turn.as_mut() {
                turn.phase = Phase::Running(index, handle, tools::Cancel::new());
            }
            return task;
        }
        if call.function.name == "fetch_url" {
            let allowed = self.session(id).is_some_and(|s| s.web_access);
            let (task, handle) = Task::perform(
                async move {
                    if allowed {
                        tools::fetch_url(&call).await
                    } else {
                        "Error: Web access is off for this chat.".to_string()
                    }
                },
                move |output| Message::ToolFinished(id, output),
            )
            .abortable();
            if let Some(turn) = self.turn.as_mut() {
                turn.phase = Phase::Running(index, handle, tools::Cancel::new());
            }
            return task;
        }
        let sandbox = Sandbox::new(self.session(id).map(|s| s.allowed_folders.as_slice()).unwrap_or_default());
        let cancel = tools::Cancel::new();
        let thread_cancel = cancel.clone();
        let (task, handle) = Task::perform(
            async move {
                let (sender, receiver) = futures::channel::oneshot::channel();
                std::thread::spawn(move || {
                    let _ = sender.send(tools::execute_with(&call, &sandbox, &thread_cancel));
                });
                receiver.await.unwrap_or_else(|_| "Error: the tool stopped unexpectedly.".to_string())
            },
            move |output| Message::ToolFinished(id, output),
        )
        .abortable();
        if let Some(turn) = self.turn.as_mut() {
            turn.phase = Phase::Running(index, handle, cancel);
        }
        task
    }

    /// Records a tool's output and moves on to the next call.
    fn tool_done(&mut self, index: usize, output: String) -> Task<Message> {
        let Some(turn) = self.turn.as_ref() else {
            return Task::none();
        };
        let (id, assistant) = (turn.session, turn.assistant);
        let name = self
            .session(id)
            .and_then(|s| s.messages.get(assistant))
            .and_then(|m| m.tool_calls.get(index))
            .map(|c| c.function.name.clone())
            .unwrap_or_default();
        self.push_message(id, ChatMessage::tool_result(name, output));
        self.next_tool(index + 1)
    }

    /// If the model wrote tool calls as text instead of making real ones,
    /// turn them into real calls (only when the chat has granted folders).
    fn recover_text_tool_calls(&mut self, id: Uuid) {
        let Some(session) = self.session_mut(id) else {
            return;
        };
        let tools_on = !session.allowed_folders.is_empty() || session.web_access || session.search_access;
        let Some(last) = session.messages.last_mut() else {
            return;
        };
        if last.role != Role::Assistant || !tools::has_text_tool_calls(&last.content) {
            return;
        }
        let text = if tools::has_gemma_markers(&last.content) {
            // Gemma without a tool template: its calls come first, then any
            // the server already read; made-up results after them are cut.
            let (text, mut calls, _) = tools::parse_gemma_reply(&last.content);
            if tools_on {
                calls.append(&mut last.tool_calls);
                last.tool_calls = calls;
            }
            text
        } else {
            if !tools_on || !last.tool_calls.is_empty() {
                return;
            }
            let (text, calls) = tools::parse_text_tool_calls(&last.content);
            if calls.is_empty() {
                return;
            }
            last.tool_calls = calls;
            text
        };
        last.content = text.clone();
        if let Some(rendered) = self.rendered.get_mut(&id).and_then(|r| r.last_mut()) {
            rendered.markdown = markdown::Content::parse(&text);
        }
    }

    /// The tool call waiting for the user's approval, if any.
    fn awaiting_approval(&self) -> Option<(Uuid, usize, usize)> {
        let turn = self.turn.as_ref()?;
        match turn.phase {
            Phase::Approval(index) => Some((turn.session, turn.assistant, index)),
            _ => None,
        }
    }

    fn move_to_top(&mut self, id: Uuid) {
        if let Some(pos) = self.sessions.iter().position(|s| s.id == id) {
            let session = self.sessions.remove(pos);
            self.sessions.insert(0, session);
        }
    }

    /// Ends the turn, stopping any stream or tool still going, and drops an
    /// assistant reply that never got text or tool calls.
    fn finish_turn(&mut self) {
        let Some(turn) = self.turn.take() else {
            return;
        };
        match &turn.phase {
            Phase::Streaming(handle) => handle.abort(),
            Phase::Running(_, handle, cancel) => {
                handle.abort();
                // Stops the command and everything it started.
                cancel.cancel();
            }
            Phase::Approval(_) => {}
            Phase::Compacting { handle, .. } => handle.abort(),
        }
        let id = turn.session;
        let empty = self
            .session(id)
            .and_then(|s| s.messages.last())
            .is_some_and(|m| {
                m.role == Role::Assistant && m.content.is_empty() && m.tool_calls.is_empty() && m.attachments.is_empty()
            });
        if empty {
            if let Some(session) = self.session_mut(id) {
                session.messages.pop();
            }
            if let Some(rendered) = self.rendered.get_mut(&id) {
                rendered.pop();
            }
        }
        // A tool call that never got a result gets one, so the history
        // stays valid for the next request.
        let missing: Vec<String> = self
            .session(id)
            .and_then(|s| s.messages.get(turn.assistant).map(|m| (m, s.messages.len() - turn.assistant - 1)))
            .map(|(m, answered)| m.tool_calls.iter().skip(answered).map(|c| c.function.name.clone()).collect())
            .unwrap_or_default();
        for name in missing {
            self.push_message(id, ChatMessage::tool_result(name, "Stopped by the user before it ran."));
        }
        if let Some(session) = self.session_mut(id) {
            session.updated = chrono::Utc::now();
        }
        self.save(id);
    }

    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::NewSessionClicked => {
                self.select_mode = None;
                self.screen = Screen::NewSession;
                Task::none()
            }
            Message::SessionSelected(id) => {
                self.select_mode = None;
                self.ensure_rendered(id);
                self.screen = Screen::Chat(id);
                self.chat_input = text_editor::Content::new();
                self.show_summary = false;
                let model = self.session(id).map(|s| s.model.clone()).unwrap_or_default();
                self.load_context_length(&model)
            }
            Message::SettingsOpened => {
                self.address_draft = self.settings.server_address.clone();
                self.search_draft = self.settings.search_address.clone();
                self.search_read_draft = self.settings.search_read;
                self.local_domains_draft = self.settings.local_domains.join(", ");
                self.limit_rounds_draft = self.settings.tool_round_limit.is_some();
                self.round_limit_draft = round_limit_text(&self.settings);
                self.screen = Screen::Settings;
                self.check_search()
            }
            Message::SearchAddressChanged(address) => {
                self.search_draft = address;
                Task::none()
            }
            Message::SearchReadSelected(mode) => {
                self.search_read_draft = mode;
                Task::none()
            }
            Message::LocalDomainsChanged(domains) => {
                self.local_domains_draft = domains;
                Task::none()
            }
            Message::LicenseToggled => {
                self.show_license = !self.show_license;
                Task::none()
            }
            Message::LimitRoundsToggled(on) => {
                self.limit_rounds_draft = on;
                Task::none()
            }
            Message::RoundLimitChanged(limit) => {
                // Digits only.
                self.round_limit_draft = limit.chars().filter(char::is_ascii_digit).take(6).collect();
                Task::none()
            }
            Message::SearchChecked(result) => {
                self.search_status = Some(result);
                Task::none()
            }
            Message::SearchAccessToggled(on) => {
                match self.screen {
                    Screen::Chat(id) => {
                        if let Some(session) = self.session_mut(id) {
                            session.search_access = on;
                            self.save(id);
                        }
                    }
                    _ => self.pending_search = on,
                }
                Task::none()
            }
            Message::AddressChanged(address) => {
                self.address_draft = address;
                Task::none()
            }
            Message::SettingsSaved => {
                let address = self.address_draft.trim();
                if address.is_empty() {
                    self.error = Some("Enter a server address, like 127.0.0.1:11434.".into());
                    return Task::none();
                }
                let limit = match self.round_limit_draft.parse::<u32>() {
                    Ok(n) if n >= 1 => n,
                    _ if !self.limit_rounds_draft => self.settings.tool_round_limit.unwrap_or(DEFAULT_TOOL_ROUND_LIMIT),
                    _ => {
                        self.error = Some("Enter a tool round limit of 1 or more, or turn the limit off.".into());
                        return Task::none();
                    }
                };
                self.settings.tool_round_limit = self.limit_rounds_draft.then_some(limit);
                self.round_limit_draft = limit.to_string();
                self.settings.server_address = vkllm_harness::api::normalize_address(address);
                self.address_draft = self.settings.server_address.clone();
                let search_address = self.search_draft.trim();
                self.settings.search_address = if search_address.is_empty() {
                    search::DEFAULT_ADDRESS.to_string()
                } else {
                    vkllm_harness::api::normalize_address(search_address)
                };
                self.search_draft = self.settings.search_address.clone();
                self.settings.search_read = self.search_read_draft;
                self.settings.local_domains = web::parse_domains(&self.local_domains_draft);
                self.local_domains_draft = self.settings.local_domains.join(", ");
                self.search = search_client(&self.settings);
                if let Err(e) = self.store.save_settings(&self.settings) {
                    self.error = Some(format!("Could not save settings: {e}"));
                }
                self.client = Client::new(&self.settings.server_address);
                self.models = Models::Loading;
                self.screen = Screen::NewSession;
                self.load_models()
            }
            Message::SettingsCancelled => {
                self.screen = Screen::NewSession;
                Task::none()
            }
            Message::RefreshModels => {
                self.models = Models::Loading;
                self.load_models()
            }
            Message::ModelsLoaded(result) => {
                match result {
                    Ok(models) => {
                        let keep = self
                            .selected_model
                            .as_ref()
                            .is_some_and(|m| models.iter().any(|i| &i.name == m && i.kind != ModelKind::Embedding));
                        if !keep {
                            self.selected_model =
                                models.iter().find(|m| m.kind == ModelKind::Chat).map(|m| m.name.clone());
                        }
                        self.models = Models::Loaded(models);
                    }
                    Err(e) => self.models = Models::Failed(e),
                }
                Task::none()
            }
            Message::ModelSelected(model) => {
                self.selected_model = Some(model);
                Task::none()
            }
            Message::NewPromptAction(action) => {
                self.new_prompt.perform(action);
                Task::none()
            }
            Message::StartSession => {
                let prompt = self.new_prompt.text().trim().to_string();
                let Some(model) = self.selected_model.clone() else {
                    self.error = Some("Pick a model first.".into());
                    return Task::none();
                };
                if (prompt.is_empty() && self.pending.is_empty()) || self.turn.is_some() {
                    return Task::none();
                }
                let title_source = if prompt.is_empty() { self.pending[0].attachment.name().to_string() } else { prompt.clone() };
                let mut session = Session::new(model, &title_source);
                session.allowed_folders = std::mem::take(&mut self.pending_folders);
                session.web_access = std::mem::take(&mut self.pending_web);
                session.search_access = std::mem::replace(&mut self.pending_search, true);
                let id = session.id;
                self.sessions.insert(0, session);
                self.rendered.insert(id, Vec::new());
                self.new_prompt = text_editor::Content::new();
                self.screen = Screen::Chat(id);
                self.show_summary = false;
                let model = self.session(id).map(|s| s.model.clone()).unwrap_or_default();
                let length = self.load_context_length(&model);
                Task::batch([self.send(id, prompt), length])
            }
            Message::ChatInputAction(action) => {
                self.chat_input.perform(action);
                Task::none()
            }
            Message::SendChat => {
                let Screen::Chat(id) = self.screen else {
                    return Task::none();
                };
                let prompt = self.chat_input.text().trim().to_string();
                if (prompt.is_empty() && self.pending.is_empty()) || self.turn.is_some() {
                    return Task::none();
                }
                self.chat_input = text_editor::Content::new();
                self.send(id, prompt)
            }
            Message::Stream(id, event) => {
                let streaming = self
                    .turn
                    .as_ref()
                    .is_some_and(|t| t.session == id && matches!(t.phase, Phase::Streaming(_)));
                if !streaming {
                    return Task::none();
                }
                match event {
                    ChatEvent::Delta(delta) => {
                        if self.select_mode.as_ref().is_some_and(|(s, _)| *s == id) {
                            self.select_mode = None;
                        }
                        if let Some(last) = self.session_mut(id).and_then(|s| s.messages.last_mut()) {
                            last.content.push_str(&delta);
                        }
                        if let Some(last) = self.rendered.get_mut(&id).and_then(|r| r.last_mut()) {
                            last.markdown.push_str(&delta);
                        }
                        Task::none()
                    }
                    ChatEvent::ImageProgress { completed, total } => {
                        if let Some(turn) = self.turn.as_mut() {
                            turn.progress = Some((completed, total));
                        }
                        Task::none()
                    }
                    ChatEvent::Image(data) => {
                        let attachment = Attachment::Image { name: "generated.png".into(), data };
                        let handle = attach::image_handle(&attachment);
                        if let Some(last) = self.session_mut(id).and_then(|s| s.messages.last_mut()) {
                            last.attachments.push(attachment);
                        }
                        if let (Some(last), Some(handle)) = (self.rendered.get_mut(&id).and_then(|r| r.last_mut()), handle) {
                            last.images.push(handle);
                        }
                        Task::none()
                    }
                    ChatEvent::ToolCalls(calls) => {
                        if let Some(last) = self.session_mut(id).and_then(|s| s.messages.last_mut()) {
                            last.tool_calls.extend(calls);
                        }
                        Task::none()
                    }
                    ChatEvent::Usage { prompt, reply } => {
                        if let Some(session) = self.session_mut(id) {
                            let messages = session.messages.len();
                            session.context_usage = Some(context::Usage { tokens: prompt + reply, messages });
                        }
                        Task::none()
                    }
                    ChatEvent::Done => {
                        self.recover_text_tool_calls(id);
                        self.save(id);
                        // The window the loaded model really got.
                        let model = self.session(id).map(|s| s.model.clone()).unwrap_or_default();
                        let length = self.load_context_length(&model);
                        let has_calls = self
                            .session(id)
                            .and_then(|s| s.messages.last())
                            .is_some_and(|m| !m.tool_calls.is_empty());
                        if has_calls {
                            return Task::batch([self.next_tool(0), length]);
                        }
                        // Some models (nemotron) sometimes end their reply
                        // to a tool result without a word. Ask once more,
                        // then say so instead of stopping silently.
                        let (empty, after_tool) = self.session(id).map_or((false, false), |s| {
                            let n = s.messages.len();
                            let empty = s.messages.last().is_some_and(|m| {
                                m.role == Role::Assistant && m.content.trim().is_empty() && m.attachments.is_empty()
                            });
                            (empty, n >= 2 && s.messages[n - 2].role == Role::Tool)
                        });
                        if empty && after_tool {
                            let retried = self.turn.as_ref().is_some_and(|t| t.retried);
                            if !retried {
                                if let Some(session) = self.session_mut(id) {
                                    session.messages.pop();
                                }
                                if let Some(rendered) = self.rendered.get_mut(&id) {
                                    rendered.pop();
                                }
                                if let Some(turn) = self.turn.as_mut() {
                                    turn.retried = true;
                                }
                                return Task::batch([self.start_round(id), length]);
                            }
                            self.error = Some(
                                "The model stopped without replying to the tool result. Send a message (like \"continue\") to go on.".into(),
                            );
                        }
                        self.finish_turn();
                        length
                    }
                    ChatEvent::Error(e) => {
                        self.error = Some(e);
                        self.finish_turn();
                        Task::none()
                    }
                }
            }
            Message::ContextLengthLoaded(model, length) => {
                let Some(length) = length else {
                    return Task::none();
                };
                let changed: Vec<Uuid> = self
                    .sessions
                    .iter_mut()
                    .filter(|s| s.model == model && s.context_window != Some(length))
                    .map(|s| {
                        s.context_window = Some(length);
                        s.id
                    })
                    .collect();
                for id in changed {
                    self.save(id);
                }
                self.context_lengths.insert(model, length);
                Task::none()
            }
            Message::CompactNow(id) => {
                if self.turn.is_some() {
                    return Task::none();
                }
                match self.start_compaction(id, false) {
                    Some(task) => task,
                    None => {
                        self.error = Some("There is nothing to compact yet.".into());
                        Task::none()
                    }
                }
            }
            Message::Compacted(id, upto, result) => {
                let reply = match self.turn.as_ref() {
                    Some(Turn { session, phase: Phase::Compacting { reply, .. }, .. }) if *session == id => *reply,
                    _ => return Task::none(),
                };
                match result.map(|r| context::clean_summary(&r)) {
                    Ok(summary) if !summary.is_empty() => {
                        if let Some(session) = self.session_mut(id) {
                            session.compaction = Some(Compaction { summary, upto });
                            session.context_usage = None;
                        }
                        self.save(id);
                    }
                    Ok(_) => self.error = Some("The model returned an empty summary, so the chat wasn't compacted.".into()),
                    Err(e) => self.error = Some(format!("Couldn't compact the chat: {e}")),
                }
                if reply {
                    if let Some(turn) = self.turn.as_mut() {
                        turn.compacted = true;
                    }
                    self.start_round(id)
                } else {
                    self.finish_turn();
                    Task::none()
                }
            }
            Message::ToggleSummary => {
                self.show_summary = !self.show_summary;
                Task::none()
            }
            Message::StopStreaming => {
                self.finish_turn();
                Task::none()
            }
            Message::ToolFinished(id, output) => match self.turn.as_ref().map(|t| (t.session, &t.phase)) {
                Some((session, Phase::Running(index, _, _))) if session == id => {
                    let index = *index;
                    self.tool_done(index, output)
                }
                _ => Task::none(),
            },
            Message::ApproveTool { always } => {
                let Some((id, assistant, index)) = self.awaiting_approval() else {
                    return Task::none();
                };
                if always {
                    if let Some(session) = self.session_mut(id) {
                        session.ask_before_running = false;
                    }
                    self.save(id);
                }
                let call = self.session(id).and_then(|s| s.messages.get(assistant)).and_then(|m| m.tool_calls.get(index)).cloned();
                match call {
                    Some(call) => self.run_tool(id, index, call),
                    None => self.next_tool(index + 1),
                }
            }
            Message::DenyTool => {
                let Some((_, _, index)) = self.awaiting_approval() else {
                    return Task::none();
                };
                self.tool_done(index, "The user declined this request. Do not retry it; ask the user what to do instead.".into())
            }
            Message::AddFolderClicked(id) => Task::perform(
                async {
                    rfd::AsyncFileDialog::new()
                        .set_title("Grant folder access")
                        .pick_folder()
                        .await
                        .map(|f| f.path().to_path_buf())
                },
                move |folder| Message::FolderChosen(id, folder),
            ),
            Message::FolderChosen(id, Some(folder)) => {
                let folder = std::fs::canonicalize(&folder).unwrap_or(folder);
                if let Some(session) = self.session_mut(id)
                    && !session.allowed_folders.contains(&folder)
                {
                    session.allowed_folders.push(folder);
                }
                self.save(id);
                Task::none()
            }
            Message::FolderChosen(_, None) => Task::none(),
            Message::RemoveFolder(id, index) => {
                if let Some(session) = self.session_mut(id)
                    && index < session.allowed_folders.len()
                {
                    session.allowed_folders.remove(index);
                }
                self.save(id);
                Task::none()
            }
            Message::ImageSizeSelected(id, size) => {
                if let Some(session) = self.session_mut(id) {
                    session.image_size = size;
                }
                self.save(id);
                Task::none()
            }
            Message::StepsSelected(id, steps) => {
                if let Some(session) = self.session_mut(id) {
                    session.image_steps = steps;
                }
                self.save(id);
                Task::none()
            }
            Message::SaveImage(id, message, index) => {
                let data = self
                    .session(id)
                    .and_then(|s| s.messages.get(message))
                    .and_then(|m| m.attachments.iter().filter(|a| matches!(a, Attachment::Image { .. })).nth(index))
                    .and_then(|a| match a {
                        Attachment::Image { data, .. } => Some(data.clone()),
                        Attachment::File { .. } => None,
                    });
                let Some(data) = data else {
                    return Task::none();
                };
                Task::perform(attach::save_image(data), Message::ImageSaved)
            }
            Message::ImageSaved(Err(e)) => {
                self.error = Some(e);
                Task::none()
            }
            Message::ImageSaved(Ok(_)) => Task::none(),
            Message::AskBeforeRunning(id, ask) => {
                if let Some(session) = self.session_mut(id) {
                    session.ask_before_running = ask;
                }
                self.save(id);
                Task::none()
            }
            Message::LinkClicked(uri) => {
                // Opening links in the browser comes with a later slice; for
                // now copy the link so the user can paste it.
                iced::clipboard::write(uri)
            }
            Message::ToggleChatSettings => {
                self.show_chat_settings = !self.show_chat_settings;
                Task::none()
            }
            Message::ChatModelSelected(id, model) => {
                let length = self.load_context_length(&model);
                if let Some(session) = self.session_mut(id) {
                    session.model = model;
                    session.context_window = None;
                }
                self.save(id);
                length
            }
            Message::DeleteSession(id) => {
                if self.is_streaming(id) {
                    self.finish_turn();
                }
                if let Err(e) = self.store.delete_session(id) {
                    self.error = Some(format!("Could not delete chat: {e}"));
                    return Task::none();
                }
                self.sessions.retain(|s| s.id != id);
                self.rendered.remove(&id);
                self.screen = Screen::NewSession;
                Task::none()
            }
            Message::CloseRequested => {
                self.finish_turn();
                tools::stop_all_commands(std::time::Duration::from_secs(5));
                iced::exit()
            }
            Message::DismissError => {
                self.error = None;
                Task::none()
            }
            Message::AttachClicked => {
                Task::perform(attach::pick_files(), Message::FilesChosen)
            }
            // The "+" menu opens itself; the press only makes the button live.
            Message::PlusClicked => Task::none(),
            Message::AddFolderFromComposer => {
                let pick = async {
                    rfd::AsyncFileDialog::new()
                        .set_title("Grant folder access")
                        .pick_folder()
                        .await
                        .map(|f| f.path().to_path_buf())
                };
                match self.screen {
                    Screen::Chat(id) => Task::perform(pick, move |folder| Message::FolderChosen(id, folder)),
                    _ => Task::perform(pick, Message::NewSessionFolderChosen),
                }
            }
            Message::NewSessionFolderChosen(Some(folder)) => {
                let folder = std::fs::canonicalize(&folder).unwrap_or(folder);
                if !self.pending_folders.contains(&folder) {
                    self.pending_folders.push(folder);
                }
                Task::none()
            }
            Message::NewSessionFolderChosen(None) => Task::none(),
            Message::RemovePendingFolder(index) => {
                if index < self.pending_folders.len() {
                    self.pending_folders.remove(index);
                }
                Task::none()
            }
            Message::ToggleSelectMode => {
                self.select_mode = match (&self.select_mode, self.screen) {
                    (None, Screen::Chat(id)) => self.session(id).map(|s| {
                        let editors = s.messages.iter().map(|m| text_editor::Content::with_text(&m.content)).collect();
                        (id, editors)
                    }),
                    _ => None,
                };
                Task::none()
            }
            Message::SelectAction(index, action) => {
                // Read-only: allow selecting, scrolling and copying, never edits.
                if !action.is_edit()
                    && let Some((_, editors)) = self.select_mode.as_mut()
                    && let Some(editor) = editors.get_mut(index)
                {
                    editor.perform(action);
                }
                Task::none()
            }
            Message::CopyText(index) => {
                let content = match self.screen {
                    Screen::Chat(id) => self.session(id).and_then(|s| s.messages.get(index)).map(|m| m.content.clone()),
                    _ => None,
                };
                content.map_or_else(Task::none, iced::clipboard::write)
            }
            Message::FilesChosen(paths) => {
                if paths.is_empty() {
                    return Task::none();
                }
                Task::perform(attach::load(paths), Message::AttachmentsLoaded)
            }
            Message::AttachmentsLoaded(results) => {
                let mut problems = Vec::new();
                for result in results {
                    match result {
                        Ok(attachment) => {
                            let thumbnail = attach::image_handle(&attachment);
                            self.pending.push(Pending { attachment, thumbnail });
                        }
                        Err(e) => problems.push(e),
                    }
                }
                if !problems.is_empty() {
                    self.error = Some(problems.join(" "));
                }
                Task::none()
            }
            Message::RemoveAttachment(index) => {
                if index < self.pending.len() {
                    self.pending.remove(index);
                }
                Task::none()
            }
            Message::AddWebPageClicked => {
                self.url_input = Some(String::new());
                iced::widget::operation::focus(URL_INPUT_ID)
            }
            Message::UrlInputChanged(value) => {
                if let Some(input) = self.url_input.as_mut() {
                    *input = value;
                }
                Task::none()
            }
            Message::UrlCancelled => {
                self.url_input = None;
                Task::none()
            }
            Message::UrlSubmitted => {
                let Some(input) = self.url_input.clone() else {
                    return Task::none();
                };
                if self.fetching_url || input.trim().is_empty() {
                    return Task::none();
                }
                self.fetching_url = true;
                // The user asked for this page, so it's fetched whatever the
                // chat's web access setting (that only covers the model).
                Task::perform(async move { web::fetch(&input, web::Requester::User).await }, Message::UrlFetched)
            }
            Message::UrlFetched(result) => {
                self.fetching_url = false;
                match result {
                    Ok(page) => {
                        self.url_input = None;
                        let attachment =
                            Attachment::File { name: page.name(), text: page.for_model(ATTACHED_PAGE_MAX_CHARS) };
                        self.pending.push(Pending { attachment, thumbnail: None });
                    }
                    Err(e) => self.error = Some(e),
                }
                Task::none()
            }
            Message::WebAccessToggled(on) => {
                match self.screen {
                    Screen::Chat(id) => {
                        if let Some(session) = self.session_mut(id) {
                            session.web_access = on;
                            self.save(id);
                        }
                    }
                    _ => self.pending_web = on,
                }
                Task::none()
            }
        }
    }

    /// Files dropped on the window become attachments, unless the settings
    /// screen is open.
    pub fn subscription(&self) -> Subscription<Message> {
        // Closing the window first stops any running command (see
        // `exit_on_close_request(false)` in main.rs).
        let close = window::close_requests().map(|_| Message::CloseRequested);
        if self.screen == Screen::Settings {
            return close;
        }
        let drops = event::listen_with(|event, _status, _window| match event {
            Event::Window(window::Event::FileDropped(path)) => Some(Message::FilesChosen(vec![path])),
            _ => None,
        });
        Subscription::batch([close, drops])
    }

    pub fn view(&self) -> Element<'_, Message> {
        let main: Element<'_, Message> = match self.screen {
            Screen::NewSession => self.view_new_session(),
            Screen::Chat(id) => self.view_chat(id),
            Screen::Settings => self.view_settings(),
        };

        let mut main_column = column![].height(Fill);
        if let Some(error) = &self.error {
            main_column = main_column.push(
                container(
                    row![
                        text(error).width(Fill),
                        button(text("Dismiss").size(13)).style(button::text).on_press(Message::DismissError),
                    ]
                    .align_y(Alignment::Center)
                    .spacing(10),
                )
                .padding([8, 14])
                .width(Fill)
                .style(container::danger),
            );
        }
        main_column = main_column.push(main);

        let mut layout = row![self.view_sidebar(), rule::vertical(1), main_column];
        if let Screen::Chat(id) = self.screen
            && self.show_chat_settings {
                layout = layout.push(rule::vertical(1)).push(self.view_chat_settings(id));
            }
        layout.height(Fill).into()
    }

    fn view_sidebar(&self) -> Element<'_, Message> {
        let new_style = if self.screen == Screen::NewSession { button::primary } else { button::secondary };
        let mut list = column![
            button(text("New Session +").width(Fill))
                .style(new_style)
                .width(Fill)
                .padding([8, 12])
                .on_press(Message::NewSessionClicked)
        ]
        .spacing(4);

        for session in &self.sessions {
            let selected = self.screen == Screen::Chat(session.id);
            let label = if self.is_streaming(session.id) {
                format!("{} …", session.title)
            } else {
                session.title.clone()
            };
            list = list.push(
                button(text(label).size(14).width(Fill))
                    .style(if selected { button::primary } else { button::text })
                    .width(Fill)
                    .padding([6, 12])
                    .on_press(Message::SessionSelected(session.id)),
            );
        }

        let settings_style = if self.screen == Screen::Settings { button::primary } else { button::text };
        container(
            column![
                scrollable(list).height(Fill),
                rule::horizontal(1),
                button(text("Settings").width(Fill))
                    .style(settings_style)
                    .width(Fill)
                    .padding([8, 12])
                    .on_press(Message::SettingsOpened),
            ]
            .spacing(8),
        )
        .padding(10)
        .width(SIDEBAR_WIDTH)
        .height(Fill)
        .style(container::rounded_box)
        .into()
    }

    fn model_picker(&self) -> Element<'_, Message> {
        match &self.models {
            Models::Loading => text("Loading models…").into(),
            Models::Failed(e) => column![
                text(format!("Could not load models. {e}")).style(text::danger),
                row![
                    button("Retry").on_press(Message::RefreshModels),
                    button("Open settings").style(button::secondary).on_press(Message::SettingsOpened),
                ]
                .spacing(8),
            ]
            .spacing(8)
            .into(),
            Models::Loaded(models) if !models.iter().any(|m| m.kind != ModelKind::Embedding) => {
                text("The server has no chat or image models installed.").style(text::danger).into()
            }
            Models::Loaded(_) => row![
                pick_list(self.selectable_models(), self.model_info(self.selected_model.as_deref()), |m| {
                    Message::ModelSelected(m.name)
                })
                    .placeholder("Choose a model")
                    .width(Fill),
                button("Refresh").style(button::secondary).on_press(Message::RefreshModels),
            ]
            .spacing(8)
            .into(),
        }
    }

    /// Chat models first, then image models. Embedding models can't do
    /// either, so they're left out.
    fn selectable_models(&self) -> Vec<ModelInfo> {
        let Models::Loaded(models) = &self.models else {
            return Vec::new();
        };
        let of = |kind| models.iter().filter(move |m: &&ModelInfo| m.kind == kind).cloned();
        of(ModelKind::Chat).chain(of(ModelKind::Image)).collect()
    }

    fn model_info(&self, name: Option<&str>) -> Option<ModelInfo> {
        let name = name?;
        match &self.models {
            Models::Loaded(models) => models.iter().find(|m| m.name == name).cloned(),
            _ => None,
        }
        .or_else(|| Some(ModelInfo { name: name.to_string(), kind: ModelKind::Chat }))
    }

    fn model_kind(&self, name: &str) -> ModelKind {
        self.model_info(Some(name)).map_or(ModelKind::Chat, |m| m.kind)
    }

    /// Thumbnails and file names waiting to be sent, each with a remove button.
    fn view_pending(&self) -> Option<Element<'_, Message>> {
        if self.pending.is_empty() {
            return None;
        }
        let chips = self.pending.iter().enumerate().map(|(i, pending)| {
            let preview: Element<'_, Message> = match &pending.thumbnail {
                Some(handle) => image(handle.clone()).height(48).into(),
                None => text(if pending.attachment.is_web_page() { "Web page" } else { "File" })
                    .size(12)
                    .style(text::secondary)
                    .into(),
            };
            container(
                row![
                    preview,
                    text(pending.attachment.name()).size(13),
                    button(text("×").size(14))
                        .style(button::text)
                        .padding([0, 6])
                        .on_press(Message::RemoveAttachment(i)),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
            .padding([4, 8])
            .style(container::rounded_box)
            .into()
        });
        Some(row(chips).spacing(8).wrap().into())
    }

    /// The "+" button. Its menu (attach files, or grant a folder to this
    /// chat or the one about to start) draws on top of the other widgets.
    fn attach_button(&self) -> Element<'_, Message> {
        let plus = || button(text("+").size(20)).style(button::secondary).padding([8, 16]);
        if self.turn.is_some() {
            return plus().into();
        }
        let entry = |label, message| {
            Item::new(
                button(text(label).size(14))
                    .style(button::text)
                    .width(Fill)
                    .on_press(message),
            )
        };
        let (web_on, search_on) = match self.screen {
            Screen::Chat(id) => self.session(id).map_or((false, false), |s| (s.web_access, s.search_access)),
            _ => (self.pending_web, self.pending_search),
        };
        let mut items = vec![
            entry("Attach files…", Message::AttachClicked),
            entry("Add folder…", Message::AddFolderFromComposer),
            entry("Add web page…", Message::AddWebPageClicked),
        ];
        // Image models can't use tools, so the switch only shows for chat
        // models.
        let image_model = match self.screen {
            Screen::Chat(id) => self.session(id).is_some_and(|s| self.model_kind(&s.model) == ModelKind::Image),
            _ => self.selected_model.as_deref().is_some_and(|m| self.model_kind(m) == ModelKind::Image),
        };
        if !image_model {
            items.push(
                Item::new(
                    container(
                        checkbox(search_on)
                            .label("Let the model search your index")
                            .on_toggle(Message::SearchAccessToggled)
                            .text_size(14),
                    )
                    .padding([6, 10]),
                )
                .close_on_click(false),
            );
            items.push(
                Item::new(
                    container(
                        checkbox(web_on)
                            .label("Let the model use the web")
                            .on_toggle(Message::WebAccessToggled)
                            .text_size(14),
                    )
                    .padding([6, 10]),
                )
                .close_on_click(false),
            );
        }
        let menu = Menu::new(items)
        .width(270)
        .padding(4)
        .offset(6.0);
        MenuBar::new(vec![Item::with_menu(plus().on_press(Message::PlusClicked), menu)])
            .close_on_item_click_global(true)
            .close_on_background_click_global(true)
            .into()
    }

    /// The web address field shown after "+ > Add web page…".
    fn view_url_input(&self) -> Option<Element<'_, Message>> {
        let value = self.url_input.as_ref()?;
        let mut input = text_input("Web address, like https://docs.rs/iced", value).id(URL_INPUT_ID).padding(8);
        if !self.fetching_url {
            input = input.on_input(Message::UrlInputChanged).on_submit(Message::UrlSubmitted);
        }
        let add = button(text(if self.fetching_url { "Fetching…" } else { "Add page" }).size(14))
            .padding([8, 12])
            .on_press_maybe((!self.fetching_url && !value.trim().is_empty()).then_some(Message::UrlSubmitted));
        let cancel = button(text("Cancel").size(14))
            .style(button::secondary)
            .padding([8, 12])
            .on_press_maybe((!self.fetching_url).then_some(Message::UrlCancelled));
        Some(row![input, add, cancel].spacing(8).align_y(Alignment::Center).into())
    }

    /// Folders that will be granted to the chat about to start.
    fn view_pending_folders(&self) -> Option<Element<'_, Message>> {
        if self.pending_folders.is_empty() {
            return None;
        }
        let chips = self.pending_folders.iter().enumerate().map(|(i, folder)| {
            container(
                row![
                    text("Folder").size(12).style(text::secondary),
                    text(folder.display().to_string()).size(13),
                    button(text("×").size(14))
                        .style(button::text)
                        .padding([0, 6])
                        .on_press(Message::RemovePendingFolder(i)),
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
            .padding([4, 8])
            .style(container::rounded_box)
            .into()
        });
        Some(row(chips).spacing(8).wrap().into())
    }

    fn view_new_session(&self) -> Element<'_, Message> {
        let has_input = !self.new_prompt.text().trim().is_empty() || !self.pending.is_empty();
        let can_send = has_input && self.selected_model.is_some() && self.turn.is_none();
        let content = column![
            text(greeting()).size(34),
            text("Pick a model and ask anything to start a new session.").style(text::secondary),
            self.model_picker(),
        ]
        .push(self.view_pending_folders())
        .push(self.view_url_input())
        .push(self.view_pending())
        .push(row![
                self.attach_button(),
                composer(
                    "Message the model…",
                    &self.new_prompt,
                    Message::NewPromptAction,
                    can_send.then_some(Message::StartSession),
                ),
                button(text("Send").align_y(Alignment::Center))
                    .padding([12, 20])
                    .on_press_maybe(can_send.then_some(Message::StartSession)),
            ]
            .spacing(8)
            .align_y(Alignment::End))
        .spacing(18)
        .max_width(CONTENT_MAX_WIDTH);

        container(content).center(Fill).padding(24).into()
    }

    fn view_chat(&self, id: Uuid) -> Element<'_, Message> {
        let Some(session) = self.session(id) else {
            return container(text("This chat no longer exists.")).center(Fill).into();
        };
        let rendered = self.rendered.get(&id);
        let streaming = self.is_streaming(id);
        let theme = self.theme();
        let approval = self.awaiting_approval().filter(|(s, _, _)| *s == id);
        let running = self.turn.as_ref().and_then(|t| match t.phase {
            Phase::Running(index, _, _) if t.session == id => Some((t.assistant, index)),
            _ => None,
        });

        let mut messages = column![].spacing(16).padding([16, 24]).max_width(CONTENT_MAX_WIDTH);
        let compacted_at = session.compaction.as_ref().filter(|c| c.upto < session.messages.len());
        for (i, message) in session.messages.iter().enumerate() {
            if let Some(compaction) = compacted_at.filter(|c| c.upto == i) {
                messages = messages.push(self.compaction_note(compaction));
            }
            let selectable = self.select_mode.as_ref().filter(|(s, _)| *s == id).and_then(|(_, e)| e.get(i));
            let body: Element<'_, Message> = if let Some(editor) = selectable {
                if message.content.is_empty() {
                    space().into()
                } else {
                    text_editor(editor).on_action(move |action| Message::SelectAction(i, action)).into()
                }
            } else { match message.role {
                Role::User => {
                    let images = rendered.and_then(|r| r.get(i)).map(|r| r.images.as_slice()).unwrap_or_default();
                    let files = message.attachments.iter().filter(|a| matches!(a, Attachment::File { .. }));
                    let mut body = column![].spacing(8);
                    if !images.is_empty() {
                        body = body.push(
                            row(images.iter().map(|h| image(h.clone()).height(160).into())).spacing(8).wrap(),
                        );
                    }
                    for file in files {
                        let kind = if file.is_web_page() { "page" } else { "file" };
                        body = body.push(text(format!("Attached {kind}: {}", file.name())).size(13));
                    }
                    if !message.content.is_empty() {
                        body = body.push(text(&message.content));
                    }
                    body.into()
                }
                Role::Tool => tool_output(&message.content),
                _ => {
                    let mut body = column![].spacing(10);
                    match rendered.and_then(|r| r.get(i)) {
                        Some(r) if !message.content.is_empty() => {
                            body = body.push(markdown::view(r.markdown.items(), &theme).map(Message::LinkClicked));
                        }
                        _ if message.tool_calls.is_empty()
                            && streaming
                            && i + 1 == session.messages.len()
                            && self.model_kind(&session.model) != ModelKind::Image =>
                        {
                            body = body.push(text("Thinking…").style(text::secondary));
                        }
                        _ if message.content.is_empty() => {}
                        _ => body = body.push(text(&message.content)),
                    }
                    if let Some(r) = rendered.and_then(|r| r.get(i)) {
                        for (k, handle) in r.images.iter().enumerate() {
                            body = body.push(
                                column![
                                    container(image(handle.clone()).width(Fill)).max_width(512),
                                    button(text("Save image…").size(13))
                                        .style(button::secondary)
                                        .on_press(Message::SaveImage(id, i, k)),
                                ]
                                .spacing(6),
                            );
                        }
                    }
                    let generating = streaming
                        && i + 1 == session.messages.len()
                        && message.attachments.is_empty()
                        && self.model_kind(&session.model) == ModelKind::Image;
                    if generating {
                        let status = match self.turn.as_ref().and_then(|t| t.progress) {
                            Some((done, total)) => format!("Generating image… step {done} of {total}"),
                            None => "Generating image… (the first image can take a minute while the model loads)".into(),
                        };
                        body = body.push(text(status).style(text::secondary));
                    }
                    for (k, call) in message.tool_calls.iter().enumerate() {
                        let waiting = approval.is_some_and(|(_, a, n)| a == i && n == k);
                        let is_running = running == Some((i, k));
                        body = body.push(tool_call_card(call, waiting, is_running));
                    }
                    body.into()
                }
            }};
            let bubble = match message.role {
                Role::User => container(body).padding([10, 14]).style(container::primary).max_width(640),
                _ => container(body).padding([4, 0]).width(Fill),
            };
            let finished = !(streaming && i + 1 == session.messages.len());
            let copy = (message.role == Role::Assistant && !message.content.is_empty() && finished).then(|| {
                button(text("Copy").size(12)).style(button::text).padding([2, 6]).on_press(Message::CopyText(i))
            });
            messages = messages.push(match message.role {
                Role::User => Element::from(container(bubble).align_right(Fill)),
                _ => column![bubble].push(copy).spacing(2).into(),
            });
        }

        let compacting = self
            .turn
            .as_ref()
            .is_some_and(|t| t.session == id && matches!(t.phase, Phase::Compacting { .. }));
        if compacting {
            messages = messages.push(
                text("Compacting the chat: the model is summarizing older messages to free up context…")
                    .style(text::secondary),
            );
        }

        let header = row![
            text(&session.title).size(18).width(Fill),
            text(&session.model).size(13).style(text::secondary),
            button(text(if self.select_mode.is_some() { "Done selecting" } else { "Select text" }).size(13))
                .style(if self.select_mode.is_some() { button::primary } else { button::secondary })
                .on_press(Message::ToggleSelectMode),
            button(text(if self.show_chat_settings { "Hide settings" } else { "Chat settings" }).size(13))
                .style(button::secondary)
                .on_press(Message::ToggleChatSettings),
        ]
        .spacing(12)
        .align_y(Alignment::Center)
        .padding([10, 16]);

        let can_send = (!self.chat_input.text().trim().is_empty() || !self.pending.is_empty()) && self.turn.is_none();
        let action = if streaming {
            button(text("Stop")).style(button::danger).padding([12, 20]).on_press(Message::StopStreaming)
        } else {
            button(text("Send")).padding([12, 20]).on_press_maybe(can_send.then_some(Message::SendChat))
        };
        let input = row![
            self.attach_button(),
            composer("Reply…", &self.chat_input, Message::ChatInputAction, can_send.then_some(Message::SendChat)),
            row![].push(self.context_meter(session)).push(action).spacing(8).align_y(Alignment::Center),
        ]
        .spacing(8)
        .align_y(Alignment::End);

        column![
            header,
            rule::horizontal(1),
            scrollable(container(messages).center_x(Fill)).anchor_bottom().height(Fill).width(Fill),
            container(
                container(
                    column![].push(self.view_url_input()).push(self.view_pending()).push(input).spacing(8),
                )
                .max_width(CONTENT_MAX_WIDTH)
            )
            .center_x(Fill)
            .padding(16),
        ]
        .into()
    }

    /// How much of the model's context window the chat uses, shown between
    /// the reply box and Send. Clicking it compacts the chat.
    fn context_meter(&self, session: &Session) -> Option<Element<'_, Message>> {
        if self.model_kind(&session.model) == ModelKind::Image {
            return None;
        }
        let used = self.context_used(session);
        let length = self.context_window(session);
        let can_compact = self.turn.is_none()
            && length.is_some_and(|l| context::plan(&session.messages, session.compaction.as_ref(), l).is_some());
        let (meter, help): (Element<'_, Message>, String) = match length {
            Some(length) => {
                let share = used as f32 / length.max(1) as f32;
                let style = if share >= context::COMPACT_AT {
                    progress_bar::danger
                } else if share >= context::COMPACT_AT * 0.75 {
                    progress_bar::warning
                } else {
                    progress_bar::primary
                };
                let meter = column![
                    progress_bar(0.0..=1.0, share.min(1.0)).length(84).girth(6).style(style),
                    text(format!("{} / {}", short_count(used), short_count(length))).size(11).style(text::secondary),
                ]
                .spacing(3)
                .align_x(Alignment::Center);
                let mut help = format!(
                    "Context: about {} of {} tokens ({:.0}%).\nThe chat is compacted automatically at {:.0}%: \
                     older messages are summarized and the original request is kept word for word.",
                    group_digits(used),
                    group_digits(length),
                    share * 100.0,
                    context::COMPACT_AT * 100.0,
                );
                if can_compact {
                    help.push_str("\nClick to compact now.");
                }
                (meter.into(), help)
            }
            None => (
                text(format!("{} tokens", short_count(used))).size(11).style(text::secondary).into(),
                format!(
                    "Context: about {} tokens. The server reports the model's context window once the model \
                     is loaded, so the full meter shows after the next reply.",
                    group_digits(used)
                ),
            ),
        };
        let meter = button(meter)
            .style(button::text)
            .padding([4, 6])
            .on_press_maybe(can_compact.then_some(Message::CompactNow(session.id)));
        Some(
            tooltip(meter, container(text(help).size(13)).padding(8).max_width(320).style(container::rounded_box), tooltip::Position::Top)
                .into(),
        )
    }

    /// The line where a compacted chat's recent messages start.
    fn compaction_note<'a>(&self, compaction: &'a Compaction) -> Element<'a, Message> {
        let toggle = button(text(if self.show_summary { "Hide summary" } else { "Show summary" }).size(12))
            .style(button::text)
            .padding([2, 6])
            .on_press(Message::ToggleSummary);
        let mut note = column![
            row![
                rule::horizontal(1),
                text("Older messages above were compacted. The model sees your first message and a summary instead.")
                    .size(12)
                    .style(text::secondary)
                    .width(Length::Shrink),
                toggle,
                rule::horizontal(1),
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        ]
        .spacing(6);
        if self.show_summary {
            note = note.push(container(text(&compaction.summary).size(13)).padding([8, 12]).style(container::rounded_box));
        }
        note.into()
    }

    fn view_chat_settings(&self, id: Uuid) -> Element<'_, Message> {
        let Some(session) = self.session(id) else {
            return space().into();
        };
        let mut models = self.selectable_models();
        let current = self.model_info(Some(&session.model));
        if let Some(current) = &current
            && !models.contains(current)
        {
            models.insert(0, current.clone());
        }
        let image_settings: Element<'_, Message> = if self.model_kind(&session.model) == ModelKind::Image {
            column![
                text("Image size").size(13).style(text::secondary),
                pick_list(IMAGE_SIZES, Some(ImageSize(session.image_size)), move |s: ImageSize| {
                    Message::ImageSizeSelected(id, s.0)
                })
                .width(Fill),
                text("Steps").size(13).style(text::secondary),
                pick_list(STEP_CHOICES, Some(Steps(session.image_steps)), move |s: Steps| Message::StepsSelected(id, s.0))
                    .width(Fill),
            ]
            .spacing(10)
            .into()
        } else {
            space().into()
        };
        let folders: Element<'_, Message> = if session.allowed_folders.is_empty() {
            text("No folders granted. Add one to let the model read, write and run commands there.")
                .size(13)
                .style(text::secondary)
                .into()
        } else {
            column(session.allowed_folders.iter().enumerate().map(|(i, f)| {
                row![
                    text(f.display().to_string()).size(13).width(Fill),
                    button(text("Remove").size(12))
                        .style(button::text)
                        .padding([2, 6])
                        .on_press(Message::RemoveFolder(id, i)),
                ]
                .align_y(Alignment::Center)
                .spacing(6)
                .into()
            }))
            .spacing(6)
            .into()
        };
        // Image models can't use tools, so folder access only shows for chat
        // models.
        let folder_settings: Element<'_, Message> = if self.model_kind(&session.model) == ModelKind::Image {
            space().into()
        } else {
            column![
                text("Web access").size(13).style(text::secondary),
                checkbox(session.search_access)
                    .label("Let the model search your index")
                    .on_toggle(Message::SearchAccessToggled)
                    .text_size(13),
                checkbox(session.web_access)
                    .label("Let the model fetch public web pages")
                    .on_toggle(Message::WebAccessToggled)
                    .text_size(13),
                text("Folder access").size(13).style(text::secondary),
                folders,
                button(text("Add folder…").size(13))
                    .style(button::secondary)
                    .on_press(Message::AddFolderClicked(id)),
                checkbox(session.ask_before_running)
                    .label("Ask before running commands, writing files or fetching pages")
                    .on_toggle(move |ask| Message::AskBeforeRunning(id, ask))
                    .text_size(13),
            ]
            .spacing(10)
            .into()
        };
        container(
            column![
                text("Chat settings").size(18),
                text("Model").size(13).style(text::secondary),
                pick_list(models, current, move |m: ModelInfo| Message::ChatModelSelected(id, m.name)).width(Fill),
                image_settings,
                folder_settings,
                space().height(Fill),
                button(text("Delete chat").width(Fill))
                    .style(button::danger)
                    .width(Fill)
                    .on_press(Message::DeleteSession(id)),
            ]
            .spacing(10),
        )
        .padding(16)
        .width(Length::Fixed(CHAT_SETTINGS_WIDTH))
        .height(Fill)
        .into()
    }

    fn view_settings(&self) -> Element<'_, Message> {
        let status: Element<'_, Message> = match &self.models {
            Models::Loading => text("Connecting…").into(),
            Models::Loaded(m) => text(format!("Connected. {} models available.", m.len())).style(text::success).into(),
            Models::Failed(e) => text(e).style(text::danger).into(),
        };
        let search_status: Element<'_, Message> = match &self.search_status {
            None => text("Checking the search server…").size(13).into(),
            Some(Ok(version)) => text(format!("Search server answered (lsearch {version}).")).size(13).style(text::success).into(),
            Some(Err(e)) => text(e).size(13).style(text::danger).into(),
        };
        let content = column![
            text("Settings").size(28),
            text("vkllm server address").style(text::secondary),
            text_input("127.0.0.1:11434", &self.address_draft)
                .on_input(Message::AddressChanged)
                .on_submit(Message::SettingsSaved)
                .padding(10),
            text("Host and port of your vkllm server. http:// is added if you leave it out.")
                .size(13)
                .style(text::secondary),
            status,
            text("Local search server").style(text::secondary),
            text_input("127.0.0.1:8080", &self.search_draft)
                .on_input(Message::SearchAddressChanged)
                .on_submit(Message::SettingsSaved)
                .padding(10),
            text("Address of your lsearch server, used by the model's web_search tool, like 127.0.0.1:8080. Port 80 if you leave the port out.")
                .size(13)
                .style(text::secondary),
            search_status,
            text("Reading search results").style(text::secondary),
            pick_list(search::ReadMode::ALL, Some(self.search_read_draft), Message::SearchReadSelected).width(Fill),
            text(match self.search_read_draft {
                search::ReadMode::Stored => "The model reads the text lsearch saved when it crawled the page. Works offline; as fresh as your last crawl.",
                search::ReadMode::Live => "The model reads the current page, as Markdown. Falls back to the stored copy if the fetch fails. Only pages in your index can be read.",
            })
            .size(13)
            .style(text::secondary),
            text("Your network's domains").style(text::secondary),
            text_input("localhost, local, lan", &self.local_domains_draft)
                .on_input(Message::LocalDomainsChanged)
                .on_submit(Message::SettingsSaved)
                .padding(10),
            text("For live reads. Indexed pages under these domains (and their subdomains) or at private IP addresses may be read from your own network. Pages can't redirect to any other local address. Separate with commas.")
                .size(13)
                .style(text::secondary),
            text("Tool rounds").style(text::secondary),
            checkbox(self.limit_rounds_draft).label("Limit tool rounds per message").on_toggle(Message::LimitRoundsToggled),
            {
                let input = text_input("25", &self.round_limit_draft).padding(10).width(120);
                if self.limit_rounds_draft {
                    input.on_input(Message::RoundLimitChanged).on_submit(Message::SettingsSaved)
                } else {
                    input
                }
            },
            text(if self.limit_rounds_draft {
                "How many times the model may use tools and continue before it stops and waits for you. Applies to every chat."
            } else {
                "No limit: the model keeps using tools until it answers or you press Stop. Applies to every chat."
            })
            .size(13)
            .style(text::secondary),
            row![
                button("Save and connect").on_press(Message::SettingsSaved),
                button("Cancel").style(button::secondary).on_press(Message::SettingsCancelled),
            ]
            .spacing(8),
            rule::horizontal(1),
            text("About").style(text::secondary),
            text(LEGAL_NOTICE).size(13).style(text::secondary),
            button(if self.show_license { "Hide license" } else { "Show license" })
                .style(button::secondary)
                .on_press(Message::LicenseToggled),
        ]
        .push(self.show_license.then(|| text(LICENSE_TEXT).size(12).font(iced::Font::MONOSPACE)))
        .spacing(14)
        .max_width(560);
        scrollable(container(content).center_x(Fill).padding(32)).into()
    }
}

/// The license, shown from Settings.
const LICENSE_TEXT: &str = include_str!("../LICENSE");

/// The notices the AGPL asks an interactive program to show.
const LEGAL_NOTICE: &str = concat!(
    "vkllm harness ",
    env!("CARGO_PKG_VERSION"),
    "\nCopyright (C) 2026 Pasquale Nicola Popolizio\n\n",
    "This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero \
     General Public License as published by the Free Software Foundation, either version 3 of the License, or \
     (at your option) any later version.\n\n",
    "This program comes with ABSOLUTELY NO WARRANTY; without even the implied warranty of MERCHANTABILITY or \
     FITNESS FOR A PARTICULAR PURPOSE. See the license for details.\n\n",
    "It includes open source components under their own licenses (MIT, Apache-2.0, BSD and others); see \
     THIRD-PARTY-LICENSES.md in the source.",
);

/// A token count in a few characters, like `950`, `12.3k` or `128k`.
fn short_count(tokens: u32) -> String {
    match tokens {
        0..1_000 => tokens.to_string(),
        1_000..100_000 => format!("{:.1}k", tokens as f32 / 1_000.0),
        _ => format!("{}k", tokens / 1_000),
    }
}

/// A count with thousands separators, like `32,768`.
fn group_digits(n: u32) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The tool round limit as shown in Settings.
fn round_limit_text(settings: &Settings) -> String {
    settings.tool_round_limit.unwrap_or(DEFAULT_TOOL_ROUND_LIMIT).to_string()
}

/// The lsearch client the settings describe.
fn search_client(settings: &Settings) -> search::Client {
    search::Client::new(&settings.search_address)
        .with_read_mode(settings.search_read)
        .with_local_domains(settings.local_domains.clone())
}

/// A message box that grows with its text: Enter sends, Shift+Enter starts a
/// new line. `submit` is `None` while there is nothing to send.
fn composer<'a>(
    placeholder: &'a str,
    content: &'a text_editor::Content,
    on_action: fn(text_editor::Action) -> Message,
    submit: Option<Message>,
) -> Element<'a, Message> {
    let editor = text_editor(content)
        .placeholder(placeholder)
        .on_action(on_action)
        .key_binding(move |press| composer_binding(press, content.selection().is_some(), submit.clone()))
        .wrapping(text::Wrapping::WordOrGlyph)
        .padding(12)
        .max_height(COMPOSER_MAX_HEIGHT);
    container(editor).width(Fill).into()
}

/// What a key press does in a message box.
fn composer_binding(
    press: text_editor::KeyPress,
    has_selection: bool,
    submit: Option<Message>,
) -> Option<text_editor::Binding<Message>> {
    use iced::keyboard::{key::Named, Key};
    use text_editor::{Binding, Motion};

    if !matches!(press.status, text_editor::Status::Focused { .. }) {
        return None;
    }
    match press.key {
        Key::Named(Named::Enter) if press.modifiers.shift() => Some(Binding::Enter),
        Key::Named(Named::Enter) => submit.map(Binding::Custom),
        // The editor has no word delete of its own, unlike a text input.
        Key::Named(Named::Backspace) if press.modifiers.jump() && !has_selection => {
            Some(Binding::Sequence(vec![Binding::Select(Motion::WordLeft), Binding::Backspace]))
        }
        Key::Named(Named::Delete) if press.modifiers.jump() && !has_selection => {
            Some(Binding::Sequence(vec![Binding::Select(Motion::WordRight), Binding::Delete]))
        }
        _ => Binding::from_key_press(press),
    }
}

/// One tool call in the chat, with Allow/Deny buttons when it is waiting.
fn tool_call_card(call: &ToolCall, waiting: bool, running: bool) -> Element<'_, Message> {
    let mut card = column![text(call.summary()).font(iced::Font::MONOSPACE).size(13)].spacing(8);
    if running {
        card = card.push(text("Running…").size(12).style(text::secondary));
    }
    if waiting {
        card = card.push(
            row![
                button(text("Allow").size(13)).on_press(Message::ApproveTool { always: false }),
                button(text("Always allow in this chat").size(13))
                    .style(button::secondary)
                    .on_press(Message::ApproveTool { always: true }),
                button(text("Deny").size(13)).style(button::danger).on_press(Message::DenyTool),
            ]
            .spacing(8),
        );
    }
    container(card).padding([8, 12]).width(Fill).style(container::bordered_box).into()
}

/// A tool's output, cut to the first lines so long logs don't flood the chat.
fn tool_output(output: &str) -> Element<'_, Message> {
    const MAX_LINES: usize = 12;
    let lines: Vec<&str> = output.lines().collect();
    let mut shown = lines.iter().take(MAX_LINES).copied().collect::<Vec<_>>().join("\n");
    if lines.len() > MAX_LINES {
        shown.push_str(&format!("\n… {} more lines", lines.len() - MAX_LINES));
    }
    container(text(shown).font(iced::Font::MONOSPACE).size(12).style(text::secondary))
        .padding([6, 12])
        .width(Fill)
        .style(container::rounded_box)
        .into()
}

fn greeting() -> &'static str {
    use chrono::Timelike;
    match chrono::Local::now().hour() {
        5..=11 => "Good morning",
        12..=17 => "Good afternoon",
        _ => "Good evening",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced::keyboard::{key, Key, Modifiers};
    use text_editor::{Action, Binding, Edit, KeyPress, Status};

    fn press(named: key::Named, code: key::Code, modifiers: Modifiers) -> KeyPress {
        KeyPress {
            key: Key::Named(named),
            modified_key: Key::Named(named),
            physical_key: key::Physical::Code(code),
            modifiers,
            text: None,
            status: Status::Focused { is_hovered: false },
        }
    }

    fn enter(modifiers: Modifiers) -> KeyPress {
        press(key::Named::Enter, key::Code::Enter, modifiers)
    }

    #[test]
    fn shift_enter_adds_a_line_and_enter_sends() {
        let send = || Some(Message::SendChat);
        assert!(matches!(composer_binding(enter(Modifiers::SHIFT), false, send()), Some(Binding::Enter)));
        assert!(matches!(composer_binding(enter(Modifiers::SHIFT), false, None), Some(Binding::Enter)));
        assert!(matches!(
            composer_binding(enter(Modifiers::empty()), false, send()),
            Some(Binding::Custom(Message::SendChat))
        ));
        // Nothing to send: Enter must not fall back to adding a line.
        assert!(composer_binding(enter(Modifiers::empty()), false, None).is_none());
    }

    #[test]
    fn unfocused_box_ignores_enter() {
        let mut key = enter(Modifiers::empty());
        key.status = Status::Active;
        assert!(composer_binding(key, false, Some(Message::SendChat)).is_none());
    }

    #[test]
    fn word_delete_spares_an_existing_selection() {
        let key = || press(key::Named::Backspace, key::Code::Backspace, Modifiers::CTRL | Modifiers::ALT);
        assert!(matches!(composer_binding(key(), false, None), Some(Binding::Sequence(_))));
        assert!(matches!(composer_binding(key(), true, None), Some(Binding::Backspace)));
    }

    #[test]
    fn typed_lines_are_kept_in_the_prompt() {
        let mut content = text_editor::Content::<iced::Renderer>::with_text("one");
        content.perform(Action::Move(text_editor::Motion::DocumentEnd));
        content.perform(Action::Edit(Edit::Enter));
        content.perform(Action::Edit(Edit::Insert('2')));
        assert_eq!(content.text().trim(), "one\n2");
    }
}
