// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Client for the vkllm server, which speaks the Ollama HTTP API.
//!
//! Only the endpoints the app needs are covered: `/api/tags` to list models
//! and `/api/chat` for streamed replies. Image generation (flux2-klein,
//! z-image-turbo) and tool calls are added in later slices.

use crate::tools::ToolCall;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A file the user attached to a message.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Attachment {
    /// An image, sent to vision models as base64.
    Image { name: String, data: String },
    /// A text file, sent inline with the message.
    File { name: String, text: String },
}

impl Attachment {
    pub fn name(&self) -> &str {
        match self {
            Attachment::Image { name, .. } | Attachment::File { name, .. } => name,
        }
    }

    /// A web page the user added (see `web::Page::for_model`).
    pub fn is_web_page(&self) -> bool {
        matches!(self, Attachment::File { text, .. } if text.starts_with("Source: http"))
    }
}

/// One message in a session, as the app stores it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMessage {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Tools the assistant asked to run in this message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For `Role::Tool` messages, which tool produced this output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// For user messages another session of a project sent, who that was,
    /// like `agent "Tests"`. `None` means the user wrote it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
}

impl SessionMessage {
    pub fn user(content: impl Into<String>, attachments: Vec<Attachment>) -> Self {
        Self { role: Role::User, content: content.into(), attachments, tool_calls: Vec::new(), tool_name: None, from: None }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            attachments: Vec::new(),
            tool_calls: Vec::new(),
            tool_name: None,
            from: None,
        }
    }

    /// A message from another session of the same project.
    pub fn from_session(from: impl Into<String>, content: impl Into<String>) -> Self {
        Self { from: Some(from.into()), ..Self::user(content, Vec::new()) }
    }

    pub fn tool_result(tool_name: impl Into<String>, output: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: output.into(),
            attachments: Vec::new(),
            tool_calls: Vec::new(),
            tool_name: Some(tool_name.into()),
            from: None,
        }
    }

    fn system(content: String) -> Self {
        Self { role: Role::System, content, attachments: Vec::new(), tool_calls: Vec::new(), tool_name: None, from: None }
    }

    /// The message in the shape `/api/chat` expects: images go in `images`
    /// and text files are appended to the content.
    fn to_wire(&self) -> WireMessage<'_> {
        let mut content = self.content.clone();
        let mut images = Vec::new();
        for attachment in &self.attachments {
            match attachment {
                // Generated images on assistant messages stay out of the
                // history; models only accept images from the user.
                Attachment::Image { data, .. } if self.role == Role::User => images.push(data.as_str()),
                Attachment::Image { .. } => {}
                Attachment::File { name, text } => {
                    content.push_str(&format!("\n\n<file name=\"{name}\">\n{text}\n</file>"));
                }
            }
        }
        WireMessage { role: &self.role, content, images, tool_calls: &self.tool_calls, tool_name: self.tool_name.as_deref() }
    }
}

/// The note added to the latest user message when tools are offered.
pub fn tool_reminder(definitions: &serde_json::Value) -> String {
    let names: Vec<&str> = definitions
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|d| d.pointer("/function/name").and_then(serde_json::Value::as_str))
        .collect();
    if names.is_empty() {
        return String::new();
    }
    format!(
        "\n\n(Note from the app: in this session you can call these tools: {}. Use them when they help answer. Answer this message itself first; don't just carry on with earlier work unless it asks you to.)",
        names.join(", ")
    )
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'a Role,
    content: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    images: Vec<&'a str>,
    #[serde(skip_serializing_if = "<[ToolCall]>::is_empty")]
    tool_calls: &'a [ToolCall],
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_name: Option<&'a str>,
}

/// What a model is for, from `/api/show` capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Answers in text and can use tools.
    Text,
    /// Text-to-image, like flux2-klein and z-image-turbo.
    Image,
    Embedding,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub name: String,
    pub kind: ModelKind,
}

impl std::fmt::Display for ModelInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            ModelKind::Image => write!(f, "{}  (image)", self.name),
            _ => write!(f, "{}", self.name),
        }
    }
}

impl ModelKind {
    /// Reads `/api/show` capabilities, falling back to the model's name when
    /// the server doesn't report any.
    fn detect(name: &str, capabilities: Option<&[String]>) -> Self {
        if let Some(caps) = capabilities.filter(|c| !c.is_empty()) {
            if caps.iter().any(|c| c == "image") {
                return ModelKind::Image;
            }
            if caps.iter().any(|c| c == "embedding") && !caps.iter().any(|c| c == "completion") {
                return ModelKind::Embedding;
            }
            return ModelKind::Text;
        }
        let lower = name.to_ascii_lowercase();
        if ["flux", "z-image", "stable-diffusion", "sdxl"].iter().any(|k| lower.contains(k)) {
            ModelKind::Image
        } else if lower.contains("embed") {
            ModelKind::Embedding
        } else {
            ModelKind::Text
        }
    }
}

/// Settings for an image generation request. `None` uses the server default.
#[derive(Debug, Clone, Copy, Default)]
pub struct ImageOptions {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct Client {
    base: String,
    http: reqwest::Client,
}

/// Something that came back while a reply streams.
#[derive(Debug, Clone)]
pub enum ReplyEvent {
    /// More text for the assistant's reply.
    Delta(String),
    /// The assistant wants to run tools.
    ToolCalls(Vec<ToolCall>),
    /// Image generation finished step `completed` of `total`.
    ImageProgress { completed: u32, total: u32 },
    /// A generated image, base64-encoded PNG.
    Image(String),
    /// The server's token counts for the request and the reply; sent just
    /// before `Done` when the server reports them.
    Usage { prompt: u32, reply: u32 },
    /// The reply is complete.
    Done,
    /// The request failed; the reply ends here.
    Error(String),
}

#[derive(Deserialize)]
struct TagsResponse {
    #[serde(default)]
    models: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    name: String,
}

#[derive(Serialize)]
struct ModelRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    options: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ReplyChunk {
    #[serde(default)]
    message: Option<ChunkMessage>,
    #[serde(default)]
    image: Option<String>,
    #[serde(default)]
    completed: Option<u32>,
    #[serde(default)]
    total: Option<u32>,
    #[serde(default)]
    done: bool,
    #[serde(default)]
    prompt_eval_count: Option<u32>,
    #[serde(default)]
    eval_count: Option<u32>,
    #[serde(default)]
    error: Option<String>,
}

#[derive(Deserialize)]
struct ChunkMessage {
    #[serde(default)]
    content: String,
    #[serde(default)]
    tool_calls: Vec<ToolCall>,
}

/// Turns what the user typed into a base URL: adds `http://` when no scheme
/// is given and drops trailing slashes.
pub fn normalize_address(address: &str) -> String {
    let trimmed = address.trim().trim_end_matches('/');
    if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

impl Client {
    pub fn new(address: &str) -> Self {
        Self { base: normalize_address(address), http: reqwest::Client::new() }
    }

    /// Lists the server's models and what each one is for.
    pub async fn list_models(&self) -> Result<Vec<ModelInfo>, String> {
        let names = self.model_names().await?;
        let kinds = futures::future::join_all(names.iter().map(|name| self.capabilities(name))).await;
        Ok(names
            .into_iter()
            .zip(kinds)
            .map(|(name, caps)| {
                let kind = ModelKind::detect(&name, caps.as_deref());
                ModelInfo { name, kind }
            })
            .collect())
    }

    async fn capabilities(&self, name: &str) -> Option<Vec<String>> {
        #[derive(Deserialize)]
        struct Show {
            #[serde(default)]
            capabilities: Vec<String>,
        }
        let response = self
            .http
            .post(format!("{}/api/show", self.base))
            .json(&serde_json::json!({ "model": name }))
            .send()
            .await
            .ok()?;
        response.json::<Show>().await.ok().map(|s| s.capabilities)
    }

    async fn model_names(&self) -> Result<Vec<String>, String> {
        let response = self
            .http
            .get(format!("{}/api/tags", self.base))
            .send()
            .await
            .map_err(|e| format!("Could not reach {}: {e}", self.base))?;
        if !response.status().is_success() {
            return Err(format!("Server returned {}", response.status()));
        }
        let tags: TagsResponse =
            response.json().await.map_err(|e| format!("Unexpected reply from server: {e}"))?;
        let mut names: Vec<String> = tags.models.into_iter().map(|m| m.name).collect();
        names.sort();
        Ok(names)
    }

    /// Streams a reply. The stream always ends with `Done` or `Error`.
    /// With `tools`, the system prompt and tool definitions are sent too.
    pub fn stream_reply(
        &self,
        model: String,
        mut messages: Vec<SessionMessage>,
        tools: Option<(String, serde_json::Value)>,
    ) -> impl Stream<Item = ReplyEvent> + Send + 'static {
        let mut wire_reminder = None;
        let tool_definitions = tools.map(|(system, definitions)| {
            messages.insert(0, SessionMessage::system(system));
            // After a long session, models (gemma4 especially) forget the tools
            // described at the top and say they have none. Repeat their
            // names at the end of the latest user message, on the wire only.
            let index = messages.iter().rposition(|m| m.role == Role::User);
            wire_reminder = index.map(|i| (i, tool_reminder(&definitions)));
            definitions
        });
        let mut wire: Vec<WireMessage<'_>> = messages.iter().map(SessionMessage::to_wire).collect();
        if let Some((index, reminder)) = wire_reminder {
            wire[index].content.push_str(&reminder);
        }
        let request = self
            .http
            .post(format!("{}/api/chat", self.base))
            .json(&ModelRequest {
                model: &model,
                messages: wire,
                stream: true,
                // Vendor sampling values and a larger context; with tools,
                // also stop Gemma where it starts writing made-up tool
                // results, so the real ones run.
                options: Some(crate::sampling::request_options(&model, tool_definitions.is_some())),
                tools: tool_definitions.as_ref(),
            });
        stream_events(request)
    }

    /// Gets a whole reply at once, without tools. Used to summarize a session
    /// when it is compacted. Pass the context window the model is loaded
    /// with as `num_ctx`: a request with another size makes the server
    /// reload the model.
    pub async fn complete(&self, model: &str, messages: &[SessionMessage], num_ctx: Option<u32>) -> Result<String, String> {
        #[derive(Deserialize)]
        struct Reply {
            #[serde(default)]
            message: Option<ChunkMessage>,
            #[serde(default)]
            error: Option<String>,
        }
        let response = self
            .http
            .post(format!("{}/api/chat", self.base))
            .json(&ModelRequest {
                model,
                messages: messages.iter().map(SessionMessage::to_wire).collect(),
                stream: false,
                tools: None,
                options: num_ctx.map(|n| serde_json::json!({ "num_ctx": n })),
            })
            .send()
            .await
            .map_err(|e| format!("Request failed: {e}"))?;
        let status = response.status();
        let body = response.text().await.map_err(|e| format!("Connection lost: {e}"))?;
        let reply: Reply = serde_json::from_str(&body).map_err(|_| format!("Server returned {status}: {body}"))?;
        if let Some(error) = reply.error {
            return Err(error);
        }
        if !status.is_success() {
            return Err(format!("Server returned {status}"));
        }
        Ok(reply.message.map(|m| m.content).unwrap_or_default())
    }

    /// The context window the server runs `model` with, in tokens: from
    /// `/api/ps` while the model is loaded, else the `num_ctx` parameter
    /// from `/api/show`. `None` when neither says: the model's own maximum
    /// in `/api/show` can be far larger than the window the server gives it
    /// (vkllm runs gemma4:26b, trained for 262144, at 32768).
    pub async fn context_length(&self, model: &str) -> Option<u32> {
        if let Some(length) = self.loaded_context_length(model).await {
            return Some(length);
        }
        let show: serde_json::Value = self
            .http
            .post(format!("{}/api/show", self.base))
            .json(&serde_json::json!({ "model": model }))
            .send()
            .await
            .ok()?
            .json()
            .await
            .ok()?;
        context_length_from_show(&show)
    }

    async fn loaded_context_length(&self, model: &str) -> Option<u32> {
        let ps: serde_json::Value =
            self.http.get(format!("{}/api/ps", self.base)).send().await.ok()?.json().await.ok()?;
        ps.get("models")?
            .as_array()?
            .iter()
            .find(|m| {
                ["name", "model"]
                    .iter()
                    .filter_map(|key| m.get(*key).and_then(serde_json::Value::as_str))
                    .any(|name| same_model(name, model))
            })?
            .get("context_length")?
            .as_u64()
            .filter(|&n| n > 0)
            .map(|n| n.min(u32::MAX as u64) as u32)
    }

    /// Generates an image with a model like flux2-klein or z-image-turbo,
    /// reporting progress per step and ending with `Image` then `Done`.
    pub fn generate_image(
        &self,
        model: String,
        prompt: String,
        options: ImageOptions,
    ) -> impl Stream<Item = ReplyEvent> + Send + 'static {
        let mut body = serde_json::json!({ "model": model, "prompt": prompt, "stream": true });
        for (key, value) in [("width", options.width), ("height", options.height), ("steps", options.steps)] {
            if let Some(value) = value {
                body[key] = value.into();
            }
        }
        stream_events(self.http.post(format!("{}/api/generate", self.base)).json(&body))
    }
}

/// Reads the `num_ctx` parameter from an `/api/show` reply.
fn context_length_from_show(show: &serde_json::Value) -> Option<u32> {
    show.get("parameters").and_then(serde_json::Value::as_str).and_then(|p| {
        p.lines().find_map(|line| {
            let mut words = line.split_whitespace();
            (words.next() == Some("num_ctx")).then(|| words.next()?.parse::<u32>().ok()).flatten()
        })
    })
    .filter(|&n| n > 0)
}

/// Whether two model names mean the same model: a name without a tag is
/// the `:latest` one, as `/api/ps` spells it.
fn same_model(a: &str, b: &str) -> bool {
    let tagged = |name: &str| if name.contains(':') { name.to_string() } else { format!("{name}:latest") };
    tagged(a) == tagged(b)
}

/// Sends a request and turns its NDJSON reply into events. The stream always
/// ends with `Done` or `Error`.
fn stream_events(request: reqwest::RequestBuilder) -> impl Stream<Item = ReplyEvent> + Send + 'static {
        enum State {
            Start(reqwest::RequestBuilder),
            Reading {
                body: futures::stream::BoxStream<'static, reqwest::Result<bytes::Bytes>>,
                buffer: Vec<u8>,
            },
            Finished,
        }

        futures::stream::unfold(State::Start(request), |state| async move {
            match state {
                State::Finished => None,
                State::Start(request) => match request.send().await {
                    Err(e) => Some((vec![ReplyEvent::Error(format!("Request failed: {e}"))], State::Finished)),
                    Ok(response) if !response.status().is_success() => {
                        let status = response.status();
                        let body = response.text().await.unwrap_or_default();
                        let detail = serde_json::from_str::<ReplyChunk>(&body)
                            .ok()
                            .and_then(|c| c.error)
                            .unwrap_or(body);
                        Some((vec![ReplyEvent::Error(format!("Server returned {status}: {detail}"))], State::Finished))
                    }
                    Ok(response) => Some((
                        Vec::new(),
                        State::Reading { body: response.bytes_stream().boxed(), buffer: Vec::new() },
                    )),
                },
                State::Reading { mut body, mut buffer } => match body.next().await {
                    Some(Ok(bytes)) => {
                        buffer.extend_from_slice(&bytes);
                        let mut events = Vec::new();
                        while let Some(pos) = buffer.iter().position(|&b| b == b'\n') {
                            let line: Vec<u8> = buffer.drain(..=pos).collect();
                            for event in parse_line(&line) {
                                let end = matches!(event, ReplyEvent::Done | ReplyEvent::Error(_));
                                events.push(event);
                                if end {
                                    return Some((events, State::Finished));
                                }
                            }
                        }
                        Some((events, State::Reading { body, buffer }))
                    }
                    Some(Err(e)) => Some((vec![ReplyEvent::Error(format!("Connection lost: {e}"))], State::Finished)),
                    None => {
                        // Body ended; handle a final line without a newline.
                        let mut events = parse_line(&buffer);
                        if !events.iter().any(|e| matches!(e, ReplyEvent::Done | ReplyEvent::Error(_))) {
                            events.push(ReplyEvent::Done);
                        }
                        Some((events, State::Finished))
                    }
                },
            }
        })
        .flat_map(futures::stream::iter)
}

fn parse_line(line: &[u8]) -> Vec<ReplyEvent> {
    let Some(text) = std::str::from_utf8(line).ok().map(str::trim) else {
        return vec![ReplyEvent::Error("Server sent invalid UTF-8".into())];
    };
    if text.is_empty() {
        return Vec::new();
    }
    match serde_json::from_str::<ReplyChunk>(text) {
        Err(e) => vec![ReplyEvent::Error(format!("Bad chunk from server: {e}"))],
        Ok(chunk) => {
            if let Some(error) = chunk.error {
                return vec![ReplyEvent::Error(error)];
            }
            let mut events = Vec::new();
            if let Some(message) = chunk.message {
                if !message.content.is_empty() {
                    events.push(ReplyEvent::Delta(message.content));
                }
                if !message.tool_calls.is_empty() {
                    events.push(ReplyEvent::ToolCalls(message.tool_calls));
                }
            }
            if let (Some(completed), Some(total)) = (chunk.completed, chunk.total) {
                events.push(ReplyEvent::ImageProgress { completed, total });
            }
            if let Some(image) = chunk.image.filter(|i| !i.is_empty()) {
                events.push(ReplyEvent::Image(image));
            }
            if chunk.done {
                if let Some(prompt) = chunk.prompt_eval_count {
                    events.push(ReplyEvent::Usage { prompt, reply: chunk.eval_count.unwrap_or(0) });
                }
                events.push(ReplyEvent::Done);
            }
            events
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn reminds_the_model_of_its_tools() {
        let all = crate::tools::Abilities { folders: false, web: true, search: true };
        let note = tool_reminder(&crate::tools::definitions(all));
        assert!(note.contains("web_search") && note.contains("read_search_result") && note.contains("fetch_url"), "{note}");
        assert_eq!(tool_reminder(&serde_json::json!([])), "");
    }

    use super::*;

    #[test]
    fn detects_model_kinds() {
        let caps = |c: &[&str]| c.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(ModelKind::detect("x/z-image-turbo", Some(&caps(&["image"]))), ModelKind::Image);
        assert_eq!(ModelKind::detect("gemma4", Some(&caps(&["completion"]))), ModelKind::Text);
        assert_eq!(ModelKind::detect("mxbai-embed-large", Some(&caps(&["embedding"]))), ModelKind::Embedding);
        assert_eq!(ModelKind::detect("x/flux2-klein:4b", None), ModelKind::Image);
        assert_eq!(ModelKind::detect("nomic-embed-text", None), ModelKind::Embedding);
        assert_eq!(ModelKind::detect("qwen3", None), ModelKind::Text);
    }

    #[test]
    fn reads_context_length() {
        let show = serde_json::json!({
            "parameters": "stop \"<end>\"\nnum_ctx 32768",
            "model_info": { "general.architecture": "gemma3", "gemma3.context_length": 131072 },
        });
        assert_eq!(context_length_from_show(&show), Some(32768));
        // The model's own maximum isn't the server's window.
        let show = serde_json::json!({ "model_info": { "qwen3.context_length": 40960 } });
        assert_eq!(context_length_from_show(&show), None);
        assert_eq!(context_length_from_show(&serde_json::json!({})), None);
    }

    #[test]
    fn matches_model_names_with_and_without_tags() {
        assert!(same_model("nemotron-3.5-lightning", "nemotron-3.5-lightning:latest"));
        assert!(same_model("gemma4:26b", "gemma4:26b"));
        assert!(!same_model("gemma4:26b", "gemma4:latest"));
    }

    #[test]
    fn reports_usage_before_done() {
        assert!(matches!(
            parse_line(br#"{"done":true,"prompt_eval_count":120,"eval_count":30}"#).as_slice(),
            [ReplyEvent::Usage { prompt: 120, reply: 30 }, ReplyEvent::Done]
        ));
    }

    #[test]
    fn normalizes_addresses() {
        assert_eq!(normalize_address("localhost:11434"), "http://localhost:11434");
        assert_eq!(normalize_address(" https://box:1/ "), "https://box:1");
    }

    #[test]
    fn attachments_go_on_the_wire() {
        let message = SessionMessage::user(
            "look",
            vec![
                Attachment::Image { name: "a.png".into(), data: "QUJD".into() },
                Attachment::File { name: "notes.txt".into(), text: "hello".into() },
            ],
        );
        let wire = serde_json::to_value(message.to_wire()).unwrap();
        assert_eq!(wire["images"][0], "QUJD");
        assert_eq!(wire["role"], "user");
        let content = wire["content"].as_str().unwrap();
        assert!(content.starts_with("look"));
        assert!(content.contains("<file name=\"notes.txt\">\nhello\n</file>"));
    }

    #[test]
    fn parses_chunks() {
        assert!(matches!(
            parse_line(br#"{"message":{"role":"assistant","content":"Hi"},"done":false}"#).as_slice(),
            [ReplyEvent::Delta(s)] if s == "Hi"
        ));
        assert!(matches!(parse_line(br#"{"done":true}"#).as_slice(), [ReplyEvent::Done]));
        assert!(matches!(
            parse_line(br#"{"message":{"content":"!"},"done":true}"#).as_slice(),
            [ReplyEvent::Delta(_), ReplyEvent::Done]
        ));
        assert!(matches!(parse_line(br#"{"error":"no model"}"#).as_slice(), [ReplyEvent::Error(_)]));
        assert!(matches!(
            parse_line(br#"{"completed":2,"total":4,"done":false}"#).as_slice(),
            [ReplyEvent::ImageProgress { completed: 2, total: 4 }]
        ));
        assert!(matches!(
            parse_line(br#"{"done":true,"image":"iVBOR","response":""}"#).as_slice(),
            [ReplyEvent::Image(i), ReplyEvent::Done] if i == "iVBOR"
        ));
        let calls = parse_line(
            br#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"run_command","arguments":{"program":"ls"}}}]},"done":false}"#,
        );
        assert!(matches!(calls.as_slice(), [ReplyEvent::ToolCalls(c)] if c[0].function.name == "run_command"));
        assert!(parse_line(b"  \n").is_empty());
    }
}
