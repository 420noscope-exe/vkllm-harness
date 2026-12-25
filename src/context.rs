// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Keeping a session inside the model's context window.
//!
//! The context meter shows how much of the window a session uses: the server's
//! token count from the last reply, plus an estimate for messages added
//! since. When a session nears the end of the window, older messages are
//! compacted: the model writes a summary of them, and from then on the model
//! is sent the user's first message (the original task, kept word for
//! word), that summary, and the recent messages. The saved session keeps every
//! message; only what goes to the model changes.

use crate::api::{Attachment, SessionMessage, Role};
use serde::{Deserialize, Serialize};

/// Share of the context window at which a session is compacted before the next
/// request. The rest is room for the model's reply.
pub const COMPACT_AT: f32 = 0.8;
/// Share of the context window that recent messages may keep, word for word,
/// when a session is compacted.
pub const KEEP_RECENT: f32 = 0.25;
/// Rough cost of an attached image.
const IMAGE_TOKENS: u32 = 768;
/// Rough cost of a message's role and separators.
const MESSAGE_OVERHEAD: u32 = 4;
/// Longest a single message may be in the transcript the model summarizes.
const SUMMARY_MESSAGE_MAX_CHARS: usize = 6_000;

/// Older messages that the model now sees only as a summary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Compaction {
    /// The model's summary of every message before `upto`, apart from the
    /// original task.
    pub summary: String,
    /// Index of the first message still sent word for word.
    pub upto: usize,
}

/// The server's token count after a reply.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    /// Tokens of the request plus the reply, as the server counted them.
    pub tokens: u32,
    /// How many of the session's messages that count covers.
    pub messages: usize,
}

/// A rough token count for some text: about four characters per token.
pub fn estimate_text(text: &str) -> u32 {
    (text.chars().count() as u32).div_ceil(4)
}

/// A rough token count for one message as it goes to the model.
pub fn estimate_message(message: &SessionMessage) -> u32 {
    let mut tokens = MESSAGE_OVERHEAD + estimate_text(&message.content);
    for attachment in &message.attachments {
        tokens += match attachment {
            Attachment::Image { .. } if message.role == Role::User => IMAGE_TOKENS,
            Attachment::Image { .. } => 0,
            Attachment::File { name, text } => estimate_text(name) + estimate_text(text) + 8,
        };
    }
    for call in &message.tool_calls {
        tokens += estimate_text(&call.function.name) + estimate_text(&call.function.arguments.to_string()) + 8;
    }
    tokens
}

pub fn estimate_messages(messages: &[SessionMessage]) -> u32 {
    messages.iter().map(estimate_message).sum()
}

/// Where the original task is: the session's first user message.
fn task_index(messages: &[SessionMessage]) -> Option<usize> {
    messages.iter().position(|m| m.role == Role::User)
}

/// The messages to send the model: everything, or after compaction the
/// original task with the summary added, then the recent messages.
pub fn wire_history(messages: &[SessionMessage], compaction: Option<&Compaction>) -> Vec<SessionMessage> {
    let Some(compaction) = compaction else {
        return name_senders(messages.to_vec());
    };
    let Some(task) = task_index(messages).filter(|&t| t < compaction.upto) else {
        return name_senders(messages.to_vec());
    };
    let mut first = messages[task].clone();
    first.content.push_str(&summary_note(&compaction.summary));
    let mut history = vec![first];
    history.extend_from_slice(messages.get(compaction.upto..).unwrap_or_default());
    name_senders(history)
}

/// Says in the text who sent each message that came from another session of
/// the project, since to the model they all look like the user's. Several in
/// a row (reports that came in together) are joined into one message: some
/// prompt templates want user and assistant to take turns.
fn name_senders(messages: Vec<SessionMessage>) -> Vec<SessionMessage> {
    if messages.iter().all(|m| m.from.is_none()) {
        return messages;
    }
    let mut out: Vec<SessionMessage> = Vec::with_capacity(messages.len());
    let mut last_was_sent = false;
    for mut message in messages {
        let sent = message.from.take();
        let is_user = message.role == Role::User;
        if let Some(from) = &sent {
            message.content = format!("[Message from {from}, not from the user]\n{}", message.content);
        } else if last_was_sent && is_user {
            message.content = format!("[Message from the user]\n{}", message.content);
        }
        match out.last_mut() {
            Some(last) if is_user && last.role == Role::User && (sent.is_some() || last_was_sent) => {
                last.content.push_str("\n\n");
                last.content.push_str(&message.content);
                last.attachments.append(&mut message.attachments);
            }
            _ => out.push(message),
        }
        last_was_sent = is_user && (sent.is_some() || last_was_sent);
    }
    out
}

fn summary_note(summary: &str) -> String {
    format!(
        "\n\n(Note from the app: this session grew too long for your context, so earlier messages were \
         compacted. The message above is the user's original request, word for word. Summary of the \
         conversation since then:\n\n{}\n\nThe recent messages follow unchanged. Keep working toward the \
         user's request.)",
        summary.trim()
    )
}

/// Tokens the session uses: the server's count from the last reply plus an
/// estimate for anything added since, or the estimate for the whole session
/// when that is larger. Servers that reuse a cached prompt (vkllm does
/// while the model stays loaded) count only the tokens they read anew, so
/// their count can be far too low; the estimate keeps the meter, and the
/// point where the session is compacted, from trailing behind.
pub fn tokens_used(messages: &[SessionMessage], compaction: Option<&Compaction>, usage: Option<Usage>) -> u32 {
    let wire_start = compaction.map_or(0, |c| c.upto);
    let estimate = estimate_wire(messages, compaction);
    match usage {
        Some(usage) if usage.messages <= messages.len() => {
            let since = estimate_messages(&messages[usage.messages.max(wire_start).min(messages.len())..]);
            usage.tokens.saturating_add(since).max(estimate)
        }
        _ => estimate,
    }
}

fn estimate_wire(messages: &[SessionMessage], compaction: Option<&Compaction>) -> u32 {
    estimate_messages(&wire_history(messages, compaction))
}

/// Whether the next request should compact the session first.
pub fn should_compact(used: u32, context_length: u32) -> bool {
    context_length > 0 && used as f32 >= context_length as f32 * COMPACT_AT
}

/// Picks where the recent messages start after a new compaction, or `None`
/// when there is nothing older left to summarize. Recent messages start at
/// a user or assistant message, so a tool call is never split from its
/// results, and fit in `KEEP_RECENT` of the window when they can; the
/// latest such message is used when they can't.
pub fn plan(messages: &[SessionMessage], compaction: Option<&Compaction>, context_length: u32) -> Option<usize> {
    let task = task_index(messages)?;
    let start = compaction.map_or(task + 1, |c| c.upto.max(task + 1));
    let budget = (context_length as f32 * KEEP_RECENT) as u32;
    let mut tail = 0u32;
    let mut best = None;
    for i in (start + 1..messages.len()).rev() {
        tail += estimate_message(&messages[i]);
        if !matches!(messages[i].role, Role::User | Role::Assistant) {
            continue;
        }
        if tail <= budget || best.is_none() {
            best = Some(i);
        } else {
            break;
        }
    }
    best
}

/// The request that asks the model to summarize `messages[..upto]`: a
/// system prompt and one user message holding the transcript. The
/// transcript is cut from the front to fit in `max_chars`.
pub fn summary_request(
    messages: &[SessionMessage],
    compaction: Option<&Compaction>,
    upto: usize,
    max_chars: usize,
) -> Vec<SessionMessage> {
    let task = task_index(messages).unwrap_or(0);
    let from = compaction.map_or(task + 1, |c| c.upto.max(task + 1));
    let original = messages.get(task).map(|m| m.content.as_str()).unwrap_or_default();

    let mut parts: Vec<String> = messages
        .get(from..upto.min(messages.len()))
        .unwrap_or_default()
        .iter()
        .map(transcript_entry)
        .collect();
    let fixed = original.len() + compaction.map_or(0, |c| c.summary.len()) + 1_500;
    let mut total: usize = parts.iter().map(|p| p.len() + 2).sum::<usize>() + fixed;
    let mut cut = false;
    while total > max_chars && parts.len() > 1 {
        total -= parts.remove(0).len() + 2;
        cut = true;
    }

    let mut prompt = format!("<original_request>\n{}\n</original_request>\n\n", original.trim());
    if let Some(previous) = compaction {
        prompt.push_str(&format!("<earlier_summary>\n{}\n</earlier_summary>\n\n", previous.summary.trim()));
    }
    prompt.push_str("<conversation>\n");
    if cut {
        prompt.push_str("[The start of this part was left out to fit.]\n\n");
    }
    prompt.push_str(&parts.join("\n\n"));
    prompt.push_str("\n</conversation>\n\n");
    prompt.push_str(
        "Write the summary now. Use these headings: Goal, Done so far, Current state, Next steps, Key \
         details. Under Goal, say in a line or two what the user wants, including any later changes they \
         asked for. Under Key details, keep exact file paths, names, commands, versions, errors and \
         decisions that later work will need. Don't copy the original request; it is kept separately. \
         Reply with the summary only.",
    );

    vec![
        SessionMessage {
            role: Role::System,
            content: "You compact long sessions between a user and an AI assistant that uses tools. You are \
                      given the user's original request, maybe an earlier summary, and the conversation \
                      since. Write a summary the assistant can continue from without the conversation: \
                      what the user wants, what has been done and found, what is left, and every detail \
                      needed to carry on. Be complete but brief, at most about 600 words."
                .into(),
            attachments: Vec::new(),
            tool_calls: Vec::new(),
            tool_name: None,
            from: None,
        },
        SessionMessage::user(prompt, Vec::new()),
    ]
}

fn transcript_entry(message: &SessionMessage) -> String {
    let who = match message.role {
        Role::User => message.from.as_ref().map_or_else(|| "User".to_string(), |from| format!("Message from {from}")),
        Role::Assistant => "Assistant".to_string(),
        Role::Tool => format!("Tool result ({})", message.tool_name.as_deref().unwrap_or("tool")),
        Role::System => "System".to_string(),
    };
    let mut body = shorten(&message.content, SUMMARY_MESSAGE_MAX_CHARS);
    for attachment in &message.attachments {
        body.push_str(&format!("\n[Attached: {}]", attachment.name()));
    }
    for call in &message.tool_calls {
        let arguments = shorten(&call.function.arguments.to_string(), 1_000);
        body.push_str(&format!("\n[Called {} with {arguments}]", call.function.name));
    }
    format!("[{who}]\n{}", body.trim())
}

/// The end of a session as text, for the orchestrator to check on an agent:
/// as many of the latest messages as fit in `max_chars`.
pub fn recent_transcript(messages: &[SessionMessage], max_chars: usize) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut total = 0;
    for message in messages.iter().rev() {
        let entry = shorten(&transcript_entry(message), max_chars / 2);
        total += entry.chars().count() + 2;
        if total > max_chars && !parts.is_empty() {
            parts.push("[Earlier messages left out.]".into());
            break;
        }
        parts.push(entry);
    }
    parts.reverse();
    parts.join("\n\n")
}

/// Keeps the start and end of a long text.
pub fn shorten(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let half = max_chars / 2;
    let head: String = text.chars().take(half).collect();
    let tail: String = text.chars().skip(count - half).collect();
    format!("{head}\n[… {} characters left out …]\n{tail}", count - 2 * half)
}

/// Removes a reasoning block some models put before their answer.
pub fn clean_summary(reply: &str) -> String {
    let mut text = reply.trim();
    if let Some(end) = text.find("</think>") {
        text = &text[end + "</think>".len()..];
    }
    text.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{FunctionCall, ToolCall};

    fn user(text: &str) -> SessionMessage {
        SessionMessage::user(text, Vec::new())
    }

    fn calls(text: &str) -> SessionMessage {
        let mut m = SessionMessage::assistant(text);
        m.tool_calls.push(ToolCall {
            function: FunctionCall { name: "run_command".into(), arguments: serde_json::json!({ "program": "ls" }) },
        });
        m
    }

    /// A long agent run: one request, then many tool rounds.
    fn agent_run(rounds: usize) -> Vec<SessionMessage> {
        let mut messages = vec![user("Port the tutorial to Rust")];
        for i in 0..rounds {
            messages.push(calls(&format!("step {i}")));
            messages.push(SessionMessage::tool_result("run_command", "x".repeat(400)));
        }
        messages
    }

    #[test]
    fn plan_keeps_tool_calls_with_their_results() {
        let messages = agent_run(20);
        let upto = plan(&messages, None, 1_000).unwrap();
        assert_eq!(messages[upto].role, Role::Assistant);
        assert!(upto > 1);
        assert!(estimate_messages(&messages[upto..]) <= 250);
    }

    #[test]
    fn plan_keeps_the_latest_round_when_it_is_too_big() {
        let mut messages = agent_run(3);
        messages.push(calls("big"));
        messages.push(SessionMessage::tool_result("run_command", "y".repeat(10_000)));
        assert_eq!(plan(&messages, None, 1_000), Some(messages.len() - 2));
    }

    #[test]
    fn nothing_to_compact() {
        let messages = vec![user("hi")];
        assert_eq!(plan(&messages, None, 1_000), None);
        let messages = agent_run(1);
        assert_eq!(plan(&messages, None, 10), None);
        let c = Compaction { summary: "s".into(), upto: 1 };
        assert_eq!(plan(&messages, Some(&c), 10), None);
    }

    #[test]
    fn wire_history_keeps_the_original_task() {
        let messages = agent_run(10);
        let c = Compaction { summary: "Did steps 0 to 7.".into(), upto: 17 };
        let wire = wire_history(&messages, Some(&c));
        assert_eq!(wire.len(), 1 + messages.len() - 17);
        assert!(wire[0].content.starts_with("Port the tutorial to Rust"));
        assert!(wire[0].content.contains("Did steps 0 to 7."));
        assert_eq!(wire[1].content, messages[17].content);
        assert_eq!(wire_history(&messages, None).len(), messages.len());
    }

    #[test]
    fn usage_adds_an_estimate_for_new_messages() {
        let mut messages = agent_run(2);
        let usage = Usage { tokens: 500, messages: messages.len() };
        assert_eq!(tokens_used(&messages, None, Some(usage)), 500);
        messages.push(user("more"));
        assert_eq!(tokens_used(&messages, None, Some(usage)), 500 + MESSAGE_OVERHEAD + 1);
        // A count that left out cached tokens doesn't pull the meter below
        // the estimate.
        let cached = Usage { tokens: 1, messages: messages.len() };
        assert_eq!(tokens_used(&messages, None, Some(cached)), estimate_messages(&messages));
    }

    #[test]
    fn compacts_near_the_end_of_the_window() {
        assert!(!should_compact(700, 1_000));
        assert!(should_compact(800, 1_000));
        assert!(!should_compact(800, 0));
    }

    #[test]
    fn summary_request_fits_and_names_the_task() {
        let messages = agent_run(50);
        let request = summary_request(&messages, None, 90, 8_000);
        let prompt = &request[1].content;
        assert!(prompt.contains("<original_request>\nPort the tutorial to Rust"));
        assert!(prompt.contains("left out to fit"));
        assert!(prompt.len() < 8_000);
        assert!(prompt.contains("step 44"));
        assert!(!prompt.contains("step 45"));
    }

    #[test]
    fn names_who_sent_a_message() {
        let messages = vec![
            user("Build it"),
            SessionMessage::assistant("Started two agents."),
            SessionMessage::from_session("agent \"A\"", "done"),
            SessionMessage::from_session("agent \"B\"", "failed"),
            user("How is it going?"),
        ];
        let wire = wire_history(&messages, None);
        assert_eq!(wire.len(), 3);
        assert_eq!(wire[0].content, "Build it");
        assert_eq!(
            wire[2].content,
            "[Message from agent \"A\", not from the user]\ndone\n\n\
             [Message from agent \"B\", not from the user]\nfailed\n\n\
             [Message from the user]\nHow is it going?"
        );
        // Plain sessions go out as they are.
        let plain = vec![user("a"), user("b")];
        assert_eq!(wire_history(&plain, None).len(), 2);
    }

    #[test]
    fn recent_transcript_keeps_the_end() {
        let text = recent_transcript(&agent_run(50), 3_000);
        assert!(text.starts_with("[Earlier messages left out.]"));
        assert!(text.contains("step 49") && !text.contains("step 1\n"));
        assert!(text.chars().count() < 3_100);
    }

    #[test]
    fn cleans_reasoning() {
        assert_eq!(clean_summary("<think>hmm</think>\n\nGoal: x"), "Goal: x");
        assert_eq!(clean_summary(" Goal: x "), "Goal: x");
    }
}
