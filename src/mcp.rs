// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! MCP (Model Context Protocol) servers the user adds, whose tools the models
//! can use.
//!
//! A server is a program on this computer, which the harness starts and talks
//! to over its standard input and output, or an address that speaks
//! Streamable HTTP. This file holds what the user sets up; `client.rs` runs
//! the servers and calls their tools.
//!
//! What a server may do:
//!
//! - Only the user adds or changes servers. Every session starts with all of
//!   them off, and the user turns them on one by one.
//! - A program is started under the same guards as `run_command` (never
//!   elevated, stopped with everything it started), with only the environment
//!   variables listed in `client.rs` and those set for it.
//! - A call with a path outside the session's granted folders is refused when
//!   the server runs on this computer. The harness can't see what the program
//!   opens by itself: like any allowed command, it runs with the user's
//!   rights.
//! - Tokens in environment variables and headers are kept out of the settings
//!   file, the sessions, error messages and what models see.

pub mod client;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use uuid::Uuid;

/// In a server's arguments, stands for the session's granted folders: an
/// argument that holds it is repeated for each folder.
pub const FOLDERS: &str = "{folders}";
const NAME_MAX_CHARS: usize = 40;

/// A value that must not show up in logs or messages, like a token.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Secret(pub String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[hidden]")
    }
}

/// Names with their values: environment variables or HTTP headers.
pub type Secrets = BTreeMap<String, Secret>;

#[derive(Debug, Clone, PartialEq)]
pub struct Server {
    /// Sessions refer to a server by this, so that another server that takes
    /// over its name isn't turned on anywhere.
    pub id: Uuid,
    pub name: String,
    pub transport: Transport,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Transport {
    /// A program the harness starts on this computer.
    Local { program: String, args: Vec<String>, env: Secrets },
    /// A server at an http or https address.
    Remote { url: String, headers: Secrets },
}

impl Server {
    /// The server's part of its tools' names: letters, digits and single
    /// underscores.
    pub fn slug(&self) -> String {
        let mut slug = String::new();
        for c in self.name.chars() {
            if c.is_ascii_alphanumeric() || c == '-' {
                slug.push(c.to_ascii_lowercase());
            } else if !slug.ends_with('_') {
                slug.push('_');
            }
        }
        slug.trim_matches('_').to_string()
    }

    /// The command line or address, as the user typed it.
    pub fn target(&self) -> String {
        match &self.transport {
            Transport::Local { program, args, .. } => join_words(program, args),
            Transport::Remote { url, .. } => url.clone(),
        }
    }

    pub fn is_local(&self) -> bool {
        matches!(self.transport, Transport::Local { .. })
    }

    /// Whether the server runs on this computer, where paths in its tools'
    /// arguments mean this computer's files.
    pub fn on_this_computer(&self) -> bool {
        match &self.transport {
            Transport::Local { .. } => true,
            Transport::Remote { url, .. } => match reqwest::Url::parse(url).ok().and_then(|u| host(&u)) {
                Some(host) => host == "localhost" || host.ends_with(".localhost") || ip(&host).is_some_and(|ip| ip.is_loopback()),
                None => false,
            },
        }
    }

    pub fn secrets(&self) -> &Secrets {
        match &self.transport {
            Transport::Local { env, .. } => env,
            Transport::Remote { headers, .. } => headers,
        }
    }

    /// Checks what the user entered, before it is saved. `local_domains` are
    /// the user's own network's, from Settings.
    pub fn check(&self, local_domains: &[String]) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("Give the MCP server a name.".into());
        }
        if self.name.chars().count() > NAME_MAX_CHARS {
            return Err(format!("The MCP server's name can have at most {NAME_MAX_CHARS} characters."));
        }
        if self.slug().is_empty() {
            return Err("The MCP server's name needs a letter or digit from a to z or 0 to 9; models see it in its tools' names.".into());
        }
        match &self.transport {
            Transport::Local { program, args, env } => {
                if program.trim().is_empty() {
                    return Err(format!("Enter the command that starts the MCP server {}.", self.name));
                }
                let has_folder = program.contains('/') || (cfg!(windows) && program.contains('\\'));
                if has_folder && !program.starts_with("~/") && !std::path::Path::new(program).is_absolute() {
                    return Err(format!("Give the full path of {program}, or just its name if it is on your PATH."));
                }
                crate::tools::check_not_elevating(program, args)?;
                if let Some(name) = env.keys().find(|n| n.is_empty() || n.contains(['=', '\0', ' '])) {
                    return Err(format!("\"{name}\" can't be the name of an environment variable."));
                }
            }
            Transport::Remote { url, headers } => {
                let url = crate::web::parse_url(url)?;
                if !url.username().is_empty() || url.password().is_some() {
                    return Err("Put the MCP server's password or token in a header, not in its address.".into());
                }
                if let Some(name) = headers.keys().find(|n| reqwest::header::HeaderName::from_bytes(n.as_bytes()).is_err()) {
                    return Err(format!("\"{name}\" can't be the name of a header."));
                }
                if url.scheme() == "http" && !headers.is_empty() && !is_local_network(&url, local_domains) {
                    return Err("Use an https address: over http, others could read the headers and any token in them. If the server is on your own network, add its domain to \"Your network's domains\" above first, and save.".into());
                }
            }
        }
        Ok(())
    }
}

/// The host without the brackets of an IPv6 address.
fn host(url: &reqwest::Url) -> Option<String> {
    url.host_str().map(|h| h.trim_matches(['[', ']']).to_ascii_lowercase())
}

fn ip(host: &str) -> Option<std::net::IpAddr> {
    host.parse().ok()
}

/// Whether an address is on this computer or the user's own network.
fn is_local_network(url: &reqwest::Url, local_domains: &[String]) -> bool {
    let Some(host) = host(url) else {
        return false;
    };
    match ip(&host) {
        Some(ip) => !crate::web::is_public(ip),
        None => !host.contains('.') || local_domains.iter().any(|d| host == *d || host.ends_with(&format!(".{d}"))),
    }
}

/// Checks a whole list: each server, and that their tools' names can't clash.
pub fn check_all(servers: &[Server], local_domains: &[String]) -> Result<(), String> {
    for (i, server) in servers.iter().enumerate() {
        server.check(local_domains)?;
        if let Some(other) = servers[..i].iter().find(|s| s.slug() == server.slug()) {
            return Err(format!("There already is an MCP server called \"{}\". Pick another name.", other.name));
        }
    }
    Ok(())
}

/// Splits a typed command line into words. Quotes keep a word together; a
/// backslash is only special before a quote or backslash in double quotes, so
/// that Windows paths can be typed as they are.
pub fn split_words(line: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote = None;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match (quote, c) {
            (Some(q), _) if c == q => quote = None,
            (Some('"'), '\\') if matches!(chars.peek(), Some('"' | '\\')) => {
                word.get_or_insert_default().extend(chars.next());
            }
            (Some(_), _) => word.get_or_insert_default().push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            (None, _) if c.is_whitespace() => words.extend(word.take()),
            (None, _) => word.get_or_insert_default().push(c),
        }
    }
    if quote.is_some() {
        return Err("A quote in the command isn't closed.".into());
    }
    words.extend(word);
    Ok(words)
}

/// The command line that [`split_words`] splits into these words.
fn join_words(program: &str, args: &[String]) -> String {
    let quoted = |word: &str| {
        if !word.is_empty() && !word.contains(|c: char| c.is_whitespace() || c == '"' || c == '\'') {
            word.to_string()
        } else if !word.contains('\'') {
            format!("'{word}'")
        } else {
            format!("\"{}\"", word.replace('\\', "\\\\").replace('"', "\\\""))
        }
    };
    std::iter::once(program).chain(args.iter().map(String::as_str)).map(quoted).collect::<Vec<_>>().join(" ")
}

/// One server as MCP programs write it in their JSON configuration.
#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
struct Entry {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Uuid>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    command: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    args: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    env: Secrets,
    #[serde(skip_serializing_if = "Option::is_none")]
    url: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    headers: Secrets,
}

/// Reads servers from the JSON other MCP programs use,
/// `{"mcpServers": {"name": {"command": ...}}}`. The outer object may be
/// called `servers` or be left out. Errors never quote the text, which can
/// hold tokens.
pub fn from_json(text: &str) -> Result<Vec<Server>, String> {
    let bad = "That isn't an MCP configuration. It should look like {\"mcpServers\": {\"name\": {\"command\": \"...\"}}}.";
    let Ok(Value::Object(mut root)) = serde_json::from_str::<Value>(text) else {
        return Err(bad.into());
    };
    let servers = match root.remove("mcpServers").or_else(|| root.remove("servers")) {
        Some(Value::Object(servers)) => servers,
        Some(_) => return Err(bad.into()),
        None => root,
    };
    servers
        .into_iter()
        .map(|(name, value)| {
            let entry: Entry =
                serde_json::from_value(value).map_err(|_| format!("The entry \"{name}\" isn't an MCP server."))?;
            if entry.kind.as_deref() == Some("sse") {
                return Err(format!(
                    "\"{name}\" uses the old SSE transport, which isn't supported. Use the server's Streamable HTTP address, often ending in /mcp."
                ));
            }
            let transport = match (entry.command, entry.url) {
                (Some(program), None) => Transport::Local { program, args: entry.args, env: entry.env },
                (None, Some(url)) => Transport::Remote { url, headers: entry.headers },
                _ => return Err(format!("The MCP server \"{name}\" needs either a \"command\" or a \"url\".")),
            };
            Ok(Server { id: entry.id.unwrap_or_else(Uuid::new_v4), name, transport })
        })
        .collect()
}

/// The same JSON for the harness's own file, with each server's id.
pub fn to_json(servers: &[Server]) -> Value {
    let entries: Map<String, Value> = servers
        .iter()
        .map(|server| {
            let mut entry = Entry { id: Some(server.id), ..Entry::default() };
            match server.transport.clone() {
                Transport::Local { program, args, env } => {
                    entry.command = Some(program);
                    entry.args = args;
                    entry.env = env;
                }
                Transport::Remote { url, headers } => {
                    entry.url = Some(url);
                    entry.headers = headers;
                }
            }
            (server.name.clone(), serde_json::to_value(entry).unwrap_or_default())
        })
        .collect();
    serde_json::json!({ "mcpServers": entries })
}

/// A tool the user no longer wants to be asked about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllowedTool {
    pub server: Uuid,
    /// The tool's name on its server.
    pub tool: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local(name: &str, line: &str) -> Server {
        let mut words = split_words(line).unwrap().into_iter();
        let program = words.next().unwrap();
        Server { id: Uuid::new_v4(), name: name.into(), transport: Transport::Local { program, args: words.collect(), env: Secrets::new() } }
    }

    fn remote(url: &str, headers: &[(&str, &str)]) -> Server {
        let headers = headers.iter().map(|(k, v)| (k.to_string(), Secret(v.to_string()))).collect();
        Server { id: Uuid::new_v4(), name: "r".into(), transport: Transport::Remote { url: url.into(), headers } }
    }

    #[test]
    fn command_lines_survive_editing() {
        for words in [
            vec!["npx", "-y", "@scope/server", "{folders}"],
            vec!["C:\\Program Files\\x\\", "it's \"quoted\" \\ here", "", "a'b"],
        ] {
            let args: Vec<String> = words[1..].iter().map(|w| w.to_string()).collect();
            assert_eq!(split_words(&join_words(words[0], &args)).unwrap(), words);
        }
        assert_eq!(split_words(r"C:\bin\x.exe  --a='b c'").unwrap(), [r"C:\bin\x.exe", "--a=b c"]);
        assert!(split_words("npx 'oops").is_err());
    }

    #[test]
    fn reads_other_programs_configurations() {
        let text = r#"{"mcpServers": {
            "files": {"command": "npx", "args": ["-y", "server"], "env": {"TOKEN": "s3cret-value"}, "disabled": false},
            "docs": {"type": "http", "url": "https://example.com/mcp", "headers": {"Authorization": "Bearer s3cret-value"}}}}"#;
        let servers = from_json(text).unwrap();
        assert_eq!(servers.len(), 2);
        check_all(&servers, &[]).unwrap();
        assert!(!format!("{servers:?}").contains("s3cret"));
        // The harness's own file keeps the ids.
        assert_eq!(from_json(&to_json(&servers).to_string()).unwrap(), servers);

        assert_eq!(from_json(r#"{"a": {"command": "x"}}"#).unwrap()[0].name, "a");
        for bad in ["", "[]", r#"{"mcpServers": 1}"#, r#"{"a": {}}"#, r#"{"a": {"type": "sse", "url": "https://example.com"}}"#] {
            assert!(from_json(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn servers_are_checked_before_saving() {
        assert!(local("a", "npx -y server").check(&[]).is_ok());
        assert!(local("a", "sudo npx server").check(&[]).is_err());
        assert!(local("a", "sh -c 'sudo id'").check(&[]).is_err());
        assert!(local("a", "./server").check(&[]).is_err());
        assert!(local("  ", "npx").check(&[]).is_err());
        assert!(local("日本", "npx").check(&[]).is_err());

        let token = [("Authorization", "Bearer x")];
        assert!(remote("https://example.com/mcp", &token).check(&[]).is_ok());
        assert!(remote("http://example.com/mcp", &token).check(&[]).is_err());
        assert!(remote("http://example.com/mcp", &[]).check(&[]).is_ok());
        assert!(remote("http://127.0.0.1:8000/mcp", &token).check(&[]).is_ok());
        assert!(remote("http://box:8000/mcp", &token).check(&[]).is_ok());
        let own = remote("http://mcp.home.example/mcp", &token);
        assert!(own.check(&[]).is_err() && own.check(&["home.example".into()]).is_ok());
        assert!(remote("https://user:pw@example.com/mcp", &[]).check(&[]).is_err());
        assert!(remote("ftp://example.com", &[]).check(&[]).is_err());
    }

    #[test]
    fn names_cant_clash() {
        assert_eq!(local("My  Files (new)", "x").slug(), "my_files_new");
        assert!(check_all(&[local("My files", "x"), local("my_files", "y")], &[]).is_err());
    }

    #[test]
    fn knows_which_servers_run_here() {
        assert!(local("a", "x").on_this_computer());
        assert!(remote("http://localhost:1/mcp", &[]).on_this_computer());
        assert!(remote("http://[::1]:1/mcp", &[]).on_this_computer());
        assert!(!remote("https://example.com/mcp", &[]).on_this_computer());
    }
}
