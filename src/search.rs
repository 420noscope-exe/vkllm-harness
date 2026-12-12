// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Searching the user's local-search server (`lsearch`), for the model's
//! `web_search` and `read_search_result` tools.
//!
//! The server's address comes from the harness settings, never from the
//! model, so it may be on the local network. Only its public endpoints are
//! used: `GET /api/v1/search` and `GET /api/v1/page`.

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Where `lsearch serve --port 8080` listens on the same machine.
pub const DEFAULT_ADDRESS: &str = "http://127.0.0.1:8080";
const TIMEOUT: Duration = Duration::from_secs(15);
/// Results per search unless the model asks for another number.
pub const DEFAULT_LIMIT: u64 = 8;
const MAX_LIMIT: u64 = 20;

/// Where `read_search_result` gets a page's text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadMode {
    /// The text lsearch stored when it crawled the page. Nothing leaves
    /// the search server.
    #[default]
    Stored,
    /// The live page from the internet, as Markdown, falling back to the
    /// stored copy when the fetch fails.
    Live,
}

impl ReadMode {
    pub const ALL: [ReadMode; 2] = [ReadMode::Stored, ReadMode::Live];
}

impl std::fmt::Display for ReadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReadMode::Stored => "Stored copy in the index (offline)",
            ReadMode::Live => "Live page from the internet",
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Hit {
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub snippet: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Results {
    #[serde(default)]
    pub total: u64,
    #[serde(default)]
    pub results: Vec<Hit>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StoredPage {
    pub url: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub text: String,
}

#[derive(Deserialize)]
struct ErrorBody {
    error: String,
}

#[derive(Debug, Clone)]
pub struct Client {
    base: String,
    http: reqwest::Client,
    read_mode: ReadMode,
    local_domains: Vec<String>,
}

impl Client {
    pub fn new(address: &str) -> Self {
        let http = reqwest::Client::builder().timeout(TIMEOUT).build().unwrap_or_default();
        Self { base: crate::api::normalize_address(address), http, read_mode: ReadMode::Stored, local_domains: Vec::new() }
    }

    pub fn with_read_mode(mut self, read_mode: ReadMode) -> Self {
        self.read_mode = read_mode;
        self
    }

    /// Domains on the user's own network whose indexed pages may be read
    /// live (see [`crate::web::fetch_indexed`]).
    pub fn with_local_domains(mut self, local_domains: Vec<String>) -> Self {
        self.local_domains = local_domains;
        self
    }

    pub fn read_mode(&self) -> ReadMode {
        self.read_mode
    }

    /// A search result's text for the model, the way the settings say.
    /// Only URLs in the index are read, so the model can't use this to
    /// fetch arbitrary pages; in live mode the page itself is then fetched.
    pub async fn read(&self, url: &str, max_chars: usize) -> Result<String, String> {
        let stored = self.page(url).await.map_err(|e| {
            if e.contains("404") {
                format!("{url} isn't in the local index. Use a URL exactly as web_search returned it.")
            } else {
                e
            }
        })?;
        if self.read_mode == ReadMode::Live {
            match crate::web::fetch_indexed(&stored.url, &self.local_domains).await {
                Ok(page) => return Ok(page.for_model(max_chars)),
                Err(e) => {
                    return Ok(format!(
                        "(Couldn't fetch the live page: {e} Showing the copy stored in the index.)\n{}",
                        format_page(&stored, max_chars)
                    ));
                }
            }
        }
        Ok(format_page(&stored, max_chars))
    }

    pub fn address(&self) -> &str {
        &self.base
    }

    /// Checks the server answers `/health`; returns its version.
    pub async fn health(&self) -> Result<String, String> {
        #[derive(Deserialize)]
        struct Health {
            #[serde(default)]
            version: String,
        }
        let health: Health = self.get("/health", &[]).await?;
        Ok(health.version)
    }

    pub async fn search(&self, query: &str, limit: u64) -> Result<Results, String> {
        let limit = limit.clamp(1, MAX_LIMIT).to_string();
        self.get("/api/v1/search", &[("q", query), ("limit", &limit)]).await
    }

    /// Searches, and when nothing matches (lsearch ANDs every word), tries
    /// simpler versions of the query: without filler words and version
    /// numbers, then with fewer words. Returns the query that matched.
    pub async fn search_relaxed(&self, query: &str, limit: u64) -> Result<(String, Results), String> {
        let mut last = None;
        for candidate in relaxations(query) {
            let results = self.search(&candidate, limit).await?;
            if !results.results.is_empty() {
                return Ok((candidate, results));
            }
            last = Some((candidate, results));
        }
        Ok(last.unwrap_or_else(|| (query.to_string(), Results { total: 0, results: vec![] })))
    }

    /// The full stored text of an indexed page.
    pub async fn page(&self, url: &str) -> Result<StoredPage, String> {
        self.get("/api/v1/page", &[("url", url)]).await
    }

    async fn get<T: for<'de> Deserialize<'de>>(&self, path: &str, query: &[(&str, &str)]) -> Result<T, String> {
        let response = self
            .http
            .get(format!("{}{path}", self.base))
            .query(query)
            .send()
            .await
            .map_err(|e| {
                if e.is_timeout() {
                    format!("The search server at {} didn't answer in {} seconds.", self.base, TIMEOUT.as_secs())
                } else {
                    format!("Couldn't reach the search server at {}. Is lsearch running? ({e})", self.base)
                }
            })?;
        let status = response.status();
        let body = response.bytes().await.map_err(|e| format!("The search server stopped answering: {e}"))?;
        if !status.is_success() {
            let message = serde_json::from_slice::<ErrorBody>(&body).map(|b| b.error).unwrap_or_default();
            return Err(format!("The search server answered {status}{}", if message.is_empty() { String::new() } else { format!(": {message}") }));
        }
        serde_json::from_slice(&body).map_err(|e| format!("The search server sent something unexpected: {e}"))
    }
}

/// Words that make an ANDed search miss without narrowing it usefully.
const FILLER: &[&str] = &[
    "a", "an", "the", "to", "of", "in", "on", "for", "with", "and", "or", "how", "what", "is", "are", "do", "does",
    "use", "using", "example", "examples", "tutorial", "guide", "documentation", "docs", "doc", "crate", "library",
    "rust", "api", "reference", "latest", "version", "mode", "page",
];

/// The query, then simpler versions of it to try when it finds nothing.
pub fn relaxations(query: &str) -> Vec<String> {
    let mut out = vec![query.trim().to_string()];
    let mut push = |q: String| {
        if !q.is_empty() && !out.contains(&q) {
            out.push(q);
        }
    };
    // Plain words, with site: filters reduced to their domain (lsearch
    // matches site: against the domain only), quotes and punctuation removed.
    let mut sites = Vec::new();
    let mut words = Vec::new();
    for token in query.split_whitespace() {
        if let Some(site) = token.strip_prefix("site:") {
            let mut parts = site.trim_start_matches("https://").trim_start_matches("http://").split('/');
            if let Some(domain) = parts.next().filter(|d| !d.is_empty()) {
                sites.push(format!("site:{domain}"));
            }
            // docs.rs/iced -> also search for "iced".
            words.extend(parts.filter(|p| !p.is_empty() && *p != "latest").map(str::to_lowercase));
            continue;
        }
        if token.starts_with('-') || token.contains(':') {
            continue;
        }
        for word in token.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
            let lower = word.to_lowercase();
            let is_version = lower.chars().all(|c| c.is_ascii_digit() || c == '.');
            if !lower.is_empty() && !is_version && !FILLER.contains(&lower.as_str()) && !words.contains(&lower) {
                words.push(lower);
            }
        }
    }
    let join = |w: &[String], with_sites: bool| {
        let mut parts: Vec<String> = w.to_vec();
        if with_sites {
            parts.extend(sites.iter().cloned());
        }
        parts.join(" ")
    };
    push(join(&words, true));
    push(join(&words, false));
    // Then fewer words, keeping the first ones (usually the crate and item).
    for keep in (1..words.len()).rev() {
        if keep < 2 && words.len() > 2 {
            break;
        }
        push(join(&words[..keep], true));
        push(join(&words[..keep], false));
    }
    out
}

/// Search results as text for the model. `asked` is the model's query and
/// `matched` the one that found these results.
pub fn format_results_for(asked: &str, matched: &str, results: &Results) -> String {
    let text = format_results(matched, results);
    if asked.trim() == matched || results.results.is_empty() {
        text
    } else {
        format!("Nothing matched \"{asked}\" exactly (every word must appear), so these are for \"{matched}\".\n{text}")
    }
}

/// Search results as text for the model.
pub fn format_results(query: &str, results: &Results) -> String {
    if results.results.is_empty() {
        return format!(
            "No results for \"{query}\" in the local index. Try other words, fewer words, or site:docs.rs style filters."
        );
    }
    let mut out = format!("{} result(s) for \"{query}\" (showing {}):\n", results.total, results.results.len());
    for (i, hit) in results.results.iter().enumerate() {
        let title = if hit.title.is_empty() { &hit.url } else { &hit.title };
        out.push_str(&format!("\n{}. {title}\n   {}\n", i + 1, hit.url));
        let snippet = hit.snippet.split_whitespace().collect::<Vec<_>>().join(" ");
        if !snippet.is_empty() {
            out.push_str(&format!("   {snippet}\n"));
        }
    }
    out.push_str("\nUse read_search_result with a URL above to read the whole page.");
    out
}

/// A stored page as text for the model, cut to `max_chars`.
pub fn format_page(page: &StoredPage, max_chars: usize) -> String {
    let mut out = format!("Source: {}\n", page.url);
    if !page.title.is_empty() {
        out.push_str(&format!("Title: {}\n", page.title));
    }
    out.push('\n');
    out.push_str(&crate::web::truncate(page.text.trim(), max_chars));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_results_for_the_model() {
        let results: Results = serde_json::from_str(
            r#"{"query":"q","total":12,"offset":0,"took_ms":0.4,"results":[
                {"url":"https://docs.rs/iced/latest/iced/widget/fn.text_editor.html","title":"text_editor in iced::widget - Rust",
                 "snippet":"Creates a new  TextEditor\nwith the given content.","domain":"docs.rs","score":5.1,"crawled_at":1}]}"#,
        )
        .unwrap();
        let text = format_results("text_editor", &results);
        assert!(text.starts_with("12 result(s) for \"text_editor\" (showing 1)"), "{text}");
        assert!(text.contains("1. text_editor in iced::widget - Rust\n   https://docs.rs/iced/"), "{text}");
        assert!(text.contains("Creates a new TextEditor with the given content."), "{text}");
        assert!(format_results("x", &Results { total: 0, results: vec![] }).starts_with("No results"));
    }

    #[test]
    fn relaxes_queries_that_find_nothing() {
        let r = relaxations("iced 0.14 read-only text editor tutorial");
        assert_eq!(r[0], "iced 0.14 read-only text editor tutorial");
        assert_eq!(r[1], "iced read only text editor");
        assert!(r.contains(&"iced read only".to_string()), "{r:?}");
        assert!(r.contains(&"iced read".to_string()), "{r:?}");
        assert!(!r.contains(&"iced".to_string()), "{r:?}");

        let r = relaxations("site:docs.rs/iced text_editor read-only");
        assert_eq!(r[1], "iced text_editor read only site:docs.rs");
        assert_eq!(r[2], "iced text_editor read only");

        assert_eq!(relaxations("iced markdown"), ["iced markdown", "iced"]);
    }

    /// Serves `bodies` in order, one HTTP response per connection.
    fn serve(bodies: Vec<String>) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for body in bodies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let kind = if body.starts_with('{') { "application/json" } else { "text/html" };
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        address
    }

    #[tokio::test]
    async fn reads_stored_or_live_pages() {
        let site = serve(vec!["<html><head><title>Live</title></head><body><h1>Fresh</h1></body></html>".into()]);
        let stored = format!(r#"{{"url":"http://{site}/doc","title":"Stored","text":"old text","crawled_at":1}}"#);
        let index = serve(vec![stored.clone(), stored]);
        let text = Client::new(&index).read(&format!("http://{site}/doc"), 1000).await.unwrap();
        assert!(text.contains("Title: Stored") && text.contains("old text"), "{text}");
        let live = Client::new(&index).with_read_mode(ReadMode::Live);
        let text = live.read(&format!("http://{site}/doc"), 1000).await.unwrap();
        assert!(text.contains("Title: Live") && text.contains("# Fresh"), "{text}");
    }

    #[tokio::test]
    async fn reports_an_unreachable_server() {
        let error = Client::new("127.0.0.1:9").search("iced", 5).await.unwrap_err();
        assert!(error.contains("Is lsearch running?"), "{error}");
    }
}
