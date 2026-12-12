// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Pasquale Nicola Popolizio
//! Fetching web pages as readable Markdown, for pages the user adds to a
//! message and for the model's `fetch_url` tool.
//!
//! Pages the user adds may come from any address. Pages the model asks for
//! may only come from public internet addresses, so a model can't use the
//! harness to reach the user's router, the vkllm server or other machines on
//! their network. Every redirect is checked again, and the connection goes to
//! the exact address that was checked.
//!
//! A `web_search` tool can sit next to `fetch_url` later, backed by a search
//! server; `tools::definitions` is where it would be offered.

use reqwest::Url;
use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

/// Largest response body we'll read.
const MAX_BODY_BYTES: usize = 5 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const TIMEOUT: Duration = Duration::from_secs(20);
const USER_AGENT: &str = concat!("vkllm-harness/", env!("CARGO_PKG_VERSION"));

/// Who asked for the page, which decides the addresses it may come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Requester {
    /// The user added it: any http or https address is fine.
    User,
    /// The model asked for it: public addresses only.
    Model,
    /// The model asked for a page the user indexed (see [`fetch_indexed`]).
    Indexed,
}

/// A fetched page as Markdown (or plain text for non-HTML pages).
#[derive(Debug, Clone)]
pub struct Page {
    /// The address after redirects.
    pub url: String,
    pub title: Option<String>,
    pub text: String,
}

impl Page {
    /// The page as text for a model, cut to `max_chars` characters.
    pub fn for_model(&self, max_chars: usize) -> String {
        let mut out = format!("Source: {}\n", self.url);
        if let Some(title) = &self.title {
            out.push_str(&format!("Title: {title}\n"));
        }
        out.push('\n');
        out.push_str(&truncate(&self.text, max_chars));
        out
    }

    /// A short name for the attachment chip.
    pub fn name(&self) -> String {
        self.title.clone().filter(|t| !t.is_empty()).unwrap_or_else(|| self.url.clone())
    }
}

/// Adds `https://` when the user leaves the scheme out and checks the result
/// is an http or https address.
pub fn parse_url(input: &str) -> Result<Url, String> {
    let input = input.trim();
    if input.is_empty() {
        return Err("Enter a web address.".into());
    }
    let with_scheme = if input.contains("://") {
        input.to_string()
    } else if is_local_host(input) {
        // Servers on the user's own network rarely have certificates.
        format!("http://{input}")
    } else {
        format!("https://{input}")
    };
    let url = Url::parse(&with_scheme).map_err(|e| format!("\"{input}\" isn't a web address ({e})."))?;
    match url.scheme() {
        "http" | "https" => {}
        other => return Err(format!("Only http and https addresses can be fetched, not {other}.")),
    }
    if url.host_str().is_none_or(str::is_empty) {
        return Err(format!("\"{input}\" has no host name."));
    }
    Ok(url)
}

/// Whether an address typed without a scheme names this machine or the
/// local network: an IP address, `localhost`, or a `.local`/`.lan` name.
fn is_local_host(input: &str) -> bool {
    let host_port = input.split(['/', '?', '#']).next().unwrap_or("");
    let host = if host_port.starts_with('[') {
        host_port.split(']').next().unwrap_or("").trim_start_matches('[')
    } else {
        host_port.rsplit_once(':').map_or(host_port, |(h, port)| if port.chars().all(|c| c.is_ascii_digit()) { h } else { host_port })
    };
    let host = host.to_ascii_lowercase();
    host.parse::<IpAddr>().is_ok() || host == "localhost" || host.ends_with(".local") || host.ends_with(".lan")
}

/// The local domains new settings start with.
pub const DEFAULT_LOCAL_DOMAINS: [&str; 3] = ["localhost", "local", "lan"];

/// Splits a typed list of domains ("example.org, lan") into clean entries.
pub fn parse_domains(input: &str) -> Vec<String> {
    let mut domains: Vec<String> = input
        .split([',', ' ', '\n', '\t', ';'])
        .map(|d| d.trim().trim_matches('.').to_ascii_lowercase())
        .filter(|d| !d.is_empty())
        .collect();
    domains.dedup();
    domains
}

/// Fetches a page and converts it to Markdown.
pub async fn fetch(input: &str, requester: Requester) -> Result<Page, String> {
    fetch_with(input, requester, &[]).await
}

/// Fetches a page the user indexed, for the model. Public addresses only,
/// except the indexed page's own host and port when that host is a private
/// IP or is in `local_domains` (the domain or any name under it). Redirects
/// may stay on that host or go to public addresses, never to other local
/// ones.
pub async fn fetch_indexed(input: &str, local_domains: &[String]) -> Result<Page, String> {
    fetch_with(input, Requester::Indexed, local_domains).await
}

async fn fetch_with(input: &str, requester: Requester, local_domains: &[String]) -> Result<Page, String> {
    let mut url = parse_url(input)?;
    let first = url.clone();
    for _ in 0..=MAX_REDIRECTS {
        let rules = match requester {
            Requester::Indexed if same_local_host(&url, &first, local_domains) => Requester::User,
            Requester::Indexed => Requester::Model,
            other => other,
        };
        let address = resolve(&url, rules).await?;
        let host = url.host_str().unwrap_or_default().to_string();
        let client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            // Connect to the address we checked, not a fresh lookup.
            .resolve(&host, address)
            .build()
            .map_err(|e| format!("Couldn't start the request: {e}"))?;
        let response = client
            .get(url.clone())
            .header(reqwest::header::ACCEPT, "text/html, text/plain, text/markdown, application/json;q=0.9, */*;q=0.5")
            .send()
            .await
            .map_err(|e| format!("Couldn't fetch {url}: {}", describe(&e)))?;
        let status = response.status();
        if status.is_redirection() {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| format!("{url} redirected without saying where to."))?;
            url = url.join(location).map_err(|e| format!("Bad redirect from {url}: {e}"))?;
            if !matches!(url.scheme(), "http" | "https") {
                return Err(format!("{url} isn't an http or https address."));
            }
            continue;
        }
        if !status.is_success() {
            return Err(format!("{url} answered {status}."));
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let body = read_body(response).await?;
        return to_page(url.to_string(), &content_type, &body);
    }
    Err(format!("Stopped after {MAX_REDIRECTS} redirects."))
}

/// Whether `url` is on the same host and port as `first` and that host is
/// a private IP or in `local_domains`. Other names that merely resolve to a
/// local address don't count, so public DNS can't point an indexed page at
/// this network.
fn same_local_host(url: &Url, first: &Url, local_domains: &[String]) -> bool {
    let host = first.host_str().unwrap_or_default().to_ascii_lowercase();
    let local = match host.trim_start_matches('[').trim_end_matches(']').parse::<IpAddr>() {
        Ok(ip) => !is_public(ip),
        Err(_) => local_domains.iter().any(|d| host == *d || host.ends_with(&format!(".{d}"))),
    };
    local
        && url.host_str().map(str::to_ascii_lowercase).as_deref() == Some(host.as_str()) && url.port_or_known_default() == first.port_or_known_default()
}

/// Looks up the host and returns an address the requester may connect to.
async fn resolve(url: &Url, requester: Requester) -> Result<SocketAddr, String> {
    let host = url.host_str().unwrap_or_default();
    let port = url.port_or_known_default().unwrap_or(80);
    // IPv6 literals come bracketed from `host_str`.
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let addresses: Vec<SocketAddr> = match bare.parse::<IpAddr>() {
        Ok(ip) => vec![SocketAddr::new(ip, port)],
        Err(_) => tokio::net::lookup_host((bare, port))
            .await
            .map_err(|e| format!("Couldn't find {host}: {e}"))?
            .collect(),
    };
    match requester {
        Requester::User => addresses.into_iter().next(),
        Requester::Model | Requester::Indexed => addresses.into_iter().find(|a| is_public(a.ip())),
    }
    .ok_or_else(|| match requester {
        Requester::User => format!("Couldn't find {host}."),
        Requester::Model | Requester::Indexed => format!(
            "Refused: {host} is a local or private network address. The model may only fetch public web pages; \
             you can add this page yourself with + > Add web page."
        ),
    })
}

/// Whether an address is on the public internet (not loopback, private,
/// link-local, shared, multicast or reserved).
pub fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let [a, b, ..] = v4.octets();
            !(v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_multicast()
                || v4.is_documentation()
                || a == 0
                || (a == 100 && (64..128).contains(&b)) // shared address space (CGNAT)
                || (a == 192 && b == 0 && v4.octets()[2] == 0)
                || (a == 198 && (b == 18 || b == 19)) // benchmarking
                || a >= 240)
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_public(IpAddr::V4(v4));
            }
            let first = v6.segments()[0];
            !(v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || (first & 0xfe00) == 0xfc00 // unique local
                || (first & 0xffc0) == 0xfe80 // link local
                || first == 0x2001 && v6.segments()[1] == 0x0db8) // documentation
        }
    }
}

async fn read_body(mut response: reqwest::Response) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| format!("The download stopped: {}", describe(&e)))? {
        if body.len() + chunk.len() > MAX_BODY_BYTES {
            return Err(format!("The page is larger than {} MB.", MAX_BODY_BYTES / (1024 * 1024)));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

fn to_page(url: String, content_type: &str, body: &[u8]) -> Result<Page, String> {
    let is_html = content_type.contains("html") || (content_type.is_empty() && looks_like_html(body));
    let is_text = content_type.starts_with("text/")
        || content_type.contains("json")
        || content_type.contains("xml")
        || content_type.contains("javascript")
        || content_type.is_empty();
    if !is_html && !is_text {
        return Err(format!(
            "{url} is {}, not a web page or text.",
            content_type.split(';').next().unwrap_or("a binary file")
        ));
    }
    let raw = String::from_utf8_lossy(body);
    if is_html {
        let (title, text) = html_to_markdown(&raw)?;
        Ok(Page { url, title, text })
    } else {
        Ok(Page { url, title: None, text: raw.trim().to_string() })
    }
}

fn looks_like_html(body: &[u8]) -> bool {
    let start = String::from_utf8_lossy(&body[..body.len().min(512)]).to_ascii_lowercase();
    start.contains("<!doctype html") || start.contains("<html")
}

/// Converts HTML to Markdown, leaving out scripts, styles, navigation and
/// other page furniture. Returns the page title too.
pub fn html_to_markdown(html: &str) -> Result<(Option<String>, String), String> {
    let title = extract_title(html);
    let converter = htmd::HtmlToMarkdown::builder()
        .skip_tags(vec![
            "head", "script", "style", "noscript", "template", "svg", "canvas", "iframe", "nav", "footer", "form",
            "button", "select", "input", "textarea", "dialog",
        ])
        .build();
    let markdown = converter.convert(html).map_err(|e| format!("Couldn't read the page: {e}"))?;
    Ok((title, tidy(&markdown)))
}

fn extract_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let open_end = start + lower[start..].find('>')? + 1;
    let close = open_end + lower[open_end..].find("</title>")?;
    let title = decode_entities(html[open_end..close].trim());
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}

fn decode_entities(text: &str) -> String {
    text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
}

/// Collapses runs of blank lines and trailing spaces left by the conversion.
fn tidy(markdown: &str) -> String {
    let mut out = String::with_capacity(markdown.len());
    let mut blank = 0;
    for line in markdown.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push_str(line);
        out.push('\n');
    }
    out.trim().to_string()
}

/// Cuts text to at most `max_chars` characters, saying so when it does.
pub fn truncate(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((cut, _)) => format!(
            "{}\n\n[Cut here: the page has {} more characters.]",
            &text[..cut],
            text[cut..].chars().count()
        ),
        None => text.to_string(),
    }
}

fn describe(error: &reqwest::Error) -> String {
    if error.is_timeout() {
        format!("it took longer than {} seconds", TIMEOUT.as_secs())
    } else if error.is_connect() {
        "couldn't connect".to_string()
    } else {
        error.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_addresses() {
        assert_eq!(parse_url("example.com/a").unwrap().as_str(), "https://example.com/a");
        assert_eq!(parse_url("192.168.0.10:8080/x").unwrap().as_str(), "http://192.168.0.10:8080/x");
        assert_eq!(parse_url("localhost:3000").unwrap().as_str(), "http://localhost:3000/");
        assert_eq!(parse_url("[::1]:8000").unwrap().as_str(), "http://[::1]:8000/");
        assert_eq!(parse_url("docs.rs:443").unwrap().as_str(), "https://docs.rs/");
        assert_eq!(parse_url(" http://example.com ").unwrap().as_str(), "http://example.com/");
        assert!(parse_url("file:///etc/passwd").is_err());
        assert!(parse_url("ftp://example.com").is_err());
        assert!(parse_url("").is_err());
    }

    #[test]
    fn only_public_addresses_count_as_public() {
        for private in ["127.0.0.1", "10.1.2.3", "192.168.0.10", "172.16.0.1", "169.254.1.1", "100.64.0.1", "0.0.0.0", "::1", "fd00::1", "fe80::1", "::ffff:192.168.0.10"] {
            assert!(!is_public(private.parse().unwrap()), "{private}");
        }
        for public in ["1.1.1.1", "93.184.215.14", "2606:4700:4700::1111"] {
            assert!(is_public(public.parse().unwrap()), "{public}");
        }
    }

    #[test]
    fn converts_html_to_markdown() {
        let html = "<html><head><title>Rust &amp; Iced</title><style>p{}</style></head><body>\
                    <nav><a href='/'>Home</a></nav><h1>Hello</h1><p>Some <b>bold</b> text.</p>\
                    <script>alert(1)</script><ul><li>one</li><li>two</li></ul></body></html>";
        let (title, md) = html_to_markdown(html).unwrap();
        assert_eq!(title.as_deref(), Some("Rust & Iced"));
        assert!(md.contains("# Hello"), "{md}");
        assert!(md.contains("**bold**"), "{md}");
        assert!(md.contains("one") && md.contains("two"), "{md}");
        assert!(!md.contains("alert") && !md.contains("Home") && !md.contains("p{}"), "{md}");
    }

    #[test]
    fn truncates_long_pages() {
        assert_eq!(truncate("short", 10), "short");
        assert!(truncate("abcdefghij", 4).starts_with("abcd\n\n[Cut here: the page has 6 more"));
    }

    #[tokio::test]
    async fn model_cannot_fetch_local_addresses() {
        let error = fetch("http://127.0.0.1:9/", Requester::Model).await.unwrap_err();
        assert!(error.starts_with("Refused"), "{error}");
        let error = fetch("http://192.168.0.10:11434/api/tags", Requester::Model).await.unwrap_err();
        assert!(error.starts_with("Refused"), "{error}");
    }

    #[test]
    fn indexed_pages_keep_only_their_own_local_host() {
        let u = |s: &str| Url::parse(s).unwrap();
        let domains = parse_domains(" .Example.org, lan ");
        assert_eq!(domains, ["example.org", "lan"]);
        let same = |a: &str, b: &str| same_local_host(&u(a), &u(b), &domains);
        assert!(same("http://192.168.0.20:8000/docs/index.html", "http://192.168.0.20:8000/docs/"));
        assert!(!same("http://192.168.0.20:9000/", "http://192.168.0.20:8000/docs/"));
        assert!(!same("http://127.0.0.1:8000/", "http://192.168.0.20:8000/docs/"));
        assert!(same("http://nas.lan/a", "http://NAS.lan/"));
        assert!(same("https://wiki.example.org/a", "https://wiki.example.org/"));
        assert!(same("https://example.org/a", "https://example.org/"));
        assert!(!same("https://notexample.org/a", "https://notexample.org/"));
        assert!(!same("http://box.local/", "http://box.local/"));
        // A public name stays under public-only rules, whatever it resolves to.
        assert!(!same("https://docs.rs/x", "https://docs.rs/"));
    }

    #[tokio::test]
    async fn indexed_pages_cannot_redirect_to_other_local_addresses() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf);
            let _ = write!(stream, "HTTP/1.1 302 Found\r\nLocation: http://192.168.0.10:11434/api/tags\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        });
        let error = fetch_indexed(&format!("http://{address}/doc"), &[]).await.unwrap_err();
        assert!(error.starts_with("Refused"), "{error}");
    }
}
