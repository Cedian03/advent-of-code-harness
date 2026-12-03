use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use tracing::{debug, warn};

const BASE_URL: &str = "https://adventofcode.com";
const USER_AGENT: &str = "harness/0.1 (personal Advent of Code helper; one request per second)";
const REQUEST_DELAY: Duration = Duration::from_millis(1_100);

/// HTTP client for adventofcode.com.
///
/// It stores nothing: the archive keeps the parsed Day, and `init` only calls
/// this when it actually needs to fetch. Requests are throttled to one per
/// second, as AoC asks.
pub struct Fetcher {
    agent: ureq::Agent,
    cookie: Option<String>,
    last_request: Option<Instant>,
}

impl Fetcher {
    pub fn new(cookie: Option<String>) -> Self {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(30)))
            .build()
            .into();

        Self {
            agent,
            cookie: normalize_cookie(cookie),
            last_request: None,
        }
    }

    pub fn day(&mut self, year: u32, day: u32) -> Result<String> {
        self.get(&format!("{BASE_URL}/{year}/day/{day}"))
    }

    /// Puzzle inputs are personal, so this only works with a session cookie.
    pub fn input(&mut self, year: u32, day: u32) -> Result<Option<String>> {
        if self.cookie.is_none() {
            return Ok(None);
        }
        self.get(&format!("{BASE_URL}/{year}/day/{day}/input"))
            .map(Some)
    }

    /// Submit an answer for a Part. Only works with a session cookie.
    pub fn submit_answer(
        &mut self,
        year: u32,
        day: u32,
        level: u8,
        answer: &str,
    ) -> Result<String> {
        let cookie = self
            .cookie
            .clone()
            .context("submitting answers requires AOC_SESSION")?;
        let url = format!("{BASE_URL}/{year}/day/{day}/answer");
        let body = format!("level={level}&answer={}", form_encode(answer));

        self.throttle();
        debug!(%url, level, "submitting answer");

        let mut response = self
            .agent
            .post(&url)
            .header("User-Agent", USER_AGENT)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "text/html")
            .header("Cookie", cookie)
            .send(body)
            .with_context(|| format!("posting answer to {url}"))?;

        let status = response.status().as_u16();
        let text = response
            .body_mut()
            .read_to_string()
            .with_context(|| format!("reading submission response from {url}"))?;

        if status != 200 {
            bail!("submission to {url} returned HTTP {status}");
        }
        debug!(%url, status, bytes = text.len(), "submission response");
        Ok(text)
    }

    fn get(&mut self, url: &str) -> Result<String> {
        let mut last_error = None;

        for attempt in 1..=4u32 {
            self.throttle();
            let mut request = self
                .agent
                .get(url)
                .header("User-Agent", USER_AGENT)
                .header("Accept", "text/html,text/plain");

            if let Some(cookie) = &self.cookie {
                request = request.header("Cookie", cookie);
            }

            match request.call() {
                Ok(mut response) => {
                    let status = response.status().as_u16();
                    let body = response
                        .body_mut()
                        .read_to_string()
                        .with_context(|| format!("reading body of {url}"))?;
                    if status == 200 {
                        if body.trim().is_empty() {
                            bail!("empty response from {url}");
                        }
                        debug!(%url, status, bytes = body.len(), "fetched");
                        return Ok(body);
                    }
                    last_error = Some(anyhow::anyhow!("{url} returned HTTP {status}"));
                    if !is_retryable(status) {
                        break;
                    }
                }
                Err(ureq::Error::StatusCode(status)) => {
                    last_error = Some(anyhow::anyhow!("{url} returned HTTP {status}"));
                    if !is_retryable(status) {
                        break;
                    }
                }
                Err(err) => {
                    last_error = Some(anyhow::anyhow!("{url}: {err}"));
                }
            }

            if attempt < 4 {
                let backoff = Duration::from_secs(5 * u64::from(attempt));
                warn!(
                    %url,
                    attempt,
                    error = %last_error.as_ref().unwrap(),
                    "retrying request"
                );
                thread::sleep(backoff);
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("{url}: request failed")))
    }

    fn throttle(&mut self) {
        if let Some(last) = self.last_request {
            let elapsed = last.elapsed();
            if elapsed < REQUEST_DELAY {
                thread::sleep(REQUEST_DELAY - elapsed);
            }
        }
        self.last_request = Some(Instant::now());
    }
}

fn form_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

fn is_retryable(status: u16) -> bool {
    status == 429 || (500..=599).contains(&status)
}

fn normalize_cookie(value: Option<String>) -> Option<String> {
    let value = value?.trim().to_string();
    if value.is_empty() {
        return None;
    }
    if value.contains('=') {
        Some(value)
    } else {
        Some(format!("session={value}"))
    }
}
