use ego_tree::NodeRef;
use scraper::{ElementRef, Html, Node, Selector};

use crate::aoc::now_unix;
use crate::model::{Part, Puzzle};

const BASE_URL: &str = "https://adventofcode.com";

/// Parse a day page into a Puzzle. Part Two is present only when AoC rendered
/// it (that is, when the request carried a session that has solved Part One).
pub fn parse_day(year: u32, day: u32, html: &str) -> Puzzle {
    let doc = Html::parse_document(html);
    let article_selector = Selector::parse("article.day-desc").expect("valid selector");

    let articles: Vec<ElementRef<'_>> = doc.select(&article_selector).collect();
    let first_heading = articles
        .first()
        .map(|a| heading_text(*a))
        .unwrap_or_default();
    let title = extract_title(&first_heading).unwrap_or_else(|| format!("Day {day}"));
    let puzzle_url = format!("{BASE_URL}/{year}/day/{day}");

    let parts: Vec<Part> = articles
        .iter()
        .enumerate()
        .map(|(index, article)| Part {
            number: (index + 1) as u8,
            heading: heading_text(*article),
            markdown: render_markdown(*article, &puzzle_url),
        })
        .collect();

    Puzzle {
        year,
        day,
        title,
        url: puzzle_url,
        fetched_at: now_unix(),
        parts,
    }
}

/// Render a Puzzle article (or any subtree) as Markdown.
pub fn render_markdown(el: ElementRef<'_>, base_url: &str) -> String {
    let mut out = String::new();
    render_children(el, &mut out, base_url);
    collapse_excess_blank_lines(&out).trim().to_string()
}

fn render_children(parent: ElementRef<'_>, out: &mut String, base_url: &str) {
    for child in parent.children() {
        render_node(child, out, base_url);
    }
}

fn render_node(node: NodeRef<'_, Node>, out: &mut String, base_url: &str) {
    match node.value() {
        Node::Text(text) => out.push_str(&text.text),
        Node::Element(element) => {
            let Some(el) = ElementRef::wrap(node) else {
                return;
            };
            match element.name() {
                "p" => {
                    block_break(out);
                    render_children(el, out, base_url);
                    out.push_str("\n\n");
                }
                "h1" | "h2" | "h3" | "h4" => {
                    block_break(out);
                    let level = element.name().trim_start_matches('h');
                    out.push_str(&"#".repeat(level.parse().unwrap_or(2)));
                    out.push(' ');
                    out.push_str(&clean_heading(&el.text().collect::<String>()));
                    out.push_str("\n\n");
                }
                "pre" => {
                    block_break(out);
                    let code = el.text().collect::<String>();
                    let code = code.trim_end_matches('\n');
                    out.push_str("```\n");
                    out.push_str(code);
                    out.push_str("\n```\n\n");
                }
                "code" => {
                    let code = el.text().collect::<String>();
                    inline_code(out, &code);
                }
                "em" | "i" => {
                    out.push('*');
                    render_children(el, out, base_url);
                    out.push('*');
                }
                "strong" | "b" => {
                    out.push_str("**");
                    render_children(el, out, base_url);
                    out.push_str("**");
                }
                "ul" => render_list(el, false, out, base_url),
                "ol" => render_list(el, true, out, base_url),
                "li" => {
                    // Only reached for stray list items; the normal path is render_list.
                    render_children(el, out, base_url);
                }
                "br" => out.push('\n'),
                "a" => {
                    let text = el.text().collect::<String>();
                    match el.value().attr("href") {
                        Some(href) => {
                            out.push('[');
                            out.push_str(text.trim());
                            out.push_str("](");
                            out.push_str(&resolve_url(href, base_url));
                            out.push(')');
                        }
                        None => out.push_str(&text),
                    }
                }
                // span, sup, sub, table scaffolding: keep the text, drop styling.
                _ => render_children(el, out, base_url),
            }
        }
        _ => {}
    }
}

fn render_list(el: ElementRef<'_>, ordered: bool, out: &mut String, base_url: &str) {
    block_break(out);
    let mut number = 0;
    for child in el.children() {
        let Some(li) = ElementRef::wrap(child) else {
            continue;
        };
        if li.value().name() != "li" {
            continue;
        }
        number += 1;
        if ordered {
            out.push_str(&format!("{number}. "));
        } else {
            out.push_str("- ");
        }
        let mut item = String::new();
        render_children(li, &mut item, base_url);
        out.push_str(item.trim());
        if !out.ends_with('\n') {
            out.push('\n');
        }
    }
    out.push('\n');
}

fn resolve_url(href: &str, base_url: &str) -> String {
    if href.starts_with("http://") || href.starts_with("https://") || href.starts_with("//") {
        return href.to_string();
    }
    if href.starts_with('#') {
        return format!("{base_url}{href}");
    }
    if let Some(path) = href.strip_prefix('/') {
        return format!("{BASE_URL}/{path}");
    }
    // Relative links on AoC resolve against the current day page, e.g.
    // <a href="1"> on /2015/day/25 points at /2015/day/1.
    let base = base_url.trim_end_matches('/');
    let base = base.rsplit_once('/').map(|(dir, _)| dir).unwrap_or(base);
    format!("{base}/{href}")
}

fn inline_code(out: &mut String, code: &str) {
    let longest = longest_backtick_run(code);
    let fence = "`".repeat(if longest == 0 { 1 } else { longest + 1 });
    let pad = if code.starts_with('`') || code.ends_with('`') {
        " "
    } else {
        ""
    };
    out.push_str(&fence);
    out.push_str(pad);
    out.push_str(code);
    out.push_str(pad);
    out.push_str(&fence);
}

fn longest_backtick_run(text: &str) -> usize {
    text.split(|c| c != '`')
        .map(|run| run.len())
        .max()
        .unwrap_or(0)
}

fn block_break(out: &mut String) {
    if out.is_empty() {
        return;
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    if !out.ends_with("\n\n") {
        out.push('\n');
    }
}

fn collapse_excess_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut newlines = 0;
    let mut in_fence = false;
    for line in text.split_inclusive('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
        }
        if !in_fence && line.trim().is_empty() {
            newlines += 1;
            if newlines > 1 {
                continue;
            }
        } else {
            newlines = 0;
        }
        out.push_str(line);
    }
    out
}

fn heading_text(article: ElementRef<'_>) -> String {
    let selector = Selector::parse("h2").expect("valid selector");
    article
        .select(&selector)
        .next()
        .map(|h| h.text().collect::<String>())
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn clean_heading(text: &str) -> String {
    text.trim().trim_matches('-').trim().to_string()
}

/// "--- Day 1: Historian Hysteria ---" -> "Historian Hysteria".
fn extract_title(heading: &str) -> Option<String> {
    let cleaned = clean_heading(heading);
    let rest = cleaned.strip_prefix("Day ")?;
    let rest = rest.split_once(':').map_or(rest, |(_, title)| title);
    let title = rest.trim();
    (!title.is_empty()).then(|| title.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY_HTML: &str = r#"
    <html><body><main>
      <article class="day-desc">
        <h2>--- Day 3: Binary Diagnostic ---</h2>
        <p>Some prose with <code>inline</code> and <em>emphasis</em>.</p>
        <p>For example:</p>
        <pre><code>00100
11110
</code></pre>
        <p>The answer would be <code><em>198</em></code>.</p>
        <ul><li>first</li><li>second</li></ul>
      </article>
      <article class="day-desc">
        <h2>--- Part Two ---</h2>
        <p>More text.</p>
      </article>
    </main></body></html>
    "#;

    #[test]
    fn parses_title_and_parts() {
        let puzzle = parse_day(2021, 3, DAY_HTML);
        assert_eq!(puzzle.title, "Binary Diagnostic");
        assert_eq!(puzzle.parts.len(), 2);
        assert_eq!(puzzle.parts[0].number, 1);
        assert_eq!(puzzle.parts[1].number, 2);
    }

    #[test]
    fn renders_markdown() {
        let puzzle = parse_day(2021, 3, DAY_HTML);
        let md = &puzzle.parts[0].markdown;
        assert!(md.contains("`inline`"));
        assert!(md.contains("*emphasis*"));
        assert!(md.contains("```\n00100\n11110\n```"));
        assert!(md.contains("- first\n- second"));
    }

    #[test]
    fn resolves_relative_links_against_the_day_page() {
        let base = "https://adventofcode.com/2015/day/25";
        assert_eq!(
            resolve_url("1", base),
            "https://adventofcode.com/2015/day/1"
        );
        assert_eq!(
            resolve_url("/2015/about", base),
            "https://adventofcode.com/2015/about"
        );
        assert_eq!(resolve_url("#part2", base), format!("{base}#part2"));
        assert_eq!(
            resolve_url("https://example.com", base),
            "https://example.com"
        );
    }
}
