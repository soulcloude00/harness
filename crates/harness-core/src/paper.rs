use std::io::Read;
use std::path::PathBuf;
use std::process::Command;

use crate::model::{CampaignLedger, MemoryKind, MemoryRecord, SourceRecord, new_id, unix_now};
use crate::store::CampaignStore;

/// Read a source as UTF-8-ish text. URLs are fetched with `curl`, PDFs with `pdftotext`, and `-`
/// means stdin. Conversion is deliberately delegated to ubiquitous tools so the core stays portable.
pub fn read_source(source: &str) -> Result<(String, String), String> {
    if source == "-" {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| format!("read stdin: {e}"))?;
        return Ok((text, "stdin".into()));
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        let output = Command::new("curl")
            .args(["-L", "--fail", "--max-time", "30", source])
            .output()
            .map_err(|e| format!("spawn curl: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "curl failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        return Ok((
            String::from_utf8_lossy(&output.stdout).to_string(),
            source.rsplit('/').next().unwrap_or(source).to_string(),
        ));
    }
    let path = PathBuf::from(source);
    let default_title = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(source)
        .to_string();
    if path.extension().is_some_and(|ext| ext == "pdf") {
        let output = Command::new("pdftotext")
            .arg(&path)
            .arg("-")
            .output()
            .map_err(|e| {
                format!("spawn pdftotext: {e}. Install poppler or convert the PDF to text first")
            })?;
        if !output.status.success() {
            return Err(format!(
                "pdftotext failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        return Ok((
            String::from_utf8_lossy(&output.stdout).to_string(),
            default_title,
        ));
    }
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok((text, default_title))
}

/// Ingest a plain-text/markdown source into the campaign evidence store. PDFs and web pages can
/// be converted by the CLI before calling this; keeping this function pure text makes it portable.
pub fn ingest_text(
    store: &CampaignStore,
    ledger: &mut CampaignLedger,
    title: impl Into<String>,
    uri: impl Into<String>,
    text: &str,
) -> Result<SourceRecord, String> {
    let title = title.into();
    let uri = uri.into();
    let id = new_id("src");
    let relative = format!("sources/{id}.txt");
    store.write_text(&relative, text)?;
    let excerpt = compact(text, 900);
    let record = SourceRecord {
        id: id.clone(),
        title: title.clone(),
        uri,
        ingested_at: unix_now(),
        bytes: text.len(),
        excerpt,
    };
    ledger.sources.push(record.clone());
    ledger.memory.push(MemoryRecord {
        id: new_id("mem"),
        kind: MemoryKind::Source,
        created_at: unix_now(),
        statement: format!(
            "Ingested source `{title}` ({} bytes): {}",
            text.len(),
            compact(text, 220)
        ),
        evidence: vec![id],
        confidence: 0.8,
    });
    Ok(record)
}

/// Extract candidate evidence sentences with transparent heuristics. This is not a substitute for
/// agent comprehension; it creates stable prompts and memory anchors for the research agent.
pub fn evidence_candidates(text: &str, limit: usize) -> Vec<String> {
    let keywords = [
        "we show",
        "we find",
        "result",
        "evidence",
        "experiment",
        "measure",
        "significant",
        "ablation",
        "however",
        "limitation",
        "contradict",
        "dataset",
        "method",
    ];
    let mut scored = Vec::new();
    for sentence in split_sentences(text) {
        let lower = sentence.to_ascii_lowercase();
        let score = keywords.iter().filter(|k| lower.contains(**k)).count()
            + usize::from(lower.chars().filter(|c| c.is_ascii_digit()).count() >= 2);
        if score > 0 && sentence.len() >= 45 {
            scored.push((score, sentence));
        }
    }
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.len().cmp(&b.1.len())));
    scored.into_iter().take(limit).map(|(_, s)| s).collect()
}

pub fn source_brief(record: &SourceRecord, text: &str) -> String {
    let mut out = format!(
        "# Source brief: {}\n\nURI: {}\n\n",
        record.title, record.uri
    );
    out.push_str("## Heuristic evidence candidates\n\n");
    for candidate in evidence_candidates(text, 12) {
        out.push_str(&format!("- {candidate}\n"));
    }
    out.push_str("\n## Excerpt\n\n");
    out.push_str(&record.excerpt);
    out.push('\n');
    out
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?') {
            let cleaned = compact(&current, 500);
            if !cleaned.is_empty() {
                out.push(cleaned);
            }
            current.clear();
        }
    }
    let cleaned = compact(&current, 500);
    if !cleaned.is_empty() {
        out.push(cleaned);
    }
    out
}

fn compact(value: &str, max_chars: usize) -> String {
    let squashed = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if squashed.chars().count() <= max_chars {
        return squashed;
    }
    let mut out: String = squashed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_evidence_like_sentences() {
        let text = "A long prelude. We show that the measured result improves by 12% in experiment 3. Another sentence.";
        let candidates = evidence_candidates(text, 3);
        assert!(candidates.iter().any(|s| s.contains("We show")));
    }
}
