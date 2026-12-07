use std::collections::BTreeMap;

use regex::Regex;

use crate::model::{MetricDirection, MetricPattern, MetricSpec};

pub fn extract_metric(pattern: &str, text: &str) -> Result<Option<f64>, String> {
    let re = Regex::new(pattern).map_err(|e| format!("invalid metric regex `{pattern}`: {e}"))?;
    let Some(caps) = re.captures(text) else {
        return Ok(None);
    };
    let raw = if let Some(group) = caps.get(1) {
        group.as_str()
    } else {
        caps.get(0).map_or("", |m| m.as_str())
    };
    let normalized = raw.trim().trim_end_matches('%');
    normalized
        .parse::<f64>()
        .map(Some)
        .map_err(|e| format!("metric match `{normalized}` is not a number: {e}"))
}

pub fn extract_all(
    spec: &MetricSpec,
    secondary: &[MetricPattern],
    text: &str,
) -> Result<(Option<f64>, BTreeMap<String, f64>), String> {
    let primary = extract_metric(&spec.regex, text)?;
    let mut values = BTreeMap::new();
    if let Some(value) = primary {
        values.insert(spec.name.clone(), value);
    }
    for pattern in secondary {
        if let Some(value) = extract_metric(&pattern.regex, text)? {
            values.insert(pattern.name.clone(), value);
        }
    }
    Ok((primary, values))
}

pub fn extract_memory(spec: &MetricSpec, text: &str) -> Result<Option<f64>, String> {
    spec.memory_regex
        .as_deref()
        .map_or(Ok(None), |pattern| extract_metric(pattern, text))
}

pub fn improved(direction: MetricDirection, candidate: f64, incumbent: Option<f64>) -> bool {
    match incumbent {
        None => true,
        Some(best) => direction.is_better(candidate, best),
    }
}

pub fn tail(text: &str, lines: usize) -> String {
    let mut out: Vec<&str> = text.lines().rev().take(lines).collect();
    out.reverse();
    out.join("\n")
}

pub fn percent(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_first_capture_group() {
        let value = extract_metric(
            r"(?m)^val_bpb:\s*([0-9]+(?:\.[0-9]+)?)",
            "noise\nval_bpb: 0.9979\n",
        )
        .unwrap();
        assert_eq!(value, Some(0.9979));
    }

    #[test]
    fn rejects_invalid_regex() {
        assert!(extract_metric("(", "x").is_err());
    }

    #[test]
    fn directions_compare_correctly() {
        assert!(MetricDirection::Minimize.is_better(0.9, 1.0));
        assert!(!MetricDirection::Minimize.is_better(1.1, 1.0));
        assert!(MetricDirection::Maximize.is_better(1.1, 1.0));
        assert!(!MetricDirection::Maximize.is_better(0.9, 1.0));
    }
}
