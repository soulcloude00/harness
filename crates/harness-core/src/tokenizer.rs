//! Token counting.
//!
//! Exact counts come from the provider (`AnthropicClient::count` hits
//! `/v1/messages/count_tokens`) or from a model tokenizer. The harness's built-in estimate is a
//! budgeting heuristic, never a billing measurement, and says so.

use crate::context::estimate_tokens;

/// Counts tokens in a piece of text.
///
/// `count` is fallible because exact providers are network calls; a heuristic always returns
/// `Ok`.
pub trait TokenCounter {
    fn name(&self) -> &'static str;
    fn count(&mut self, text: &str) -> Result<usize, String>;
    /// Whether the count matches the model's tokenizer exactly.
    fn is_exact(&self) -> bool {
        false
    }
}

/// Cheap character-based estimate: 4 ASCII chars per token, 1 token per non-ASCII char.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeuristicCounter;

impl TokenCounter for HeuristicCounter {
    fn name(&self) -> &'static str {
        "heuristic"
    }

    fn count(&mut self, text: &str) -> Result<usize, String> {
        Ok(estimate_tokens(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_counts_like_the_context_estimator() {
        let mut counter = HeuristicCounter;
        assert_eq!(counter.name(), "heuristic");
        assert!(!counter.is_exact());
        assert_eq!(counter.count("").unwrap(), 0);
        assert_eq!(counter.count("abcd").unwrap(), 1);
        assert_eq!(
            counter.count(&"x".repeat(400)).unwrap(),
            estimate_tokens(&"x".repeat(400))
        );
    }
}
