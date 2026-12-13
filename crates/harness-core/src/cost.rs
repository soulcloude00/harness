//! Usage attribution and cost accounting.
//!
//! Providers report token buckets but never per-component attribution; the harness derives that
//! from [`crate::context::ContextPlan`] and logs both. Cost per *successful task* is the metric
//! that matters, because a cheaper model that fails more often can lose on it.

use serde::{Deserialize, Serialize};

use crate::model_profile::{CacheProfile, ModelProfile, PricingProfile};

/// Disjoint token buckets. `input_tokens` is fresh (uncached) input only, matching the way
/// providers report cache reads and writes separately.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Usage {
    pub input_tokens: u64,
    pub cache_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
}

impl std::ops::AddAssign for Usage {
    fn add_assign(&mut self, other: Self) {
        self.input_tokens += other.input_tokens;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_write_tokens += other.cache_write_tokens;
        self.output_tokens += other.output_tokens;
    }
}

/// An aggregate of provider counts, including the possibility of missing replies.
/// Complete reports keep the original flat usage ledger format.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UsageReport {
    #[serde(flatten)]
    pub usage: Usage,
    #[serde(
        default,
        rename = "incomplete_usage",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub incomplete: bool,
}

impl UsageReport {
    pub fn merge(&mut self, other: Self) {
        self.usage += other.usage;
        self.incomplete |= other.incomplete;
    }

    pub fn cost(&self, profile: &ModelProfile) -> Option<CostBreakdown> {
        if self.incomplete {
            return None;
        }
        profile.cost(&self.usage)
    }
}

impl Usage {
    pub fn total_input(&self) -> u64 {
        self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
    }

    pub fn total(&self) -> u64 {
        self.total_input() + self.output_tokens
    }

    /// Share of input tokens served from cache. Cache writes are not hits.
    pub fn cache_hit_rate(&self) -> f64 {
        let reusable = self.cache_read_tokens + self.input_tokens;
        if reusable == 0 {
            0.0
        } else {
            self.cache_read_tokens as f64 / reusable as f64
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CostBreakdown {
    pub input: f64,
    pub cache_read: f64,
    pub cache_write: f64,
    pub output: f64,
    pub total: f64,
}

impl PricingProfile {
    /// Price one request. Cache writes are charged at the input price times the provider's write
    /// multiplier; cache reads use the published cached-input price.
    pub fn cost(&self, usage: &Usage, cache: &CacheProfile) -> CostBreakdown {
        let per_mtok = |tokens: u64, price: f64| tokens as f64 / 1_000_000.0 * price;
        let input = per_mtok(usage.input_tokens, self.input_per_mtok);
        let cache_read = per_mtok(usage.cache_read_tokens, self.cached_input_per_mtok);
        let cache_write = per_mtok(
            usage.cache_write_tokens,
            self.input_per_mtok * cache.write_multiplier,
        );
        let output = per_mtok(usage.output_tokens, self.output_per_mtok);
        CostBreakdown {
            input,
            cache_read,
            cache_write,
            output,
            total: input + cache_read + cache_write + output,
        }
    }
}

impl ModelProfile {
    pub fn cost(&self, usage: &Usage) -> Option<CostBreakdown> {
        self.pricing
            .as_ref()
            .map(|pricing| pricing.cost(usage, &self.cache))
    }
}

/// Spend per successful task, counting retries and failed attempts in `total_cost`.
pub fn cost_per_success(total_cost: f64, successes: usize) -> Option<f64> {
    (successes > 0).then(|| total_cost / successes as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_profile::{generic_autoregressive, subq_savant_1_4};

    #[test]
    fn prices_subq_savant_buckets() {
        let profile = subq_savant_1_4();
        let usage = Usage {
            input_tokens: 1_000_000,
            cache_read_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 500_000,
        };
        let cost = profile.cost(&usage).unwrap();
        assert!((cost.input - 0.10).abs() < 1e-9);
        assert!((cost.output - 0.25).abs() < 1e-9);
        assert!((cost.total - 0.35).abs() < 1e-9);

        let cached = Usage {
            input_tokens: 0,
            cache_read_tokens: 1_000_000,
            cache_write_tokens: 0,
            output_tokens: 0,
        };
        assert!((profile.cost(&cached).unwrap().total - 0.01).abs() < 1e-9);
    }

    #[test]
    fn computes_cache_hit_rate() {
        let usage = Usage {
            input_tokens: 200,
            cache_read_tokens: 800,
            cache_write_tokens: 500,
            output_tokens: 10,
        };
        assert!((usage.cache_hit_rate() - 0.8).abs() < 1e-9);
        assert_eq!(usage.total_input(), 1_500);
        assert_eq!(usage.total(), 1_510);
    }

    #[test]
    fn profiles_without_pricing_report_none() {
        assert!(generic_autoregressive().cost(&Usage::default()).is_none());
    }

    #[test]
    fn cost_per_success_counts_failures_in_the_numerator() {
        assert_eq!(cost_per_success(3.0, 2), Some(1.5));
        assert_eq!(cost_per_success(3.0, 0), None);
    }
}
