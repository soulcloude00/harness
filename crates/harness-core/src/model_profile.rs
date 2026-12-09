//! Model capability profiles.
//!
//! The harness is model-agnostic: callers describe *what a model can do* instead of branching on a
//! vendor name. A profile is plain data, so supporting a new model is a configuration change rather
//! than a code path.
//!
//! The SubQ Savant 1.4 profile records only publicly documented behavior (as of December 2026):
//! a 4M-token window shared between input and output, reasoning always on, temperature fixed at 1,
//! and $0.10 / $0.01 cached / $0.50 per 1M input/cached-input/output tokens. Sources:
//! <https://docs.subq.ai/using-the-api/models> and
//! <https://docs.subq.ai/endpoints/chat-completions-api>. Vendor values drift; treat the profile as
//! a verified default, not a contract.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// How a model produces tokens. A profile may support more than one.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum GenerationKind {
    /// Left-to-right causal decoding.
    Autoregressive,
    /// Masked/block diffusion: a canvas is denoised in parallel.
    BlockDiffusion,
    /// Any-order infilling or span editing over masked positions.
    Infill,
}

/// Discrete capabilities a harness can rely on without special-casing a model.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum ModelFeature {
    FunctionCalling,
    ParallelToolCalls,
    StructuredOutputs,
    ServerSideHistory,
    FileInput,
    ImageInput,
    WebSearch,
    ConstrainedDecoding,
    Infilling,
    SpanEditing,
    VariableLengthEditing,
    CommitTrace,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CacheKind {
    /// The provider does not reuse prefixes.
    None,
    /// The provider matches the longest common prefix automatically.
    AutomaticPrefix,
    /// The caller marks cache breakpoints explicitly.
    ExplicitBreakpoints,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CacheProfile {
    pub kind: CacheKind,
    /// Minimum cacheable prefix. `None` means the provider publishes no minimum (or none is
    /// known), so any non-empty prefix is treated as eligible.
    #[serde(default)]
    pub min_prefix_tokens: Option<usize>,
    /// Price of a cache read relative to fresh input, for planning. Vendor billing is
    /// authoritative through [`PricingProfile::cached_input_per_mtok`].
    pub read_multiplier: f64,
    /// Price of writing a cache entry relative to fresh input (1.0 = no write premium).
    pub write_multiplier: f64,
    #[serde(default)]
    pub ttl_secs: Option<u64>,
}

impl CacheProfile {
    pub fn disabled() -> Self {
        Self {
            kind: CacheKind::None,
            min_prefix_tokens: None,
            read_multiplier: 1.0,
            write_multiplier: 1.0,
            ttl_secs: None,
        }
    }

    /// Whether a prefix of `prefix_tokens` is eligible for reuse.
    pub fn prefix_eligible(&self, prefix_tokens: usize) -> bool {
        self.kind != CacheKind::None
            && prefix_tokens > 0
            && self
                .min_prefix_tokens
                .is_none_or(|min| prefix_tokens >= min)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PricingProfile {
    pub currency: String,
    pub input_per_mtok: f64,
    pub cached_input_per_mtok: f64,
    pub output_per_mtok: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningMode {
    /// The model does not expose a reasoning channel.
    None,
    /// Reasoning can be requested or left off.
    Optional,
    /// The model always reasons and bills that reasoning as output (SubQ Savant).
    AlwaysOn,
}

/// Everything the harness needs to know about one model.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelProfile {
    pub id: String,
    pub display_name: String,
    pub context_window: usize,
    /// Documented output cap, when one is published.
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    /// Whether prompt and completion draw from the same window (SubQ Savant does).
    pub shared_input_output: bool,
    pub generation: BTreeSet<GenerationKind>,
    pub features: BTreeSet<ModelFeature>,
    pub reasoning: ReasoningMode,
    /// Models that reject other temperatures (SubQ Savant fixes it at 1).
    #[serde(default)]
    pub fixed_temperature: Option<f32>,
    pub cache: CacheProfile,
    #[serde(default)]
    pub pricing: Option<PricingProfile>,
}

impl ModelProfile {
    pub fn supports(&self, kind: GenerationKind) -> bool {
        self.generation.contains(&kind)
    }

    pub fn has(&self, feature: ModelFeature) -> bool {
        self.features.contains(&feature)
    }

    /// Input tokens available after reserving `requested_output` tokens. `None` means the request
    /// cannot fit in the window at all.
    pub fn max_input_tokens(&self, requested_output: usize) -> Option<usize> {
        if self.shared_input_output {
            self.context_window.checked_sub(requested_output)
        } else {
            Some(self.context_window)
        }
    }

    /// How much of a rendered prefix can actually be reused under this provider's cache rules.
    pub fn cacheable_prefix_tokens(&self, prefix_tokens: usize) -> usize {
        if self.cache.prefix_eligible(prefix_tokens) {
            prefix_tokens
        } else {
            0
        }
    }
}

/// Stable identifier for the SubQ Savant 1.4 profile.
pub const SUBQ_SAVANT_1_4: &str = "subq-savant-1.4";
/// Stable identifier for the vendor-neutral autoregressive profile.
pub const GENERIC_AUTOREGRESSIVE: &str = "generic-autoregressive";
/// Stable identifier for the vendor-neutral block-diffusion profile.
pub const GENERIC_BLOCK_DIFFUSION: &str = "generic-block-diffusion";

/// All profiles compiled into the harness.
pub fn builtin_profiles() -> Vec<ModelProfile> {
    vec![
        generic_autoregressive(),
        generic_block_diffusion(),
        subq_savant_1_4(),
        claude_profile(
            "claude-opus-5-5",
            "Claude Opus 5.5",
            ClaudePrice {
                input: 4.0,
                cached: 0.20,
                output: 20.0,
            },
            // Thinking cannot be disabled on Opus 5.5; it is billed as output.
            ReasoningMode::AlwaysOn,
        ),
        claude_profile(
            "claude-sonnet-5-5",
            "Claude Sonnet 5.5",
            ClaudePrice {
                input: 2.0,
                cached: 0.10,
                output: 10.0,
            },
            ReasoningMode::Optional,
        ),
    ]
}

struct ClaudePrice {
    input: f64,
    cached: f64,
    output: f64,
}

/// Claude models served through the native Messages adapter: 1M window, 128K output, adaptive
/// reasoning on by default, explicit cache breakpoints. Prices are Anthropic first-party list
/// prices per 1M tokens (December 2026); the minimum cacheable prefix is model-dependent and is
/// left unset rather than guessed.
fn claude_profile(
    id: &str,
    name: &str,
    price: ClaudePrice,
    reasoning: ReasoningMode,
) -> ModelProfile {
    ModelProfile {
        id: id.into(),
        display_name: name.into(),
        context_window: 1_000_000,
        max_output_tokens: Some(128_000),
        shared_input_output: false,
        generation: kinds(&[GenerationKind::Autoregressive]),
        features: features(&[
            ModelFeature::FunctionCalling,
            ModelFeature::ParallelToolCalls,
            ModelFeature::StructuredOutputs,
            ModelFeature::FileInput,
            ModelFeature::ImageInput,
        ]),
        reasoning,
        fixed_temperature: None,
        cache: CacheProfile {
            kind: CacheKind::ExplicitBreakpoints,
            min_prefix_tokens: None,
            read_multiplier: price.cached / price.input,
            write_multiplier: 1.25,
            ttl_secs: Some(300),
        },
        pricing: Some(PricingProfile {
            currency: "USD".into(),
            input_per_mtok: price.input,
            cached_input_per_mtok: price.cached,
            output_per_mtok: price.output,
        }),
    }
}

/// Look up a built-in profile by id.
pub fn builtin_profile(id: &str) -> Option<ModelProfile> {
    builtin_profiles().into_iter().find(|p| p.id == id)
}

fn kinds(kinds: &[GenerationKind]) -> BTreeSet<GenerationKind> {
    kinds.iter().copied().collect()
}

fn features(features: &[ModelFeature]) -> BTreeSet<ModelFeature> {
    features.iter().copied().collect()
}

/// A vendor-neutral autoregressive profile: useful as a default and as a test fixture.
pub fn generic_autoregressive() -> ModelProfile {
    ModelProfile {
        id: GENERIC_AUTOREGRESSIVE.into(),
        display_name: "Generic autoregressive".into(),
        context_window: 128_000,
        max_output_tokens: Some(16_384),
        shared_input_output: false,
        generation: kinds(&[GenerationKind::Autoregressive]),
        features: features(&[
            ModelFeature::FunctionCalling,
            ModelFeature::ParallelToolCalls,
            ModelFeature::StructuredOutputs,
        ]),
        reasoning: ReasoningMode::Optional,
        fixed_temperature: None,
        cache: CacheProfile {
            kind: CacheKind::AutomaticPrefix,
            min_prefix_tokens: Some(1_024),
            read_multiplier: 0.1,
            write_multiplier: 1.0,
            ttl_secs: None,
        },
        pricing: None,
    }
}

/// A vendor-neutral block-diffusion profile. Prompt/prefix caching is exact for dLLMs (the prompt
/// is clean); in-block KV reuse is approximate and handled by the generation protocol.
pub fn generic_block_diffusion() -> ModelProfile {
    ModelProfile {
        id: GENERIC_BLOCK_DIFFUSION.into(),
        display_name: "Generic block diffusion".into(),
        context_window: 32_768,
        max_output_tokens: Some(8_192),
        shared_input_output: false,
        generation: kinds(&[GenerationKind::BlockDiffusion, GenerationKind::Infill]),
        features: features(&[
            ModelFeature::Infilling,
            ModelFeature::SpanEditing,
            ModelFeature::ConstrainedDecoding,
            ModelFeature::CommitTrace,
        ]),
        reasoning: ReasoningMode::None,
        fixed_temperature: None,
        cache: CacheProfile {
            kind: CacheKind::AutomaticPrefix,
            min_prefix_tokens: Some(1_024),
            read_multiplier: 0.1,
            write_multiplier: 1.0,
            ttl_secs: None,
        },
        pricing: None,
    }
}

/// Publicly documented SubQ Savant 1.4 profile. Unknowns are left as `None` rather than guessed.
pub fn subq_savant_1_4() -> ModelProfile {
    ModelProfile {
        id: SUBQ_SAVANT_1_4.into(),
        display_name: "SubQ Savant 1.4".into(),
        context_window: 4_000_000,
        max_output_tokens: None,
        shared_input_output: true,
        generation: kinds(&[GenerationKind::Autoregressive]),
        features: features(&[
            ModelFeature::FunctionCalling,
            ModelFeature::StructuredOutputs,
            ModelFeature::ServerSideHistory,
            ModelFeature::FileInput,
            ModelFeature::ImageInput,
            ModelFeature::WebSearch,
        ]),
        reasoning: ReasoningMode::AlwaysOn,
        fixed_temperature: Some(1.0),
        cache: CacheProfile {
            kind: CacheKind::AutomaticPrefix,
            // SubQ does not publish a minimum prefix; None avoids inventing one.
            min_prefix_tokens: None,
            // Cached input is $0.01 vs $0.10 per 1M tokens.
            read_multiplier: 0.1,
            write_multiplier: 1.0,
            ttl_secs: None,
        },
        pricing: Some(PricingProfile {
            currency: "USD".into(),
            input_per_mtok: 0.10,
            cached_input_per_mtok: 0.01,
            output_per_mtok: 0.50,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subq_window_is_shared_between_input_and_output() {
        let profile = subq_savant_1_4();
        assert_eq!(profile.max_input_tokens(250_000), Some(3_750_000));
        assert_eq!(profile.max_input_tokens(4_000_000), Some(0));
        assert_eq!(profile.max_input_tokens(4_000_001), None);
        assert_eq!(profile.reasoning, ReasoningMode::AlwaysOn);
        assert_eq!(profile.fixed_temperature, Some(1.0));
    }

    #[test]
    fn non_shared_window_does_not_charge_output() {
        let profile = generic_autoregressive();
        assert_eq!(profile.max_input_tokens(1_000_000), Some(128_000));
    }

    #[test]
    fn cache_eligibility_respects_minimum() {
        let profile = generic_autoregressive();
        assert_eq!(profile.cacheable_prefix_tokens(512), 0);
        assert_eq!(profile.cacheable_prefix_tokens(2_000), 2_000);
        // SubQ publishes no minimum, so any non-empty prefix is eligible.
        assert_eq!(subq_savant_1_4().cacheable_prefix_tokens(64), 64);
    }

    #[test]
    fn registry_round_trips() {
        for profile in builtin_profiles() {
            assert_eq!(builtin_profile(&profile.id), Some(profile));
        }
        assert!(builtin_profile("does-not-exist").is_none());
    }

    #[test]
    fn profiles_serialize() {
        let json = serde_json::to_string(&subq_savant_1_4()).unwrap();
        let back: ModelProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, SUBQ_SAVANT_1_4);
        assert_eq!(back.pricing.unwrap().cached_input_per_mtok, 0.01);
    }
}
