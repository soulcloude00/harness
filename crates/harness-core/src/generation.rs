//! Generation protocol: one request type that covers autoregressive, block-diffusion, and
//! infill/editing models.
//!
//! The harness must not treat "diffusion" as a different product. It is a different *decode
//! schedule* over the same loop:
//! - autoregressive: one token per forward pass, left to right;
//! - block diffusion: a canvas denoised in parallel, with a commit/remask/edit policy and an
//!   approximate in-block KV cache;
//! - infill: a masked span re-denoised with clean context on both sides.
//!
//! Two rules from the research are encoded here: tool-call spans are only executable once fully
//! committed and schema-valid ([`gate_tool_call`]), and diffusion compute is accounted in forward
//! passes, not just tokens ([`GenerationTrace`]).

use serde::{Deserialize, Serialize};

use crate::model_profile::{GenerationKind, ModelFeature, ModelProfile};

/// What the model is asked to do for this call.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum GenerationMode {
    Autoregressive,
    BlockDiffusion(BlockDiffusionConfig),
    Infill(InfillConfig),
}

impl GenerationMode {
    pub fn kind(&self) -> GenerationKind {
        match self {
            Self::Autoregressive => GenerationKind::Autoregressive,
            Self::BlockDiffusion(_) => GenerationKind::BlockDiffusion,
            Self::Infill(_) => GenerationKind::Infill,
        }
    }
}

/// Which positions are committed on each denoising step.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CommitPolicy {
    /// Commit only positions whose confidence exceeds the threshold (Fast-dLLM style).
    Confidence { threshold: f32 },
    /// Commit a fixed number of the most confident positions per step.
    Fixed { tokens_per_step: usize },
    /// Commit positions whose predictive entropy is below the threshold.
    Entropy { threshold: f32 },
}

/// Whether committed tokens may be un-committed.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum RemaskPolicy {
    None,
    LowConfidence,
    Random,
}

/// Token-to-token revision after the initial mask-to-token pass.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EditPolicy {
    None,
    TokenToToken { threshold: f32, max_steps: usize },
    InsertDelete,
}

/// Decode knobs for a block/semi-autoregressive diffusion model.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct BlockDiffusionConfig {
    pub block_len: usize,
    /// Denoising steps per block.
    pub steps: usize,
    pub commit: CommitPolicy,
    pub remask: RemaskPolicy,
    pub edit: EditPolicy,
    /// Classifier-free guidance scale; 0 disables guidance.
    pub cfg_scale: f32,
}

impl Default for BlockDiffusionConfig {
    fn default() -> Self {
        Self {
            block_len: 32,
            steps: 32,
            commit: CommitPolicy::Confidence { threshold: 0.9 },
            remask: RemaskPolicy::LowConfidence,
            edit: EditPolicy::None,
            cfg_scale: 0.0,
        }
    }
}

/// Whether an infill target may change length.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LengthPolicy {
    /// Reserve the target length up front and trim afterwards.
    Fixed,
    /// The model emits expand/delete (or insert/delete) actions.
    ExpandDelete,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct InfillConfig {
    pub target_len: usize,
    pub length_policy: LengthPolicy,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum EosPolicy {
    Allow,
    Suppress,
    /// Only stop when the EOS position is confident enough.
    ConfidenceGated(f32),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct StopPolicy {
    pub max_tokens: usize,
    pub max_steps: Option<usize>,
    pub max_forward_passes: Option<usize>,
    pub confidence_floor: Option<f32>,
    pub eos: EosPolicy,
}

impl Default for StopPolicy {
    fn default() -> Self {
        Self {
            max_tokens: 4_096,
            max_steps: None,
            max_forward_passes: None,
            confidence_floor: None,
            eos: EosPolicy::Allow,
        }
    }
}

/// In-block KV reuse. Exact reuse is impossible inside a denoising window because attention is
/// bidirectional, so approximation is always a quality knob.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum InBlockCache {
    Exact,
    Approximate { refresh_every_steps: usize },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CachePolicy {
    /// Exact prompt/prefix caching is always safe and should stay on.
    pub prompt_cache: bool,
    pub in_block: InBlockCache,
    /// Disable approximation for spans that will be executed or verified (tool calls, patches).
    pub verify_spans: bool,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self {
            prompt_cache: true,
            in_block: InBlockCache::Approximate {
                refresh_every_steps: 8,
            },
            verify_spans: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolProtocol {
    /// The model emits no tool calls.
    None,
    /// Provider-native JSON function calling.
    NativeJson,
    /// The model writes code that invokes tools; requires a sandbox to be meaningful.
    CodeMode { sandboxed: bool },
}

/// Sampling controls separate from the decode schedule.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SamplingConfig {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Reasoning effort (`low`, `medium`, `high`, `xhigh`, `max`). Sent only when set, so
    /// servers that do not know the parameter never see it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

/// One model call's generation configuration.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GenerationRequest {
    pub mode: GenerationMode,
    pub stop: StopPolicy,
    pub cache: CachePolicy,
    pub tool_protocol: ToolProtocol,
    #[serde(default)]
    pub sampling: SamplingConfig,
}

impl Default for GenerationRequest {
    fn default() -> Self {
        Self::autoregressive()
    }
}

impl GenerationRequest {
    pub fn autoregressive() -> Self {
        Self {
            mode: GenerationMode::Autoregressive,
            stop: StopPolicy::default(),
            cache: CachePolicy::default(),
            tool_protocol: ToolProtocol::None,
            sampling: SamplingConfig::default(),
        }
    }

    pub fn block_diffusion(config: BlockDiffusionConfig) -> Self {
        Self {
            mode: GenerationMode::BlockDiffusion(config),
            stop: StopPolicy::default(),
            cache: CachePolicy::default(),
            tool_protocol: ToolProtocol::None,
            sampling: SamplingConfig::default(),
        }
    }

    pub fn infill(config: InfillConfig) -> Self {
        Self {
            mode: GenerationMode::Infill(config),
            stop: StopPolicy::default(),
            cache: CachePolicy::default(),
            tool_protocol: ToolProtocol::None,
            sampling: SamplingConfig::default(),
        }
    }

    /// Validate this request against a model profile. Returns human-readable errors.
    pub fn validate(&self, profile: &ModelProfile) -> Vec<String> {
        let mut errors = Vec::new();
        if self.stop.max_tokens == 0 {
            errors.push("max_tokens must be greater than zero".into());
        }
        if !profile.supports(self.mode.kind()) {
            errors.push(format!(
                "profile `{}` does not support {:?} generation",
                profile.id,
                self.mode.kind()
            ));
        }
        if profile.shared_input_output && self.stop.max_tokens >= profile.context_window {
            errors.push(format!(
                "max_tokens ({}) must leave room for input inside the shared {}-token window",
                self.stop.max_tokens, profile.context_window
            ));
        }
        if let Some(cap) = profile.max_output_tokens
            && self.stop.max_tokens > cap
        {
            errors.push(format!(
                "max_tokens ({}) exceeds the profile cap ({cap})",
                self.stop.max_tokens
            ));
        }
        match &self.mode {
            GenerationMode::Autoregressive => {}
            GenerationMode::BlockDiffusion(config) => {
                if config.block_len == 0 {
                    errors.push("block_len must be greater than zero".into());
                }
                if config.steps == 0 {
                    errors.push("steps must be greater than zero".into());
                }
                if !config.cfg_scale.is_finite() || config.cfg_scale < 0.0 {
                    errors.push("cfg_scale must be finite and non-negative".into());
                }
                match config.commit {
                    CommitPolicy::Confidence { threshold }
                    | CommitPolicy::Entropy { threshold } => {
                        if !(0.0..=1.0).contains(&threshold) || threshold == 0.0 {
                            errors.push("commit threshold must be in (0, 1]".into());
                        }
                    }
                    CommitPolicy::Fixed { tokens_per_step } => {
                        if tokens_per_step == 0 {
                            errors.push("tokens_per_step must be greater than zero".into());
                        }
                    }
                }
                if let EditPolicy::TokenToToken {
                    threshold,
                    max_steps,
                } = config.edit
                {
                    if !(0.0..=1.0).contains(&threshold) {
                        errors.push("edit threshold must be in [0, 1]".into());
                    }
                    if max_steps == 0 {
                        errors.push("edit max_steps must be greater than zero".into());
                    }
                }
            }
            GenerationMode::Infill(config) => {
                if config.target_len == 0 {
                    errors.push("infill target_len must be greater than zero".into());
                }
                if config.length_policy == LengthPolicy::ExpandDelete
                    && !profile.has(ModelFeature::VariableLengthEditing)
                {
                    errors.push(format!(
                        "profile `{}` does not advertise variable-length editing",
                        profile.id
                    ));
                }
            }
        }
        if self.tool_protocol == ToolProtocol::NativeJson
            && !profile.has(ModelFeature::FunctionCalling)
        {
            errors.push(format!(
                "profile `{}` does not advertise native function calling; use code mode or prompt-based tools",
                profile.id
            ));
        }
        if let InBlockCache::Approximate {
            refresh_every_steps,
        } = self.cache.in_block
            && refresh_every_steps == 0
        {
            errors.push("cache refresh interval must be greater than zero".into());
        }
        if let Some(fixed) = profile.fixed_temperature
            && let Some(requested) = self.sampling.temperature
            && (requested - fixed).abs() > f32::EPSILON
        {
            errors.push(format!(
                "profile `{}` fixes temperature at {fixed}; {requested} would be rejected",
                profile.id
            ));
        }
        if let Some(top_p) = self.sampling.top_p
            && !(0.0..=1.0).contains(&top_p)
        {
            errors.push("top_p must be in [0, 1]".into());
        }
        errors
    }

    pub fn is_valid(&self, profile: &ModelProfile) -> bool {
        self.validate(profile).is_empty()
    }
}

/// One denoising step of a diffusion decode.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct CommitStep {
    pub step: usize,
    pub committed: usize,
    pub remasked: usize,
    pub edited: usize,
    /// Mean confidence over committed positions; dLLM confidence is not a logprob.
    pub mean_confidence: Option<f32>,
}

/// Replayable accounting for one generation. A confidence-thresholded decode has a
/// content-dependent number of steps, so the trace is the only way to reproduce a run.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GenerationTrace {
    pub steps: Vec<CommitStep>,
    pub forward_passes: usize,
    pub cache_refreshes: usize,
}

impl GenerationTrace {
    pub fn record(&mut self, step: CommitStep) {
        self.forward_passes += 1;
        self.steps.push(step);
    }

    pub fn note_cache_refresh(&mut self) {
        self.cache_refreshes += 1;
    }

    pub fn tokens_committed(&self) -> usize {
        self.steps.iter().map(|s| s.committed).sum()
    }

    pub fn tokens_remasked(&self) -> usize {
        self.steps.iter().map(|s| s.remasked).sum()
    }

    pub fn tokens_edited(&self) -> usize {
        self.steps.iter().map(|s| s.edited).sum()
    }

    /// Tokens committed per forward pass; the diffusion analogue of tok/s.
    pub fn effective_tokens_per_forward(&self) -> f64 {
        if self.forward_passes == 0 {
            0.0
        } else {
            self.tokens_committed() as f64 / self.forward_passes as f64
        }
    }
}

/// A tool call the model wants to execute.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ToolCallProposal {
    pub tool: String,
    pub arguments: String,
    /// Every position of the call span has been committed (no masks remain).
    pub fully_committed: bool,
    /// Arguments parse and match the tool schema.
    pub schema_valid: bool,
    /// Lowest confidence over the committed span.
    pub min_confidence: f32,
}

/// What the dispatcher should do with a proposal.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallDecision {
    Execute,
    PendingDenoise { reason: String },
    Reject { reason: String },
}

/// Tool-call barrier: never execute a partially denoised or schema-invalid call.
pub fn gate_tool_call(proposal: &ToolCallProposal, confidence_threshold: f32) -> ToolCallDecision {
    if !proposal.fully_committed {
        return ToolCallDecision::PendingDenoise {
            reason: "tool-call span still contains masked positions".into(),
        };
    }
    if !proposal.schema_valid {
        return ToolCallDecision::Reject {
            reason: format!("arguments for `{}` are not schema-valid", proposal.tool),
        };
    }
    if proposal.min_confidence < confidence_threshold {
        return ToolCallDecision::PendingDenoise {
            reason: format!(
                "lowest tool-call confidence {:.2} is below threshold {:.2}",
                proposal.min_confidence, confidence_threshold
            ),
        };
    }
    ToolCallDecision::Execute
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_profile::{generic_autoregressive, generic_block_diffusion, subq_savant_1_4};

    #[test]
    fn autoregressive_request_validates_on_ar_profile() {
        let request = GenerationRequest::autoregressive();
        assert!(request.validate(&generic_autoregressive()).is_empty());
    }

    #[test]
    fn diffusion_mode_rejected_on_ar_profile() {
        let request = GenerationRequest::block_diffusion(BlockDiffusionConfig::default());
        let errors = request.validate(&generic_autoregressive());
        assert!(errors.iter().any(|e| e.contains("does not support")));
        assert!(request.validate(&generic_block_diffusion()).is_empty());
    }

    #[test]
    fn shared_window_reserves_room_for_input() {
        let profile = subq_savant_1_4();
        let mut request = GenerationRequest::autoregressive();
        request.stop.max_tokens = 4_000_000;
        assert!(
            request
                .validate(&profile)
                .iter()
                .any(|e| e.contains("shared"))
        );
        request.stop.max_tokens = 250_000;
        assert!(request.validate(&profile).is_empty());
    }

    #[test]
    fn rejects_bad_diffusion_knobs() {
        let profile = generic_block_diffusion();
        let config = BlockDiffusionConfig {
            block_len: 0,
            steps: 0,
            commit: CommitPolicy::Confidence { threshold: 0.0 },
            cfg_scale: -1.0,
            edit: EditPolicy::TokenToToken {
                threshold: 2.0,
                max_steps: 0,
            },
            ..BlockDiffusionConfig::default()
        };
        let errors = GenerationRequest::block_diffusion(config).validate(&profile);
        assert!(errors.iter().any(|e| e.contains("block_len")));
        assert!(errors.iter().any(|e| e.contains("steps")));
        assert!(errors.iter().any(|e| e.contains("threshold")));
        assert!(errors.iter().any(|e| e.contains("cfg_scale")));
        assert!(errors.iter().any(|e| e.contains("max_steps")));
    }

    #[test]
    fn variable_length_infill_requires_the_feature() {
        let config = InfillConfig {
            target_len: 64,
            length_policy: LengthPolicy::ExpandDelete,
        };
        let request = GenerationRequest::infill(config);
        assert!(
            request
                .validate(&generic_block_diffusion())
                .iter()
                .any(|e| e.contains("variable-length"))
        );
    }

    #[test]
    fn native_tools_require_function_calling() {
        let mut profile = generic_autoregressive();
        profile.features.remove(&ModelFeature::FunctionCalling);
        let mut request = GenerationRequest::autoregressive();
        request.tool_protocol = ToolProtocol::NativeJson;
        assert!(!request.validate(&profile).is_empty());
    }

    #[test]
    fn fixed_temperature_is_enforced() {
        let profile = subq_savant_1_4();
        let mut request = GenerationRequest::autoregressive();
        request.sampling.temperature = Some(0.7);
        assert!(
            request
                .validate(&profile)
                .iter()
                .any(|e| e.contains("temperature"))
        );
        request.sampling.temperature = Some(1.0);
        assert!(request.validate(&profile).is_empty());
    }

    #[test]
    fn trace_accounts_in_forward_passes() {
        let mut trace = GenerationTrace::default();
        for step in 0..3 {
            trace.record(CommitStep {
                step,
                committed: 4,
                remasked: 1,
                edited: 0,
                mean_confidence: Some(0.95),
            });
        }
        trace.note_cache_refresh();
        assert_eq!(trace.forward_passes, 3);
        assert_eq!(trace.tokens_committed(), 12);
        assert_eq!(trace.tokens_remasked(), 3);
        assert!((trace.effective_tokens_per_forward() - 4.0).abs() < 1e-9);
        assert_eq!(trace.cache_refreshes, 1);
    }

    #[test]
    fn tool_call_gate_blocks_until_committed_and_valid() {
        let base = ToolCallProposal {
            tool: "read_file".into(),
            arguments: r#"{"path":"a.rs"}"#.into(),
            fully_committed: true,
            schema_valid: true,
            min_confidence: 0.99,
        };
        assert_eq!(gate_tool_call(&base, 0.9), ToolCallDecision::Execute);

        let pending = ToolCallProposal {
            fully_committed: false,
            ..base.clone()
        };
        assert!(matches!(
            gate_tool_call(&pending, 0.9),
            ToolCallDecision::PendingDenoise { .. }
        ));

        let invalid = ToolCallProposal {
            schema_valid: false,
            ..base.clone()
        };
        assert!(matches!(
            gate_tool_call(&invalid, 0.9),
            ToolCallDecision::Reject { .. }
        ));

        let unsure = ToolCallProposal {
            min_confidence: 0.5,
            ..base
        };
        assert!(matches!(
            gate_tool_call(&unsure, 0.9),
            ToolCallDecision::PendingDenoise { .. }
        ));
    }
}
