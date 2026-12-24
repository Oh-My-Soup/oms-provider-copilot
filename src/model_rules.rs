//! Model family rules for GitHub Copilot (RFC-0001 §4.4 Slot 1).

use oms_provider_support::{ModelRule, find_model_rule};

/// What the provider needs to know about a model for replay compatibility grouping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// Models within the same family accept each other's replay state.
    pub family: &'static str,
}

/// First matching rule wins.
const MODEL_RULES: &[ModelRule<ModelCapabilities>] = &[
    rule("gpt-5*", "gpt-5"),
    rule("gpt-4.1*", "gpt-4.1"),
    rule("gpt-4o*", "gpt-4o"),
    rule("gpt-4*", "gpt-4"),
    rule("o4*", "o4"),
    rule("o3*", "o3"),
    rule("o1*", "o1"),
    rule("claude-opus*", "claude-opus"),
    rule("claude-sonnet*", "claude-sonnet"),
    rule("claude-haiku*", "claude-haiku"),
    rule("gemini-2.5*", "gemini-2.5"),
    rule("gemini-*", "gemini"),
    rule("grok-*", "grok"),
];

const fn rule(pattern: &'static str, family: &'static str) -> ModelRule<ModelCapabilities> {
    ModelRule {
        pattern,
        capabilities: ModelCapabilities { family },
    }
}

/// Family of `model` for the replay compatibility key. Models without a rule form their own family.
pub fn model_family(model: &str) -> String {
    find_model_rule(MODEL_RULES, model).map_or_else(
        || model.trim().to_ascii_lowercase(),
        |capabilities| capabilities.family.to_owned(),
    )
}
