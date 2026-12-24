//! Configuration types for [`crate::CopilotProvider`] (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19, B5).

use std::{fmt, str::FromStr};

use oms_contracts::{
    AuthorizationDomain, ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey,
    SecretHandleId,
};
pub use oms_provider_support::{LogicalCallIdAllocator, RetryPolicy};
pub use oms_sdk::{
    AtomicEpochProvider, CancelSignal, Clock, EpochProvider, EpochSnapshot, FixedClock,
    StaticEpochProvider, SystemClock,
};
use serde::{Deserialize, Serialize};

use crate::{
    error::CopilotError,
    headers::{
        COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION, CopilotBillingMode,
        CopilotInitiator, normalize_integration_id, validate_header_token,
    },
    host::{CopilotHost, resolve_copilot_endpoint, validate_copilot_base_url_override},
    model_rules::model_family,
};

/// Stable provider identifier returned by [`oms_sdk::Provider::provider_id`].
pub const PROVIDER_ID: &str = "github-copilot";

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-copilot";

/// Package version of `oms-provider-copilot`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// Default Copilot model identifier used when `plan.model` is empty.
pub const DEFAULT_MODEL: &str = "gpt-4.1";

/// API family tag embedded in [`ReplayCompatibilityKey`] for `/chat/completions`.
pub const COPILOT_CHAT_COMPLETIONS_API_FAMILY: &str = "copilot_chat_completions";

/// API family tag embedded in [`ReplayCompatibilityKey`] for `/responses`.
pub const COPILOT_RESPONSES_API_FAMILY: &str = "copilot_responses";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "github-copilot-v1";

/// Default encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "copilot-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default ephemeral continuation TTL in milliseconds for Responses dialect (1 hour).
pub const DEFAULT_CONTINUATION_TTL_MS: u64 = 3_600_000;

/// Wire protocol dialect supported by GitHub Copilot inference endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum CopilotApiDialect {
    /// OpenAI-compatible Chat Completions (`/chat/completions`).
    #[default]
    ChatCompletions,
    /// OpenAI-compatible Responses API (`/responses`).
    Responses,
}

impl CopilotApiDialect {
    /// Canonical API family string embedded in [`ReplayCompatibilityKey`].
    pub const fn api_family(self) -> &'static str {
        match self {
            Self::ChatCompletions => COPILOT_CHAT_COMPLETIONS_API_FAMILY,
            Self::Responses => COPILOT_RESPONSES_API_FAMILY,
        }
    }
}

impl fmt::Display for CopilotApiDialect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChatCompletions => formatter.write_str("chat_completions"),
            Self::Responses => formatter.write_str("responses"),
        }
    }
}

/// Reasoning effort hint forwarded on reasoning-capable Copilot models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CopilotReasoningEffort {
    Low,
    Medium,
    High,
}

impl CopilotReasoningEffort {
    /// Canonical wire value (`"low"`, `"medium"`, `"high"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

impl fmt::Display for CopilotReasoningEffort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for CopilotReasoningEffort {
    type Err = CopilotError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => Err(CopilotError::InvalidConfig(format!(
                "unsupported Copilot reasoning_effort `{other}`; expected `low`, `medium`, or `high`"
            ))),
        }
    }
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde `default` for an `Option<u64>` field must return the field type"
)]
const fn default_continuation_ttl_ms() -> Option<u64> {
    Some(DEFAULT_CONTINUATION_TTL_MS)
}

const fn default_true() -> bool {
    true
}

fn default_editor_version() -> String {
    COPILOT_EDITOR_VERSION.to_owned()
}

fn default_editor_plugin_version() -> String {
    COPILOT_EDITOR_PLUGIN_VERSION.to_owned()
}

/// Configuration for [`crate::CopilotProvider`].
///
/// Security guarantees (`R19`, `CS-54`, `CS-56`):
/// - NEVER holds raw GitHub OAuth tokens or Copilot session tokens.
/// - Holds at most an optional opaque [`SecretHandleId`] (redacted as `"<REDACTED>"` in
///   [`fmt::Debug`]) for static brokered mode, or `None` when managed dynamically by
///   [`crate::CopilotSessionManager`].
/// - Defaults to [`RedirectPolicy::DenyAll`] and enforces strict [`CopilotHost`] validation.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotConfig {
    /// Target GitHub deployment (`Public` `github.com` or validated `Enterprise`).
    #[serde(default)]
    pub host: CopilotHost,
    /// Optional validated Copilot inference API base URL override (e.g., plan-specific
    /// `https://api.business.githubcopilot.com` or loopback test server).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_base_url_override: Option<String>,
    /// Wire protocol dialect (`ChatCompletions` or `Responses`).
    #[serde(default)]
    pub dialect: CopilotApiDialect,
    /// Default model identifier used when `plan.model` is empty.
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`] and broker `CredentialScope`.
    pub account_affinity: ProviderAccountAffinity,
    /// Optional static opaque broker secret handle (redacted in `Debug`; `None` when using
    /// [`crate::CopilotSessionManager`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_handle: Option<SecretHandleId>,
    /// Optional explicit or pre-discovered billing mode (`individual | business | enterprise`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub billing_mode: Option<CopilotBillingMode>,
    /// Optional explicit `token_based_billing` flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_based_billing: Option<bool>,
    /// Optional explicit `Copilot-Integration-Id` header override (disables automatic fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integration_id_override: Option<String>,
    /// Optional explicit `X-Initiator` override (`user | agent`); inferred per turn when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initiator_override: Option<CopilotInitiator>,
    /// Copilot `Editor-Version` header value.
    #[serde(default = "default_editor_version")]
    pub editor_version: String,
    /// Copilot `Editor-Plugin-Version` header value.
    #[serde(default = "default_editor_plugin_version")]
    pub editor_plugin_version: String,
    /// Optional pinned [`AuthorizationDomain`]; when set, requests from any other domain are
    /// rejected fail-closed with [`CopilotError::AuthorizationDomainMismatch`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_domain: Option<AuthorizationDomain>,
    /// Optional reasoning effort hint for reasoning-capable models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<CopilotReasoningEffort>,
    /// Strip historical reasoning blocks when replaying prior assistant turns (default `true`).
    #[serde(default = "default_true")]
    pub strip_thinking_history: bool,
    /// Compatibility class scoped into [`ReplayCompatibilityKey`].
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional explicit output token ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system instructions override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional TTL in milliseconds for ephemeral [`oms_contracts::Continuation`] handles under
    /// [`CopilotApiDialect::Responses`].
    #[serde(default = "default_continuation_ttl_ms")]
    pub continuation_ttl_ms: Option<u64>,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Whether to include `"stream_options": { "include_usage": true }` for Chat Completions.
    #[serde(default = "default_true")]
    pub include_stream_usage: bool,
    /// Bounded pre-delta transient HTTP and empty-completion retry policy (`R9`, `R13`, `CS-37`).
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

#[expect(
    clippy::missing_fields_in_debug,
    reason = "`instructions_override` holds prompt text and is left out of Debug output"
)]
impl fmt::Debug for CopilotConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopilotConfig")
            .field("host", &self.host)
            .field("api_base_url_override", &self.api_base_url_override)
            .field("dialect", &self.dialect)
            .field("model", &self.model)
            .field("account_affinity", &self.account_affinity)
            .field(
                "secret_handle",
                &self.secret_handle.as_ref().map(|_| "<REDACTED>"),
            )
            .field("billing_mode", &self.billing_mode)
            .field("token_based_billing", &self.token_based_billing)
            .field("integration_id_override", &self.integration_id_override)
            .field("initiator_override", &self.initiator_override)
            .field("editor_version", &self.editor_version)
            .field("editor_plugin_version", &self.editor_plugin_version)
            .field("authorization_domain", &self.authorization_domain)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("strip_thinking_history", &self.strip_thinking_history)
            .field("compat_class", &self.compat_class)
            .field("encoding_rev", &self.encoding_rev)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("redirect_policy", &self.redirect_policy)
            .field("timeout_ms", &self.timeout_ms)
            .field("continuation_ttl_ms", &self.continuation_ttl_ms)
            .field("stream", &self.stream)
            .field("include_stream_usage", &self.include_stream_usage)
            .field("retry_policy", &self.retry_policy)
            .finish()
    }
}

impl CopilotConfig {
    /// Construct a configuration for static pre-brokered mode (caller provides an opaque
    /// [`SecretHandleId`] registered in the host broker).
    pub fn new(
        host: CopilotHost,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        let mut config = Self::for_session_manager(host, model, account_affinity);
        config.secret_handle = Some(secret_handle);
        config
    }

    /// Construct a configuration for dynamic session-managed mode where
    /// [`crate::CopilotSessionManager`] mints, caches, rotates, and revokes short-lived brokered
    /// session handles automatically.
    pub fn for_session_manager(
        host: CopilotHost,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
    ) -> Self {
        Self {
            host,
            api_base_url_override: None,
            dialect: CopilotApiDialect::ChatCompletions,
            model: model.into(),
            account_affinity,
            secret_handle: None,
            billing_mode: None,
            token_based_billing: None,
            integration_id_override: None,
            initiator_override: None,
            editor_version: default_editor_version(),
            editor_plugin_version: default_editor_plugin_version(),
            authorization_domain: None,
            reasoning_effort: None,
            strip_thinking_history: true,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            include_stream_usage: true,
            retry_policy: RetryPolicy::default(),
        }
    }

    /// Resolve the effective Copilot inference API base URL.
    pub fn resolved_api_base_url(&self) -> Result<String, CopilotError> {
        if let Some(ref raw_override) = self.api_base_url_override {
            return validate_copilot_base_url_override(raw_override);
        }
        Ok(self.host.default_copilot_api_base_url())
    }

    /// Resolve the full target endpoint URL (`/chat/completions` or `/responses`).
    pub fn resolved_endpoint_url(&self) -> Result<String, CopilotError> {
        let base = self.resolved_api_base_url()?;
        Ok(resolve_copilot_endpoint(&base, self.dialect))
    }

    /// Effective fallback billing mode when no live session lease has reported one yet.
    pub fn effective_billing_mode(&self) -> CopilotBillingMode {
        if let Some(mode) = self.billing_mode {
            return mode;
        }
        if self.host.is_enterprise() {
            return CopilotBillingMode::Enterprise;
        }
        if let Some(ref base) = self.api_base_url_override {
            let lower = base.to_ascii_lowercase();
            if lower.contains("api.enterprise.githubcopilot.com") || lower.contains("copilot-api.")
            {
                return CopilotBillingMode::Enterprise;
            }
            if lower.contains("api.business.githubcopilot.com") {
                return CopilotBillingMode::Business;
            }
        }
        CopilotBillingMode::Individual
    }

    pub fn with_api_base_url_override(mut self, base_url: impl Into<String>) -> Self {
        self.api_base_url_override = Some(base_url.into());
        self
    }

    pub const fn with_dialect(mut self, dialect: CopilotApiDialect) -> Self {
        self.dialect = dialect;
        self
    }

    pub const fn with_billing_mode(mut self, mode: CopilotBillingMode) -> Self {
        self.billing_mode = Some(mode);
        self
    }

    pub const fn with_token_based_billing(mut self, token_based: bool) -> Self {
        self.token_based_billing = Some(token_based);
        self
    }

    pub fn with_integration_id_override(mut self, integration_id: impl Into<String>) -> Self {
        self.integration_id_override = Some(integration_id.into());
        self
    }

    pub const fn with_initiator_override(mut self, initiator: CopilotInitiator) -> Self {
        self.initiator_override = Some(initiator);
        self
    }

    pub fn with_editor_version(mut self, version: impl Into<String>) -> Self {
        self.editor_version = version.into();
        self
    }

    pub fn with_editor_plugin_version(mut self, version: impl Into<String>) -> Self {
        self.editor_plugin_version = version.into();
        self
    }

    pub fn with_authorization_domain(mut self, domain: AuthorizationDomain) -> Self {
        self.authorization_domain = Some(domain);
        self
    }

    pub const fn with_reasoning_effort(mut self, effort: CopilotReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub const fn with_strip_thinking_history(mut self, strip: bool) -> Self {
        self.strip_thinking_history = strip;
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub const fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub const fn with_continuation_ttl_ms(mut self, ttl_ms: Option<u64>) -> Self {
        self.continuation_ttl_ms = ttl_ms;
        self
    }

    pub const fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub const fn with_include_stream_usage(mut self, include: bool) -> Self {
        self.include_stream_usage = include;
        self
    }

    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), CopilotError> {
        let _ = self.resolved_endpoint_url()?;
        if self.model.trim().is_empty() {
            return Err(CopilotError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.compat_class.trim().is_empty() {
            return Err(CopilotError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(CopilotError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(CopilotError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        let _ = validate_header_token("Editor-Version", &self.editor_version)?;
        let _ = validate_header_token("Editor-Plugin-Version", &self.editor_plugin_version)?;
        if let Some(ref integration_id) = self.integration_id_override {
            let _ = normalize_integration_id(integration_id)?;
        }
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(CopilotError::InvalidConfig(
                    "GitHub Copilot provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the [`ReplayCompatibilityKey`] scoped to `authorization_domain` and the default
    /// configured model.
    pub fn compatibility_key_for(
        &self,
        authorization_domain: &AuthorizationDomain,
    ) -> Result<ReplayCompatibilityKey, CopilotError> {
        self.compatibility_key_for_model(authorization_domain, &self.model, None)
    }

    /// Derive the [`ReplayCompatibilityKey`] for a specific `model` and optional resolved API
    /// base URL (e.g., from an active [`crate::CopilotSessionLease`]).
    pub fn compatibility_key_for_model(
        &self,
        authorization_domain: &AuthorizationDomain,
        model: &str,
        api_base_url_override: Option<&str>,
    ) -> Result<ReplayCompatibilityKey, CopilotError> {
        let base = match api_base_url_override {
            Some(url) => validate_copilot_base_url_override(url)?,
            None => self.resolved_api_base_url()?,
        };
        let endpoint = resolve_copilot_endpoint(&base, self.dialect);
        Ok(ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: self.dialect.api_family().to_owned(),
            endpoint,
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}:{}", self.compat_class, model_family(model)),
            encoding_rev: format!(
                "{}:domain={}",
                self.encoding_rev,
                authorization_domain.as_str()
            ),
        })
    }
}
