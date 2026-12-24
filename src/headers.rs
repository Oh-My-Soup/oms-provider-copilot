//! GitHub Copilot required editor/plugin headers, billing-mode detection
//! (`individual | business | enterprise`), `X-Initiator: user | agent` inference, and
//! RFC-0001 6-identity separation.

use std::{collections::BTreeMap, fmt, str::FromStr};

use oms_contracts::{CanonicalMessage, ContentBlock, MessageRole, ProviderRequestPlan};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{config::PROVIDER_VERSION, error::CopilotError, host::CopilotHost};

/// Copilot CLI compatibility version mirrored in `User-Agent` and `Editor-Version`.
pub const COPILOT_CLI_VERSION: &str = "1.0.82";

/// Default Copilot `User-Agent` header value.
pub const COPILOT_USER_AGENT: &str = "copilot/1.0.82";

/// Default Copilot `Editor-Version` header value.
pub const COPILOT_EDITOR_VERSION: &str = "copilot/1.0.82";

/// Default Copilot `Editor-Plugin-Version` header value.
pub const COPILOT_EDITOR_PLUGIN_VERSION: &str = "oms-provider-copilot/0.1.0";

/// Chat-surface `Copilot-Integration-Id` default for personal and Business orgs.
pub const COPILOT_CHAT_INTEGRATION_ID: &str = "copilot-chat";

/// CLI-surface `Copilot-Integration-Id` used on Enterprise deployments and on chat-surface denial.
pub const COPILOT_CLI_INTEGRATION_ID: &str = "copilot-developer-cli";

/// Default `Copilot-Harness-Id` header value.
pub const COPILOT_HARNESS_ID: &str = "copilot-sdk";

/// Default `Openai-Intent` header value for agentic chat requests.
pub const COPILOT_OPENAI_INTENT: &str = "conversation-agent";

/// Copilot API version header sent ONLY to Copilot API inference endpoints (never `api.github.com`).
pub const COPILOT_API_VERSION: &str = "2026-08-01";

/// Maximum byte length for user-supplied header metadata tokens (`CS-37`).
const MAX_HEADER_TOKEN_BYTES: usize = 256;

/// Billing tier detected for a GitHub Copilot account (`individual | business | enterprise`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CopilotBillingMode {
    /// Personal Copilot Free / Pro / Pro+ subscription (`api.individual.githubcopilot.com`).
    #[default]
    Individual,
    /// GitHub Copilot Business seat (`api.business.githubcopilot.com`).
    Business,
    /// GitHub Copilot Enterprise seat or private GHE (`api.enterprise.githubcopilot.com` / `*.ghe.com`).
    Enterprise,
}

impl CopilotBillingMode {
    /// Canonical lowercase wire tag (`"individual"`, `"business"`, `"enterprise"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Individual => "individual",
            Self::Business => "business",
            Self::Enterprise => "enterprise",
        }
    }
}

impl fmt::Display for CopilotBillingMode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for CopilotBillingMode {
    type Err = CopilotError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "individual" | "free" | "pro" | "pro_plus" | "individual_pro" => Ok(Self::Individual),
            "business" => Ok(Self::Business),
            "enterprise" => Ok(Self::Enterprise),
            other => Err(CopilotError::InvalidConfig(format!(
                "unsupported Copilot billing mode `{other}`; expected individual, business, or enterprise"
            ))),
        }
    }
}

/// Billing and plan summary discovered from `/copilot_internal/v2/token` or `/copilot_internal/user`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CopilotAccountBilling {
    /// Detected plan billing tier (`individual | business | enterprise`).
    pub mode: CopilotBillingMode,
    /// Whether the account meters usage in AI credits (`token_based_billing`) rather than premium
    /// request quotas; `None` when omitted by the server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_based_billing: Option<bool>,
    /// Optional raw `sku` tag returned by `/copilot_internal/v2/token`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sku: Option<String>,
    /// Optional raw `copilot_plan` tag returned by `/copilot_internal/user`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copilot_plan: Option<String>,
}

/// Parse whether a `/copilot_internal/user` or `/copilot_internal/v2/token` JSON payload flags
/// usage-based (AI credit) metering (`token_based_billing`).
///
/// Mirrors upstream `readCopilotTokenBilling`: `true` wins across account-level and
/// `quota_snapshots.premium_interactions.token_based_billing`, then explicit `false`, else `None`.
pub fn read_token_based_billing(payload: &Value) -> Option<bool> {
    let top_level = payload.get("token_based_billing").and_then(Value::as_bool);
    let premium = payload
        .pointer("/quota_snapshots/premium_interactions/token_based_billing")
        .and_then(Value::as_bool);
    if top_level == Some(true) || premium == Some(true) {
        Some(true)
    } else if top_level == Some(false) || premium == Some(false) {
        Some(false)
    } else {
        None
    }
}

/// Detect [`CopilotBillingMode`] (`individual | business | enterprise`) from plan metadata,
/// session token SKU, advertised API endpoint hostname, and target [`CopilotHost`].
pub fn detect_billing_mode(
    copilot_plan: Option<&str>,
    sku: Option<&str>,
    api_endpoint: Option<&str>,
    host: &CopilotHost,
    individual_flag: Option<bool>,
    enterprise_flag: Option<bool>,
) -> CopilotBillingMode {
    if let Some(plan) = copilot_plan
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let lower = plan.to_ascii_lowercase();
        if lower.contains("enterprise") {
            return CopilotBillingMode::Enterprise;
        }
        if lower.contains("business") {
            return CopilotBillingMode::Business;
        }
        if lower.contains("individual") || lower.contains("free") || lower.contains("pro") {
            return CopilotBillingMode::Individual;
        }
    }

    if let Some(raw_sku) = sku.map(str::trim).filter(|value| !value.is_empty()) {
        let lower = raw_sku.to_ascii_lowercase();
        if lower.contains("enterprise") {
            return CopilotBillingMode::Enterprise;
        }
        if lower.contains("business") {
            return CopilotBillingMode::Business;
        }
        if lower.contains("individual")
            || lower.contains("free")
            || lower.contains("monthly")
            || lower.contains("yearly")
            || lower.contains("pro")
        {
            return CopilotBillingMode::Individual;
        }
    }

    if let Some(endpoint) = api_endpoint
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let lower = endpoint.to_ascii_lowercase();
        if lower.contains("api.enterprise.githubcopilot.com") || lower.contains("copilot-api.") {
            return CopilotBillingMode::Enterprise;
        }
        if lower.contains("api.business.githubcopilot.com") {
            return CopilotBillingMode::Business;
        }
        if lower.contains("api.individual.githubcopilot.com") {
            return CopilotBillingMode::Individual;
        }
    }

    if enterprise_flag == Some(true) || host.is_enterprise() {
        return CopilotBillingMode::Enterprise;
    }
    if individual_flag == Some(true) {
        return CopilotBillingMode::Individual;
    }

    CopilotBillingMode::Individual
}

/// Request initiator classification sent on Copilot's `X-Initiator` header (`user | agent`).
///
/// User-initiated turns bill a premium request on request-metered plans; agent-initiated
/// follow-ups (such as tool-result continuations) send `X-Initiator: agent` and incur zero
/// additional premium requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CopilotInitiator {
    /// Initiated directly by a human user prompt.
    #[default]
    User,
    /// Initiated autonomously by the agent loop (e.g., after tool execution or assistant follow-up).
    Agent,
}

impl CopilotInitiator {
    /// Canonical lowercase `X-Initiator` header value (`"user"` or `"agent"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Agent => "agent",
        }
    }

    /// Corresponding `X-Interaction-Type` header value (`"conversation-user"` or `"conversation-agent"`).
    pub const fn interaction_type(self) -> &'static str {
        match self {
            Self::User => "conversation-user",
            Self::Agent => "conversation-agent",
        }
    }
}

impl fmt::Display for CopilotInitiator {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for CopilotInitiator {
    type Err = CopilotError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "user" => Ok(Self::User),
            "agent" => Ok(Self::Agent),
            other => Err(CopilotError::InvalidConfig(format!(
                "invalid Copilot X-Initiator value `{other}`; expected `user` or `agent`"
            ))),
        }
    }
}

/// Infer whether the current Copilot request is `user`-initiated or `agent`-initiated from the
/// canonical transcript, faithfully following upstream `inferCopilotInitiator`:
///
/// - Empty transcript -> [`CopilotInitiator::User`].
/// - Last message role != [`MessageRole::User`] (e.g., `Tool`, `Assistant`, `System`, `Developer`)
///   -> [`CopilotInitiator::Agent`].
/// - Last message role == [`MessageRole::User`] whose last content block is
///   [`ContentBlock::ToolResult`] -> [`CopilotInitiator::Agent`].
/// - Otherwise -> [`CopilotInitiator::User`].
pub fn infer_copilot_initiator(messages: &[CanonicalMessage]) -> CopilotInitiator {
    let Some(last) = messages.last() else {
        return CopilotInitiator::User;
    };
    if last.role != MessageRole::User {
        return CopilotInitiator::Agent;
    }
    if matches!(last.content.last(), Some(ContentBlock::ToolResult(_))) {
        return CopilotInitiator::Agent;
    }
    CopilotInitiator::User
}

/// Parse an explicit `X-Initiator` override from a caller header map (case-insensitive).
pub fn parse_initiator_header_override(
    headers: &BTreeMap<String, String>,
) -> Option<CopilotInitiator> {
    let mut resolved = None;
    for (name, value) in headers {
        if !name.eq_ignore_ascii_case("x-initiator") {
            continue;
        }
        if let Ok(parsed) = CopilotInitiator::from_str(value) {
            resolved = Some(parsed);
        }
    }
    resolved
}

/// Estimate premium requests billed for a single Copilot turn.
///
/// Returns `None` on token-based (AI credit) accounts, `Some(0)` on agent-initiated turns, and
/// the effective multiplier (minimum `1` for free plans) on user-initiated turns.
pub fn estimate_premium_requests(
    initiator: CopilotInitiator,
    billing: &CopilotAccountBilling,
    premium_multiplier: Option<u32>,
    is_free_tier: bool,
) -> Option<u32> {
    if billing.token_based_billing == Some(true) {
        return None;
    }
    if initiator == CopilotInitiator::Agent {
        return Some(0);
    }
    let multiplier = premium_multiplier.unwrap_or(1);
    if is_free_tier && multiplier == 0 {
        Some(1)
    } else {
        Some(multiplier)
    }
}

/// Returns `true` when any message in the conversation contains a [`ContentBlock::ImageRef`].
pub fn has_copilot_vision_input(messages: &[CanonicalMessage]) -> bool {
    messages.iter().any(|message| {
        message
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::ImageRef { .. }))
    })
}

/// Validate and normalize a Copilot header metadata token (such as `Copilot-Integration-Id`,
/// `Editor-Version`, or `Editor-Plugin-Version`), rejecting empty values and CR/LF/NUL bytes.
pub fn validate_header_token(field: &'static str, raw: &str) -> Result<String, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_HEADER_TOKEN_BYTES {
        return Err(CopilotError::InvalidConfig(format!(
            "{field} must be 1..={MAX_HEADER_TOKEN_BYTES} bytes"
        )));
    }
    if trimmed
        .bytes()
        .any(|byte| byte == 0 || byte.is_ascii_control())
    {
        return Err(CopilotError::InvalidConfig(format!(
            "{field} must not contain control or NUL bytes"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate an explicit `Copilot-Integration-Id` override.
pub fn normalize_integration_id(raw: &str) -> Result<String, CopilotError> {
    validate_header_token("Copilot-Integration-Id", raw)
}

/// Resolve the effective `Copilot-Integration-Id` following upstream surface selection rules:
///
/// 1. Explicit caller override (never second-guessed).
/// 2. Learned working integration ID for this provider instance (from prior denial fallback).
/// 3. GitHub Enterprise host or Enterprise billing mode -> `"copilot-developer-cli"`.
/// 4. Personal / Business default -> `"copilot-chat"`.
pub fn resolve_integration_id(
    explicit_override: Option<&str>,
    cached_working: Option<&str>,
    billing_mode: CopilotBillingMode,
    host: &CopilotHost,
) -> Result<String, CopilotError> {
    if let Some(explicit) = explicit_override {
        return normalize_integration_id(explicit);
    }
    if let Some(cached) = cached_working {
        if let Ok(valid) = normalize_integration_id(cached) {
            return Ok(valid);
        }
    }
    if host.is_enterprise() || billing_mode == CopilotBillingMode::Enterprise {
        Ok(COPILOT_CLI_INTEGRATION_ID.to_owned())
    } else {
        Ok(COPILOT_CHAT_INTEGRATION_ID.to_owned())
    }
}

/// Resolved non-credential HTTP headers and routing metadata emitted for a Copilot API turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopilotResolvedHeaders {
    /// Lowercased non-credential HTTP headers (NEVER contains `authorization`).
    pub headers: BTreeMap<String, String>,
    /// Effective `X-Initiator` classification (`user` or `agent`).
    pub initiator: CopilotInitiator,
    /// Effective `Copilot-Integration-Id` header value.
    pub integration_id: String,
    /// Whether `Copilot-Vision-Request: true` was emitted.
    pub has_vision_input: bool,
}

/// Input parameters for [`build_copilot_headers`].
pub struct CopilotHeaderParams<'a> {
    pub plan: &'a ProviderRequestPlan,
    pub host: &'a CopilotHost,
    pub billing_mode: CopilotBillingMode,
    pub stream: bool,
    pub editor_version: &'a str,
    pub editor_plugin_version: &'a str,
    pub integration_id_override: Option<&'a str>,
    pub cached_integration_id: Option<&'a str>,
    pub initiator_override: Option<CopilotInitiator>,
    pub secret_handle_for_separation: Option<&'a str>,
}

/// Build the complete non-credential HTTP headers for a GitHub Copilot inference request.
///
/// Guarantees:
/// - Always emits required Copilot editor/plugin/integration headers (`user-agent`,
///   `editor-version`, `editor-plugin-version`, `copilot-integration-id`, `copilot-harness-id`,
///   `openai-intent`, `x-github-api-version`, `x-initiator`, `x-interaction-type`).
/// - Emits `copilot-vision-request: true` when and only when the conversation contains images.
/// - Enforces RFC-0001 6-identity separation for `plan.cache_routing_key` (rejects control bytes
///   and collisions with `secret_handle`).
/// - NEVER emits `authorization` (credential injection belongs exclusively to
///   [`oms_sdk::HttpCredentialBroker`]).
pub fn build_copilot_headers(
    params: &CopilotHeaderParams<'_>,
) -> Result<CopilotResolvedHeaders, CopilotError> {
    let editor_version = validate_header_token("Editor-Version", params.editor_version)?;
    let editor_plugin_version =
        validate_header_token("Editor-Plugin-Version", params.editor_plugin_version)?;
    let integration_id = resolve_integration_id(
        params.integration_id_override,
        params.cached_integration_id,
        params.billing_mode,
        params.host,
    )?;
    let initiator = params
        .initiator_override
        .unwrap_or_else(|| infer_copilot_initiator(&params.plan.messages));
    let has_vision_input = has_copilot_vision_input(&params.plan.messages);

    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    headers.insert(
        "accept".to_owned(),
        if params.stream {
            "text/event-stream, application/json".to_owned()
        } else {
            "application/json".to_owned()
        },
    );
    headers.insert("user-agent".to_owned(), COPILOT_USER_AGENT.to_owned());
    headers.insert("editor-version".to_owned(), editor_version);
    headers.insert("editor-plugin-version".to_owned(), editor_plugin_version);
    headers.insert("copilot-integration-id".to_owned(), integration_id.clone());
    headers.insert(
        "copilot-harness-id".to_owned(),
        COPILOT_HARNESS_ID.to_owned(),
    );
    headers.insert("openai-intent".to_owned(), COPILOT_OPENAI_INTENT.to_owned());
    headers.insert(
        "x-github-api-version".to_owned(),
        COPILOT_API_VERSION.to_owned(),
    );
    headers.insert("x-initiator".to_owned(), initiator.as_str().to_owned());
    headers.insert(
        "x-interaction-type".to_owned(),
        initiator.interaction_type().to_owned(),
    );
    if has_vision_input {
        headers.insert("copilot-vision-request".to_owned(), "true".to_owned());
    }

    if let Some(ref routing_key) = params.plan.cache_routing_key {
        let key_str = routing_key.as_str().trim();
        if key_str.is_empty() {
            return Err(CopilotError::InvalidCacheRoutingKey(
                "cache_routing_key must not be blank".to_owned(),
            ));
        }
        if key_str
            .bytes()
            .any(|byte| byte == b'\r' || byte == b'\n' || byte == 0)
        {
            return Err(CopilotError::InvalidCacheRoutingKey(
                "cache_routing_key contains forbidden HTTP header control bytes".to_owned(),
            ));
        }
        if params
            .secret_handle_for_separation
            .is_some_and(|handle| key_str == handle)
        {
            return Err(CopilotError::InvalidCacheRoutingKey(
                "cache_routing_key must be distinct from secret_handle (RFC-0001 6-identity separation)"
                    .to_owned(),
            ));
        }
        headers.insert("x-copilot-session-id".to_owned(), key_str.to_owned());
    }

    Ok(CopilotResolvedHeaders {
        headers,
        initiator,
        integration_id,
        has_vision_input,
    })
}

/// Build non-credential HTTP headers for GitHub REST endpoints (`/copilot_internal/v2/token` and
/// `/copilot_internal/user`).
///
/// Deliberately omits `X-GitHub-Api-Version: 2026-08-01` because GitHub REST endpoints validate
/// `X-GitHub-Api-Version` against REST vocabulary rather than Copilot CAPI versions.
pub fn build_github_token_exchange_headers(
    editor_version: &str,
    editor_plugin_version: &str,
) -> Result<BTreeMap<String, String>, CopilotError> {
    let valid_editor = validate_header_token("Editor-Version", editor_version)?;
    let valid_plugin = validate_header_token("Editor-Plugin-Version", editor_plugin_version)?;
    let mut headers = BTreeMap::new();
    headers.insert("accept".to_owned(), "application/json".to_owned());
    headers.insert("user-agent".to_owned(), COPILOT_USER_AGENT.to_owned());
    headers.insert("editor-version".to_owned(), valid_editor);
    headers.insert("editor-plugin-version".to_owned(), valid_plugin);
    headers.insert(
        "x-oms-provider".to_owned(),
        format!("oms-provider-copilot/{PROVIDER_VERSION}"),
    );
    Ok(headers)
}
