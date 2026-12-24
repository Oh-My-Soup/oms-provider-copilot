//! GitHub Copilot SSE streaming and JSON response parser supporting both `/chat/completions`
//! and `/responses` wire dialects, chunk-safe multi-byte UTF-8 reassembly, streaming reasoning
//! (`reasoning_text`, `reasoning_content`, `reasoning`, Responses reasoning deltas), streamed
//! `tool_calls` with RFC-0001 B4 native call-ID correlation enforcement, usage accounting, and
//! refusal isolation.

use std::collections::BTreeSet;

use oms_contracts::{
    AuthorizationDomain, ConnectionEpoch, ContentDigest, ExecutionOwner, LogicalCallId,
    ProviderCallId, ProviderItemId, ProviderTurnResult, ReplayCompatibilityKey, TurnId,
};
pub use oms_provider_support::{
    ThinkingCallback, is_sse_response, parse_chat_token_usage as parse_token_usage,
};
use serde::{Deserialize, Serialize};

use crate::{
    config::CopilotApiDialect,
    headers::{CopilotBillingMode, CopilotInitiator},
};

mod chat;
mod finish;
mod responses;
mod stream;

pub(crate) use finish::StagedTurnOutcome;
pub(crate) use stream::{CopilotFrameParser, parse_copilot_body_staged};
pub use stream::{parse_copilot_body, parse_copilot_sse_chunks, parse_copilot_stream};

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s and ephemeral
/// [`oms_contracts::Continuation`]s during Copilot response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub dialect: CopilotApiDialect,
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    /// Injection IDs of the contributions that the server has after the request.
    pub delivered_injection_ids: BTreeSet<String>,
    pub authorization_domain: AuthorizationDomain,
    pub initiator: CopilotInitiator,
    pub billing_mode: CopilotBillingMode,
    pub integration_id: String,
    pub now_unix_ms: u64,
    pub continuation_ttl_ms: Option<u64>,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub provider_item_id: Option<ProviderItemId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Structured durable payload hashed to derive [`oms_contracts::ReplayAttachment::payload_ref`]
/// for GitHub Copilot turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotReplayPayload {
    pub response_id: Option<String>,
    pub dialect: CopilotApiDialect,
    pub authorization_domain: AuthorizationDomain,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub has_reasoning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_digest: Option<ContentDigest>,
    pub correlations: Vec<CopilotCallCorrelation>,
}

/// Enriched GitHub Copilot turn outcome exposing the canonical [`ProviderTurnResult`], effective
/// Copilot routing/billing metadata, and durable [`CopilotReplayPayload`].
#[derive(Debug, Clone, PartialEq)]
pub struct CopilotTurnOutcome {
    /// Canonical OMS v2 provider turn result.
    pub turn: ProviderTurnResult,
    /// Effective `X-Initiator` header value sent on this turn (`user | agent`).
    pub initiator: CopilotInitiator,
    /// Effective billing mode detected for this turn (`individual | business | enterprise`).
    pub billing_mode: CopilotBillingMode,
    /// Effective `Copilot-Integration-Id` surface that served this turn.
    pub integration_id: String,
    /// Durable replay payload whose SHA-256 digest matches the produced
    /// [`oms_contracts::ReplayAttachment`].
    pub replay_payload: Option<CopilotReplayPayload>,
}
