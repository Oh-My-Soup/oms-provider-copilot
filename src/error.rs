//! Error definitions for `oms-provider-copilot` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use oms_auth::AuthError;
use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, JsonErrorFormat, LogicalCallIdsExhausted, REDACTED_CREDENTIAL,
    ResponseFrameError, SseUtf8Error, UnresolvedContribution, WireCallIdConflict,
    scrub_error_label, scrub_error_message,
};
pub use oms_provider_support::{
    call_correlation::MalformedCorrelationKind, media::ImageEncodeError,
};
use oms_sdk::SdkError;
use thiserror::Error;

/// How GitHub Copilot OpenAI-compatible endpoints report errors in JSON responses and SSE frames.
pub(crate) const ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::CodeOrNumber).with_text_errors();

/// Typed errors produced by [`crate::CopilotProvider`], session token exchange, request encoding,
/// and SSE/JSON parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CopilotError {
    /// RFC-0001 B4: Provider batch contained duplicate, conflicting, or missing/empty native
    /// `id`/`call_id`s on host-owned function calls; rejected fail-closed prior to tool execution.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// RFC-0001 6-identity separation violation: request plan's `AuthorizationDomain` does not
    /// match the provider instance's pinned `AuthorizationDomain`.
    #[error("authorization domain mismatch: expected `{expected}`, got `{actual}`")]
    AuthorizationDomainMismatch { expected: String, actual: String },

    /// Invalid GitHub Enterprise hostname (e.g., plain HTTP, userinfo, traversal, IP literal, or
    /// malformed DNS label).
    #[error("invalid GitHub Enterprise host: {0}")]
    InvalidEnterpriseHost(String),

    /// Invalid or untrusted Copilot endpoint URL.
    #[error("invalid GitHub Copilot endpoint URL: {0}")]
    InvalidEndpointUrl(String),

    /// Rejected `cache_routing_key` (e.g., overlaps `secret_handle` or contains forbidden header
    /// control bytes).
    #[error("invalid Copilot cache routing key: {0}")]
    InvalidCacheRoutingKey(String),

    /// Invalid provider configuration or forbidden redirect policy.
    #[error("invalid GitHub Copilot provider config: {0}")]
    InvalidConfig(String),

    /// Short-lived Copilot session token exchange (`copilot_internal/v2/token`) failed.
    #[error("Copilot session token exchange failed{}: {message}", format_opt_status(*.status))]
    TokenExchangeFailed {
        status: Option<u16>,
        message: String,
    },

    /// Underlying `oms-auth` credential store or OAuth error (sanitized, non-secret).
    #[error("authentication error: {0}")]
    Auth(String),

    /// Checked non-wrapping `LogicalCallId` or `ConnectionEpoch` counter overflow.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// HTTP credential broker returned a non-2xx HTTP status code.
    #[error("Copilot HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
    },

    /// Copilot emitted an explicit error event or failed response payload.
    #[error("Copilot provider error (code={code:?}): {message}")]
    ProviderError {
        code: Option<String>,
        message: String,
    },

    /// Response payload or SSE byte stream was syntactically or semantically malformed.
    #[error("malformed Copilot response payload: {0}")]
    MalformedResponse(String),

    /// A prompt contribution of the plan has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Multimodal inline image validation, resolution, or wire encoding failure.
    #[error("image payload encoding failed: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl CopilotError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<AuthError> for CopilotError {
    fn from(error: AuthError) -> Self {
        Self::Auth(scrub_error_message(&error.to_string()))
    }
}

impl From<LogicalCallIdsExhausted> for CopilotError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<SseUtf8Error> for CopilotError {
    fn from(error: SseUtf8Error) -> Self {
        Self::MalformedResponse(error.to_string())
    }
}

impl From<WireCallIdConflict> for CopilotError {
    fn from(conflict: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            logical_call_ids: vec![conflict.logical_call_id],
            native_call_id: Some(scrub_error_label(conflict.call_id.as_str())),
            detail: conflict.to_string(),
        }
    }
}

impl From<ResponseFrameError> for CopilotError {
    fn from(error: ResponseFrameError) -> Self {
        match error {
            ResponseFrameError::Transport(sdk_err) => Self::Broker(sdk_err),
            ResponseFrameError::Utf8(utf8_err) => utf8_err.into(),
        }
    }
}

impl From<CopilotError> for SdkError {
    fn from(err: CopilotError) -> Self {
        match err {
            CopilotError::Broker(sdk_err) => sdk_err,
            CopilotError::Contract(contract_err) => Self::Contract(contract_err),
            CopilotError::InvalidConfig(msg)
            | CopilotError::InvalidEnterpriseHost(msg)
            | CopilotError::InvalidEndpointUrl(msg)
            | CopilotError::InvalidCacheRoutingKey(msg) => Self::InvalidArgument(msg),
            CopilotError::ImageEncode(ref image_err) => match image_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(image_err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::DigestMismatch(_) => {
                    Self::InvalidArgument(image_err.to_string())
                }
            },
            CopilotError::AuthorizationDomainMismatch { expected, actual } => {
                Self::CapabilityDenied(format!(
                    "authorization domain mismatch: expected `{expected}`, got `{actual}`"
                ))
            }
            CopilotError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

fn format_opt_status(status: Option<u16>) -> String {
    match status {
        Some(code) => format!(" (HTTP {code})"),
        None => String::new(),
    }
}

/// Defense-in-depth error scrubber redacting both generic credential patterns (via
/// [`oms_provider_support::scrub_error_message`]) and GitHub / Copilot token prefixes
/// (`gho_`, `ghu_`, `ghp_`, `ghs_`, `ghr_`, `github_pat_`, `tid=`).
pub(crate) fn scrub_copilot_error_text(raw: &str) -> String {
    let base = scrub_error_message(raw);
    let mut out = String::with_capacity(base.len());
    let mut remaining = base.as_str();

    while !remaining.is_empty() {
        let next_match = [
            "github_pat_",
            "gho_",
            "ghu_",
            "ghp_",
            "ghs_",
            "ghr_",
            "tid=",
        ]
        .into_iter()
        .filter_map(|prefix| remaining.find(prefix).map(|pos| (pos, prefix)))
        .min_by_key(|(pos, _)| *pos);

        let Some((pos, prefix)) = next_match else {
            out.push_str(remaining);
            break;
        };

        if let Some((head, tail)) = remaining.split_at_checked(pos) {
            out.push_str(head);
            out.push_str(REDACTED_CREDENTIAL);
            let after_prefix = tail.strip_prefix(prefix).unwrap_or(tail);
            let token_len = after_prefix
                .find(|ch: char| {
                    ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | '}' | ']' | ')' | ';')
                })
                .unwrap_or(after_prefix.len());
            remaining = after_prefix
                .split_at_checked(token_len)
                .map_or("", |(_, rest)| rest);
        } else {
            out.push_str(remaining);
            break;
        }
    }

    out
}
