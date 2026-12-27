//! Error definitions for `oms-provider-copilot` (RFC-0001 §4.4 Slot 1, B4, B5, R19).

use std::time::Duration;

use oms_auth::AuthError;
use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, ErrorScrub, JsonErrorFormat, LogicalCallIdsExhausted, REDACTED_CREDENTIAL,
    ResponseFrameError, SseUtf8Error, StreamReceiverClosed, UnresolvedContribution,
    WireCallIdConflict, is_retryable_http_status, scrub_error_label, scrub_error_message,
};
pub use oms_provider_support::{
    call_correlation::MalformedCorrelationKind, media::ImageEncodeError,
};
use oms_sdk::SdkError;
use oms_security_runtime::ScopedHttpCredentialBroker;
use thiserror::Error;

/// Maximum prefix length scanned by the Copilot-specific error scrubber (`CS-37`, aligned with
/// `oms-provider-support`).
const MAX_COPILOT_ERROR_SCAN_BYTES: usize = 8 * 1024;

/// How GitHub Copilot OpenAI-compatible endpoints report errors in JSON responses and SSE frames.
pub(crate) const ERROR_FORMAT: JsonErrorFormat = JsonErrorFormat::new(ErrorCodeField::CodeOrNumber)
    .with_text_errors()
    .with_scrub(ErrorScrub {
        label: scrub_copilot_error_label,
        message: scrub_copilot_error_text,
        raw_body: scrub_copilot_raw_body_excerpt,
    });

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

    /// GitHub refused to exchange the login for a short-lived Copilot session token
    /// (`copilot_internal/v2/token`), or to describe its account.
    #[error("Copilot session token exchange failed (HTTP {status}): {message}")]
    TokenExchangeFailed {
        status: u16,
        message: String,
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// Underlying `oms-auth` credential store or OAuth error (sanitized, non-secret).
    #[error("authentication error: {0}")]
    Auth(String),

    /// Checked non-wrapping `LogicalCallId`, `ConnectionEpoch`, or session generation overflow.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// HTTP credential broker returned a non-2xx HTTP status code.
    #[error("Copilot HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
        retryable: bool,
        retry_after: Option<Duration>,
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
    pub(crate) fn is_transient_request_failure(&self) -> bool {
        if let Self::Broker(error) = self {
            return oms_provider_support::is_retryable_sdk_error(error);
        }

        matches!(
            self,
            Self::TokenExchangeFailed {
                retryable: true,
                ..
            }
        )
    }

    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<AuthError> for CopilotError {
    fn from(error: AuthError) -> Self {
        Self::Auth(scrub_copilot_error_text(&error.to_string()))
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
            native_call_id: Some(scrub_copilot_error_label(conflict.call_id.as_str())),
            detail: scrub_copilot_error_text(&conflict.to_string()),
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

impl From<StreamReceiverClosed> for CopilotError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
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
            CopilotError::HttpStatus {
                status,
                ref provider_code,
                ref body_excerpt,
                retryable,
                retry_after,
            } => {
                let context_overflow = status == 400
                    && is_copilot_context_overflow(provider_code.as_deref(), body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            CopilotError::ProviderError {
                ref code,
                ref message,
            } => {
                let context_overflow = is_copilot_context_overflow(code.as_deref(), message);
                let (status, retryable) = if context_overflow {
                    (400, false)
                } else {
                    copilot_provider_error_status_and_retryable(code.as_deref())
                };
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after: None,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            CopilotError::TokenExchangeFailed {
                status,
                retryable,
                retry_after,
                ..
            } => Self::ProviderRejected {
                status,
                retryable,
                retry_after,
                context_overflow: false,
                message: err.to_string(),
            },
            CopilotError::ImageEncode(ref image_err) => match image_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(image_err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. }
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
            CopilotError::MalformedNativeCorrelation { .. }
            | CopilotError::Auth(_)
            | CopilotError::IdOverflow(_)
            | CopilotError::MalformedResponse(_)
            | CopilotError::UnresolvedContribution(_)
            | CopilotError::Json(_) => Self::Internal(err.to_string()),
        }
    }
}

fn is_copilot_context_overflow(code: Option<&str>, message: &str) -> bool {
    let code_matches = code.is_some_and(|raw| {
        let trimmed = raw.trim();
        trimmed.eq_ignore_ascii_case("model_max_prompt_tokens_exceeded")
            || trimmed.eq_ignore_ascii_case("context_length_exceeded")
    });
    if code_matches {
        return true;
    }
    // A throttled request is worth a retry, also when its message is about a token limit.
    if copilot_provider_error_status_and_retryable(code).0 == 429 {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    lower.contains("model_max_prompt_tokens_exceeded")
        || lower.contains("context_length_exceeded")
        || lower.contains("maximum context length")
        || lower.contains("exceeds the token limit")
}

fn copilot_provider_error_status_and_retryable(code: Option<&str>) -> (u16, bool) {
    let Some(raw) = code.map(str::trim).filter(|text| !text.is_empty()) else {
        return (500, false);
    };
    if let Ok(status @ 400..=599) = raw.parse::<u16>() {
        return (status, is_retryable_http_status(status));
    }
    match raw.to_ascii_lowercase().as_str() {
        "model_max_prompt_tokens_exceeded"
        | "context_length_exceeded"
        | "invalid_request_error"
        | "invalid_value"
        | "model_not_supported"
        | "bad_request" => (400, false),
        "authentication_error" | "invalid_api_key" | "unauthorized" => (401, false),
        "permission_denied" | "forbidden" | "insufficient_quota" => (403, false),
        "not_found" | "model_not_found" | "previous_response_not_found" | "response_not_found" => {
            (404, false)
        }
        "timeout" | "request_timeout" => (408, true),
        "rate_limit_exceeded"
        | "too_many_requests"
        | "tokens_per_minute_limit_exceeded"
        | "requests_per_minute_limit_exceeded" => (429, true),
        "server_error" | "internal_error" | "internal_server_error" => (500, true),
        "service_unavailable" | "overloaded" | "overloaded_error" | "engine_overloaded_error" => {
            (503, true)
        }
        _ => (500, false),
    }
}

/// Defense-in-depth error scrubber redacting GitHub / Copilot credentials (`gho_`, `ghu_`,
/// `ghp_`, `ghs_`, `ghr_`, `github_pat_`, semicolon-delimited Copilot session tokens
/// `tid=...;...;hmac=...`, standalone `hmac=`/`"hmac":`, `Bearer <compound>`, and
/// `Authorization: token <tok>`) before delegating to [`oms_provider_support::scrub_error_message`].
pub(crate) fn scrub_copilot_error_text(raw: &str) -> String {
    let (bounded, was_cut) = bound_copilot_scan_prefix(raw, MAX_COPILOT_ERROR_SCAN_BYTES);
    let copilot_scrubbed = scrub_copilot_tokens(bounded);
    let mut out = scrub_error_message(&copilot_scrubbed);
    if was_cut && !out.ends_with("...") {
        out.push_str("...");
    }
    out
}

/// Defense-in-depth scrubber for short upstream error labels (error codes, tool names, native IDs).
pub(crate) fn scrub_copilot_error_label(raw: &str) -> String {
    let (bounded, was_cut) = bound_copilot_scan_prefix(raw, MAX_COPILOT_ERROR_SCAN_BYTES);
    let copilot_scrubbed = scrub_copilot_tokens(bounded);
    let mut out = scrub_error_label(&copilot_scrubbed);
    if was_cut && !out.ends_with("...") {
        out.push_str("...");
    }
    out
}

/// Scrub and bound a raw non-JSON HTTP error body.
pub(crate) fn scrub_copilot_raw_body_excerpt(body: &[u8]) -> String {
    let trimmed = body.trim_ascii_start();
    let exceeded = trimmed.len() > MAX_COPILOT_ERROR_SCAN_BYTES;
    let head = trimmed
        .get(..=MAX_COPILOT_ERROR_SCAN_BYTES)
        .unwrap_or(trimmed);
    let mut out = scrub_copilot_error_text(String::from_utf8_lossy(head).trim());
    if exceeded && !out.ends_with("...") {
        out.push_str("...");
    }
    out
}

/// Scrub any registered broker secret literals (plus Copilot/generic token patterns) out of
/// diagnostic fields on `error` when a [`ScopedHttpCredentialBroker`] is attached.
pub(crate) fn scrub_error_with_broker(
    error: CopilotError,
    broker: &ScopedHttpCredentialBroker,
) -> CopilotError {
    match error {
        CopilotError::HttpStatus {
            status,
            provider_code,
            body_excerpt,
            retryable,
            retry_after,
        } => CopilotError::HttpStatus {
            status,
            provider_code: provider_code
                .map(|code| scrub_copilot_error_label(&broker.scrub_diagnostic(&code))),
            body_excerpt: scrub_copilot_error_text(&broker.scrub_diagnostic(&body_excerpt)),
            retryable,
            retry_after,
        },
        CopilotError::ProviderError { code, message } => CopilotError::ProviderError {
            code: code.map(|raw| scrub_copilot_error_label(&broker.scrub_diagnostic(&raw))),
            message: scrub_copilot_error_text(&broker.scrub_diagnostic(&message)),
        },
        CopilotError::MalformedResponse(msg) => CopilotError::MalformedResponse(
            scrub_copilot_error_text(&broker.scrub_diagnostic(&msg)),
        ),
        CopilotError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            detail,
        } => CopilotError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id: native_call_id
                .map(|raw| scrub_copilot_error_label(&broker.scrub_diagnostic(&raw))),
            detail: scrub_copilot_error_text(&broker.scrub_diagnostic(&detail)),
        },
        CopilotError::TokenExchangeFailed {
            status,
            message,
            retryable,
            retry_after,
        } => CopilotError::TokenExchangeFailed {
            status,
            message: scrub_copilot_error_text(&broker.scrub_diagnostic(&message)),
            retryable,
            retry_after,
        },
        CopilotError::Auth(msg) => {
            CopilotError::Auth(scrub_copilot_error_text(&broker.scrub_diagnostic(&msg)))
        }
        CopilotError::Json(msg) => {
            CopilotError::Json(scrub_copilot_error_text(&broker.scrub_diagnostic(&msg)))
        }
        other => other,
    }
}

/// Cut `raw` at or below `max_bytes` without splitting a UTF-8 char or a Copilot token
/// (including semicolon-delimited `tid=...;...;hmac=...` segments).
fn bound_copilot_scan_prefix(raw: &str, max_bytes: usize) -> (&str, bool) {
    if raw.len() <= max_bytes {
        return (raw, false);
    }
    let bytes = raw.as_bytes();
    let is_bound_byte = |index: usize| {
        bytes
            .get(index)
            .is_some_and(|&byte| is_copilot_kv_value_byte(byte) || byte == b';')
    };
    let mut end = raw.floor_char_boundary(max_bytes);
    if is_bound_byte(end) {
        while end > 0 && is_bound_byte(end - 1) {
            end -= 1;
        }
    }
    (raw.get(..end).unwrap_or_default(), true)
}

fn is_copilot_kv_value_byte(byte: u8) -> bool {
    byte.is_ascii_graphic()
        && !matches!(
            byte,
            b'"' | b'\''
                | b','
                | b'{'
                | b'}'
                | b'['
                | b']'
                | b'('
                | b')'
                | b';'
                | b'&'
                | b'<'
                | b'>'
                | b'\\'
        )
}

const fn is_copilot_kv_key_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .get(..needle.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(needle))
}

fn skip_blanks(bytes: &[u8], start: usize) -> usize {
    let mut pos = start;
    while matches!(bytes.get(pos), Some(b' ' | b'\t')) {
        pos += 1;
    }
    pos
}

fn skip_quote(bytes: &[u8], start: usize) -> usize {
    let mut pos = start;
    while bytes.get(pos) == Some(&b'\\') {
        pos += 1;
    }
    if matches!(bytes.get(pos), Some(b'"' | b'\'')) {
        pos + 1
    } else {
        start
    }
}

fn scan_kv_value_end(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while bytes
        .get(end)
        .is_some_and(|&byte| is_copilot_kv_value_byte(byte))
    {
        end += 1;
    }
    end
}

fn trim_trailing_punctuation(bytes: &[u8], start: usize, mut end: usize) -> usize {
    while end > start && matches!(bytes.get(end - 1), Some(b'.' | b':')) {
        end -= 1;
    }
    end
}

/// Consume consecutive `;key=value` Copilot session token segments starting at `start`.
fn scan_semicolon_kv_continuation(bytes: &[u8], start: usize) -> usize {
    let mut cursor = start;
    while bytes.get(cursor) == Some(&b';') {
        let key_start = cursor + 1;
        let mut key_end = key_start;
        while bytes
            .get(key_end)
            .is_some_and(|&byte| is_copilot_kv_key_byte(byte))
        {
            key_end += 1;
        }
        if key_end == key_start || bytes.get(key_end) != Some(&b'=') {
            break;
        }
        cursor = scan_kv_value_end(bytes, key_end + 1);
    }
    cursor
}

/// Scan a potentially semicolon-delimited Copilot token value starting at `start`.
fn scan_compound_token_end(bytes: &[u8], start: usize) -> usize {
    let first_end = scan_kv_value_end(bytes, start);
    let compound_end = scan_semicolon_kv_continuation(bytes, first_end);
    trim_trailing_punctuation(bytes, start, compound_end)
}

/// Match `Authorization: token <tok>` or `Authorization: Bearer <tok>` (including semicolon-
/// delimited Copilot session tokens) and return the byte range of `<tok>`.
fn match_authorization_header_token(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const HEADER: &[u8] = b"authorization";
    if !starts_with_ignore_ascii_case(bytes.get(start..)?, HEADER) {
        return None;
    }
    let sep_pos = skip_blanks(bytes, skip_quote(bytes, start + HEADER.len()));
    if !matches!(bytes.get(sep_pos), Some(b':' | b'=')) {
        return None;
    }
    let scheme_start = skip_quote(bytes, skip_blanks(bytes, sep_pos + 1));
    let rest = bytes.get(scheme_start..)?;
    let scheme_len = if starts_with_ignore_ascii_case(rest, b"bearer") {
        6
    } else if starts_with_ignore_ascii_case(rest, b"token") {
        5
    } else {
        return None;
    };
    let scheme_end = scheme_start + scheme_len;
    let token_start = skip_blanks(bytes, scheme_end);
    let token_end = scan_compound_token_end(bytes, token_start);
    (token_start > scheme_end && token_end > token_start).then_some((token_start, token_end))
}

/// Match `Bearer <tok>` including semicolon-delimited Copilot tokens (`tid=...;...;hmac=...`)
/// and return the byte range of `<tok>`.
fn match_bearer_compound_token(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const SCHEME: &[u8] = b"bearer";
    if !starts_with_ignore_ascii_case(bytes.get(start..)?, SCHEME) {
        return None;
    }
    let scheme_end = start + SCHEME.len();
    let token_start = skip_blanks(bytes, scheme_end);
    let token_end = scan_compound_token_end(bytes, token_start);
    (token_start > scheme_end && token_end > token_start).then_some((token_start, token_end))
}

/// Match a Copilot session token starting with `tid=` through all trailing `;key=value` fields
/// (including `;hmac=<mac>`) and return the full byte range to replace.
fn match_copilot_tid_token(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const PREFIX: &[u8] = b"tid=";
    if !starts_with_ignore_ascii_case(bytes.get(start..)?, PREFIX) {
        return None;
    }
    let value_start = start + PREFIX.len();
    let token_end = scan_compound_token_end(bytes, value_start);
    (token_end > value_start).then_some((start, token_end))
}

/// Match standalone `hmac=<mac>` or JSON/header `"hmac": "<mac>"` and return the byte range of
/// `<mac>` so even partially truncated or split Copilot session tokens never leak their HMAC.
fn match_hmac_param(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const KEY: &[u8] = b"hmac";
    if !starts_with_ignore_ascii_case(bytes.get(start..)?, KEY) {
        return None;
    }
    let sep_pos = skip_blanks(bytes, skip_quote(bytes, start + KEY.len()));
    if !matches!(bytes.get(sep_pos), Some(b'=' | b':')) {
        return None;
    }
    let value_start = skip_quote(bytes, skip_blanks(bytes, sep_pos + 1));
    let value_end =
        trim_trailing_punctuation(bytes, value_start, scan_kv_value_end(bytes, value_start));
    (value_end > value_start).then_some((value_start, value_end))
}

/// Match GitHub OAuth / PAT token prefixes (`github_pat_`, `gho_`, `ghu_`, `ghp_`, `ghs_`, `ghr_`).
fn match_github_prefixed_token(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const PREFIXES: &[&[u8]] = &[b"github_pat_", b"gho_", b"ghu_", b"ghp_", b"ghs_", b"ghr_"];
    let rest = bytes.get(start..)?;
    let prefix = PREFIXES.iter().find(|prefix| rest.starts_with(prefix))?;
    let value_start = start + prefix.len();
    let value_end =
        trim_trailing_punctuation(bytes, value_start, scan_kv_value_end(bytes, value_start));
    (value_end > value_start).then_some((start, value_end))
}

/// Scrub GitHub OAuth tokens, semicolon-delimited Copilot session tokens (`tid=...;...;hmac=...`),
/// standalone `hmac=` values, `Bearer <compound>`, and `Authorization: token <tok>`.
fn scrub_copilot_tokens(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0;

    // `pos` only advances by whole UTF-8 chars or past ASCII bytes, so it stays on char boundaries.
    while let Some(ch) = input.get(pos..).and_then(|rest| rest.chars().next()) {
        let prev = pos
            .checked_sub(1)
            .and_then(|before| bytes.get(before))
            .copied();
        let at_prefix_boundary = prev.is_none_or(|byte| !byte.is_ascii_alphanumeric());
        let at_word_boundary = at_prefix_boundary && !matches!(prev, Some(b'_' | b'-'));

        let mut secret = None;
        if at_word_boundary {
            secret = match_authorization_header_token(bytes, pos)
                .or_else(|| match_bearer_compound_token(bytes, pos));
        }
        if secret.is_none() && at_prefix_boundary {
            secret = match_copilot_tid_token(bytes, pos)
                .or_else(|| match_hmac_param(bytes, pos))
                .or_else(|| match_github_prefixed_token(bytes, pos));
        }

        if let Some((secret_start, secret_end)) = secret {
            out.push_str(input.get(pos..secret_start).unwrap_or_default());
            out.push_str(REDACTED_CREDENTIAL);
            pos = secret_end;
        } else {
            out.push(ch);
            pos += ch.len_utf8();
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use oms_auth::AuthError;

    use super::{CopilotError, scrub_copilot_error_label, scrub_copilot_error_text};

    #[test]
    fn scrub_copilot_error_text_redacts_full_session_token_hmac_and_github_tokens() {
        let session_token = "tid=a1b2c3d4;ol=00;exp=1700000000;sku=copilot_for_business_seat;proxy-ep=proxy.business.githubcopilot.com;st=dotcom;chat=1;hmac=deadbeefcafebabe0123456789abcdef";
        let inputs = [
            format!("rejected token: {session_token}."),
            format!("Authorization: Bearer {session_token}"),
            format!("Bearer {session_token}"),
            "partial Bearer [REDACTED];exp=1700000000;hmac=deadbeefcafebabe0123456789abcdef"
                .to_owned(),
            r#"{"hmac": "deadbeefcafebabe0123456789abcdef"}"#.to_owned(),
            "Authorization: token legacy_opaque_secret_xyz".to_owned(),
            "gho_secret_oauth_1 ghu_secret_2 ghp_secret_3 ghs_secret_4 ghr_secret_5 github_pat_secret_6".to_owned(),
        ];

        for raw in &inputs {
            let scrubbed = scrub_copilot_error_text(raw);
            assert!(
                !scrubbed.contains("a1b2c3d4"),
                "leaked tid in `{scrubbed}` from `{raw}`"
            );
            assert!(
                !scrubbed.contains("deadbeefcafebabe0123456789abcdef"),
                "leaked hmac in `{scrubbed}` from `{raw}`"
            );
            assert!(
                !scrubbed.contains("legacy_opaque_secret_xyz"),
                "leaked Authorization token in `{scrubbed}` from `{raw}`"
            );
            for secret in [
                "gho_secret_oauth_1",
                "ghu_secret_2",
                "ghp_secret_3",
                "ghs_secret_4",
                "ghr_secret_5",
                "github_pat_secret_6",
            ] {
                assert!(
                    !scrubbed.contains(secret),
                    "leaked GitHub token `{secret}` in `{scrubbed}`"
                );
            }
        }

        // Preserve ordinary non-secret diagnostics and keep sentence clauses after `; `.
        assert_eq!(
            scrub_copilot_error_text("invalid tid=abc123; please retry"),
            "invalid [REDACTED]; please retry"
        );
        assert_eq!(
            scrub_copilot_error_text("model_not_supported: request_id=req_12345"),
            "model_not_supported: request_id=req_12345"
        );
        assert_eq!(scrub_copilot_error_label(session_token), "[REDACTED]");

        // Token straddling the 8 KiB scan limit is dropped whole rather than leaking a prefix.
        let huge = format!("{} {session_token}", "x ".repeat(4_090));
        let scrubbed_huge = scrub_copilot_error_text(&huge);
        assert!(!scrubbed_huge.contains("a1b2c3d4"));
        assert!(!scrubbed_huge.contains("deadbeefcafebabe"));
        assert!(scrubbed_huge.ends_with("..."));
    }

    #[test]
    fn auth_error_conversion_scrubs_copilot_session_hmac_and_github_tokens() {
        let auth_err = AuthError::OAuthHttp {
            status: Some(401),
            message: "rejected gho_secret_oauth_999 and Bearer tid=abc123;exp=1700000000;hmac=cafebabe9999".to_owned(),
        };
        let converted = CopilotError::from(auth_err);
        let rendered = format!("{converted} | {converted:?}");
        assert!(!rendered.contains("gho_secret_oauth_999"), "{rendered}");
        assert!(!rendered.contains("abc123"), "{rendered}");
        assert!(!rendered.contains("cafebabe9999"), "{rendered}");
    }
}
