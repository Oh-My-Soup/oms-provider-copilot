//! `oms-provider-copilot` — Opt-in GitHub Copilot Provider for OMS v2 (Slot 1, `[P0-05]`,
//! RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **GitHub Device-Code OAuth & Short-Lived Session Token Exchange (`copilot_internal/v2/token`)**:
//!   Integrates directly with [`oms_auth`] and [`oms_security_runtime::ScopedHttpCredentialBroker`]
//!   with expiry-aware single-flight auto-refresh, temporary auto-revoked exchange handles, and
//!   **ZERO** raw tokens stored in provider structs, cached leases, or [`std::fmt::Debug`] output.
//! - **Public GitHub & Validated GitHub Enterprise**: Supports `github.com` and `enterprise_host`
//!   deployments with fail-closed HTTPS/host validation (rejecting `http://`, userinfo, path
//!   traversal, queries, fragments, non-443 ports, IP literals, and localhost).
//! - **Copilot Headers & Billing-Mode Routing**: Emits required Copilot editor/plugin/integration
//!   headers, detects `individual | business | enterprise` billing modes and `token_based_billing`,
//!   infers `X-Initiator: user | agent` (`X-Interaction-Type: conversation-user | conversation-agent`),
//!   sets `Copilot-Vision-Request: true` on multimodal turns, and performs one-shot
//!   `copilot-chat` <-> `copilot-developer-cli` fallback on identity denial.
//! - **Dual OpenAI-Compatible Dialects**: Supports streaming SSE and JSON fallback for both
//!   `/chat/completions` and `/responses` with RFC-0001 B4 native call-ID correlation and refusal
//!   isolation.
//! - **Wave 0 Parity**: Pre-delta transient HTTP and empty-completion retry via
//!   `oms_provider_support::run_pre_delta_turn`, bounded multimodal `ImageRef` encoding, and
//!   [`oms_sdk::Provider::stream_turn_with_options`] (`ModelRequestOptions`). Missing,
//!   unsupported, and over-budget images degrade to named text placeholders; only a missing or
//!   mismatched content digest is an error.

#![forbid(unsafe_code)]

pub mod auth;
pub mod config;
pub mod encode;
pub mod error;
pub mod headers;
pub mod host;
pub mod model_rules;
pub mod parse;
pub mod provider;

pub use auth::{
    CopilotAccountInfo, CopilotSessionLease, CopilotSessionManager,
    DEFAULT_SESSION_REFRESH_SKEW_MS, HARD_MAX_SESSION_TTL_MS, complete_copilot_device_login,
    copilot_oauth_descriptor, login_copilot_device_code, parse_copilot_user_account_info,
    start_copilot_device_login,
};
pub use config::{
    AtomicEpochProvider, COPILOT_CHAT_COMPLETIONS_API_FAMILY, COPILOT_RESPONSES_API_FAMILY,
    CancelSignal, Clock, CopilotApiDialect, CopilotConfig, CopilotReasoningEffort,
    DEFAULT_COMPAT_CLASS, DEFAULT_CONTINUATION_TTL_MS, DEFAULT_ENCODING_REV, DEFAULT_MODEL,
    DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator,
    PROVIDER_ID, PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, StaticEpochProvider,
    SystemClock,
};
pub use encode::{
    COPILOT_MAX_IMAGE_BYTES, COPILOT_MAX_REQUEST_IMAGE_BASE64_BYTES, COPILOT_MAX_REQUEST_IMAGES,
    ContributionResolver, EncodeOptions, EncodedCopilotRequest, EncodedImageBlock, FallbackReason,
    ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryContributionResolver, InMemoryImagePayloadResolver, RequestReplayStrategy,
    compute_projection_digest, effective_model, encode_chat_tool_descriptor,
    encode_copilot_request, encode_copilot_request_with_options, encode_responses_tool_descriptor,
    encode_tool_outcome, validate_authorization_domain,
};
pub use error::{CopilotError, MalformedCorrelationKind};
pub use headers::{
    COPILOT_API_VERSION, COPILOT_CHAT_INTEGRATION_ID, COPILOT_CLI_INTEGRATION_ID,
    COPILOT_CLI_VERSION, COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION, COPILOT_HARNESS_ID,
    COPILOT_OPENAI_INTENT, COPILOT_USER_AGENT, CopilotAccountBilling, CopilotBillingMode,
    CopilotHeaderParams, CopilotInitiator, CopilotResolvedHeaders, build_copilot_headers,
    build_github_token_exchange_headers, detect_billing_mode, estimate_premium_requests,
    has_copilot_vision_input, infer_copilot_initiator, normalize_integration_id,
    parse_initiator_header_override, read_token_based_billing, resolve_integration_id,
    validate_header_token,
};
pub use host::{
    COPILOT_BUSINESS_API_BASE_URL, COPILOT_CLI_OAUTH_CLIENT_ID, COPILOT_ENTERPRISE_API_BASE_URL,
    COPILOT_INDIVIDUAL_API_BASE_URL, COPILOT_OAUTH_SCOPE, COPILOT_PUBLIC_API_BASE_URL,
    COPILOT_TOKEN_EXCHANGE_PATH, COPILOT_USER_ACCOUNT_PATH, CopilotEndpoints, CopilotHost,
    EnterpriseHost, GITHUB_PUBLIC_API_BASE_URL, GITHUB_PUBLIC_HOST, OPENCODE_OAUTH_CLIENT_ID,
    is_githubcopilot_host, is_public_github_host, resolve_copilot_endpoint,
    validate_copilot_base_url_override,
};
pub use model_rules::{ModelCapabilities, model_family};
pub use oms_contracts::ProviderEvent as ProviderStreamEvent;
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    CopilotCallCorrelation, CopilotReplayPayload, CopilotTurnOutcome, ParseContext,
    ThinkingCallback, is_sse_response, parse_copilot_body, parse_copilot_sse_chunks,
    parse_copilot_stream, parse_token_usage,
};
pub use provider::{
    CopilotProvider, is_continuation_expired_http_error, is_copilot_identity_denial,
};
