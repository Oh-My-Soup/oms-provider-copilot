//! Request options, Copilot headers, projection digest, and entry points for both dialects.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use oms_contracts::{
    BlobRef, ConnectionEpoch, ContentDigest, ModelRequestOptions, ProviderRequestPlan,
    ReplayCompatibilityKey, ServiceTier,
};
use oms_provider_support::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadResolver, full_history_call_ids,
    native_call_ids, resolve_and_encode_image_ref, resolve_request_contributions,
    scrub_error_label,
};
use oms_sdk::ContributionResolver;
use serde_json::{Value, json};

use super::{
    chat::encode_chat_completions_body,
    continuation::{ContinuationEval, evaluate_continuation},
    responses::{ResponsesInput, encode_responses_body},
};
use crate::{
    config::{CopilotApiDialect, CopilotConfig},
    error::CopilotError,
    headers::{CopilotBillingMode, CopilotHeaderParams, CopilotInitiator, build_copilot_headers},
    host::{resolve_copilot_endpoint, validate_copilot_base_url_override},
};

/// Options controlling GitHub Copilot request encoding.
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    /// Optional resolver for multimodal [`oms_contracts::ContentBlock::ImageRef`] payloads.
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    /// Optional Wave 0 model request options (`SamplingParams`, `ServiceTier`, `CacheRetention`).
    pub model_options: Option<&'a ModelRequestOptions>,
    /// Send the full canonical history even if the plan carries a valid continuation.
    pub force_full_history_fallback: bool,
    /// Optional runtime API base URL resolved from [`crate::CopilotSessionLease`].
    pub api_base_url_override: Option<&'a str>,
    /// Optional runtime billing mode detected from [`crate::CopilotSessionLease`].
    pub billing_mode_override: Option<CopilotBillingMode>,
    /// Optional learned working `Copilot-Integration-Id` from prior surface fallback.
    pub cached_integration_id: Option<&'a str>,
    /// Active opaque secret handle identifier checked against `cache_routing_key` for RFC-0001
    /// 6-identity separation.
    pub active_secret_handle: Option<&'a str>,
}

impl<'a> EncodeOptions<'a> {
    /// Create default [`EncodeOptions`] at timestamp `now_unix_ms`.
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
            image_resolver: None,
            model_options: None,
            force_full_history_fallback: false,
            api_base_url_override: None,
            billing_mode_override: None,
            cached_integration_id: None,
            active_secret_handle: None,
        }
    }

    pub const fn with_connection_epoch(mut self, epoch: ConnectionEpoch) -> Self {
        self.expected_connection_epoch = Some(epoch);
        self
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an [`ImagePayloadResolver`] used to resolve and base64-encode canonical
    /// [`oms_contracts::ContentBlock::ImageRef`] blocks into native OpenAI/Copilot wire blocks.
    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Attach Wave 0 [`ModelRequestOptions`] (`SamplingParams`, `ServiceTier`, `CacheRetention`).
    pub const fn with_model_options(mut self, model_options: &'a ModelRequestOptions) -> Self {
        self.model_options = Some(model_options);
        self
    }

    pub const fn with_force_full_history_fallback(mut self, force: bool) -> Self {
        self.force_full_history_fallback = force;
        self
    }

    pub const fn with_api_base_url_override(mut self, api_base_url: &'a str) -> Self {
        self.api_base_url_override = Some(api_base_url);
        self
    }

    pub const fn with_billing_mode_override(mut self, billing_mode: CopilotBillingMode) -> Self {
        self.billing_mode_override = Some(billing_mode);
        self
    }

    pub const fn with_cached_integration_id(mut self, integration_id: &'a str) -> Self {
        self.cached_integration_id = Some(integration_id);
        self
    }

    pub const fn with_active_secret_handle(mut self, secret_handle: &'a str) -> Self {
        self.active_secret_handle = Some(secret_handle);
        self
    }
}

/// Format an explicit text placeholder when an inline image cannot be encoded.
pub(super) fn image_placeholder_text(blob_ref: &BlobRef, media_type: &str) -> String {
    format!("[image_ref: {} {blob_ref}]", scrub_error_label(media_type))
}

/// Validate and resolve a canonical [`oms_contracts::ContentBlock::ImageRef`] into an inline
/// image wire block, degrading missing payloads, unsupported media types, empty payloads, and
/// oversized payloads (>20 MiB) to `Ok(None)` so encoders emit an explicit text placeholder
/// instead of wedging subsequent turns of the session.
///
/// Integrity failures ([`ImageEncodeError::NotContentAddressed`] and
/// [`ImageEncodeError::DigestMismatch`]) remain fail-closed errors (`CS-34`).
pub(super) fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<Option<EncodedImageBlock>, CopilotError> {
    if blob_ref.sha256_digest()?.is_none() {
        return Err(CopilotError::ImageEncode(
            ImageEncodeError::NotContentAddressed {
                blob_ref: blob_ref.clone(),
            },
        ));
    }
    let Some(resolver) = image_resolver else {
        return Ok(None);
    };
    match resolve_and_encode_image_ref(blob_ref, media_type, resolver, None) {
        Ok(encoded) => Ok(Some(encoded)),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. },
        ) => Ok(None),
        Err(
            err @ (ImageEncodeError::DigestMismatch(_)
            | ImageEncodeError::NotContentAddressed { .. }),
        ) => Err(CopilotError::ImageEncode(err)),
    }
}

/// Map a Wave 0 [`ServiceTier`] hint to the OpenAI-compatible `service_tier` wire token.
pub(super) const fn wire_service_tier(tier: ServiceTier) -> Option<&'static str> {
    match tier {
        ServiceTier::Fast | ServiceTier::UltraFast => Some("priority"),
        ServiceTier::Slow => Some("flex"),
        ServiceTier::Default => None,
    }
}

/// Selected replay strategy for an encoded Copilot request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestReplayStrategy {
    /// Incremental Responses continuation using `previous_response_id` + delta items only.
    Continuation,
    /// Full canonical transcript replay.
    FullCanonicalReplay { reason: FallbackReason },
}

/// Reason why full canonical replay was selected instead of Responses continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    ChatCompletionsDialect,
    NoContinuation,
    MissingPreviousResponseId,
    Expired,
    ConnectionEpochMismatch,
    UnknownContributions,
    AcknowledgedPrefixMismatch,
    ProjectionDigestMismatch,
    EmptyDelta,
    StaleTurnLag,
    MissingNativeCallId,
    ResponseLost,
}

/// Output of [`encode_copilot_request`] / [`encode_copilot_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedCopilotRequest {
    /// Resolved target endpoint URL (`/chat/completions` or `/responses`).
    pub endpoint_url: String,
    /// Wire dialect used for encoding.
    pub dialect: CopilotApiDialect,
    /// Serialized OpenAI-compatible JSON request body.
    pub body: Value,
    /// Non-credential Copilot request headers (NEVER includes `authorization`).
    pub headers: BTreeMap<String, String>,
    /// Effective `X-Initiator` classification (`user` or `agent`).
    pub initiator: CopilotInitiator,
    /// Effective `Copilot-Integration-Id` header value.
    pub integration_id: String,
    /// Effective billing mode (`individual | business | enterprise`).
    pub billing_mode: CopilotBillingMode,
    /// Whether `Copilot-Vision-Request: true` was attached.
    pub has_vision_input: bool,
    /// Selected replay strategy.
    pub strategy: RequestReplayStrategy,
    /// Projection digest covering all canonical messages in `plan.messages` scoped to
    /// `plan.authorization_domain`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection to `plan.authorization_domain`.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Injection IDs of prompt contributions delivered to the server after this request.
    pub delivered_injection_ids: BTreeSet<String>,
}

/// Resolve the effective Copilot model name (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(config: &'a CopilotConfig, plan: &'a ProviderRequestPlan) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Enforce RFC-0001 6-identity separation between `config.authorization_domain` (if pinned)
/// and `plan.authorization_domain`.
pub fn validate_authorization_domain(
    config: &CopilotConfig,
    plan: &ProviderRequestPlan,
) -> Result<(), CopilotError> {
    if let Some(ref pinned) = config.authorization_domain {
        if pinned != &plan.authorization_domain {
            return Err(CopilotError::AuthorizationDomainMismatch {
                expected: pinned.as_str().to_owned(),
                actual: plan.authorization_domain.as_str().to_owned(),
            });
        }
    }
    Ok(())
}

/// Deterministically compute the projection digest for `covered_entries` under [`CopilotConfig`],
/// explicitly binding `plan.authorization_domain` so continuations and attachments cannot cross
/// distinct authorization domains.
pub fn compute_projection_digest(
    config: &CopilotConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
    api_base_url_override: Option<&str>,
) -> Result<ContentDigest, CopilotError> {
    Ok(oms_provider_support::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for_model(
            &plan.authorization_domain,
            effective_model(config, plan),
            api_base_url_override,
        )?,
        [
            ("authorization_domain", json!(plan.authorization_domain)),
            ("dialect", json!(config.dialect)),
            ("model", json!(effective_model(config, plan))),
            ("instructions_override", json!(config.instructions_override)),
            ("reasoning_effort", json!(config.reasoning_effort)),
        ],
    ))
}

/// Encode a frozen [`ProviderRequestPlan`] into a GitHub Copilot JSON request using default options.
pub fn encode_copilot_request(
    config: &CopilotConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedCopilotRequest, CopilotError> {
    encode_copilot_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into a GitHub Copilot JSON request with explicit options.
pub fn encode_copilot_request_with_options(
    config: &CopilotConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedCopilotRequest, CopilotError> {
    config.validate()?;
    validate_authorization_domain(config, plan)?;
    if let Some(model_options) = options.model_options {
        model_options.validate()?;
    }

    let resolved_base_url = match options.api_base_url_override {
        Some(raw_override) => validate_copilot_base_url_override(raw_override)?,
        None => config.resolved_api_base_url()?,
    };
    let endpoint_url = resolve_copilot_endpoint(&resolved_base_url, config.dialect);
    let compatibility_key = config.compatibility_key_for_model(
        &plan.authorization_domain,
        effective_model(config, plan),
        Some(&resolved_base_url),
    )?;
    let billing_mode = options
        .billing_mode_override
        .unwrap_or_else(|| config.effective_billing_mode());

    let separation_handle = options.active_secret_handle.or_else(|| {
        config
            .secret_handle
            .as_ref()
            .map(oms_contracts::SecretHandleId::as_str)
    });

    let resolved_headers = build_copilot_headers(&CopilotHeaderParams {
        plan,
        host: &config.host,
        billing_mode,
        stream: config.stream,
        editor_version: &config.editor_version,
        editor_plugin_version: &config.editor_plugin_version,
        integration_id_override: config.integration_id_override.as_deref(),
        cached_integration_id: options.cached_integration_id,
        initiator_override: config.initiator_override,
        secret_handle_for_separation: separation_handle,
    })?;

    let covered_entries: Vec<u64> = plan.messages.iter().map(|msg| msg.entry_id).collect();
    let next_projection_digest =
        compute_projection_digest(config, plan, &covered_entries, Some(&resolved_base_url))?;

    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let evaluation = match config.dialect {
        CopilotApiDialect::ChatCompletions => {
            ContinuationEval::Fallback(FallbackReason::ChatCompletionsDialect)
        }
        CopilotApiDialect::Responses => {
            evaluate_continuation(config, plan, options, Some(&resolved_base_url))?
        }
    };
    let (strategy, previous_response_id, delta_start) = match evaluation {
        ContinuationEval::Valid {
            previous_response_id,
            delta_start,
        } => (
            RequestReplayStrategy::Continuation,
            Some(previous_response_id),
            delta_start,
        ),
        ContinuationEval::Fallback(reason) => (
            RequestReplayStrategy::FullCanonicalReplay { reason },
            None,
            0,
        ),
    };

    let call_id_by_logical = if strategy == RequestReplayStrategy::Continuation {
        native_call_ids(&plan.messages)
    } else {
        full_history_call_ids(&plan.messages)?
    };

    let delivered_injection_ids = plan
        .continuation
        .as_ref()
        .filter(|_| strategy == RequestReplayStrategy::Continuation)
        .and_then(|continuation| continuation.delivered_injection_ids.as_ref());
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        delivered_injection_ids,
    )?;

    let (body, has_vision_input) = match config.dialect {
        CopilotApiDialect::ChatCompletions => encode_chat_completions_body(
            config,
            plan,
            &contributions,
            &call_id_by_logical,
            options.image_resolver,
            options.model_options,
        )?,
        CopilotApiDialect::Responses => encode_responses_body(
            config,
            plan,
            &ResponsesInput {
                previous_response_id,
                delta_start,
                contributions: &contributions,
                image_resolver: options.image_resolver,
                model_options: options.model_options,
            },
            &call_id_by_logical,
        )?,
    };

    let mut headers = resolved_headers.headers;
    if has_vision_input {
        headers.insert("copilot-vision-request".to_owned(), "true".to_owned());
    } else {
        headers.remove("copilot-vision-request");
    }

    Ok(EncodedCopilotRequest {
        endpoint_url,
        dialect: config.dialect,
        body,
        headers,
        initiator: resolved_headers.initiator,
        integration_id: resolved_headers.integration_id,
        billing_mode,
        has_vision_input,
        strategy,
        next_projection_digest,
        covered_entries,
        compatibility_key,
        delivered_injection_ids: contributions.delivered_injection_ids,
    })
}
