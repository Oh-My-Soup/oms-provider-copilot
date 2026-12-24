//! Decision whether a Responses request can continue the previous response.

use oms_contracts::{Continuation, MessageRole, ProviderRequestPlan};
use oms_provider_support::{has_native_call_ids, native_call_ids};

use super::request::{EncodeOptions, FallbackReason, compute_projection_digest};
use crate::{config::CopilotConfig, error::CopilotError};

pub(super) enum ContinuationEval {
    Valid {
        previous_response_id: String,
        delta_start: usize,
    },
    Fallback(FallbackReason),
}

pub(super) fn evaluate_continuation(
    config: &CopilotConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
    api_base_url_override: Option<&str>,
) -> Result<ContinuationEval, CopilotError> {
    if options.force_full_history_fallback {
        return Ok(ContinuationEval::Fallback(FallbackReason::ResponseLost));
    }
    let Some(cont) = plan.continuation.as_ref() else {
        return Ok(ContinuationEval::Fallback(FallbackReason::NoContinuation));
    };
    let (previous_response_id, delta_start) = match find_delta(plan, cont, options) {
        Ok(found) => found,
        Err(reason) => return Ok(ContinuationEval::Fallback(reason)),
    };

    let prefix_digest = compute_projection_digest(
        config,
        plan,
        &cont.acknowledged_input,
        api_base_url_override,
    )?;
    if prefix_digest != cont.projection_digest {
        return Ok(ContinuationEval::Fallback(
            FallbackReason::ProjectionDigestMismatch,
        ));
    }

    Ok(ContinuationEval::Valid {
        previous_response_id: previous_response_id.to_owned(),
        delta_start,
    })
}

fn find_delta<'a>(
    plan: &ProviderRequestPlan,
    cont: &'a Continuation,
    options: &EncodeOptions<'_>,
) -> Result<(&'a str, usize), FallbackReason> {
    let previous_response_id = cont
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or(FallbackReason::MissingPreviousResponseId)?;

    if cont
        .expires_at_unix_ms
        .is_some_and(|expires_at| options.now_unix_ms >= expires_at)
    {
        return Err(FallbackReason::Expired);
    }
    if cont.delivered_injection_ids.is_none() {
        return Err(FallbackReason::UnknownContributions);
    }
    if options
        .expected_connection_epoch
        .is_some_and(|expected| cont.connection_epoch != expected)
    {
        return Err(FallbackReason::ConnectionEpochMismatch);
    }

    let (acknowledged, mut delta) = plan
        .messages
        .split_at_checked(cont.acknowledged_input.len())
        .ok_or(FallbackReason::AcknowledgedPrefixMismatch)?;
    let last_acknowledged = acknowledged
        .last()
        .ok_or(FallbackReason::AcknowledgedPrefixMismatch)?;
    if acknowledged
        .iter()
        .zip(&cont.acknowledged_input)
        .any(|(message, entry_id)| message.entry_id != *entry_id)
    {
        return Err(FallbackReason::AcknowledgedPrefixMismatch);
    }

    let mut delta_start = acknowledged.len();
    if last_acknowledged.role != MessageRole::Assistant {
        if let Some((reply, rest)) = delta.split_first() {
            if reply.role == MessageRole::Assistant {
                delta = rest;
                delta_start = delta_start.saturating_add(1);
            }
        }
    }

    if delta.is_empty() {
        return Err(FallbackReason::EmptyDelta);
    }
    if delta
        .iter()
        .any(|message| message.role == MessageRole::Assistant)
    {
        return Err(FallbackReason::StaleTurnLag);
    }
    if !has_native_call_ids(delta, &native_call_ids(&plan.messages)) {
        return Err(FallbackReason::MissingNativeCallId);
    }
    Ok((previous_response_id, delta_start))
}
