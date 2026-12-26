//! HTTP rejection classification and retryability helpers for [`super::CopilotProvider`].

use std::{collections::BTreeMap, time::Duration};

use oms_provider_support::{PendingTurnCommit, PreDeltaAttemptOutcome, is_retryable_sdk_error};
use oms_sdk::SdkError;
use oms_security_runtime::ScopedHttpCredentialBroker;

use crate::{
    error::{CopilotError, ERROR_FORMAT, scrub_error_with_broker},
    headers::{COPILOT_CHAT_INTEGRATION_ID, COPILOT_CLI_INTEGRATION_ID},
};

/// Classify an error from before the start of the response. Only then can the request be repeated.
pub(super) fn classify_request_error(
    error: CopilotError,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, CopilotError> {
    let CopilotError::Broker(sdk_err) = &error else {
        return PreDeltaAttemptOutcome::FatalError(error);
    };
    if !is_retryable_sdk_error(sdk_err) {
        return PreDeltaAttemptOutcome::FatalError(error);
    }

    let retry_after = match sdk_err {
        SdkError::ProviderRejected { retry_after, .. } => *retry_after,
        _ => None,
    };
    PreDeltaAttemptOutcome::RetryableError {
        error,
        emitted_any_delta: false,
        retry_after,
    }
}

pub(super) fn alternate_integration_id(current: &str) -> Option<&'static str> {
    if current == COPILOT_CHAT_INTEGRATION_ID {
        Some(COPILOT_CLI_INTEGRATION_ID)
    } else if current == COPILOT_CLI_INTEGRATION_ID {
        Some(COPILOT_CHAT_INTEGRATION_ID)
    } else {
        None
    }
}

pub(super) struct HttpRejection {
    pub(super) status: u16,
    pub(super) headers: BTreeMap<String, String>,
    pub(super) body: Vec<u8>,
}

impl HttpRejection {
    pub(super) fn into_error(
        self,
        broker: Option<&ScopedHttpCredentialBroker>,
        retryable: bool,
        retry_after: Option<Duration>,
    ) -> CopilotError {
        let scrubbed_body;
        let raw_bytes = if let Some(broker) = broker {
            scrubbed_body = broker.scrub_diagnostic(&String::from_utf8_lossy(&self.body));
            scrubbed_body.as_bytes()
        } else {
            &self.body
        };
        let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(raw_bytes);
        let error = CopilotError::HttpStatus {
            status: self.status,
            provider_code,
            body_excerpt,
            retryable,
            retry_after,
        };
        if let Some(broker) = broker {
            scrub_error_with_broker(error, broker)
        } else {
            error
        }
    }
}

/// Whether an HTTP error indicates a Copilot client-identity denial (`403` or `400` with
/// `error.code == "model_not_supported"`), eligible for one-shot surface fallback.
pub fn is_copilot_identity_denial(status: u16, body: &[u8]) -> bool {
    if status == 403 {
        return true;
    }
    if status != 400 {
        return false;
    }
    let (code, _) = ERROR_FORMAT.read_http_error(body);
    code.as_deref()
        .is_some_and(|raw| raw.eq_ignore_ascii_case("model_not_supported"))
}

/// Whether an error response indicates that the server no longer holds `previous_response_id`
/// (RFC-0001 Scenario 12).
pub fn is_continuation_expired_http_error(status: u16, body: &[u8]) -> bool {
    if status != 404 && status != 400 {
        return false;
    }
    let (code, message) = ERROR_FORMAT.read_http_error(body);
    let code = code.unwrap_or_default().to_ascii_lowercase();
    let message = message.to_ascii_lowercase();
    code == "previous_response_not_found"
        || code == "response_not_found"
        || message.contains("previous_response")
        || message.contains("previous response")
        || (status == 404 && (message.contains("not found") || message.contains("expired")))
}
