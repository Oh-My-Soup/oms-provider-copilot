//! Parsing and zeroizing container for `GET /copilot_internal/v2/token` responses.

use oms_auth::SecretString;
use oms_contracts::ProviderAccountAffinity;
use serde_json::Value;
use url::Url;
use zeroize::{Zeroize as _, ZeroizeOnDrop};

use super::HARD_MAX_SESSION_TTL_MS;
use crate::{
    error::CopilotError,
    headers::{CopilotAccountBilling, detect_billing_mode, read_token_based_billing},
    host::CopilotEndpoints,
};

/// Threshold distinguishing Unix epoch seconds from Unix epoch milliseconds.
const UNIX_MS_THRESHOLD: u64 = 1_000_000_000_000;

/// Temporary zeroizing container for an exchanged Copilot session token.
///
/// Dropped and zeroized immediately after registering into
/// [`oms_security_runtime::ScopedHttpCredentialBroker`].
pub(super) struct ExchangedSessionToken {
    pub(super) raw_token: SecretString,
    pub(super) account_affinity: ProviderAccountAffinity,
    pub(super) api_base_url: String,
    pub(super) billing: CopilotAccountBilling,
    pub(super) expires_at_unix_ms: u64,
    pub(super) refresh_after_unix_ms: u64,
}

impl Drop for ExchangedSessionToken {
    fn drop(&mut self) {
        self.raw_token.zeroize();
    }
}

impl ZeroizeOnDrop for ExchangedSessionToken {}

pub(super) fn parse_token_exchange_response(
    body: &[u8],
    account_affinity: ProviderAccountAffinity,
    endpoints: &CopilotEndpoints,
    now_unix_ms: u64,
    refresh_skew_ms: u64,
) -> Result<ExchangedSessionToken, CopilotError> {
    let payload: Value =
        serde_json::from_slice(body).map_err(|_| CopilotError::TokenExchangeFailed {
            status: Some(200),
            message: "Copilot /copilot_internal/v2/token returned malformed JSON".to_owned(),
        })?;
    if !payload.is_object() {
        return Err(CopilotError::TokenExchangeFailed {
            status: Some(200),
            message: "Copilot /copilot_internal/v2/token response was not a JSON object".to_owned(),
        });
    }

    let raw_token_str = payload
        .get("token")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| CopilotError::TokenExchangeFailed {
            status: Some(200),
            message: "Copilot token exchange response missing `token`".to_owned(),
        })?;

    let token_metadata = extract_session_token_metadata(raw_token_str);
    let raw_token = SecretString::new(raw_token_str.to_owned())?;

    let refresh_in_ms = payload
        .get("refresh_in")
        .and_then(Value::as_u64)
        .filter(|secs| *secs > 0)
        .map(|secs| secs.saturating_mul(1_000).min(HARD_MAX_SESSION_TTL_MS));

    let raw_expires = payload
        .get("expires_at")
        .and_then(Value::as_u64)
        .or(token_metadata.exp_unix_secs);

    let expires_at_unix_ms = match raw_expires {
        Some(value) if value >= UNIX_MS_THRESHOLD => {
            value.min(now_unix_ms.saturating_add(HARD_MAX_SESSION_TTL_MS))
        }
        Some(secs) if secs > 0 => secs
            .saturating_mul(1_000)
            .min(now_unix_ms.saturating_add(HARD_MAX_SESSION_TTL_MS)),
        _ => match refresh_in_ms {
            Some(delta_ms) => now_unix_ms.saturating_add(delta_ms),
            None => {
                return Err(CopilotError::TokenExchangeFailed {
                    status: Some(200),
                    message:
                        "Copilot token exchange response missing valid `expires_at` or `refresh_in`"
                            .to_owned(),
                });
            }
        },
    };

    if expires_at_unix_ms <= now_unix_ms {
        return Err(CopilotError::TokenExchangeFailed {
            status: Some(200),
            message: "Copilot token exchange returned an already-expired session token".to_owned(),
        });
    }

    let skew_target = expires_at_unix_ms.saturating_sub(refresh_skew_ms);
    let refresh_after_unix_ms = match refresh_in_ms {
        Some(delta_ms) => now_unix_ms.saturating_add(delta_ms).min(skew_target),
        None => skew_target,
    }
    .min(expires_at_unix_ms);

    let advertised_api = payload
        .pointer("/endpoints/api")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            payload
                .pointer("/endpoints/proxy")
                .and_then(Value::as_str)
                .and_then(derive_api_from_proxy_endpoint)
        })
        .or_else(|| {
            token_metadata
                .proxy_endpoint
                .as_deref()
                .and_then(derive_api_from_proxy_endpoint)
        });

    let api_base_url = match advertised_api {
        Some(url) => endpoints.validate_advertised_api_endpoint(&url)?,
        None => endpoints.default_copilot_api_base_url().to_owned(),
    };

    let sku = payload
        .get("sku")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
        .or(token_metadata.sku);
    let copilot_plan = payload
        .get("copilot_plan")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    let token_based_billing = read_token_based_billing(&payload);
    let mode = detect_billing_mode(
        copilot_plan.as_deref(),
        sku.as_deref(),
        Some(&api_base_url),
        endpoints.host(),
        payload.get("individual").and_then(Value::as_bool),
        payload.get("enterprise").and_then(Value::as_bool),
    );

    Ok(ExchangedSessionToken {
        raw_token,
        account_affinity,
        api_base_url,
        billing: CopilotAccountBilling {
            mode,
            token_based_billing,
            sku,
            copilot_plan,
        },
        expires_at_unix_ms,
        refresh_after_unix_ms,
    })
}

struct ParsedTokenMetadata {
    exp_unix_secs: Option<u64>,
    sku: Option<String>,
    proxy_endpoint: Option<String>,
}

/// Extract non-secret routing hints (`exp`, `sku`, `proxy-ep`) from semicolon-delimited Copilot
/// session tokens without ever retaining secret token material (`tid`, `hmac`, etc.).
fn extract_session_token_metadata(raw_token: &str) -> ParsedTokenMetadata {
    let mut exp_unix_secs = None;
    let mut sku = None;
    let mut proxy_endpoint = None;
    for part in raw_token.split(';') {
        let Some((key, value)) = part.split_once('=') else {
            continue;
        };
        match key.trim() {
            "exp" => {
                if let Ok(parsed) = value.trim().parse::<u64>() {
                    exp_unix_secs = Some(parsed);
                }
            }
            "sku" => {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    sku = Some(trimmed.to_owned());
                }
            }
            "proxy-ep" => {
                let trimmed = value.trim();
                if !trimmed.is_empty() {
                    proxy_endpoint = Some(trimmed.to_owned());
                }
            }
            _ => {}
        }
    }
    ParsedTokenMetadata {
        exp_unix_secs,
        sku,
        proxy_endpoint,
    }
}

fn derive_api_from_proxy_endpoint(raw_proxy: &str) -> Option<String> {
    let trimmed = raw_proxy.trim();
    if trimmed.is_empty() {
        return None;
    }
    let with_scheme = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };
    let parsed = Url::parse(&with_scheme).ok()?;
    let host = parsed.host_str()?;
    let api_host = host
        .strip_prefix("proxy.")
        .map_or_else(|| host.to_owned(), |rest| format!("api.{rest}"));
    Some(format!("https://{api_host}"))
}
