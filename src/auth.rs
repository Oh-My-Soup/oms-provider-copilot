//! GitHub Device-Code OAuth helpers and short-lived Copilot session token exchange
//! (`copilot_internal/v2/token`) with expiry-aware single-flight auto-refresh over
//! [`oms_auth::CredentialStore`] and [`oms_security_runtime::ScopedHttpCredentialBroker`]
//! (`R19`, `CS-54`, `CS-56`).
//!
//! # Security Guarantees
//! - Zero raw GitHub OAuth tokens or Copilot session tokens are stored in any provider struct,
//!   cached lease, or [`fmt::Debug`] output.
//! - The long-lived GitHub OAuth credential stays encrypted in [`oms_auth::CredentialStore`] and
//!   is registered into [`ScopedHttpCredentialBroker`] only for the duration of a single
//!   `GET /copilot_internal/v2/token` or `GET /copilot_internal/user` call, then revoked
//!   immediately via an RAII drop guard.
//! - The short-lived Copilot session token returned by `/copilot_internal/v2/token` is wrapped in
//!   a zeroizing [`oms_auth::SecretString`], registered directly into
//!   [`ScopedHttpCredentialBroker`] with strict origin/path/method/scope/expiry bounds, and
//!   zeroized on drop before returning an opaque [`CopilotSessionLease`].

use std::{
    collections::BTreeMap,
    fmt,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use oms_auth::{
    BrokerRegistrationSpec, BrokeredCredentialHandle, CredentialId, CredentialSecret,
    CredentialStore, DEFAULT_REFRESH_WINDOW_MS, DeviceCodeFlowOptions, DeviceCodeGrant,
    DeviceCodePrompt, OAuthGrantMode, OAuthHttpTransport, OAuthProviderDescriptor,
    OAuthRefreshCoordinator, OAuthSleeper, ProviderId, SecretString, StoredCredentialMeta,
    TokenRequestEncoding, builtin_oauth_descriptor, poll_device_token, revoke_brokered_handle,
    start_device_authorization,
};
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, ProviderAccountAffinity, RedirectPolicy, SecretHandleId,
};
use oms_sdk::{Clock, EpochProvider as _, HttpCredentialBroker as _, SystemClock};
use oms_security_runtime::{
    BrokerSecretEntry, DEFAULT_CREDENTIAL_HEADER, ScopedHttpCredentialBroker, canonical_origin,
};
use serde_json::Value;
use url::Url;
use zeroize::{Zeroize as _, ZeroizeOnDrop};

use crate::{
    config::{DEFAULT_TIMEOUT_MS, PROVIDER_MODULE_ID},
    error::CopilotError,
    headers::{
        COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION, CopilotAccountBilling,
        build_github_token_exchange_headers, detect_billing_mode, read_token_based_billing,
        validate_header_token,
    },
    host::{
        COPILOT_OAUTH_SCOPE, COPILOT_TOKEN_EXCHANGE_PATH, COPILOT_USER_ACCOUNT_PATH,
        CopilotEndpoints, CopilotHost,
    },
};

/// Default proactive refresh lead time before short-lived Copilot session token expiry (2 minutes).
pub const DEFAULT_SESSION_REFRESH_SKEW_MS: u64 = 120_000;

/// Maximum accepted session token TTL (`CS-37`: 24 hours).
pub const HARD_MAX_SESSION_TTL_MS: u64 = 24 * 60 * 60 * 1_000;

/// Threshold distinguishing Unix epoch seconds from Unix epoch milliseconds.
const UNIX_MS_THRESHOLD: u64 = 1_000_000_000_000;

/// Build the [`OAuthProviderDescriptor`] for GitHub Copilot RFC 8628 Device-Code OAuth targeting
/// `host` (`github.com` or validated [`crate::EnterpriseHost`]).
pub fn copilot_oauth_descriptor(host: &CopilotHost) -> OAuthProviderDescriptor {
    match host {
        CopilotHost::Public => builtin_oauth_descriptor(&ProviderId::github_copilot())
            .unwrap_or_else(|| build_descriptor_for_host(host)),
        CopilotHost::Enterprise { .. } => build_descriptor_for_host(host),
    }
}

fn build_descriptor_for_host(host: &CopilotHost) -> OAuthProviderDescriptor {
    OAuthProviderDescriptor {
        provider: ProviderId::github_copilot(),
        display_name: match host {
            CopilotHost::Public => "GitHub Copilot".to_owned(),
            CopilotHost::Enterprise { enterprise_host } => {
                format!("GitHub Copilot Enterprise ({enterprise_host})")
            }
        },
        grant_mode: OAuthGrantMode::DeviceCode,
        client_id: host.oauth_client_id().to_owned(),
        authorize_url: None,
        token_url: host.access_token_url(),
        refresh_url: None,
        device_authorization_url: Some(host.device_code_url()),
        userinfo_url: Some(format!("{}/user", host.github_api_base_url())),
        scopes: vec![COPILOT_OAUTH_SCOPE.to_owned()],
        token_encoding: TokenRequestEncoding::FormUrlEncoded,
        callback_path: "/callback".to_owned(),
        default_callback_port: 0,
        refresh_window_ms: DEFAULT_REFRESH_WINDOW_MS,
        org_scoped_identity: false,
        requires_state: true,
        redirect_param_name: "redirect_uri".to_owned(),
        extra_authorize_params: BTreeMap::new(),
        default_allowed_origins: vec![
            host.default_copilot_api_base_url(),
            host.github_api_base_url(),
        ],
        default_credential_header: DEFAULT_CREDENTIAL_HEADER.to_owned(),
        default_credential_prefix: Some("Bearer ".to_owned()),
    }
}

/// Initiate RFC 8628 GitHub Device-Code OAuth authorization for `host` using `oms-auth`.
pub async fn start_copilot_device_login(
    host: &CopilotHost,
    transport: &dyn OAuthHttpTransport,
    clock: &dyn Clock,
    options: DeviceCodeFlowOptions,
) -> Result<DeviceCodeGrant, CopilotError> {
    let descriptor = copilot_oauth_descriptor(host);
    Ok(start_device_authorization(&descriptor, transport, clock, options).await?)
}

/// Complete RFC 8628 GitHub Device-Code polling and persist the encrypted GitHub OAuth credential
/// inside [`CredentialStore`] (recording `enterprise_url` when targeting GitHub Enterprise).
pub async fn complete_copilot_device_login(
    host: &CopilotHost,
    grant: &DeviceCodeGrant,
    store: &CredentialStore,
    transport: &dyn OAuthHttpTransport,
    sleeper: &dyn OAuthSleeper,
    options: DeviceCodeFlowOptions,
) -> Result<StoredCredentialMeta, CopilotError> {
    let descriptor = copilot_oauth_descriptor(host);
    let mut token_secret = poll_device_token(
        &descriptor,
        grant,
        transport,
        store.clock(),
        sleeper,
        options,
    )
    .await?;

    if let Some(enterprise_host) = host.enterprise_host() {
        token_secret.enterprise_url = Some(enterprise_host.as_str().to_owned());
    }
    token_secret.api_endpoint = Some(host.default_copilot_api_base_url());

    Ok(store.upsert_credential(
        &ProviderId::github_copilot(),
        &CredentialSecret::oauth(token_secret),
        descriptor.org_scoped_identity,
    )?)
}

/// Run the full GitHub Copilot Device-Code OAuth login flow end-to-end and persist the encrypted
/// credential into [`CredentialStore`].
pub async fn login_copilot_device_code<F>(
    host: &CopilotHost,
    store: &CredentialStore,
    transport: &dyn OAuthHttpTransport,
    sleeper: &dyn OAuthSleeper,
    options: DeviceCodeFlowOptions,
    on_prompt: F,
) -> Result<StoredCredentialMeta, CopilotError>
where
    F: FnOnce(&DeviceCodePrompt),
{
    let grant =
        start_copilot_device_login(host, transport, store.clock().as_ref(), options).await?;
    on_prompt(&grant.prompt);
    complete_copilot_device_login(host, &grant, store, transport, sleeper, options).await
}

/// Account metadata discovered from `GET /copilot_internal/user`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopilotAccountInfo {
    /// Validated plan-specific Copilot API base URL, when advertised.
    pub api_endpoint: Option<String>,
    /// Detected billing tier and token-based billing metadata.
    pub billing: CopilotAccountBilling,
}

/// Parse non-secret account and billing metadata from a `/copilot_internal/user` JSON body.
pub fn parse_copilot_user_account_info(
    payload: &Value,
    endpoints: &CopilotEndpoints,
) -> Result<CopilotAccountInfo, CopilotError> {
    if !payload.is_object() {
        return Err(CopilotError::MalformedResponse(
            "expected JSON object from /copilot_internal/user".to_owned(),
        ));
    }
    let raw_api_endpoint = payload
        .pointer("/endpoints/api")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let api_endpoint = raw_api_endpoint
        .map(|url| endpoints.validate_advertised_api_endpoint(url))
        .transpose()?;
    let copilot_plan = payload
        .get("copilot_plan")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    let sku = payload
        .get("sku")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    let token_based_billing = read_token_based_billing(payload);
    let mode = detect_billing_mode(
        copilot_plan.as_deref(),
        sku.as_deref(),
        api_endpoint.as_deref(),
        endpoints.host(),
        payload.get("individual").and_then(Value::as_bool),
        payload.get("enterprise").and_then(Value::as_bool),
    );

    Ok(CopilotAccountInfo {
        api_endpoint,
        billing: CopilotAccountBilling {
            mode,
            token_based_billing,
            sku,
            copilot_plan,
        },
    })
}

/// Non-secret handle lease for an active short-lived Copilot session token registered inside
/// [`ScopedHttpCredentialBroker`] (`R19`, `CS-54`, `CS-56`).
///
/// Contains **ZERO** raw token bytes and redacts `secret_handle` in [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct CopilotSessionLease {
    /// Opaque handle registered inside [`ScopedHttpCredentialBroker`].
    pub secret_handle: SecretHandleId,
    /// Account affinity tag bound into the broker's [`CredentialScope`].
    pub account_affinity: ProviderAccountAffinity,
    /// Validated Copilot inference API base URL for this session.
    pub api_base_url: String,
    /// Detected billing tier and token-based billing metadata.
    pub billing: CopilotAccountBilling,
    /// Absolute session token expiration timestamp in Unix epoch milliseconds.
    pub expires_at_unix_ms: u64,
    /// Proactive refresh threshold timestamp in Unix epoch milliseconds.
    pub refresh_after_unix_ms: u64,
    /// Monotonic lease generation counter.
    pub generation: u64,
}

impl CopilotSessionLease {
    /// Returns `true` if the session lease is still valid and outside its proactive refresh window.
    pub const fn is_fresh_at(&self, now_unix_ms: u64) -> bool {
        now_unix_ms < self.refresh_after_unix_ms && now_unix_ms < self.expires_at_unix_ms
    }

    /// Returns `true` if the session token has already reached or passed expiry.
    pub const fn is_expired_at(&self, now_unix_ms: u64) -> bool {
        now_unix_ms >= self.expires_at_unix_ms
    }
}

impl fmt::Debug for CopilotSessionLease {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopilotSessionLease")
            .field("secret_handle", &"<REDACTED>")
            .field("account_affinity", &self.account_affinity)
            .field("api_base_url", &self.api_base_url)
            .field("billing", &self.billing)
            .field("expires_at_unix_ms", &self.expires_at_unix_ms)
            .field("refresh_after_unix_ms", &self.refresh_after_unix_ms)
            .field("generation", &self.generation)
            .finish()
    }
}

/// Expiry-aware, single-flight Copilot session token exchange and broker coordinator.
///
/// Exchanges the encrypted GitHub OAuth credential stored in [`oms_auth::CredentialStore`] at
/// `GET /copilot_internal/v2/token` via [`ScopedHttpCredentialBroker`], registers the resulting
/// short-lived Copilot session token directly into [`ScopedHttpCredentialBroker`] with strict
/// origin/path/method/scope/expiry bounds, and caches ONLY the non-secret [`CopilotSessionLease`].
pub struct CopilotSessionManager {
    store: Arc<CredentialStore>,
    credential_id: CredentialId,
    broker: Arc<ScopedHttpCredentialBroker>,
    endpoints: CopilotEndpoints,
    clock: Arc<dyn Clock>,
    oauth_refresher: Option<Arc<OAuthRefreshCoordinator>>,
    redirect_policy: RedirectPolicy,
    editor_version: String,
    editor_plugin_version: String,
    refresh_skew_ms: u64,
    timeout_ms: u64,
    cache: Mutex<Option<CopilotSessionLease>>,
    refresh_lock: tokio::sync::Mutex<()>,
    next_generation: AtomicU64,
}

impl fmt::Debug for CopilotSessionManager {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached_generation = self
            .cache
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|lease| lease.generation));
        formatter
            .debug_struct("CopilotSessionManager")
            .field("credential_id", &self.credential_id)
            .field("endpoints", &self.endpoints)
            .field("redirect_policy", &self.redirect_policy)
            .field("refresh_skew_ms", &self.refresh_skew_ms)
            .field("timeout_ms", &self.timeout_ms)
            .field("cached_generation", &cached_generation)
            .finish_non_exhaustive()
    }
}

impl CopilotSessionManager {
    /// Construct a validated [`CopilotSessionManager`] backed by `store` and `broker`.
    pub fn new(
        store: Arc<CredentialStore>,
        credential_id: CredentialId,
        broker: Arc<ScopedHttpCredentialBroker>,
        endpoints: CopilotEndpoints,
    ) -> Result<Self, CopilotError> {
        Ok(Self {
            store,
            credential_id,
            broker,
            endpoints,
            clock: Arc::new(SystemClock),
            oauth_refresher: None,
            redirect_policy: RedirectPolicy::DenyAll,
            editor_version: COPILOT_EDITOR_VERSION.to_owned(),
            editor_plugin_version: COPILOT_EDITOR_PLUGIN_VERSION.to_owned(),
            refresh_skew_ms: DEFAULT_SESSION_REFRESH_SKEW_MS,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            cache: Mutex::new(None),
            refresh_lock: tokio::sync::Mutex::new(()),
            next_generation: AtomicU64::new(1),
        })
    }

    /// Attach a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for expiry/refresh tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Attach an [`OAuthRefreshCoordinator`] so expiring GitHub OAuth credentials are refreshed
    /// automatically before exchanging a Copilot session token.
    pub fn with_oauth_refresher(mut self, refresher: Arc<OAuthRefreshCoordinator>) -> Self {
        self.oauth_refresher = Some(refresher);
        self
    }

    /// Override the proactive session token refresh lead window in milliseconds.
    pub const fn with_refresh_skew_ms(mut self, skew_ms: u64) -> Self {
        self.refresh_skew_ms = skew_ms;
        self
    }

    /// Override the redirect policy bound onto registered Copilot session tokens (default:
    /// [`RedirectPolicy::DenyAll`]).
    pub fn with_redirect_policy(mut self, policy: RedirectPolicy) -> Result<Self, CopilotError> {
        match &policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {
                self.redirect_policy = policy;
                Ok(self)
            }
            RedirectPolicy::AllowListedOrigins { .. } => Err(CopilotError::InvalidConfig(
                "CopilotSessionManager only permits RedirectPolicy::DenyAll or SameOriginOnly"
                    .to_owned(),
            )),
        }
    }

    /// Override the HTTP timeout for session token exchange requests.
    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Result<Self, CopilotError> {
        if timeout_ms == 0 {
            return Err(CopilotError::InvalidConfig(
                "session exchange timeout_ms must be greater than zero".to_owned(),
            ));
        }
        self.timeout_ms = timeout_ms;
        Ok(self)
    }

    /// Override the `Editor-Version` and `Editor-Plugin-Version` headers sent during token
    /// exchange.
    pub fn with_editor_metadata(
        mut self,
        editor_version: impl Into<String>,
        editor_plugin_version: impl Into<String>,
    ) -> Result<Self, CopilotError> {
        let valid_editor = validate_header_token("Editor-Version", &editor_version.into())?;
        let valid_plugin =
            validate_header_token("Editor-Plugin-Version", &editor_plugin_version.into())?;
        self.editor_version = valid_editor;
        self.editor_plugin_version = valid_plugin;
        Ok(self)
    }

    /// Borrow the underlying [`ScopedHttpCredentialBroker`].
    pub const fn broker(&self) -> &Arc<ScopedHttpCredentialBroker> {
        &self.broker
    }

    /// Borrow the resolved [`CopilotEndpoints`].
    pub const fn endpoints(&self) -> &CopilotEndpoints {
        &self.endpoints
    }

    /// Return the currently cached non-secret [`CopilotSessionLease`], if any.
    pub fn cached_lease(&self) -> Option<CopilotSessionLease> {
        self.cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Clear the cached session lease and immediately revoke its opaque handle from
    /// [`ScopedHttpCredentialBroker`]. Returns `true` if a handle was revoked.
    pub fn invalidate_and_revoke(&self) -> bool {
        let previous = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        previous.is_some_and(|lease| self.broker.revoke_secret(&lease.secret_handle))
    }

    /// Return a fresh [`CopilotSessionLease`], using the cached lease when valid or performing a
    /// single-flight `/copilot_internal/v2/token` exchange when absent, within the proactive
    /// refresh skew window, or expired.
    pub async fn ensure_session(&self) -> Result<CopilotSessionLease, CopilotError> {
        let now_ms = self.clock.now_unix_ms();
        if let Some(lease) = self.cached_lease() {
            if lease.is_fresh_at(now_ms) {
                return Ok(lease);
            }
        }
        self.refresh_session_inner(false).await
    }

    /// Force a fresh `/copilot_internal/v2/token` exchange (for example after an upstream HTTP 401),
    /// replacing and revoking any previous brokered session handle.
    pub async fn force_refresh_session(&self) -> Result<CopilotSessionLease, CopilotError> {
        self.refresh_session_inner(true).await
    }

    /// Probe `GET /copilot_internal/user` through [`ScopedHttpCredentialBroker`] using a temporary
    /// auto-revoked exchange handle and return the detected [`CopilotAccountInfo`].
    pub async fn probe_account_billing(&self) -> Result<CopilotAccountInfo, CopilotError> {
        let user_url = self.endpoints.user_account_url();
        let headers =
            build_github_token_exchange_headers(&self.editor_version, &self.editor_plugin_version)?;
        let exchange_guard = self.register_temporary_exchange_handle(&user_url)?;
        let epochs = self.broker.epochs().current_epochs();

        let request = HttpBrokerRequest {
            method: "GET".to_owned(),
            url: user_url,
            headers,
            body: Vec::new(),
            secret_handle: Some(exchange_guard.handle.secret_handle.clone()),
            credential_header: Some(exchange_guard.handle.credential_header.clone()),
            credential_prefix: exchange_guard.handle.credential_prefix.clone(),
            credential_scope: Some(exchange_guard.handle.credential_scope()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: self.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        };

        let response = self.broker.execute_http(request).await?;
        drop(exchange_guard);

        if !(200..300).contains(&response.status) {
            return Err(CopilotError::TokenExchangeFailed {
                status: Some(response.status),
                message: format!("Copilot account probe returned HTTP {}", response.status),
            });
        }

        let payload: Value = serde_json::from_slice(&response.body).map_err(|_| {
            CopilotError::MalformedResponse(
                "Copilot /copilot_internal/user returned malformed JSON".to_owned(),
            )
        })?;
        let info = parse_copilot_user_account_info(&payload, &self.endpoints)?;

        // Update cached billing metadata if a lease is active.
        if let Some(ref mut lease) = *self.cache.lock().unwrap_or_else(PoisonError::into_inner) {
            lease.billing = info.billing.clone();
        }
        Ok(info)
    }

    async fn refresh_session_inner(
        &self,
        force_refresh: bool,
    ) -> Result<CopilotSessionLease, CopilotError> {
        let _single_flight = self.refresh_lock.lock().await;

        let now_ms = self.clock.now_unix_ms();
        if !force_refresh {
            if let Some(lease) = self.cached_lease() {
                if lease.is_fresh_at(now_ms) {
                    return Ok(lease);
                }
            }
        }

        if let Some(ref refresher) = self.oauth_refresher {
            let _ = refresher.ensure_fresh_token(self.credential_id).await?;
        }

        let first_attempt = self.execute_token_exchange_once().await;
        let exchange_result = match first_attempt {
            Ok(outcome) => outcome,
            Err(CopilotError::TokenExchangeFailed {
                status: Some(401), ..
            }) if self.oauth_refresher.is_some() => {
                if let Some(ref refresher) = self.oauth_refresher {
                    let _ = refresher
                        .force_refresh_token(self.credential_id, None)
                        .await?;
                }
                self.execute_token_exchange_once().await?
            }
            Err(error) => return Err(error),
        };

        let generation = self.next_generation.fetch_add(1, Ordering::AcqRel);
        let session_handle = SecretHandleId::new(format!(
            "copilot-session:{}:{generation}",
            self.credential_id.as_u64()
        ))?;

        let api_url = Url::parse(&exchange_result.api_base_url).map_err(|_| {
            CopilotError::InvalidEndpointUrl(
                "validated Copilot API base URL failed parse".to_owned(),
            )
        })?;
        let origin = canonical_origin(&api_url)?;

        let session_entry = BrokerSecretEntry::new(
            session_handle.clone(),
            exchange_result.raw_token.expose_secret(),
            vec![origin],
            vec![
                "/chat/completions".to_owned(),
                "/v1/chat/completions".to_owned(),
                "/responses".to_owned(),
                "/v1/responses".to_owned(),
                "/models".to_owned(),
            ],
        )?
        .with_credential_scope(CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: exchange_result.account_affinity.clone(),
        })
        .with_allowed_methods(["POST", "GET"])
        .with_max_redirect_policy(self.redirect_policy.clone())
        .with_expires_at_unix_ms(exchange_result.expires_at_unix_ms);

        self.broker.register_secret(session_entry)?;

        // Construct the non-secret lease and immediately drop + zeroize `exchange_result`.
        let new_lease = CopilotSessionLease {
            secret_handle: session_handle,
            account_affinity: exchange_result.account_affinity.clone(),
            api_base_url: exchange_result.api_base_url.clone(),
            billing: exchange_result.billing.clone(),
            expires_at_unix_ms: exchange_result.expires_at_unix_ms,
            refresh_after_unix_ms: exchange_result.refresh_after_unix_ms,
            generation,
        };
        drop(exchange_result);

        let previous = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(new_lease.clone());

        if let Some(old_lease) = previous {
            if old_lease.secret_handle != new_lease.secret_handle {
                let _ = self.broker.revoke_secret(&old_lease.secret_handle);
            }
        }

        Ok(new_lease)
    }

    async fn execute_token_exchange_once(&self) -> Result<ExchangedSessionToken, CopilotError> {
        let token_url = self.endpoints.token_exchange_url();
        let headers =
            build_github_token_exchange_headers(&self.editor_version, &self.editor_plugin_version)?;
        let exchange_guard = self.register_temporary_exchange_handle(&token_url)?;
        let account_affinity = exchange_guard.handle.account_affinity.clone();
        let epochs = self.broker.epochs().current_epochs();

        let request = HttpBrokerRequest {
            method: "GET".to_owned(),
            url: token_url,
            headers,
            body: Vec::new(),
            secret_handle: Some(exchange_guard.handle.secret_handle.clone()),
            credential_header: Some(exchange_guard.handle.credential_header.clone()),
            credential_prefix: exchange_guard.handle.credential_prefix.clone(),
            credential_scope: Some(exchange_guard.handle.credential_scope()),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: self.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        };

        let response = self.broker.execute_http(request).await;
        let response = match response {
            Ok(resp) => resp,
            Err(error) => {
                drop(exchange_guard);
                return Err(CopilotError::Broker(error));
            }
        };
        if !(200..300).contains(&response.status) {
            // Scrub BEFORE dropping `exchange_guard` so the broker's registered secret redaction
            // rule still covers the temporary GitHub OAuth credential literal!
            let excerpt = self.broker.scrubbed_error_excerpt(&response, 256);
            drop(exchange_guard);
            return Err(CopilotError::TokenExchangeFailed {
                status: Some(response.status),
                message: crate::error::scrub_copilot_error_text(&excerpt),
            });
        }
        // Always revoke the temporary GitHub OAuth handle immediately after the exchange call.
        drop(exchange_guard);

        let now_ms = self.clock.now_unix_ms();
        parse_token_exchange_response(
            &response.body,
            account_affinity,
            &self.endpoints,
            now_ms,
            self.refresh_skew_ms,
        )
    }

    fn register_temporary_exchange_handle(
        &self,
        target_url: &str,
    ) -> Result<ExchangeHandleGuard<'_>, CopilotError> {
        let parsed = Url::parse(target_url).map_err(|_| {
            CopilotError::InvalidEndpointUrl("invalid token exchange URL".to_owned())
        })?;
        let origin = canonical_origin(&parsed)?;
        let spec = BrokerRegistrationSpec::bearer(PROVIDER_MODULE_ID, vec![origin])
            .with_allowed_path_prefixes(vec![
                COPILOT_TOKEN_EXCHANGE_PATH.to_owned(),
                COPILOT_USER_ACCOUNT_PATH.to_owned(),
            ])
            .with_allowed_methods(vec!["GET".to_owned()])
            .with_max_redirect_policy(RedirectPolicy::DenyAll)
            .with_credential_header(DEFAULT_CREDENTIAL_HEADER, Some("token ".to_owned()))
            .with_handle_namespace("copilot-exchange");
        let handle = self
            .store
            .register_in_broker(self.credential_id, &self.broker, &spec)?;
        Ok(ExchangeHandleGuard {
            broker: &self.broker,
            handle,
        })
    }
}

struct ExchangeHandleGuard<'a> {
    broker: &'a ScopedHttpCredentialBroker,
    handle: BrokeredCredentialHandle,
}

impl Drop for ExchangeHandleGuard<'_> {
    fn drop(&mut self) {
        let _ = revoke_brokered_handle(self.broker, &self.handle);
    }
}

/// Temporary zeroizing container for an exchanged Copilot session token.
///
/// Dropped and zeroized immediately after registering into [`ScopedHttpCredentialBroker`].
struct ExchangedSessionToken {
    raw_token: SecretString,
    account_affinity: ProviderAccountAffinity,
    api_base_url: String,
    billing: CopilotAccountBilling,
    expires_at_unix_ms: u64,
    refresh_after_unix_ms: u64,
}

impl Drop for ExchangedSessionToken {
    fn drop(&mut self) {
        self.raw_token.zeroize();
    }
}

impl ZeroizeOnDrop for ExchangedSessionToken {}

fn parse_token_exchange_response(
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
