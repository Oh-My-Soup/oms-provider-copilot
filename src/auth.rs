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
    OAuthRefreshCoordinator, OAuthSleeper, ProviderId, StoredCredentialMeta, TokenRequestEncoding,
    builtin_oauth_descriptor, poll_device_token, revoke_brokered_handle,
    start_device_authorization,
};
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, HttpBrokerResponse, ProviderAccountAffinity,
    RedirectPolicy, SecretHandleId,
};
use oms_provider_support::{RetryableHttpOutcome, classify_http_response};
use oms_sdk::{Clock, EpochProvider as _, HttpCredentialBroker as _, SystemClock};
use oms_security_runtime::{
    BrokerSecretEntry, DEFAULT_CREDENTIAL_HEADER, ScopedHttpCredentialBroker, canonical_origin,
};
use serde_json::Value;
use url::Url;

mod token_response;

use self::token_response::{ExchangedSessionToken, parse_token_exchange_response};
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

/// Maximum non-expired superseded session leases retained during proactive refreshes (`CS-37`).
const MAX_RETIRED_SESSION_LEASES: usize = 4;

struct RetiredSessionLease {
    secret_handle: SecretHandleId,
    expires_at_unix_ms: u64,
}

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
    retired_leases: Mutex<Vec<RetiredSessionLease>>,
    internal_revocation_count: Mutex<u64>,
    refresh_lock: tokio::sync::Mutex<()>,
    last_generation: AtomicU64,
    last_exchange_id: AtomicU64,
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
            retired_leases: Mutex::new(Vec::new()),
            internal_revocation_count: Mutex::new(0),
            refresh_lock: tokio::sync::Mutex::new(()),
            last_generation: AtomicU64::new(0),
            last_exchange_id: AtomicU64::new(0),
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

    /// Clear the cached session lease and immediately revoke its opaque handle (plus any
    /// retired leases awaiting expiry) from [`ScopedHttpCredentialBroker`]. Returns `true` if
    /// any handle was revoked.
    pub fn invalidate_and_revoke(&self) -> bool {
        let previous = self
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let retired = std::mem::take(
            &mut *self
                .retired_leases
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let mut revoked_any =
            previous.is_some_and(|lease| self.broker.revoke_secret(&lease.secret_handle));
        for lease in retired {
            if self.broker.revoke_secret(&lease.secret_handle) {
                revoked_any = true;
            }
        }
        revoked_any
    }

    /// Execute `snapshot` serialized against this manager's internal handle revocations,
    /// returning `(internal_revocation_count, snapshot())`.
    ///
    /// Allows [`crate::CopilotProvider`] to distinguish `capability_epoch` increments caused by
    /// this manager's own temporary exchange handles or superseded-lease cleanup from external
    /// host revocations (`B3`).
    pub(crate) fn with_revocation_snapshot<T>(&self, snapshot: impl FnOnce() -> T) -> (u64, T) {
        let count = self
            .internal_revocation_count
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        (*count, snapshot())
    }

    fn revoke_internal_handle(&self, handle: &SecretHandleId) -> bool {
        let mut count = self
            .internal_revocation_count
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let removed = self.broker.revoke_secret(handle);
        if removed {
            *count = count.saturating_add(1);
        }
        removed
    }

    fn revoke_internal_brokered_handle(&self, handle: &BrokeredCredentialHandle) -> usize {
        let mut count = self
            .internal_revocation_count
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let revoked = revoke_brokered_handle(&self.broker, handle);
        *count = count.saturating_add(u64::try_from(revoked).unwrap_or(u64::MAX));
        revoked
    }

    fn sweep_retired_leases(&self, now_ms: u64) {
        let to_revoke: Vec<SecretHandleId> = {
            let mut retired = self
                .retired_leases
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut expired = Vec::new();
            let mut retained = Vec::with_capacity(retired.len());
            for lease in retired.drain(..) {
                if lease.expires_at_unix_ms <= now_ms {
                    expired.push(lease.secret_handle);
                } else {
                    retained.push(lease);
                }
            }
            if retained.len() > MAX_RETIRED_SESSION_LEASES {
                let overflow = retained.len().saturating_sub(MAX_RETIRED_SESSION_LEASES);
                for evicted in retained.drain(..overflow) {
                    expired.push(evicted.secret_handle);
                }
            }
            *retired = retained;
            expired
        };
        for handle in to_revoke {
            let _ = self.revoke_internal_handle(&handle);
        }
    }

    /// Refresh proactively, keeping the current lease during a temporary outage only until
    /// expiry. Explicit refusals and failed authorization checks still end the request.
    pub async fn ensure_session(&self) -> Result<CopilotSessionLease, CopilotError> {
        let now_ms = self.clock.now_unix_ms();
        if let Some(lease) = self.cached_lease() {
            if lease.is_fresh_at(now_ms) {
                return Ok(lease);
            }
        }
        self.refresh_session_inner(false, None)
            .await
            .or_else(|error| {
                if !error.is_transient_request_failure() {
                    return Err(error);
                }

                // An exchange can outlive the old lease, or another caller may invalidate it.
                self.cached_lease()
                    .filter(|lease| !lease.is_expired_at(self.clock.now_unix_ms()))
                    .ok_or(error)
            })
    }

    /// Force a fresh `/copilot_internal/v2/token` exchange (for example after an upstream HTTP 401),
    /// replacing and revoking any previous brokered session handle.
    ///
    /// When `rejected_handle` is supplied and the cached lease has already rotated to a different,
    /// non-expired handle (e.g., refreshed by a concurrent turn that received HTTP 401 on the same
    /// prior lease), adopts and returns that newer lease without issuing a redundant exchange or
    /// revoking the sibling turn's active handle.
    pub async fn force_refresh_session(
        &self,
        rejected_handle: Option<&SecretHandleId>,
    ) -> Result<CopilotSessionLease, CopilotError> {
        if let Some(rejected) = rejected_handle {
            let now_ms = self.clock.now_unix_ms();
            if let Some(lease) = self.cached_lease() {
                if lease.secret_handle != *rejected && !lease.is_expired_at(now_ms) {
                    return Ok(lease);
                }
            }
        }
        self.refresh_session_inner(true, rejected_handle).await
    }

    /// Probe `GET /copilot_internal/user` through [`ScopedHttpCredentialBroker`] using a temporary
    /// auto-revoked exchange handle and return the detected [`CopilotAccountInfo`].
    ///
    /// Serialized behind the manager's single-flight lock so temporary exchange handle revocation
    /// and `capability_epoch` increments never race with concurrent session exchanges or probes.
    pub async fn probe_account_billing(&self) -> Result<CopilotAccountInfo, CopilotError> {
        let _single_flight = self.refresh_lock.lock().await;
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

        let response = match self.broker.execute_http(request).await {
            Ok(resp) => resp,
            Err(error) => {
                drop(exchange_guard);
                return Err(CopilotError::Broker(error));
            }
        };
        drop(exchange_guard);

        if !(200..300).contains(&response.status) {
            let message = format!("Copilot account probe returned HTTP {}", response.status);
            return Err(self.token_exchange_error(&response, message));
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
        rejected_handle: Option<&SecretHandleId>,
    ) -> Result<CopilotSessionLease, CopilotError> {
        let _single_flight = self.refresh_lock.lock().await;

        let now_ms = self.clock.now_unix_ms();
        if let Some(lease) = self.cached_lease() {
            let already_rotated =
                rejected_handle.is_some_and(|rejected| lease.secret_handle != *rejected);
            if (!force_refresh && lease.is_fresh_at(now_ms))
                || (already_rotated && !lease.is_expired_at(now_ms))
            {
                return Ok(lease);
            }
        }

        if self.last_generation.load(Ordering::Acquire) == u64::MAX {
            return Err(CopilotError::IdOverflow(
                "Copilot session generation counter exhausted u64::MAX".to_owned(),
            ));
        }

        if let Some(ref refresher) = self.oauth_refresher {
            let _ = refresher.ensure_fresh_token(self.credential_id).await?;
        }

        let first_attempt = self.execute_token_exchange_once().await;
        let exchange_result = match first_attempt {
            Ok(outcome) => outcome,
            Err(CopilotError::TokenExchangeFailed { status: 401, .. })
                if self.oauth_refresher.is_some() =>
            {
                if let Some(ref refresher) = self.oauth_refresher {
                    let _ = refresher
                        .force_refresh_token(self.credential_id, None)
                        .await?;
                }
                self.execute_token_exchange_once().await?
            }
            Err(error) => return Err(error),
        };

        let generation =
            allocate_checked_counter(&self.last_generation, "Copilot session generation")?;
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

        let post_exchange_now_ms = self.clock.now_unix_ms();
        if let Some(old_lease) = previous {
            if old_lease.secret_handle != new_lease.secret_handle {
                if !force_refresh && !old_lease.is_expired_at(post_exchange_now_ms) {
                    // Retain the still-valid handle through its broker-enforced expiry so
                    // concurrent turns that already acquired `old_lease` finish cleanly.
                    self.retired_leases
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(RetiredSessionLease {
                            secret_handle: old_lease.secret_handle,
                            expires_at_unix_ms: old_lease.expires_at_unix_ms,
                        });
                } else {
                    let _ = self.revoke_internal_handle(&old_lease.secret_handle);
                }
            }
        }
        self.sweep_retired_leases(post_exchange_now_ms);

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

        let response = match self.broker.execute_http(request).await {
            Ok(resp) => resp,
            Err(error) => {
                drop(exchange_guard);
                return Err(CopilotError::Broker(error));
            }
        };
        if !(200..300).contains(&response.status) {
            // Scrub BEFORE dropping `exchange_guard` so the broker's registered secret redaction
            // rule still covers the temporary GitHub OAuth credential literal!
            let scrubbed_body = self
                .broker
                .scrub_diagnostic(&String::from_utf8_lossy(&response.body));
            drop(exchange_guard);
            let message = crate::error::scrub_copilot_error_text(&scrubbed_body);
            return Err(self.token_exchange_error(&response, message));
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

    /// Error for a `response` with an error status, with what its headers say about a retry.
    fn token_exchange_error(&self, response: &HttpBrokerResponse, message: String) -> CopilotError {
        let now_unix_ms = self.clock.now_unix_ms();
        let (retryable, retry_after) =
            match classify_http_response(response.status, &response.headers, now_unix_ms) {
                RetryableHttpOutcome::Retryable { retry_after, .. } => (true, retry_after),
                RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                    (false, None)
                }
            };
        CopilotError::TokenExchangeFailed {
            status: response.status,
            message,
            retryable,
            retry_after,
        }
    }

    fn register_temporary_exchange_handle(
        &self,
        target_url: &str,
    ) -> Result<ExchangeHandleGuard<'_>, CopilotError> {
        let parsed = Url::parse(target_url).map_err(|_| {
            CopilotError::InvalidEndpointUrl("invalid token exchange URL".to_owned())
        })?;
        let origin = canonical_origin(&parsed)?;
        let exchange_id =
            allocate_checked_counter(&self.last_exchange_id, "Copilot exchange handle")?;
        let spec = BrokerRegistrationSpec::bearer(PROVIDER_MODULE_ID, vec![origin])
            .with_allowed_path_prefixes(vec![
                COPILOT_TOKEN_EXCHANGE_PATH.to_owned(),
                COPILOT_USER_ACCOUNT_PATH.to_owned(),
            ])
            .with_allowed_methods(vec!["GET".to_owned()])
            .with_max_redirect_policy(RedirectPolicy::DenyAll)
            .with_credential_header(DEFAULT_CREDENTIAL_HEADER, Some("token ".to_owned()))
            .with_handle_namespace(format!("copilot-ex-{exchange_id}"));
        let handle = self
            .store
            .register_in_broker(self.credential_id, &self.broker, &spec)?;
        Ok(ExchangeHandleGuard {
            manager: self,
            handle,
        })
    }
}

/// Checked non-wrapping monotonic `u64` allocator (`CS-36`: never wraps on `u64::MAX`).
fn allocate_checked_counter(counter: &AtomicU64, label: &str) -> Result<u64, CopilotError> {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        let next = current.checked_add(1).ok_or_else(|| {
            CopilotError::IdOverflow(format!("{label} counter exhausted u64::MAX"))
        })?;
        match counter.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Ok(next),
            Err(observed) => current = observed,
        }
    }
}

struct ExchangeHandleGuard<'a> {
    manager: &'a CopilotSessionManager,
    handle: BrokeredCredentialHandle,
}

impl Drop for ExchangeHandleGuard<'_> {
    fn drop(&mut self) {
        let _ = self.manager.revoke_internal_brokered_handle(&self.handle);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    use oms_auth::{
        CredentialSecret, CredentialStore, OAuthTokenSecret, ProviderId, SecretString,
        VaultKeyLocator,
    };
    use oms_platform_user::vault::{MasterKeyBytes, MasterKeyStore, VaultError};
    use oms_sdk::{Clock, FixedClock};
    use oms_security_runtime::{LiveEpochFence, ScopedHttpCredentialBroker};

    use super::{CopilotSessionManager, allocate_checked_counter};
    use crate::{
        error::CopilotError,
        host::{CopilotEndpoints, CopilotHost},
    };

    struct StaticTestKeyStore {
        key: Mutex<Option<MasterKeyBytes>>,
    }

    impl MasterKeyStore for StaticTestKeyStore {
        fn load_key(
            &self,
            _service: &str,
            _account: &str,
        ) -> Result<Option<MasterKeyBytes>, VaultError> {
            Ok(self.key.lock().expect("lock").clone())
        }

        fn store_key(
            &self,
            _service: &str,
            _account: &str,
            key: &MasterKeyBytes,
        ) -> Result<(), VaultError> {
            *self.key.lock().expect("lock") = Some(key.clone());
            Ok(())
        }

        fn delete_key(&self, _service: &str, _account: &str) -> Result<bool, VaultError> {
            Ok(self.key.lock().expect("lock").take().is_some())
        }
    }

    #[test]
    fn checked_counter_allocator_returns_id_overflow_without_wrapping() {
        let counter = AtomicU64::new(u64::MAX - 1);
        assert_eq!(
            allocate_checked_counter(&counter, "generation"),
            Ok(u64::MAX)
        );
        assert!(matches!(
            allocate_checked_counter(&counter, "generation"),
            Err(CopilotError::IdOverflow(_))
        ));
        assert_eq!(counter.load(Ordering::Acquire), u64::MAX);
    }

    #[tokio::test]
    async fn session_manager_rejects_exhausted_generation_counter_with_id_overflow() {
        let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
        let store = Arc::new(
            CredentialStore::open_in_memory(
                Arc::new(StaticTestKeyStore {
                    key: Mutex::new(Some(MasterKeyBytes::from_array([0x11; 32]))),
                }),
                VaultKeyLocator::default(),
                Arc::clone(&clock),
            )
            .expect("open store"),
        );
        let meta = store
            .upsert_credential(
                &ProviderId::github_copilot(),
                &CredentialSecret::oauth(OAuthTokenSecret::new(
                    SecretString::new("gho_overflow_check").expect("secret"),
                )),
                false,
            )
            .expect("upsert");

        let broker = Arc::new(
            ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("create broker"),
        );
        let endpoints = CopilotEndpoints::for_host(CopilotHost::Public);
        let manager = CopilotSessionManager::new(store, meta.id, broker, endpoints)
            .expect("create manager")
            .with_clock(clock);

        manager.last_generation.store(u64::MAX, Ordering::Release);
        assert!(matches!(
            manager.ensure_session().await,
            Err(CopilotError::IdOverflow(_))
        ));
        assert!(matches!(
            manager.force_refresh_session(None).await,
            Err(CopilotError::IdOverflow(_))
        ));

        manager.last_generation.store(0, Ordering::Release);
        manager.last_exchange_id.store(u64::MAX, Ordering::Release);
        assert!(matches!(
            manager.probe_account_billing().await,
            Err(CopilotError::IdOverflow(_))
        ));
    }
}
