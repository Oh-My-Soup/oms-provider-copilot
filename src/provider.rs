//! [`CopilotProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1,
//! `provider_id = "github-copilot"`) strictly over the brokered
//! [`oms_sdk::HttpCredentialBroker`] boundary with Device-Code OAuth + short-lived
//! `copilot_internal/v2/token` session exchange, GitHub.com + GitHub Enterprise support,
//! billing-mode & `X-Initiator` routing, Chat Completions + Responses streaming dialects,
//! bounded pre-delta retry, and multimodal `ImageRef` support (RFC-0001 §4.3, §4.4 Slot 1,
//! R9–R11, R19, B4, B5).

use std::{
    fmt,
    future::Future,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderAccountAffinity, ProviderEvent, ProviderRequestEnvelope,
    ProviderRequestPlan, ProviderTurnResult, SecretHandleId,
};
use oms_provider_support::{
    ImagePayloadResolver, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError,
    ProjectionOutline, ReplayPayloadStore, ResponseBody, RetryPolicy, RetrySleeper,
    RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker, classify_http_response,
    estimate_plan_tokens, is_benign_empty_completion, run_pre_delta_turn,
};
use oms_sdk::{CancelSignal, EpochSnapshot, HttpCredentialBroker, Provider, SdkError};
use oms_security_runtime::ScopedHttpCredentialBroker;
use tokio::sync::mpsc;

mod http_recovery;

use self::http_recovery::{HttpRejection, alternate_integration_id, classify_request_error};
pub use self::http_recovery::{is_continuation_expired_http_error, is_copilot_identity_denial};
use crate::{
    auth::CopilotSessionManager,
    config::{
        Clock, CopilotConfig, EpochProvider, LogicalCallIdAllocator, PROVIDER_ID,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedCopilotRequest, RequestReplayStrategy,
        encode_copilot_request_with_options,
    },
    error::{CopilotError, scrub_error_with_broker},
    headers::CopilotBillingMode,
    parse::{
        CopilotFrameParser, CopilotTurnOutcome, ParseContext, StagedTurnOutcome, ThinkingCallback,
        parse_copilot_body_staged,
    },
};

/// Upper bound on pre-delta HTTP recovery re-dispatches within a single attempt (`CS-37`):
/// at most one 401 session refresh, one Responses continuation fallback, and one surface switch.
const MAX_PRE_DELTA_RECOVERY_HOPS: usize = 3;

/// Upper bound on local pre-send re-dispatches when `CopilotSessionManager` concurrently rotates
/// a handle or revokes a temporary exchange handle (`CS-37`).
const MAX_SESSION_EPOCH_RETRIES: usize = 3;

/// [`RetrySleeper`] that waits with a closure.
struct SleepFn<F>(F);

#[async_trait]
impl<F, Fut> RetrySleeper for SleepFn<F>
where
    F: Fn(Duration) -> Fut + Send + Sync,
    Fut: Future<Output = ()> + Send,
{
    async fn sleep(&self, duration: Duration) {
        (self.0)(duration).await;
    }
}

/// GitHub Copilot streaming provider implementing [`oms_sdk::Provider`] (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ZERO raw GitHub OAuth tokens or Copilot session tokens anywhere in memory or `Debug`.
/// - Operates either with an opaque static [`SecretHandleId`] via [`Self::new`] or with an
///   expiry-aware auto-refreshing [`CopilotSessionManager`] via [`Self::with_session_manager`].
/// - Delegates `Authorization: Bearer <token>` injection exclusively to
///   [`oms_sdk::HttpCredentialBroker`] with [`oms_contracts::RedirectPolicy::DenyAll`] by default.
pub struct CopilotProvider {
    config: CopilotConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    session_manager: Option<Arc<CopilotSessionManager>>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    thinking_callback: Option<ThinkingCallback>,
    replay_store: Option<Arc<dyn ReplayPayloadStore>>,
    cancel_signal: CancelSignal,
    retry_sleeper: Arc<dyn RetrySleeper>,
    learned_integration_id: Mutex<Option<String>>,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

impl fmt::Debug for CopilotProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let learned = self
            .learned_integration_id
            .lock()
            .ok()
            .and_then(|guard| guard.clone());
        formatter
            .debug_struct("CopilotProvider")
            .field("config", &self.config)
            .field("has_session_manager", &self.session_manager.is_some())
            .field("learned_integration_id", &learned)
            .field("connection_epoch", &self.connection_epoch())
            .finish_non_exhaustive()
    }
}

impl CopilotProvider {
    /// Construct a validated [`CopilotProvider`] in static pre-brokered mode using an opaque
    /// [`SecretHandleId`] already registered inside `http_broker`.
    pub fn new(
        config: CopilotConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, CopilotError> {
        config.validate()?;
        if config.secret_handle.is_none() {
            return Err(CopilotError::InvalidConfig(
                "CopilotProvider::new requires config.secret_handle; use CopilotProvider::with_session_manager for dynamic session token exchange"
                    .to_owned(),
            ));
        }
        Ok(Self {
            config,
            http_broker,
            session_manager: None,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            thinking_callback: None,
            replay_store: None,
            cancel_signal: CancelSignal::never(),
            retry_sleeper: Arc::new(TokioRetrySleeper),
            learned_integration_id: Mutex::new(None),
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Construct a validated [`CopilotProvider`] backed by an auto-refreshing
    /// [`CopilotSessionManager`] (`copilot_internal/v2/token` exchange + `ScopedHttpCredentialBroker`).
    ///
    /// Automatically binds `http_broker` to `session_manager.broker()` and `epoch_provider` to
    /// the broker's live [`oms_security_runtime::LiveEpochFence`] so handle rotations and
    /// revocations stay seamlessly synchronized.
    pub fn with_session_manager(
        config: CopilotConfig,
        session_manager: Arc<CopilotSessionManager>,
    ) -> Result<Self, CopilotError> {
        config.validate()?;
        let broker_arc = Arc::clone(session_manager.broker());
        let epoch_provider: Arc<dyn EpochProvider> = Arc::new(broker_arc.epochs().clone());
        let http_broker: Arc<dyn HttpCredentialBroker> = broker_arc;
        Ok(Self {
            config,
            http_broker,
            session_manager: Some(session_manager),
            epoch_provider,
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            thinking_callback: None,
            replay_store: None,
            cancel_signal: CancelSignal::never(),
            retry_sleeper: Arc::new(TokioRetrySleeper),
            learned_integration_id: Mutex::new(None),
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped onto every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g. [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an optional [`ImagePayloadResolver`] for multimodal
    /// [`oms_contracts::ContentBlock::ImageRef`] payloads.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Override the bounded pre-delta transient HTTP and empty-completion [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Attach a cooperative [`CancelSignal`] checked before retry attempts and during retry waits.
    pub fn with_cancel_signal(mut self, cancel_signal: CancelSignal) -> Self {
        self.cancel_signal = cancel_signal;
        self
    }

    /// Inject a custom async sleep function for retry backoff delays (defaults to
    /// [`TokioRetrySleeper`]).
    pub fn with_retry_sleep<F, Fut>(mut self, sleep: F) -> Self
    where
        F: Fn(Duration) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.retry_sleeper = Arc::new(SleepFn(sleep));
        self
    }

    /// Attach an optional live [`ThinkingCallback`] invoked on every extracted reasoning delta.
    pub fn with_thinking_callback(mut self, callback: ThinkingCallback) -> Self {
        self.thinking_callback = Some(callback);
        self
    }

    /// Persist replay attachment payloads into `store`.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = Some(store);
        self
    }

    /// Override the initial [`ConnectionEpoch`].
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID.
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub const fn config(&self) -> &CopilotConfig {
        &self.config
    }

    /// Borrow the attached [`CopilotSessionManager`], when operating in dynamic session mode.
    pub fn session_manager(&self) -> Option<&Arc<CopilotSessionManager>> {
        self.session_manager.as_ref()
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Return the currently learned working `Copilot-Integration-Id` surface, if any.
    pub fn learned_integration_id(&self) -> Option<String> {
        self.learned_integration_id
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Copilot request using the supplied
    /// opaque `secret_handle` and `account_affinity`.
    ///
    /// Strictly delegates `Authorization: Bearer <secret>` injection to
    /// [`HttpCredentialBroker`] and NEVER embeds raw secrets in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedCopilotRequest,
        secret_handle: &SecretHandleId,
        account_affinity: &ProviderAccountAffinity,
    ) -> Result<HttpBrokerRequest, CopilotError> {
        let epochs = self.epoch_provider.current_epochs();
        self.build_http_request_with_epochs(encoded, secret_handle, account_affinity, epochs)
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedCopilotRequest,
        secret_handle: &SecretHandleId,
        account_affinity: &ProviderAccountAffinity,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, CopilotError> {
        let body_bytes = serde_json::to_vec(&encoded.body)
            .map_err(|error| CopilotError::Json(error.to_string()))?;

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers: encoded.headers.clone(),
            body: body_bytes,
            secret_handle: Some(secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let mut outline = ProjectionOutline::new(&plan.messages);
        outline.mark_exchange_ends();
        let estimated_input_cost = estimate_plan_tokens(
            plan,
            self.config.instructions_override.as_deref(),
            !self.config.strip_thinking_history,
        );
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "isolate_copilot_session_and_authorization_domain",
            ],
            estimated_input_cost,
        )
    }

    /// Execute a streaming Copilot turn returning canonical [`ProviderTurnResult`] plus resolved
    /// Copilot initiator, billing mode, integration surface, and durable replay payload.
    pub async fn stream_turn_detailed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<CopilotTurnOutcome, CopilotError> {
        self.stream_turn_detailed_with_options(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Like [`Self::stream_turn_detailed`], applying [`ModelRequestOptions`].
    ///
    /// Closing the receiver of `event_tx` stops a running request at once.
    pub async fn stream_turn_detailed_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<CopilotTurnOutcome, CopilotError> {
        options.validate()?;
        let conn_epoch = self.connection_epoch();
        let policy = self.config.retry_policy;
        let state = RetryAttemptState {
            plan: &plan,
            options: &options,
            conn_epoch,
            force_full_history: AtomicBool::new(false),
            rejected_session: OnceLock::new(),
            identity_fallback_used: AtomicBool::new(false),
            active_integration_id: Mutex::new(self.learned_integration_id()),
            selected: Mutex::new(None),
            event_tx: &event_tx,
        };

        run_pre_delta_turn(
            &policy,
            &self.cancel_signal,
            self.clock.as_ref(),
            self.retry_sleeper.as_ref(),
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Cancelled => CopilotError::Broker(SdkError::Cancelled(
                    "Copilot turn cancelled during pre-delta retry".to_owned(),
                )),
                PreDeltaRetryError::Attempt(err) => err,
            },
            CopilotError::from,
            |_attempt_num, ack_tracker| self.run_single_attempt(&state, ack_tracker),
        )
        .await?;

        let selected = state
            .selected
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .ok_or_else(|| {
                CopilotError::MalformedResponse("Copilot turn ended without a reply".to_owned())
            })?;
        selected
            .commit(&event_tx, self.replay_store.as_deref())
            .await
    }

    /// Execute a streaming Copilot turn returning the strongly typed [`CopilotError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, CopilotError> {
        self.stream_turn_detailed(plan, event_tx)
            .await
            .map(|outcome| outcome.turn)
    }

    /// Execute a streaming Copilot turn with [`ModelRequestOptions`], returning the strongly typed
    /// [`CopilotError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, CopilotError> {
        self.stream_turn_detailed_with_options(plan, options, event_tx)
            .await
            .map(|outcome| outcome.turn)
    }

    fn diagnostic_broker(&self) -> Option<&ScopedHttpCredentialBroker> {
        self.session_manager
            .as_deref()
            .map(|manager| manager.broker().as_ref())
    }

    fn scrub_error(&self, error: CopilotError) -> CopilotError {
        match self.diagnostic_broker() {
            Some(broker) => scrub_error_with_broker(error, broker),
            None => error,
        }
    }

    async fn resolve_active_credentials(
        &self,
        rejected_handle: Option<&SecretHandleId>,
    ) -> Result<ActiveCredentials, CopilotError> {
        if let Some(ref manager) = self.session_manager {
            let lease = if let Some(rejected) = rejected_handle {
                manager.force_refresh_session(Some(rejected)).await?
            } else {
                manager.ensure_session().await?
            };
            return Ok(ActiveCredentials {
                secret_handle: lease.secret_handle,
                account_affinity: lease.account_affinity,
                api_base_url_override: Some(lease.api_base_url),
                billing_mode_override: Some(lease.billing.mode),
            });
        }
        let Some(ref handle) = self.config.secret_handle else {
            return Err(CopilotError::InvalidConfig(
                "no Copilot secret handle or session manager configured".to_owned(),
            ));
        };
        Ok(ActiveCredentials {
            secret_handle: handle.clone(),
            account_affinity: self.config.account_affinity.clone(),
            api_base_url_override: None,
            billing_mode_override: None,
        })
    }

    async fn run_single_attempt(
        &self,
        state: &RetryAttemptState<'_>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, CopilotError> {
        // Retrying a failed forced exchange must never resend the rejected handle.
        let mut creds = match self
            .resolve_active_credentials(state.rejected_session.get())
            .await
        {
            Ok(active) => active,
            Err(err) => return classify_request_error(self.scrub_error(err)),
        };

        let mut active_integration = state
            .active_integration_id
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let mut switched_integration_id: Option<&'static str> = None;

        let mut encoded = match self.encode(
            state.plan,
            state.options,
            &creds,
            active_integration.as_deref(),
            state.force_full_history.load(Ordering::Acquire),
        ) {
            Ok(req) => req,
            Err(err) => return PreDeltaAttemptOutcome::FatalError(self.scrub_error(err)),
        };

        let mut opened = match self
            .open_response_with_session_recovery(
                state,
                &mut creds,
                &mut encoded,
                active_integration.as_deref(),
            )
            .await
        {
            Ok(outcome) => outcome,
            Err(err) => return classify_request_error(self.scrub_error(err)),
        };

        // Bounded pre-delta recovery loop covering every order of one-shot HTTP recoveries:
        // 401 session refresh, Responses expired-continuation full-history fallback, and
        // 403 / 400 `model_not_supported` client-identity surface fallback.
        for _ in 0..MAX_PRE_DELTA_RECOVERY_HOPS {
            let Err(ref rejection) = opened else {
                break;
            };

            if self.session_manager.is_some()
                && rejection.status == 401
                && state
                    .rejected_session
                    .set(creds.secret_handle.clone())
                    .is_ok()
            {
                creds = match self
                    .resolve_active_credentials(Some(&creds.secret_handle))
                    .await
                {
                    Ok(refreshed) => refreshed,
                    Err(err) => return classify_request_error(self.scrub_error(err)),
                };
            } else if encoded.strategy == RequestReplayStrategy::Continuation
                && is_continuation_expired_http_error(rejection.status, &rejection.body)
                && !state.force_full_history.swap(true, Ordering::AcqRel)
            {
                // Re-encode below with `force_full_history = true`.
            } else if self.config.integration_id_override.is_none()
                && is_copilot_identity_denial(rejection.status, &rejection.body)
                && !state.identity_fallback_used.swap(true, Ordering::AcqRel)
            {
                let Some(next_id) = alternate_integration_id(&encoded.integration_id) else {
                    break;
                };
                active_integration = Some(next_id.to_owned());
                state
                    .active_integration_id
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone_from(&active_integration);
                switched_integration_id = Some(next_id);
            } else {
                break;
            }

            encoded = match self.encode(
                state.plan,
                state.options,
                &creds,
                active_integration.as_deref(),
                state.force_full_history.load(Ordering::Acquire),
            ) {
                Ok(reencoded) => reencoded,
                Err(err) => return PreDeltaAttemptOutcome::FatalError(self.scrub_error(err)),
            };
            opened = match self
                .open_response_with_session_recovery(
                    state,
                    &mut creds,
                    &mut encoded,
                    active_integration.as_deref(),
                )
                .await
            {
                Ok(outcome) => outcome,
                Err(err) => return classify_request_error(self.scrub_error(err)),
            };
        }

        let mut response = match opened {
            Ok(resp) => {
                if let Some(next_id) = switched_integration_id {
                    *self
                        .learned_integration_id
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = Some(next_id.to_owned());
                } else if state.identity_fallback_used.load(Ordering::Acquire) {
                    if let Some(ref learned) = active_integration {
                        *self
                            .learned_integration_id
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner) = Some(learned.clone());
                    }
                }
                resp
            }
            Err(rejection) => {
                let now_unix_ms = self.clock.now_unix_ms();
                let outcome =
                    classify_http_response(rejection.status, &rejection.headers, now_unix_ms);
                let broker = self.diagnostic_broker();
                return match outcome {
                    RetryableHttpOutcome::Retryable { retry_after, .. } => {
                        PreDeltaAttemptOutcome::RetryableError {
                            error: rejection.into_error(broker, true, retry_after),
                            emitted_any_delta: false,
                            retry_after,
                        }
                    }
                    RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                        if switched_integration_id.is_some() {
                            *self
                                .learned_integration_id
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner) = None;
                        }
                        PreDeltaAttemptOutcome::FatalError(
                            rejection.into_error(broker, false, None),
                        )
                    }
                };
            }
        };

        let parse_ctx = ParseContext {
            dialect: encoded.dialect,
            connection_epoch: state.conn_epoch,
            turn_id: state.plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            delivered_injection_ids: encoded.delivered_injection_ids,
            authorization_domain: state.plan.authorization_domain.clone(),
            initiator: encoded.initiator,
            billing_mode: encoded.billing_mode,
            integration_id: encoded.integration_id,
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };
        let thinking_callback = self.thinking_callback.as_ref();

        // Once the response has started, a lost connection is final, because the server may still
        // run and bill the first request.
        let is_sse = match response.is_sse().await {
            Ok(flag) => flag,
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(CopilotError::Broker(sdk_err));
            }
        };

        let (staged, emitted_any_delta) = if is_sse {
            let mut parser = CopilotFrameParser::new_retry_aware(
                &parse_ctx,
                &self.logical_call_ids,
                state.event_tx,
                ack_tracker,
                thinking_callback,
            );
            let mut frames = response.into_frames();
            loop {
                let is_done = match frames.next_frame().await {
                    Ok(Some(frame)) => parser.push(&frame).await,
                    Ok(None) => Ok(true),
                    Err(frame_err) => Err(CopilotError::from(frame_err)),
                };
                match is_done {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(err) => return PreDeltaAttemptOutcome::FatalError(self.scrub_error(err)),
                }
            }
            let emitted = parser.emitted_any_delta();
            match parser.finish_staged() {
                Ok(staged) => (staged, emitted),
                Err(err) => return PreDeltaAttemptOutcome::FatalError(self.scrub_error(err)),
            }
        } else {
            let body_bytes = match response.read_to_end().await {
                Ok(bytes) => bytes,
                Err(sdk_err) => {
                    return PreDeltaAttemptOutcome::FatalError(CopilotError::Broker(sdk_err));
                }
            };
            let (staged_res, emitted) = parse_copilot_body_staged(
                &body_bytes,
                &parse_ctx,
                &self.logical_call_ids,
                state.event_tx,
                ack_tracker,
                thinking_callback,
            )
            .await;
            match staged_res {
                Ok(staged) => (staged, emitted),
                Err(err) => return PreDeltaAttemptOutcome::FatalError(self.scrub_error(err)),
            }
        };

        let is_empty = is_benign_empty_completion(&staged.outcome.turn, emitted_any_delta);
        // No events here: `StagedTurnOutcome::commit` sends them after it has stored the replay
        // payload that they refer to.
        let commit = PendingTurnCommit::new(staged.outcome.turn.clone(), Vec::new());
        *state
            .selected
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(staged);

        if is_empty {
            PreDeltaAttemptOutcome::EmptyCompletion {
                result: commit,
                emitted_any_delta,
            }
        } else {
            PreDeltaAttemptOutcome::Completed(commit)
        }
    }

    fn encode(
        &self,
        plan: &ProviderRequestPlan,
        model_options: &ModelRequestOptions,
        creds: &ActiveCredentials,
        cached_integration_id: Option<&str>,
        force_full_history: bool,
    ) -> Result<EncodedCopilotRequest, CopilotError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(self.connection_epoch())
            .with_model_options(model_options)
            .with_force_full_history_fallback(force_full_history)
            .with_active_secret_handle(creds.secret_handle.as_str());
        if let Some(ref api_url) = creds.api_base_url_override {
            options = options.with_api_base_url_override(api_url);
        }
        if let Some(mode) = creds.billing_mode_override {
            options = options.with_billing_mode_override(mode);
        }
        if let Some(integration_id) = cached_integration_id {
            options = options.with_cached_integration_id(integration_id);
        }
        if let Some(ref resolver) = self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref image_resolver) = self.image_resolver {
            options = options.with_image_resolver(image_resolver.as_ref());
        }
        encode_copilot_request_with_options(&self.config, plan, &options)
    }

    async fn open_response_with_session_recovery(
        &self,
        state: &RetryAttemptState<'_>,
        creds: &mut ActiveCredentials,
        encoded: &mut EncodedCopilotRequest,
        cached_integration_id: Option<&str>,
    ) -> Result<Result<ResponseBody, HttpRejection>, CopilotError> {
        let Some(ref manager) = self.session_manager else {
            let epochs = self.epoch_provider.current_epochs();
            return self.open_response_with_epochs(encoded, creds, epochs).await;
        };

        let mut retries: usize = 0;
        loop {
            let (rev_before, epochs_before) =
                manager.with_revocation_snapshot(|| self.epoch_provider.current_epochs());
            match self
                .open_response_with_epochs(encoded, creds, epochs_before)
                .await
            {
                Ok(outcome) => return Ok(outcome),
                Err(err) if retries < MAX_SESSION_EPOCH_RETRIES => {
                    let should_retry = match &err {
                        CopilotError::Broker(SdkError::StaleEpoch(_)) => {
                            let (rev_after, epochs_now) = manager
                                .with_revocation_snapshot(|| self.epoch_provider.current_epochs());
                            let cap_delta = epochs_now
                                .capability_epoch
                                .as_u64()
                                .saturating_sub(epochs_before.capability_epoch.as_u64());
                            let rev_delta = rev_after.saturating_sub(rev_before);
                            epochs_now.lease_epoch == epochs_before.lease_epoch
                                && epochs_now.policy_epoch == epochs_before.policy_epoch
                                && cap_delta > 0
                                && cap_delta <= rev_delta
                        }
                        CopilotError::Broker(SdkError::CapabilityDenied(_)) => {
                            let now_ms = self.clock.now_unix_ms();
                            manager.cached_lease().is_some_and(|lease| {
                                lease.secret_handle != creds.secret_handle
                                    && !lease.is_expired_at(now_ms)
                            })
                        }
                        _ => false,
                    };
                    if !should_retry {
                        return Err(err);
                    }
                    let now_ms = self.clock.now_unix_ms();
                    if let Some(newer) = manager.cached_lease().filter(|lease| {
                        lease.secret_handle != creds.secret_handle && !lease.is_expired_at(now_ms)
                    }) {
                        creds.secret_handle = newer.secret_handle;
                        creds.account_affinity = newer.account_affinity;
                        creds.api_base_url_override = Some(newer.api_base_url);
                        creds.billing_mode_override = Some(newer.billing.mode);
                        *encoded = self.encode(
                            state.plan,
                            state.options,
                            creds,
                            cached_integration_id,
                            state.force_full_history.load(Ordering::Acquire),
                        )?;
                    }
                    retries = retries.saturating_add(1);
                }
                Err(err) => return Err(err),
            }
        }
    }

    async fn open_response_with_epochs(
        &self,
        encoded: &EncodedCopilotRequest,
        creds: &ActiveCredentials,
        epochs: EpochSnapshot,
    ) -> Result<Result<ResponseBody, HttpRejection>, CopilotError> {
        let request = self.build_http_request_with_epochs(
            encoded,
            &creds.secret_handle,
            &creds.account_affinity,
            epochs,
        )?;
        let mut stream_response = self.http_broker.execute_http_stream(request).await?;
        let status = stream_response.status;
        if (200..300).contains(&status) {
            return Ok(Ok(ResponseBody::new(stream_response)));
        }
        let headers = std::mem::take(&mut stream_response.headers);
        let body = ResponseBody::new(stream_response).read_error_body().await;
        Ok(Err(HttpRejection {
            status,
            headers,
            body,
        }))
    }
}

#[async_trait]
impl Provider for CopilotProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        envelope.validate()?;
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

struct ActiveCredentials {
    secret_handle: SecretHandleId,
    account_affinity: ProviderAccountAffinity,
    api_base_url_override: Option<String>,
    billing_mode_override: Option<CopilotBillingMode>,
}

struct RetryAttemptState<'a> {
    plan: &'a ProviderRequestPlan,
    options: &'a ModelRequestOptions,
    conn_epoch: ConnectionEpoch,
    force_full_history: AtomicBool,
    rejected_session: OnceLock<SecretHandleId>,
    identity_fallback_used: AtomicBool,
    active_integration_id: Mutex<Option<String>>,
    /// Whole outcome of the last completed attempt, because [`run_pre_delta_turn`] returns only the
    /// canonical turn.
    selected: Mutex<Option<StagedTurnOutcome>>,
    event_tx: &'a mpsc::Sender<ProviderEvent>,
}
