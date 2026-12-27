//! Integration tests for GitHub Enterprise host validation, Device-Code OAuth (`oms-auth`),
//! short-lived Copilot session token exchange (`copilot_internal/v2/token`), expiry-aware
//! single-flight refresh caching via `ScopedHttpCredentialBroker`, billing-mode detection,
//! and secret redaction.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_auth::{
    AuthError, CredentialSecret, CredentialStore, DeviceCodeFlowOptions, OAuthHttpRequest,
    OAuthHttpResponse, OAuthHttpTransport, OAuthSleeper, OAuthTokenSecret, ProviderId,
    SecretString, VaultKeyLocator, ZeroizingBytes,
};
use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ContentBlock, ContentDigest,
    HttpBrokerRequest, MessageRole, ProviderRequestPlan, RedirectPolicy, RunId, SessionId, TurnId,
};
use oms_platform_user::vault::{MasterKeyBytes, MasterKeyStore, VaultError};
use oms_provider_copilot::{
    COPILOT_BUSINESS_API_BASE_URL, COPILOT_CLI_OAUTH_CLIENT_ID, COPILOT_ENTERPRISE_API_BASE_URL,
    COPILOT_INDIVIDUAL_API_BASE_URL, COPILOT_PUBLIC_API_BASE_URL, Clock, CopilotAccountBilling,
    CopilotBillingMode, CopilotConfig, CopilotEndpoints, CopilotError, CopilotHost,
    CopilotProvider, CopilotSessionManager, EnterpriseHost, FixedClock, ModelProvider,
    OPENCODE_OAUTH_CLIENT_ID, PROVIDER_MODULE_ID, SystemClock, copilot_oauth_descriptor,
    detect_billing_mode, login_copilot_device_code, parse_copilot_user_account_info,
    read_token_based_billing,
};
use oms_sdk::{HttpCredentialBroker, SdkError};
use oms_security_runtime::{LiveEpochFence, ScopedHttpCredentialBroker};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};

// ============================================================================
// Test Helpers
// ============================================================================

struct InMemoryKeyStore {
    key: Mutex<Option<MasterKeyBytes>>,
}

impl InMemoryKeyStore {
    fn fixed() -> Self {
        Self {
            key: Mutex::new(Some(MasterKeyBytes::from_array([0x42; 32]))),
        }
    }
}

impl MasterKeyStore for InMemoryKeyStore {
    fn load_key(
        &self,
        _service: &str,
        _account: &str,
    ) -> Result<Option<MasterKeyBytes>, VaultError> {
        Ok(self.key.lock().expect("lock key store").clone())
    }

    fn store_key(
        &self,
        _service: &str,
        _account: &str,
        key: &MasterKeyBytes,
    ) -> Result<(), VaultError> {
        *self.key.lock().expect("lock key store") = Some(key.clone());
        Ok(())
    }

    fn delete_key(&self, _service: &str, _account: &str) -> Result<bool, VaultError> {
        Ok(self.key.lock().expect("lock key store").take().is_some())
    }
}

struct MutableClock {
    now_ms: AtomicU64,
}

impl MutableClock {
    fn new(initial_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_ms),
        }
    }

    fn advance_ms(&self, delta_ms: u64) {
        self.now_ms.fetch_add(delta_ms, Ordering::AcqRel);
    }
}

impl Clock for MutableClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

struct InstantSleeper {
    recorded: Mutex<Vec<Duration>>,
}

impl InstantSleeper {
    fn new() -> Self {
        Self {
            recorded: Mutex::new(Vec::new()),
        }
    }

    fn sleeps(&self) -> Vec<Duration> {
        self.recorded.lock().expect("lock sleeps").clone()
    }
}

#[async_trait]
impl OAuthSleeper for InstantSleeper {
    async fn sleep(&self, duration: Duration) {
        self.recorded.lock().expect("lock sleeps").push(duration);
    }
}

struct MockOAuthTransport {
    requests: Mutex<Vec<(String, String, String)>>,
    responses: Mutex<VecDeque<OAuthHttpResponse>>,
}

impl MockOAuthTransport {
    fn with_responses(responses: Vec<OAuthHttpResponse>) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            responses: Mutex::new(VecDeque::from(responses)),
        }
    }

    fn captured_requests(&self) -> Vec<(String, String, String)> {
        self.requests.lock().expect("lock requests").clone()
    }
}

#[async_trait]
impl OAuthHttpTransport for MockOAuthTransport {
    async fn send(&self, request: OAuthHttpRequest) -> Result<OAuthHttpResponse, AuthError> {
        let body_text = String::from_utf8_lossy(request.body.as_slice()).into_owned();
        self.requests
            .lock()
            .expect("lock requests")
            .push((request.method, request.url, body_text));
        self.responses
            .lock()
            .expect("lock responses")
            .pop_front()
            .ok_or_else(|| AuthError::OAuthHttp {
                status: None,
                message: "unexpected extra OAuth request".to_owned(),
            })
    }
}

fn json_oauth_response(status: u16, value: &Value) -> OAuthHttpResponse {
    OAuthHttpResponse {
        status,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: ZeroizingBytes::new(serde_json::to_vec(value).expect("serialize JSON")),
    }
}

#[derive(Debug, Clone)]
struct CapturedHttp {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http(stream: &mut TcpStream) -> CapturedHttp {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let read_len = stream.read(&mut tmp).await.expect("read HTTP request");
        if read_len == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&tmp[..read_len]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let path = parts.next().unwrap_or("").to_owned();

    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((key, val)) = line.split_once(':') {
            let lower = key.trim().to_ascii_lowercase();
            let value = val.trim().to_owned();
            if lower == "content-length" {
                content_length = value.parse::<usize>().unwrap_or(0);
            }
            headers.insert(lower, value);
        }
    }

    let already = buf.len().saturating_sub(header_end);
    let mut body = buf[header_end..].to_vec();
    if content_length > already {
        let mut rest = vec![0u8; content_length - already];
        stream.read_exact(&mut rest).await.expect("read HTTP body");
        body.extend_from_slice(&rest);
    }

    CapturedHttp {
        method,
        path,
        headers,
        body,
    }
}

async fn write_json_response(stream: &mut TcpStream, status_line: &str, body: &Value) {
    let bytes = serde_json::to_vec(body).expect("serialize JSON");
    let header = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    stream
        .write_all(header.as_bytes())
        .await
        .expect("write header");
    stream.write_all(&bytes).await.expect("write body");
    stream.flush().await.expect("flush");
}

async fn write_sse_response(stream: &mut TcpStream, events: &[&str]) {
    let mut body = Vec::new();
    for event in events {
        body.extend_from_slice(event.as_bytes());
    }
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .await
        .expect("write sse header");
    stream.write_all(&body).await.expect("write sse body");
    stream.flush().await.expect("flush sse");
}

fn future_base_unix_ms() -> u64 {
    // Keep synthetic test timestamps cleanly ahead of SystemClock so ScopedHttpCredentialBroker's
    // wall-clock CredentialBounds check allows live broker execution while MutableClock controls
    // expiry transitions deterministically.
    SystemClock.now_unix_ms().saturating_add(3_600_000)
}

fn minimal_user_plan(text: &str) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::initial(),
        attempt_id: AttemptId::initial(),
        model: "gpt-4.1".to_owned(),
        messages: vec![CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::initial(),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: text.to_owned(),
            }],
            created_at_unix_ms: 1_700_000_000_000,
            injection_receipts: Vec::new(),
        }],
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-main").expect("domain"),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

// ============================================================================
// Enterprise Host Validation Tests
// ============================================================================

#[test]
fn enterprise_host_accepts_valid_https_and_bare_domains() {
    let bare = EnterpriseHost::parse("company.ghe.com").expect("valid bare GHE host");
    assert_eq!(bare.as_str(), "company.ghe.com");
    assert_eq!(
        bare.device_code_url(),
        "https://company.ghe.com/login/device/code"
    );
    assert_eq!(
        bare.access_token_url(),
        "https://company.ghe.com/login/oauth/access_token"
    );
    assert_eq!(bare.github_api_base_url(), "https://api.company.ghe.com");
    assert_eq!(
        bare.token_exchange_url(),
        "https://api.company.ghe.com/copilot_internal/v2/token"
    );
    assert_eq!(
        bare.default_copilot_api_base_url(),
        "https://copilot-api.company.ghe.com"
    );

    let https = EnterpriseHost::parse("https://ACME-Corp.GHE.com/").expect("valid https GHE");
    assert_eq!(https.as_str(), "acme-corp.ghe.com");

    let explicit_443 =
        EnterpriseHost::parse("https://corp.ghe.com:443").expect("valid explicit 443");
    assert_eq!(explicit_443.as_str(), "corp.ghe.com");

    let already_api = EnterpriseHost::parse("api.corp.ghe.com").expect("api prefix");
    assert_eq!(
        already_api.github_api_base_url(),
        "https://api.corp.ghe.com"
    );

    let already_copilot =
        EnterpriseHost::parse("copilot-api.corp.ghe.com").expect("copilot-api prefix");
    assert_eq!(
        already_copilot.default_copilot_api_base_url(),
        "https://copilot-api.corp.ghe.com"
    );
}

#[test]
fn enterprise_host_rejects_http_userinfo_traversal_and_unsafe_targets() {
    let rejected_inputs = [
        "",
        "   ",
        // Plain HTTP and non-HTTPS schemes
        "http://company.ghe.com",
        "HTTP://company.ghe.com",
        "ftp://company.ghe.com",
        "file:///etc/passwd",
        "javascript:alert(1)",
        // Embedded URL userinfo
        "user@company.ghe.com",
        "user:secret-password@company.ghe.com",
        "https://user@company.ghe.com",
        "https://user:secret-password@company.ghe.com",
        // Paths and traversal
        "company.ghe.com/api",
        "https://company.ghe.com/v1",
        "company.ghe.com/../etc",
        "https://company.ghe.com/../secret",
        "https://company.ghe.com/%2e%2e/secret",
        "https://company.ghe.com/%2fadmin",
        "https://company.ghe.com/%5cadmin",
        "company.ghe.com\\admin",
        "company..ghe.com",
        // Query, fragment, non-443 ports
        "https://company.ghe.com?token=leak",
        "https://company.ghe.com#frag",
        "https://company.ghe.com:8443",
        "company.ghe.com:80",
        // Localhost, IP literals, single-label, control chars, public github.com
        "localhost",
        "https://localhost",
        "sub.localhost",
        "127.0.0.1",
        "https://127.0.0.1",
        "https://[::1]",
        "10.0.0.1",
        "intranet",
        "bad host.ghe.com",
        "bad\r\nhost.ghe.com",
        "-leading.ghe.com",
        "trailing-.ghe.com",
        "company.ghe.com.",
        "github.com",
        "https://api.github.com",
        "www.github.com",
    ];

    for raw in rejected_inputs {
        let err = EnterpriseHost::parse(raw).expect_err(&format!("must reject `{raw}`"));
        assert!(
            matches!(err, CopilotError::InvalidEnterpriseHost(_)),
            "unexpected error variant for `{raw}`: {err:?}"
        );
        // Never leak userinfo passwords into error diagnostics.
        assert!(
            !err.to_string().contains("secret-password"),
            "error message leaked userinfo secret for `{raw}`"
        );
    }
}

#[test]
fn copilot_host_resolves_public_and_enterprise_oauth_identities_and_validates_endpoints() {
    assert_eq!(
        CopilotHost::from_optional_enterprise(None).expect("none"),
        CopilotHost::Public
    );
    assert_eq!(
        CopilotHost::from_optional_enterprise(Some("  ")).expect("blank"),
        CopilotHost::Public
    );
    assert_eq!(
        CopilotHost::from_optional_enterprise(Some("github.com")).expect("github.com"),
        CopilotHost::Public
    );
    assert_eq!(
        CopilotHost::from_optional_enterprise(Some("https://api.github.com")).expect("api.github"),
        CopilotHost::Public
    );
    // Still rejects plain HTTP even for github.com!
    assert!(CopilotHost::from_optional_enterprise(Some("http://github.com")).is_err());

    let public = CopilotHost::Public;
    assert_eq!(public.oauth_client_id(), OPENCODE_OAUTH_CLIENT_ID);
    assert_eq!(
        public
            .validate_advertised_api_endpoint("https://api.business.githubcopilot.com/")
            .expect("business endpoint"),
        COPILOT_BUSINESS_API_BASE_URL
    );
    assert!(
        public
            .validate_advertised_api_endpoint("http://api.githubcopilot.com")
            .is_err()
    );
    assert!(
        public
            .validate_advertised_api_endpoint("https://evil.example.com")
            .is_err()
    );

    let ghe = CopilotHost::from_optional_enterprise(Some("https://acme.ghe.com"))
        .expect("enterprise host");
    assert!(ghe.is_enterprise());
    assert_eq!(ghe.oauth_client_id(), COPILOT_CLI_OAUTH_CLIENT_ID);
    assert_eq!(
        ghe.validate_advertised_api_endpoint("https://copilot-api.acme.ghe.com/")
            .expect("ghe endpoint"),
        "https://copilot-api.acme.ghe.com"
    );
    assert!(
        ghe.validate_advertised_api_endpoint("https://copilot-api.other.ghe.com")
            .is_err()
    );
}

// ============================================================================
// GitHub Device-Code OAuth Integration (`oms-auth`)
// ============================================================================

#[tokio::test]
async fn device_code_login_supports_public_and_enterprise_and_persists_encrypted_credential() {
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(future_base_unix_ms()));
    let store = CredentialStore::open_in_memory(
        Arc::new(InMemoryKeyStore::fixed()),
        VaultKeyLocator::default(),
        Arc::clone(&clock),
    )
    .expect("open in-memory store");

    let ghe_host =
        CopilotHost::enterprise(EnterpriseHost::parse("enterprise.ghe.com").expect("ghe"));
    let descriptor = copilot_oauth_descriptor(&ghe_host);
    assert_eq!(descriptor.client_id, COPILOT_CLI_OAUTH_CLIENT_ID);
    assert_eq!(
        descriptor.device_authorization_url.as_deref(),
        Some("https://enterprise.ghe.com/login/device/code")
    );
    assert_eq!(
        descriptor.token_url,
        "https://enterprise.ghe.com/login/oauth/access_token"
    );

    let public_desc = copilot_oauth_descriptor(&CopilotHost::Public);
    assert_eq!(public_desc.client_id, OPENCODE_OAUTH_CLIENT_ID);

    let raw_gh_token = "gho_super_secret_device_oauth_token_abc123";
    let transport = MockOAuthTransport::with_responses(vec![
        json_oauth_response(
            200,
            &json!({
                "device_code": "dc_secret_xyz",
                "user_code": "ABCD-1234",
                "verification_uri": "https://enterprise.ghe.com/login/device",
                "expires_in": 900,
                "interval": 2
            }),
        ),
        json_oauth_response(200, &json!({ "error": "authorization_pending" })),
        json_oauth_response(200, &json!({ "error": "slow_down", "interval": 4 })),
        json_oauth_response(
            200,
            &json!({
                "access_token": raw_gh_token,
                "token_type": "bearer",
                "scope": "read:user"
            }),
        ),
    ]);
    let sleeper = InstantSleeper::new();
    let mut prompted_code = String::new();

    let meta = login_copilot_device_code(
        &ghe_host,
        &store,
        &transport,
        &sleeper,
        DeviceCodeFlowOptions {
            max_polls: 10,
            min_poll_interval: Duration::from_secs(1),
            ..DeviceCodeFlowOptions::default()
        },
        |prompt| {
            prompted_code = prompt.user_code.clone();
            assert_eq!(
                prompt.verification_uri,
                "https://enterprise.ghe.com/login/device"
            );
        },
    )
    .await
    .expect("device login succeeds");

    assert_eq!(prompted_code, "ABCD-1234");
    assert_eq!(meta.provider, ProviderId::github_copilot());
    assert_eq!(
        sleeper.sleeps(),
        vec![Duration::from_secs(2), Duration::from_secs(4)]
    );

    let requests = transport.captured_requests();
    assert_eq!(requests.len(), 4);
    assert_eq!(
        requests[0].1,
        "https://enterprise.ghe.com/login/device/code"
    );
    assert!(requests[0].2.contains(COPILOT_CLI_OAUTH_CLIENT_ID));
    assert_eq!(
        requests[1].1,
        "https://enterprise.ghe.com/login/oauth/access_token"
    );

    let (_loaded_meta, loaded_secret) = store.load_secret(meta.id).expect("load secret");
    match &loaded_secret {
        CredentialSecret::OAuth(oauth) => {
            assert_eq!(oauth.access_token.expose_secret(), raw_gh_token);
            assert_eq!(oauth.enterprise_url.as_deref(), Some("enterprise.ghe.com"));
            assert_eq!(
                oauth.api_endpoint.as_deref(),
                Some("https://copilot-api.enterprise.ghe.com")
            );
        }
        other => panic!("expected OAuth secret, got {other:?}"),
    }
}

// ============================================================================
// Short-Lived Session Token Exchange, Caching, Refresh, 401 Recovery, Redaction
// ============================================================================

#[tokio::test]
async fn session_token_exchange_caches_coalesces_refreshes_on_expiry_and_revokes_old_handles() {
    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let raw_github_oauth = "gho_long_lived_secret_token_999999";
    let stored_meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(SecretString::new(raw_github_oauth).expect("secret"))
                    .with_account_id("octocat"),
            ),
            false,
        )
        .expect("store oauth credential");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback server");
    let addr = listener.local_addr().expect("local addr");
    let base_url = format!("http://{addr}");

    let exchange_count = Arc::new(AtomicUsize::new(0));
    let captured_exchanges = Arc::new(Mutex::new(Vec::<CapturedHttp>::new()));
    let captured_chats = Arc::new(Mutex::new(Vec::<CapturedHttp>::new()));
    let chat_count = Arc::new(AtomicUsize::new(0));

    let server_exchange_count = Arc::clone(&exchange_count);
    let server_exchanges = Arc::clone(&captured_exchanges);
    let server_chats = Arc::clone(&captured_chats);
    let server_chat_count = Arc::clone(&chat_count);
    let server_base_url = base_url.clone();
    let server_clock = Arc::clone(&clock);

    let server_handle = tokio::spawn(async move {
        // Expect:
        // 1. Exchange #1 (coalesced across 4 concurrent ensure_session calls)
        // 2. Chat #1 (returns 401 to test forced session refresh)
        // 3. Exchange #2 (triggered by 401 recovery)
        // 4. Chat #2 (returns 200 SSE with new token)
        // 5. Exchange #3 (triggered after clock advances into refresh skew window)
        // 6. Account billing probe (/copilot_internal/user)
        for _ in 0..6 {
            let (mut stream, _) = listener.accept().await.expect("accept connection");
            let req = read_http(&mut stream).await;
            if req.path == "/copilot_internal/v2/token" {
                let seq = server_exchange_count.fetch_add(1, Ordering::AcqRel) + 1;
                server_exchanges.lock().expect("lock").push(req);
                let exp_secs = (server_clock.now_unix_ms() / 1_000) + 1_800;
                let session_token = format!(
                    "tid=session_secret_token_gen_{seq};exp={exp_secs};sku=copilot_for_business_seat"
                );
                write_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "token": session_token,
                        "expires_at": exp_secs,
                        "refresh_in": 1500,
                        "sku": "copilot_for_business_seat",
                        "endpoints": { "api": server_base_url },
                        "token_based_billing": false
                    }),
                )
                .await;
            } else if req.path == "/copilot_internal/user" {
                write_json_response(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "copilot_plan": "business",
                        "token_based_billing": true,
                        "endpoints": { "api": server_base_url },
                        "quota_snapshots": {
                            "premium_interactions": {
                                "token_based_billing": true
                            }
                        }
                    }),
                )
                .await;
            } else if req.path == "/chat/completions" {
                let cseq = server_chat_count.fetch_add(1, Ordering::AcqRel) + 1;
                server_chats.lock().expect("lock").push(req);
                if cseq == 1 {
                    write_json_response(
                        &mut stream,
                        "401 Unauthorized",
                        &json!({ "error": { "code": "token_expired", "message": "expired" } }),
                    )
                    .await;
                } else {
                    write_sse_response(
                        &mut stream,
                        &[
                            "data: {\"id\":\"chatcmpl-copilot-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello from Copilot!\"}}]}\n\n",
                            "data: {\"id\":\"chatcmpl-copilot-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}\n\n",
                            "data: [DONE]\n\n",
                        ],
                    )
                    .await;
                }
            }
        }
    });

    let fence = LiveEpochFence::initial();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(fence).expect("create broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("loopback endpoints");
    let manager = Arc::new(
        CopilotSessionManager::new(
            Arc::clone(&store),
            stored_meta.id,
            Arc::clone(&broker),
            endpoints,
        )
        .expect("create manager")
        .with_clock(Arc::clone(&clock) as Arc<dyn Clock>)
        .with_refresh_skew_ms(300_000),
    );

    // 1. Concurrent ensure_session() callers coalesce into a SINGLE /copilot_internal/v2/token exchange.
    let (lease_a, lease_b, lease_c, lease_d) = tokio::join!(
        manager.ensure_session(),
        manager.ensure_session(),
        manager.ensure_session(),
        manager.ensure_session(),
    );
    let lease_gen1 = lease_a.expect("lease a");
    assert_eq!(lease_gen1, lease_b.expect("lease b"));
    assert_eq!(lease_gen1, lease_c.expect("lease c"));
    assert_eq!(lease_gen1, lease_d.expect("lease d"));
    assert_eq!(exchange_count.load(Ordering::Acquire), 1);
    assert_eq!(lease_gen1.generation, 1);
    assert_eq!(lease_gen1.billing.mode, CopilotBillingMode::Business);
    assert_eq!(lease_gen1.billing.token_based_billing, Some(false));

    // Verify exchange request carried broker-injected `token <github_oauth>` and NO CAPI version header.
    {
        let exchanges = captured_exchanges.lock().expect("lock exchanges");
        assert_eq!(exchanges.len(), 1);
        assert_eq!(exchanges[0].method, "GET");
        assert_eq!(exchanges[0].body, Vec::<u8>::new());
        assert_eq!(
            exchanges[0]
                .headers
                .get("authorization")
                .map(String::as_str),
            Some(format!("token {raw_github_oauth}").as_str())
        );
        assert!(exchanges[0].headers.contains_key("editor-version"));
        assert!(exchanges[0].headers.contains_key("editor-plugin-version"));
        assert!(!exchanges[0].headers.contains_key("x-github-api-version"));
    }

    // 2. Subsequent ensure_session() within validity hits cache (0 new exchanges).
    let cached = manager.ensure_session().await.expect("cached lease");
    assert_eq!(cached.generation, 1);
    assert_eq!(exchange_count.load(Ordering::Acquire), 1);

    // 3. CopilotProvider::with_session_manager runs a turn, gets HTTP 401 with gen-1 token,
    //    auto-refreshes to gen-2 token, and succeeds!
    let config = CopilotConfig::for_session_manager(
        CopilotHost::Public,
        "gpt-4.1",
        stored_meta.account_affinity.clone(),
    );
    let provider = CopilotProvider::with_session_manager(config.clone(), Arc::clone(&manager))
        .expect("create provider")
        .with_clock(Arc::clone(&clock) as Arc<dyn Clock>);

    // Verify secret redaction across ALL provider structs BEFORE & AFTER token exchange!
    let debug_dump = format!("{config:?}\n{lease_gen1:?}\n{manager:?}\n{provider:?}");
    assert!(!debug_dump.contains(raw_github_oauth));
    assert!(!debug_dump.contains("session_secret_token_gen_1"));
    assert!(!debug_dump.contains(lease_gen1.secret_handle.as_str()));
    assert!(debug_dump.contains("<REDACTED>"));

    let (tx, mut rx) = mpsc::channel(32);
    let turn = provider
        .stream_turn(minimal_user_plan("Hi Copilot"), tx)
        .await
        .expect("turn recovers from 401 via fresh session token");
    assert_eq!(
        turn.assistant_content,
        vec![ContentBlock::Text {
            text: "Hello from Copilot!".to_owned()
        }]
    );
    assert_eq!(exchange_count.load(Ordering::Acquire), 2);
    assert_eq!(chat_count.load(Ordering::Acquire), 2);

    // Confirm Chat #1 used gen-1 token and Chat #2 used gen-2 token (injected strictly by broker).
    {
        let chats = captured_chats.lock().expect("lock chats");
        assert_eq!(chats.len(), 2);
        assert!(
            chats[0]
                .headers
                .get("authorization")
                .is_some_and(|val| val.starts_with("Bearer tid=session_secret_token_gen_1"))
        );
        assert!(
            chats[1]
                .headers
                .get("authorization")
                .is_some_and(|val| val.starts_with("Bearer tid=session_secret_token_gen_2"))
        );
    }

    // Confirm old gen-1 handle was revoked from ScopedHttpCredentialBroker!
    let live_epochs = broker.epochs().current();
    let stale_req = HttpBrokerRequest {
        method: "POST".to_owned(),
        url: format!("{base_url}/chat/completions"),
        headers: BTreeMap::new(),
        body: b"{}".to_vec(),
        secret_handle: Some(lease_gen1.secret_handle.clone()),
        credential_header: Some("authorization".to_owned()),
        credential_prefix: Some("Bearer ".to_owned()),
        credential_scope: Some(oms_contracts::CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: stored_meta.account_affinity.clone(),
        }),
        redirect_policy: RedirectPolicy::DenyAll,
        timeout_ms: 5_000,
        lease_epoch: live_epochs.lease_epoch,
        policy_epoch: live_epochs.policy_epoch,
        capability_epoch: live_epochs.capability_epoch,
    };
    assert!(
        broker.execute_http(stale_req).await.is_err(),
        "revoked gen-1 handle must be rejected by broker"
    );

    // 4. Advance clock past refresh_in / skew window -> triggers Exchange #3 automatically.
    clock.advance_ms(1_550_000);
    let lease_gen3 = manager.ensure_session().await.expect("refreshed gen-3");
    assert_eq!(lease_gen3.generation, 3);
    assert_eq!(exchange_count.load(Ordering::Acquire), 3);

    // 5. Probe /copilot_internal/user updates billing metadata cleanly.
    let probed = manager
        .probe_account_billing()
        .await
        .expect("probe billing");
    assert_eq!(probed.billing.mode, CopilotBillingMode::Business);
    assert_eq!(probed.billing.token_based_billing, Some(true));
    assert_eq!(
        manager
            .cached_lease()
            .expect("cached")
            .billing
            .token_based_billing,
        Some(true)
    );

    // Drain events to confirm clean completion.
    let mut saw_completed = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, oms_contracts::ProviderEvent::Completed(_)) {
            saw_completed = true;
        }
    }
    assert!(saw_completed);

    server_handle.await.expect("mock server exited cleanly");
}

#[test]
fn billing_mode_detection_covers_individual_business_enterprise_and_token_based_billing() {
    let public = CopilotHost::Public;
    let ghe = CopilotHost::enterprise(EnterpriseHost::parse("corp.ghe.com").expect("ghe"));

    assert_eq!(
        detect_billing_mode(
            Some("individual_pro"),
            None,
            Some(COPILOT_INDIVIDUAL_API_BASE_URL),
            &public,
            None,
            None
        ),
        CopilotBillingMode::Individual
    );
    assert_eq!(
        detect_billing_mode(
            Some("business"),
            None,
            Some(COPILOT_BUSINESS_API_BASE_URL),
            &public,
            None,
            None
        ),
        CopilotBillingMode::Business
    );
    assert_eq!(
        detect_billing_mode(
            None,
            Some("copilot_enterprise_seat"),
            Some(COPILOT_ENTERPRISE_API_BASE_URL),
            &public,
            None,
            None
        ),
        CopilotBillingMode::Enterprise
    );
    assert_eq!(
        detect_billing_mode(None, None, None, &ghe, None, None),
        CopilotBillingMode::Enterprise
    );
    assert_eq!(
        detect_billing_mode(
            None,
            None,
            Some(COPILOT_PUBLIC_API_BASE_URL),
            &public,
            Some(true),
            None
        ),
        CopilotBillingMode::Individual
    );

    // `token_based_billing` parsing rules (true wins over false; absent -> None).
    assert_eq!(
        read_token_based_billing(&json!({ "token_based_billing": true })),
        Some(true)
    );
    assert_eq!(
        read_token_based_billing(&json!({
            "token_based_billing": false,
            "quota_snapshots": { "premium_interactions": { "token_based_billing": true } }
        })),
        Some(true)
    );
    assert_eq!(
        read_token_based_billing(&json!({
            "quota_snapshots": { "premium_interactions": { "token_based_billing": false } }
        })),
        Some(false)
    );
    assert_eq!(read_token_based_billing(&json!({})), None);

    let endpoints = CopilotEndpoints::for_host(CopilotHost::Public);
    let parsed = parse_copilot_user_account_info(
        &json!({
            "copilot_plan": "enterprise",
            "endpoints": { "api": "https://api.enterprise.githubcopilot.com/" },
            "token_based_billing": false
        }),
        &endpoints,
    )
    .expect("parse user account info");
    assert_eq!(
        parsed.api_endpoint.as_deref(),
        Some(COPILOT_ENTERPRISE_API_BASE_URL)
    );
    assert_eq!(
        parsed.billing,
        CopilotAccountBilling {
            mode: CopilotBillingMode::Enterprise,
            token_based_billing: Some(false),
            sku: None,
            copilot_plan: Some("enterprise".to_owned()),
        }
    );
}

async fn exchange_fixture() -> (
    TcpListener,
    Arc<MutableClock>,
    Arc<CopilotSessionManager>,
    CopilotConfig,
) {
    let clock = Arc::new(MutableClock::new(future_base_unix_ms()));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );
    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(OAuthTokenSecret::new(
                SecretString::new("gho_fixture").expect("secret"),
            )),
            false,
        )
        .expect("upsert");
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let base = format!("http://{}", listener.local_addr().expect("addr"));
    let endpoints = CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base, &base)
        .expect("endpoints");
    let broker =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("broker"));
    let manager = CopilotSessionManager::new(store, meta.id, broker, endpoints)
        .expect("manager")
        .with_clock(Arc::clone(&clock) as Arc<dyn Clock>);
    let config =
        CopilotConfig::for_session_manager(CopilotHost::Public, "gpt-4.1", meta.account_affinity);
    (listener, clock, Arc::new(manager), config)
}

async fn answer_exchange(listener: &TcpListener, expires_at: Option<u64>) {
    let (mut stream, _) = listener.accept().await.expect("exchange");
    assert_eq!(
        read_http(&mut stream).await.path,
        "/copilot_internal/v2/token"
    );
    let Some(expiry) = expires_at else {
        write_json_response(
            &mut stream,
            "503 Unavailable\r\nRetry-After: 3",
            &json!({"message":"busy"}),
        )
        .await;
        return;
    };

    let base = format!("http://{}", listener.local_addr().expect("addr"));
    write_json_response(
        &mut stream,
        "200 OK",
        &json!({
            "token": "tid=test_session", "expires_at": expiry, "refresh_in": 1500,
            "endpoints": {"api": base}
        }),
    )
    .await;
}

#[tokio::test]
async fn transient_exchange_retries_before_sending_the_model_request() {
    check_exchange_retry(false).await;
}

#[tokio::test]
async fn transient_exchange_after_401_never_replays_the_rejected_handle() {
    check_exchange_retry(true).await;
}

async fn check_exchange_retry(after_rejection: bool) {
    let (listener, clock, manager, config) = exchange_fixture().await;
    let expires_at = clock.now_unix_ms() / 1000 + 1800;
    let server = tokio::spawn(async move {
        if after_rejection {
            answer_exchange(&listener, Some(expires_at)).await;
            let (mut stream, _) = listener.accept().await.expect("initial request");
            assert_eq!(read_http(&mut stream).await.path, "/chat/completions");
            write_json_response(
                &mut stream,
                "401 Unauthorized",
                &json!({"message":"expired"}),
            )
            .await;
        }

        answer_exchange(&listener, None).await;
        answer_exchange(&listener, Some(expires_at)).await;
        let (mut stream, _) = listener.accept().await.expect("model request");
        assert_eq!(read_http(&mut stream).await.path, "/chat/completions");
        write_sse_response(&mut stream, &[
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n",
        ]).await;
    });
    let sleeps = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&sleeps);
    let provider = CopilotProvider::with_session_manager(config, manager)
        .expect("provider")
        .with_clock(clock)
        .with_retry_sleep(move |delay| {
            recorded.lock().expect("lock").push(delay);
            std::future::ready(())
        });
    let (tx, _rx) = mpsc::channel(32);
    provider
        .stream_turn(minimal_user_plan("hello"), tx)
        .await
        .expect("retry exchange");
    assert_eq!(*sleeps.lock().expect("lock"), [Duration::from_secs(3)]);
    server.await.expect("server");
}

#[tokio::test]
async fn transient_exchange_falls_back_only_during_proactive_refresh() {
    let (listener, clock, manager, _) = exchange_fixture().await;
    let expires_at = clock.now_unix_ms() / 1000 + 1800;
    let server = tokio::spawn(async move {
        answer_exchange(&listener, Some(expires_at)).await;
        for _ in 0..3 {
            answer_exchange(&listener, None).await;
        }
    });
    let lease = manager.ensure_session().await.expect("first lease");
    clock.advance_ms(1_501_000);
    assert_eq!(manager.ensure_session().await.expect("still valid"), lease);
    assert!(matches!(
        manager
            .force_refresh_session(Some(&lease.secret_handle))
            .await,
        Err(CopilotError::TokenExchangeFailed { status: 503, .. })
    ));
    clock.advance_ms(300_000);
    assert!(matches!(
        manager.ensure_session().await,
        Err(CopilotError::TokenExchangeFailed { status: 503, .. })
    ));
    server.await.expect("server");
}

#[tokio::test]
async fn token_exchange_scrubs_secrets_rejects_malformed_or_untrusted_payloads_and_revokes_on_invalidate()
 {
    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let raw_gh_secret = "gho_must_never_leak_into_errors_777777";
    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(SecretString::new(raw_gh_secret).expect("secret"))
                    .with_account_id("security-test"),
            ),
            false,
        )
        .expect("upsert");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");
    let server_base_url = base_url.clone();

    let server = tokio::spawn(async move {
        // 1. 403 echoing the raw GitHub OAuth secret in the error body.
        let (mut s1, _) = listener.accept().await.expect("accept 1");
        let _ = read_http(&mut s1).await;
        write_json_response(
            &mut s1,
            "403 Forbidden",
            &json!({ "message": format!("token rejected: {raw_gh_secret}") }),
        )
        .await;

        // 1b. 429 that says when to try again.
        let (mut throttled, _) = listener.accept().await.expect("accept 1b");
        let _ = read_http(&mut throttled).await;
        write_json_response(
            &mut throttled,
            "429 Too Many Requests\r\nRetry-After: 17",
            &json!({ "message": "slow down" }),
        )
        .await;

        // 2. 200 missing `token` field.
        let (mut s2, _) = listener.accept().await.expect("accept 2");
        let _ = read_http(&mut s2).await;
        write_json_response(
            &mut s2,
            "200 OK",
            &json!({ "expires_at": (base_ms / 1_000) + 600 }),
        )
        .await;

        // 3. 200 already expired token.
        let (mut s3, _) = listener.accept().await.expect("accept 3");
        let _ = read_http(&mut s3).await;
        write_json_response(
            &mut s3,
            "200 OK",
            &json!({ "token": "tid=stale", "expires_at": (base_ms / 1_000) - 10 }),
        )
        .await;

        // 4. 200 advertising an untrusted third-party API endpoint.
        let (mut s4, _) = listener.accept().await.expect("accept 4");
        let _ = read_http(&mut s4).await;
        write_json_response(
            &mut s4,
            "200 OK",
            &json!({
                "token": "tid=evil_redirect",
                "expires_at": (base_ms / 1_000) + 600,
                "endpoints": { "api": "https://evil.example.com" }
            }),
        )
        .await;

        // 5. 200 valid response for invalidate_and_revoke verification.
        let (mut s5, _) = listener.accept().await.expect("accept 5");
        let _ = read_http(&mut s5).await;
        write_json_response(
            &mut s5,
            "200 OK",
            &json!({
                "token": "tid=valid_for_revoke",
                "expires_at": (base_ms / 1_000) + 600,
                "endpoints": { "api": server_base_url }
            }),
        )
        .await;
    });

    let fence = LiveEpochFence::initial();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(fence).expect("broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("endpoints");
    let manager =
        CopilotSessionManager::new(Arc::clone(&store), meta.id, Arc::clone(&broker), endpoints)
            .expect("manager")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>);

    // 1. Secret echoed by upstream 403 is scrubbed from error Display and Debug.
    let err1 = manager.ensure_session().await.expect_err("403 must fail");
    assert!(matches!(
        err1,
        CopilotError::TokenExchangeFailed { status: 403, .. }
    ));
    let rendered = format!("{err1} | {err1:?}");
    assert!(
        !rendered.contains(raw_gh_secret),
        "raw secret leaked into token exchange error: {rendered}"
    );

    // 1b. The delay that GitHub asks for reaches the runtime.
    let throttled = manager.ensure_session().await.expect_err("429 must fail");
    assert!(matches!(
        SdkError::from(throttled),
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            ..
        } if delay == Duration::from_secs(17)
    ));

    // 2. and 3. A reply without a token or with an expired one is no refusal with status 200.
    for case in ["missing token", "expired token"] {
        let error = manager.ensure_session().await.expect_err(case);
        assert!(
            matches!(error, CopilotError::MalformedResponse(_)),
            "{case}"
        );
        assert!(
            matches!(SdkError::from(error), SdkError::Internal(_)),
            "{case}"
        );
    }

    // 4. Untrusted third-party endpoint rejected fail-closed.
    assert!(matches!(
        manager.ensure_session().await,
        Err(CopilotError::InvalidEndpointUrl(_))
    ));

    // 5. Valid exchange followed by invalidate_and_revoke removes cache and revokes broker handle.
    let lease = manager.ensure_session().await.expect("valid lease");
    assert!(manager.cached_lease().is_some());
    assert!(manager.invalidate_and_revoke());
    assert!(manager.cached_lease().is_none());
    assert!(!manager.invalidate_and_revoke());
    assert!(!broker.revoke_secret(&lease.secret_handle));

    server.await.expect("server done");
}

#[tokio::test]
async fn session_manager_uses_oauth_refresher_when_github_token_returns_401() {
    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(SecretString::new("gho_stale_access").expect("secret"))
                    .with_refresh_token(SecretString::new("ghr_refresh_token_1").expect("refresh"))
                    .with_account_id("refresh-user"),
            ),
            false,
        )
        .expect("upsert");

    let oauth_transport = Arc::new(MockOAuthTransport::with_responses(vec![
        json_oauth_response(
            200,
            &json!({
                "access_token": "gho_fresh_access_after_refresh",
                "refresh_token": "ghr_refresh_token_2",
                "expires_in": 28800,
                "token_type": "bearer"
            }),
        ),
    ]));
    let descriptors = Arc::new(std::sync::RwLock::new(BTreeMap::from([(
        ProviderId::github_copilot(),
        copilot_oauth_descriptor(&CopilotHost::Public),
    )])));
    let refresher = Arc::new(oms_auth::OAuthRefreshCoordinator::new(
        Arc::clone(&store),
        oauth_transport,
        descriptors,
    ));

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");
    let server_base_url = base_url.clone();

    let server = tokio::spawn(async move {
        // Attempt 1 receives stale token -> 401
        let (mut s1, _) = listener.accept().await.expect("accept 1");
        let r1 = read_http(&mut s1).await;
        assert_eq!(
            r1.headers.get("authorization").map(String::as_str),
            Some("token gho_stale_access")
        );
        write_json_response(
            &mut s1,
            "401 Unauthorized",
            &json!({ "message": "Bad credentials" }),
        )
        .await;

        // Attempt 2 receives refreshed token -> 200
        let (mut s2, _) = listener.accept().await.expect("accept 2");
        let r2 = read_http(&mut s2).await;
        assert_eq!(
            r2.headers.get("authorization").map(String::as_str),
            Some("token gho_fresh_access_after_refresh")
        );
        write_json_response(
            &mut s2,
            "200 OK",
            &json!({
                "token": "tid=recovered_after_oauth_refresh",
                "expires_at": (base_ms / 1_000) + 1800,
                "endpoints": { "api": server_base_url }
            }),
        )
        .await;
    });

    let fence = LiveEpochFence::initial();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(fence).expect("broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("endpoints");
    let manager =
        CopilotSessionManager::new(Arc::clone(&store), meta.id, Arc::clone(&broker), endpoints)
            .expect("manager")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>)
            .with_oauth_refresher(refresher);

    let lease = manager
        .ensure_session()
        .await
        .expect("recovers via OAuth refresh coordinator");
    assert_eq!(lease.generation, 1);

    server.await.expect("server done");
}

#[tokio::test]
async fn concurrent_billing_probe_and_session_exchange_never_collide_or_race_capability_epoch() {
    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(
                    SecretString::new("gho_concurrent_probe_exchange_secret").expect("secret"),
                )
                .with_account_id("race-user"),
            ),
            false,
        )
        .expect("upsert");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");
    let server_base_url = base_url.clone();

    let server = tokio::spawn(async move {
        // Handle 1 token exchange + 2 billing probes concurrently scheduled by clients.
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let server_base = server_base_url.clone();
            tokio::spawn(async move {
                let req = read_http(&mut stream).await;
                // Deliberate small delay so unlocked concurrent callers would overlap and
                // drop each other's temporary exchange handles / bump capability_epoch.
                tokio::time::sleep(Duration::from_millis(25)).await;
                if req.path == "/copilot_internal/v2/token" {
                    let exp_secs = (base_ms / 1_000) + 1_800;
                    write_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "token": format!("tid=race_ok;exp={exp_secs};hmac=abcdef0123456789"),
                            "expires_at": exp_secs,
                            "refresh_in": 1500,
                            "endpoints": { "api": server_base }
                        }),
                    )
                    .await;
                } else if req.path == "/copilot_internal/user" {
                    write_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "copilot_plan": "enterprise",
                            "token_based_billing": true,
                            "endpoints": { "api": server_base }
                        }),
                    )
                    .await;
                }
            });
        }
    });

    let broker =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("endpoints");
    let manager = Arc::new(
        CopilotSessionManager::new(Arc::clone(&store), meta.id, Arc::clone(&broker), endpoints)
            .expect("manager")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>),
    );

    let (lease_res, probe_a, probe_b) = tokio::join!(
        manager.ensure_session(),
        manager.probe_account_billing(),
        manager.probe_account_billing(),
    );

    let lease = lease_res.expect("ensure_session must not fail with StaleEpoch/CapabilityDenied");
    assert_eq!(lease.generation, 1);
    assert_eq!(
        probe_a.expect("first probe succeeds").billing.mode,
        CopilotBillingMode::Enterprise
    );
    assert_eq!(
        probe_b.expect("second probe succeeds").billing.mode,
        CopilotBillingMode::Enterprise
    );

    server.await.expect("server done");
}

#[tokio::test]
async fn concurrent_turns_hitting_401_coalesce_session_refresh_without_revoking_sibling_handle() {
    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(
                    SecretString::new("gho_coalesced_401_oauth_secret").expect("secret"),
                )
                .with_account_id("concurrent-401-user"),
            ),
            false,
        )
        .expect("upsert");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let exchange_count = Arc::new(AtomicUsize::new(0));
    let retry_auth_headers = Arc::new(Mutex::new(Vec::<String>::new()));

    let server_exchanges = Arc::clone(&exchange_count);
    let server_retries = Arc::clone(&retry_auth_headers);
    let server_base_url = base_url.clone();
    let initial_401_barrier = Arc::new(tokio::sync::Barrier::new(2));

    let server = tokio::spawn(async move {
        // Expected requests:
        // - Exchange #1 (initial gen-1 lease)
        // - 2 concurrent /chat/completions using gen-1 -> both receive 401 simultaneously
        // - Exchange #2 (single coalesced refresh to gen-2)
        // - 2 /chat/completions retries using gen-2 -> both succeed
        let mut handlers = Vec::new();
        for _ in 0..6 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let exchanges = Arc::clone(&server_exchanges);
            let retries = Arc::clone(&server_retries);
            let base = server_base_url.clone();
            let barrier = Arc::clone(&initial_401_barrier);
            handlers.push(tokio::spawn(async move {
                let req = read_http(&mut stream).await;
                if req.path == "/copilot_internal/v2/token" {
                    let seq = exchanges.fetch_add(1, Ordering::AcqRel) + 1;
                    // Slight delay during gen-2 exchange so Turn 2 queues behind Turn 1's lock.
                    if seq == 2 {
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }
                    let exp_secs = (base_ms / 1_000) + 1_800;
                    write_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "token": format!("tid=session_gen_{seq};exp={exp_secs};hmac=mac_{seq}"),
                            "expires_at": exp_secs,
                            "refresh_in": 1500,
                            "endpoints": { "api": base }
                        }),
                    )
                    .await;
                } else if req.path == "/chat/completions" {
                    let auth = req
                        .headers
                        .get("authorization")
                        .cloned()
                        .unwrap_or_default();
                    if auth.contains("session_gen_1") {
                        // Hold until both concurrent turns have sent gen-1, then 401 both together.
                        barrier.wait().await;
                        write_json_response(
                            &mut stream,
                            "401 Unauthorized",
                            &json!({ "error": { "code": "token_expired", "message": "expired" } }),
                        )
                        .await;
                    } else {
                        retries.lock().expect("lock retries").push(auth);
                        // Hold briefly so a buggy Turn 2 revoking gen-2 would break Turn 1 mid-flight.
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        write_sse_response(
                            &mut stream,
                            &[
                                "data: {\"id\":\"chatcmpl-coalesced\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Coalesced OK\"}}]}\n\n",
                                "data: {\"id\":\"chatcmpl-coalesced\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                                "data: [DONE]\n\n",
                            ],
                        )
                        .await;
                    }
                }
            }));
        }
        for handle in handlers {
            handle.await.expect("handler finished");
        }
    });

    let broker =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("endpoints");
    let manager = Arc::new(
        CopilotSessionManager::new(Arc::clone(&store), meta.id, Arc::clone(&broker), endpoints)
            .expect("manager")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>),
    );

    // Warm gen-1 lease so both concurrent turns start on generation 1.
    let gen1 = manager.ensure_session().await.expect("initial gen-1");
    assert_eq!(gen1.generation, 1);

    let config = CopilotConfig::for_session_manager(
        CopilotHost::Public,
        "gpt-4.1",
        meta.account_affinity.clone(),
    );
    let provider = Arc::new(
        CopilotProvider::with_session_manager(config, Arc::clone(&manager))
            .expect("provider")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>),
    );

    let (tx_a, _rx_a) = mpsc::channel(32);
    let (tx_b, _rx_b) = mpsc::channel(32);
    let (res_a, res_b) = tokio::join!(
        provider.stream_turn(minimal_user_plan("Turn A"), tx_a),
        provider.stream_turn(minimal_user_plan("Turn B"), tx_b),
    );

    res_a.expect("Turn A recovers via shared gen-2 lease");
    res_b.expect("Turn B recovers via shared gen-2 lease without revoking Turn A");

    assert_eq!(
        exchange_count.load(Ordering::Acquire),
        2,
        "concurrent 401s on gen-1 must coalesce into a single gen-2 exchange"
    );
    assert_eq!(
        manager.cached_lease().expect("cached lease").generation,
        2,
        "cached lease must remain at generation 2"
    );
    {
        let retries = retry_auth_headers.lock().expect("lock retries");
        assert_eq!(retries.len(), 2);
        assert!(
            retries
                .iter()
                .all(|header| header.contains("session_gen_2")),
            "both retries must use gen-2 token: {retries:?}"
        );
    }

    server.await.expect("server done");
}

#[tokio::test]
async fn http_status_and_sse_errors_scrub_copilot_session_hmac_and_registered_broker_literals() {
    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(
                    SecretString::new("gho_scrub_diag_oauth_secret").expect("secret"),
                )
                .with_account_id("scrub-user"),
            ),
            false,
        )
        .expect("upsert");

    let opaque_session_secret = "opaque-registered-broker-literal-never-leak-777";
    let real_format_token = "tid=echoed_tid_555;exp=1799999999;sku=copilot_pro;proxy-ep=proxy.individual.githubcopilot.com;hmac=deadbeefhmacsecret999";

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");
    let server_base_url = base_url.clone();

    let server = tokio::spawn(async move {
        // 1. Token exchange returning an unprefixed opaque session token (only broker literal
        //    redaction knows this secret!).
        let (mut s0, _) = listener.accept().await.expect("accept exchange");
        let _ = read_http(&mut s0).await;
        write_json_response(
            &mut s0,
            "200 OK",
            &json!({
                "token": opaque_session_secret,
                "expires_at": (base_ms / 1_000) + 1_800,
                "refresh_in": 1500,
                "endpoints": { "api": server_base_url }
            }),
        )
        .await;

        // 2. HTTP 500 JSON echoing both the real Copilot session token (with hmac=) and the
        //    registered opaque broker secret in both `code` and `message`.
        let (mut s1, _) = listener.accept().await.expect("accept json 500");
        let _ = read_http(&mut s1).await;
        write_json_response(
            &mut s1,
            "500 Internal Server Error",
            &json!({
                "error": {
                    "code": format!("code_{opaque_session_secret}_{real_format_token}"),
                    "message": format!("Bearer {real_format_token} and {opaque_session_secret}")
                }
            }),
        )
        .await;

        // 3. HTTP 500 plain-text raw body echoing both secrets.
        let (mut s2, _) = listener.accept().await.expect("accept raw 500");
        let _ = read_http(&mut s2).await;
        let raw_body =
            format!("upstream rejected Bearer {real_format_token} / {opaque_session_secret}");
        let resp = format!(
            "HTTP/1.1 500 Internal Server Error\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw_body}",
            raw_body.len()
        );
        s2.write_all(resp.as_bytes()).await.expect("write raw 500");
        s2.flush().await.expect("flush raw 500");

        // 4. HTTP 200 SSE error frame echoing both secrets.
        let (mut s3, _) = listener.accept().await.expect("accept sse error");
        let _ = read_http(&mut s3).await;
        let sse_err = format!(
            "data: {}\n\n",
            json!({
                "error": {
                    "code": format!("sse_{opaque_session_secret}"),
                    "message": format!("stream failed for Bearer {real_format_token} and {opaque_session_secret}")
                }
            })
        );
        write_sse_response(&mut s3, &[&sse_err]).await;

        // 5. HTTP 200 non-streaming JSON error body echoing both secrets.
        let (mut s4, _) = listener.accept().await.expect("accept json body error");
        let _ = read_http(&mut s4).await;
        write_json_response(
            &mut s4,
            "200 OK",
            &json!({
                "error": {
                    "code": format!("json_{real_format_token}"),
                    "message": format!("body failed for {real_format_token} and {opaque_session_secret}")
                }
            }),
        )
        .await;
    });

    let broker =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("endpoints");
    let manager = Arc::new(
        CopilotSessionManager::new(Arc::clone(&store), meta.id, Arc::clone(&broker), endpoints)
            .expect("manager")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>),
    );

    let config = CopilotConfig::for_session_manager(
        CopilotHost::Public,
        "gpt-4.1",
        meta.account_affinity.clone(),
    )
    .with_retry_policy(oms_provider_copilot::RetryPolicy::no_retry());
    let provider = CopilotProvider::with_session_manager(config, Arc::clone(&manager))
        .expect("provider")
        .with_clock(Arc::clone(&clock) as Arc<dyn Clock>);

    for case in ["json_500", "raw_500", "sse_error", "json_body_error"] {
        let (tx, _rx) = mpsc::channel(16);
        let err = provider
            .stream_turn_typed(minimal_user_plan(case), tx)
            .await
            .expect_err(&format!("{case} must fail"));
        let rendered = format!("{err} | {err:?}");
        assert!(
            !rendered.contains(opaque_session_secret),
            "{case} leaked registered broker secret literal: {rendered}"
        );
        assert!(
            !rendered.contains("echoed_tid_555"),
            "{case} leaked Copilot session tid: {rendered}"
        );
        assert!(
            !rendered.contains("deadbeefhmacsecret999"),
            "{case} leaked Copilot session hmac: {rendered}"
        );
    }

    server.await.expect("server done");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn proactive_session_refresh_and_concurrent_billing_probe_do_not_break_in_flight_turns() {
    use oms_provider_copilot::EpochProvider as _;

    let base_ms = future_base_unix_ms();
    let clock = Arc::new(MutableClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(InMemoryKeyStore::fixed()),
            VaultKeyLocator::default(),
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .expect("open store"),
    );

    let meta = store
        .upsert_credential(
            &ProviderId::github_copilot(),
            &CredentialSecret::oauth(
                OAuthTokenSecret::new(
                    SecretString::new("gho_concurrent_probe_refresh_oauth").expect("secret"),
                )
                .with_account_id("concurrent-turn-user"),
            ),
            false,
        )
        .expect("upsert");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let exchange_seq = Arc::new(AtomicUsize::new(0));
    let server_exchanges = Arc::clone(&exchange_seq);
    let server_base_url = base_url.clone();
    let server_clock = Arc::clone(&clock);
    let shutdown = Arc::new(tokio::sync::Notify::new());
    let server_shutdown = Arc::clone(&shutdown);

    let server = tokio::spawn(async move {
        loop {
            let accept = tokio::select! {
                () = server_shutdown.notified() => break,
                res = listener.accept() => res,
            };
            let (mut stream, _) = accept.expect("accept");
            let exchanges = Arc::clone(&server_exchanges);
            let base = server_base_url.clone();
            let clk = Arc::clone(&server_clock);
            tokio::spawn(async move {
                let req = read_http(&mut stream).await;
                if req.path == "/copilot_internal/v2/token" {
                    let seq = exchanges.fetch_add(1, Ordering::AcqRel) + 1;
                    let now_secs = clk.now_unix_ms() / 1_000;
                    let exp_secs = now_secs + 1_800;
                    write_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "token": format!("tid=proactive_gen_{seq};exp={exp_secs};hmac=mac_{seq}"),
                            "expires_at": exp_secs,
                            "refresh_in": 1500,
                            "endpoints": { "api": base }
                        }),
                    )
                    .await;
                } else if req.path == "/copilot_internal/user" {
                    write_json_response(
                        &mut stream,
                        "200 OK",
                        &json!({
                            "copilot_plan": "business",
                            "token_based_billing": true,
                            "endpoints": { "api": base }
                        }),
                    )
                    .await;
                } else if req.path == "/chat/completions" {
                    write_sse_response(
                        &mut stream,
                        &[
                            "data: {\"id\":\"chatcmpl-live\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"}}]}\n\n",
                            "data: {\"id\":\"chatcmpl-live\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n",
                        ],
                    )
                    .await;
                }
            });
        }
    });

    let broker =
        Arc::new(ScopedHttpCredentialBroker::new(LiveEpochFence::initial()).expect("broker"));
    let endpoints =
        CopilotEndpoints::loopback_for_testing(CopilotHost::Public, &base_url, &base_url)
            .expect("endpoints");
    let manager = Arc::new(
        CopilotSessionManager::new(Arc::clone(&store), meta.id, Arc::clone(&broker), endpoints)
            .expect("manager")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>)
            .with_refresh_skew_ms(300_000),
    );

    // Part A: Turn A acquires gen-1 right before proactive refresh window; clock advances into
    // proactive refresh window (still before gen-1 expiry); Turn B proactively refreshes to gen-2;
    // gen-1 must remain usable for in-flight Turn A until expiry!
    let gen1 = manager.ensure_session().await.expect("initial gen-1");
    assert_eq!(gen1.generation, 1);
    clock.advance_ms(1_550_000);
    let gen2 = manager
        .ensure_session()
        .await
        .expect("proactive refresh to gen-2");
    assert_eq!(gen2.generation, 2);

    let live_epochs = broker.epochs().current();
    let inflight_gen1_req = HttpBrokerRequest {
        method: "POST".to_owned(),
        url: format!("{base_url}/chat/completions"),
        headers: BTreeMap::new(),
        body: b"{}".to_vec(),
        secret_handle: Some(gen1.secret_handle.clone()),
        credential_header: Some("authorization".to_owned()),
        credential_prefix: Some("Bearer ".to_owned()),
        credential_scope: Some(oms_contracts::CredentialScope {
            provider_instance: PROVIDER_MODULE_ID.to_owned(),
            account: meta.account_affinity.clone(),
        }),
        redirect_policy: RedirectPolicy::DenyAll,
        timeout_ms: 5_000,
        lease_epoch: live_epochs.lease_epoch,
        policy_epoch: live_epochs.policy_epoch,
        capability_epoch: live_epochs.capability_epoch,
    };
    let inflight_resp = broker
        .execute_http(inflight_gen1_req.clone())
        .await
        .expect("non-expired gen-1 handle must remain valid across proactive refresh");
    assert_eq!(inflight_resp.status, 200);

    // Part B: Concurrent stream_turn calls racing probe_account_billing() and proactive
    // ensure_session() refreshes must NEVER fail with StaleEpoch or CapabilityDenied.
    let config = CopilotConfig::for_session_manager(
        CopilotHost::Public,
        "gpt-4.1",
        meta.account_affinity.clone(),
    )
    .with_retry_policy(oms_provider_copilot::RetryPolicy::no_retry());
    let provider = Arc::new(
        CopilotProvider::with_session_manager(config, Arc::clone(&manager))
            .expect("provider")
            .with_clock(Arc::clone(&clock) as Arc<dyn Clock>),
    );

    let turn_provider = Arc::clone(&provider);
    let turns_task = tokio::spawn(async move {
        for idx in 0..25 {
            let (tx, _rx) = mpsc::channel(16);
            turn_provider
                .stream_turn(minimal_user_plan(&format!("concurrent turn {idx}")), tx)
                .await
                .expect("stream_turn must survive concurrent probes and proactive refreshes");
        }
    });

    let probe_manager = Arc::clone(&manager);
    let probe_clock = Arc::clone(&clock);
    let probes_task = tokio::spawn(async move {
        for idx in 0..20 {
            let _ = probe_manager
                .probe_account_billing()
                .await
                .expect("probe succeeds");
            if idx % 5 == 0 {
                probe_clock.advance_ms(1_550_000);
                let _ = probe_manager
                    .ensure_session()
                    .await
                    .expect("proactive refresh succeeds");
            }
        }
    });

    turns_task.await.expect("turns task joined");
    probes_task.await.expect("probes task joined");

    // Part C: Security fail-closed — external host epoch bump with a stale epoch provider MUST
    // still fail with StaleEpoch, and explicit invalidate_and_revoke() must immediately revoke
    // BOTH the active lease and any retained retired handles.
    let frozen_epochs = broker.epochs().current_epochs();
    broker.epochs().bump_capability().expect("external bump");
    let stale_provider = CopilotProvider::with_session_manager(
        CopilotConfig::for_session_manager(
            CopilotHost::Public,
            "gpt-4.1",
            meta.account_affinity.clone(),
        )
        .with_retry_policy(oms_provider_copilot::RetryPolicy::no_retry()),
        Arc::clone(&manager),
    )
    .expect("stale provider")
    .with_clock(Arc::clone(&clock) as Arc<dyn Clock>)
    .with_epoch_provider(Arc::new(oms_provider_copilot::StaticEpochProvider::new(
        frozen_epochs,
    )));
    let (tx, _rx) = mpsc::channel(8);
    let err = stale_provider
        .stream_turn_typed(minimal_user_plan("must fail stale"), tx)
        .await
        .expect_err("external capability_epoch bump must still fail closed");
    assert!(
        matches!(err, CopilotError::Broker(SdkError::StaleEpoch(_))),
        "expected StaleEpoch on external bump, got {err:?}"
    );

    // Explicit invalidate_and_revoke must revoke both active and retired handles.
    let active_before_revoke = manager.ensure_session().await.expect("active lease");
    clock.advance_ms(1_550_000);
    let newer_before_revoke = manager.ensure_session().await.expect("proactive lease");
    assert!(manager.invalidate_and_revoke());
    let post_revoke_epochs = broker.epochs().current();
    for handle in [
        active_before_revoke.secret_handle,
        newer_before_revoke.secret_handle,
    ] {
        let mut req = inflight_gen1_req.clone();
        req.secret_handle = Some(handle);
        req.lease_epoch = post_revoke_epochs.lease_epoch;
        req.policy_epoch = post_revoke_epochs.policy_epoch;
        req.capability_epoch = post_revoke_epochs.capability_epoch;
        assert!(
            broker.execute_http(req).await.is_err(),
            "invalidate_and_revoke must immediately revoke both active and retired handles"
        );
    }

    shutdown.notify_one();
    server.await.expect("server exited cleanly");
}
