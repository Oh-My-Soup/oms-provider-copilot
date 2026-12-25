//! Closed receivers, lost connections, image limits of a request, and error codes of
//! `oms-provider-copilot`.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage, ContentBlock,
    ContentDigest, HttpBrokerRequest, HttpBrokerResponse, MessageRole, ProviderAccountAffinity,
    ProviderRequestPlan, RunId, SecretHandleId, SessionId, TurnId,
};
use oms_provider_copilot::{
    CopilotApiDialect, CopilotConfig, CopilotError, CopilotHost, CopilotProvider, EncodeOptions,
    InMemoryImagePayloadResolver, RetryPolicy, encode_copilot_request_with_options,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, SdkError};
use serde_json::Value;
use tokio::sync::{Notify, mpsc};

const MIB: usize = 1024 * 1024;
const FIRST_FRAME: &[u8] =
    b"data: {\"id\":\"r1\",\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n";
const REPLY: &[u8] = b"data: {\"id\":\"r2\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";

type BodyChunk = Result<Vec<u8>, SdkError>;

struct Reply {
    status: u16,
    content_type: &'static str,
    chunks: Vec<BodyChunk>,
}

/// Broker that answers in order and never ends a body. `None` is a request without any response.
struct OpenBodyBroker {
    replies: Mutex<VecDeque<Option<Reply>>>,
    calls: AtomicUsize,
    started: Notify,
    open_bodies: Mutex<Vec<mpsc::Sender<BodyChunk>>>,
}

impl OpenBodyBroker {
    fn new(replies: impl IntoIterator<Item = Option<Reply>>) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into_iter().collect()),
            calls: AtomicUsize::new(0),
            started: Notify::new(),
            open_bodies: Mutex::default(),
        })
    }
}

#[async_trait]
impl HttpCredentialBroker for OpenBodyBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the reply must be streamed".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.started.notify_one();
        let reply = self.replies.lock().unwrap().pop_front().unwrap();
        let Some(reply) = reply else {
            return std::future::pending().await;
        };

        let (sender, chunks) = mpsc::channel(reply.chunks.len().max(1));
        for chunk in reply.chunks {
            sender.try_send(chunk).unwrap();
        }
        self.open_bodies.lock().unwrap().push(sender);
        Ok(HttpBrokerStreamResponse {
            status: reply.status,
            headers: BTreeMap::from([("content-type".to_owned(), reply.content_type.to_owned())]),
            final_url: req.url,
            redirect_count: 0,
            chunks,
        })
    }
}

fn config(dialect: CopilotApiDialect) -> CopilotConfig {
    CopilotConfig::new(
        CopilotHost::Public,
        "gpt-5.4",
        ProviderAccountAffinity::new("account").unwrap(),
        SecretHandleId::new("copilot-handle").unwrap(),
    )
    .with_dialect(dialect)
}

fn provider(broker: &Arc<OpenBodyBroker>) -> CopilotProvider {
    let broker: Arc<dyn HttpCredentialBroker> = Arc::clone(broker) as _;
    CopilotProvider::new(config(CopilotApiDialect::ChatCompletions), broker)
        .unwrap()
        .with_retry_sleep(|_| std::future::ready(()))
}

/// Plan with one user message for each block, oldest first.
fn plan(blocks: impl IntoIterator<Item = ContentBlock>) -> ProviderRequestPlan {
    let messages = (1..)
        .zip(blocks)
        .map(|(entry_id, block)| CanonicalMessage {
            entry_id,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![block],
            created_at_unix_ms: 1,
            injection_receipts: Vec::new(),
        })
        .collect();
    ProviderRequestPlan {
        session_id: SessionId::new(1),
        branch_id: BranchId::new(1),
        run_id: RunId::new(1),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::new(1),
        model: "gpt-5.4".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"plan"),
    }
}

fn text_plan() -> ProviderRequestPlan {
    plan([ContentBlock::Text {
        text: "hello".to_owned(),
    }])
}

/// Encode one message for each image of `sizes`, oldest first. Returns which images are sent.
fn sent_images(dialect: CopilotApiDialect, sizes: &[usize]) -> Vec<bool> {
    let mut resolver = InMemoryImagePayloadResolver::new();
    let blocks: Vec<ContentBlock> = (0u8..)
        .zip(sizes)
        .map(|(seed, size)| {
            let bytes = vec![seed; *size];
            let blob_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&bytes));
            resolver.insert(blob_ref.clone(), bytes);
            ContentBlock::ImageRef {
                blob_ref,
                media_type: "image/png".to_owned(),
            }
        })
        .collect();
    let options = EncodeOptions::new(1).with_image_resolver(&resolver);
    let encoded =
        encode_copilot_request_with_options(&config(dialect), &plan(blocks), &options).unwrap();

    let messages = match dialect {
        CopilotApiDialect::ChatCompletions => &encoded.body["messages"],
        CopilotApiDialect::Responses => &encoded.body["input"],
    };
    messages.as_array().unwrap().iter().map(is_image).collect()
}

/// Whether `message` has an image. Otherwise it must have the placeholder text.
fn is_image(message: &Value) -> bool {
    let content = &message["content"];
    let part = &content[0];
    if part.get("image_url").is_some() {
        return true;
    }
    let placeholder = content.as_str().or_else(|| part["text"].as_str()).unwrap();
    assert!(placeholder.starts_with("[image_ref: image/png blob:"));
    false
}

#[tokio::test]
async fn a_closed_receiver_stops_a_running_request() {
    let silent_after = |status, chunk: &[u8]| {
        Some(Reply {
            status,
            content_type: "text/event-stream",
            chunks: vec![Ok(chunk.to_vec())],
        })
    };
    for reply in [
        None,
        silent_after(503, b"{\"error\":"),
        silent_after(200, FIRST_FRAME),
    ] {
        let broker = OpenBodyBroker::new([reply]);
        let provider = provider(&broker);
        let (events, receiver) = mpsc::channel(4);
        let turn = tokio::time::timeout(
            Duration::from_secs(5),
            provider.stream_turn_typed(text_plan(), events),
        );
        let cancel = async {
            broker.started.notified().await;
            drop(receiver);
        };
        let (result, ()) = tokio::join!(turn, cancel);

        let error = result
            .expect("the turn must end when its receiver is dropped")
            .unwrap_err();
        assert_eq!(error, CopilotError::StreamReceiverClosed);
        assert_eq!(broker.calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn a_connection_lost_after_the_response_started_is_not_retried() {
    let lost = || Err(SdkError::connection_lost("reset by peer"));
    for (content_type, chunks) in [
        ("text/event-stream", vec![lost()]),
        ("text/event-stream", vec![Ok(FIRST_FRAME.to_vec()), lost()]),
        ("application/json", vec![Ok(b"{\"id\":".to_vec()), lost()]),
        ("", vec![lost()]),
    ] {
        let first = Reply {
            status: 200,
            content_type,
            chunks,
        };
        let second = Reply {
            status: 200,
            content_type: "text/event-stream",
            chunks: vec![Ok(REPLY.to_vec())],
        };
        let broker = OpenBodyBroker::new([Some(first), Some(second)]);
        let (events, _receiver) = mpsc::channel(8);

        let error = provider(&broker)
            .stream_turn_typed(text_plan(), events)
            .await
            .unwrap_err();
        assert!(
            matches!(error, CopilotError::Broker(SdkError::ConnectionLost(_))),
            "{error:?}"
        );
        assert_eq!(broker.calls.load(Ordering::SeqCst), 1);
    }
}

/// Broker that refuses every request and says when to try again.
struct ThrottlingBroker;

#[async_trait]
impl HttpCredentialBroker for ThrottlingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(Duration::from_secs(17)),
            context_overflow: false,
            message: "slow down".to_owned(),
        })
    }
}

#[tokio::test]
async fn the_retry_delay_of_a_broker_rejection_is_honored() {
    let delays = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&delays);
    let config = config(CopilotApiDialect::ChatCompletions)
        .with_retry_policy(RetryPolicy::default().with_max_attempts(2));
    let provider = CopilotProvider::new(config, Arc::new(ThrottlingBroker))
        .unwrap()
        .with_retry_sleep(move |delay| {
            recorded.lock().unwrap().push(delay);
            std::future::ready(())
        });
    let (events, _receiver) = mpsc::channel(4);

    provider
        .stream_turn_typed(text_plan(), events)
        .await
        .unwrap_err();
    let delays = delays.lock().unwrap();
    assert_eq!(delays.len(), 1);
    assert!(delays[0] >= Duration::from_secs(17), "{delays:?}");
}

#[test]
fn a_request_has_only_the_newest_images_up_to_the_count_limit() {
    let mut expected = vec![false; 2];
    expected.extend([true; 10]);
    for dialect in [
        CopilotApiDialect::ChatCompletions,
        CopilotApiDialect::Responses,
    ] {
        assert_eq!(sent_images(dialect, &[64; 12]), expected);
    }
}

#[test]
fn an_image_that_does_not_fit_takes_nothing_from_older_images() {
    // From the newest: too large itself, 11 MiB that fit, too large for the rest, and small.
    let sizes = [
        1024,
        3 * MIB,
        2 * MIB,
        3 * MIB,
        3 * MIB,
        3 * MIB,
        3 * MIB + 1,
    ];
    assert_eq!(
        sent_images(CopilotApiDialect::ChatCompletions, &sizes),
        [true, false, true, true, true, true, false]
    );
}

#[test]
fn error_codes_of_a_stream_keep_their_meaning() {
    let convert = |code: &str, message: &str| {
        SdkError::from(CopilotError::ProviderError {
            code: Some(code.to_owned()),
            message: message.to_owned(),
        })
    };

    // A number that is no HTTP error status must not be reported as one.
    for code in ["0", "200", "1001"] {
        assert!(matches!(
            convert(code, "failed"),
            SdkError::ProviderRejected { status: 500, .. }
        ));
    }

    // Throttling is not a full context, also when the message is about a token limit.
    assert!(matches!(
        convert(
            "tokens_per_minute_limit_exceeded",
            "Request exceeds the token limit"
        ),
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            context_overflow: false,
            ..
        }
    ));
}
