//! Integration tests for GitHub Copilot SSE streaming (text, tool calls, reasoning, multi-byte
//! UTF-8, B4 correlation enforcement, refusal isolation, Responses continuations), client-identity
//! surface fallback, and Wave 0 pre-delta 429/503/empty-completion retries over real
//! `ScopedHttpCredentialBroker` + local HTTP/1.1 mock servers.

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ConnectionEpoch, ContentBlock,
    ContentDigest, ExecutionOwner, MessageRole, ModelRequestOptions, ProviderAccountAffinity,
    ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, RunId,
    SamplingParams, SecretHandleId, ServiceTier, SessionId, TurnId,
};
use oms_provider_copilot::{
    COPILOT_CHAT_INTEGRATION_ID, COPILOT_CLI_INTEGRATION_ID, CancelSignal, CopilotApiDialect,
    CopilotBillingMode, CopilotConfig, CopilotError, CopilotHost, CopilotInitiator,
    CopilotProvider, FixedClock, LogicalCallIdAllocator, MalformedCorrelationKind, ModelProvider,
    PROVIDER_MODULE_ID, ParseContext, RetryPolicy, parse_copilot_sse_chunks, parse_copilot_stream,
};
use oms_provider_support::{InMemoryReplayPayloadStore, ReplayPayloadStore};
use oms_sdk::{HttpCredentialBroker, SdkError};
use oms_security_runtime::{
    BrokerSecretEntry, LiveEpochFence, ScopedHttpCredentialBroker, canonical_origin,
};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::mpsc,
};
use url::Url;

// ============================================================================
// Helpers
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedRequest {
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_request(stream: &mut TcpStream) -> CapturedRequest {
    let mut buf = Vec::with_capacity(4096);
    let header_end = loop {
        let mut tmp = [0u8; 1024];
        let read_len = stream.read(&mut tmp).await.expect("read request");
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
    let _request_line = lines.next();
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
        stream.read_exact(&mut rest).await.expect("read body");
        body.extend_from_slice(&rest);
    }

    CapturedRequest { headers, body }
}

async fn write_http_json(
    stream: &mut TcpStream,
    status_line: &str,
    extra_headers: &[(&str, &str)],
    body: &Value,
) {
    let bytes = serde_json::to_vec(body).expect("serialize JSON");
    let mut resp = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        bytes.len()
    );
    for (name, val) in extra_headers {
        resp.push_str(name);
        resp.push_str(": ");
        resp.push_str(val);
        resp.push_str("\r\n");
    }
    resp.push_str("\r\n");
    stream
        .write_all(resp.as_bytes())
        .await
        .expect("write response headers");
    stream.write_all(&bytes).await.expect("write response body");
    stream.flush().await.expect("flush response");
}

async fn write_chunked_sse(stream: &mut TcpStream, chunks: &[&[u8]]) {
    stream
        .write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        )
        .await
        .expect("write SSE headers");
    for chunk in chunks {
        let header = format!("{:x}\r\n", chunk.len());
        stream
            .write_all(header.as_bytes())
            .await
            .expect("write chunk len");
        stream.write_all(chunk).await.expect("write chunk data");
        stream.write_all(b"\r\n").await.expect("write chunk crlf");
        stream.flush().await.expect("flush chunk");
    }
    stream
        .write_all(b"0\r\n\r\n")
        .await
        .expect("write final chunk");
    stream.flush().await.expect("flush final chunk");
}

fn sample_parse_context(dialect: CopilotApiDialect) -> ParseContext {
    let domain = AuthorizationDomain::new("domain-main").expect("domain");
    let affinity = ProviderAccountAffinity::new("copilot-acct").expect("affinity");
    let config = CopilotConfig::new(
        CopilotHost::Public,
        "gpt-5.4",
        affinity,
        SecretHandleId::new("copilot-handle").expect("handle"),
    )
    .with_dialect(dialect);
    ParseContext {
        dialect,
        connection_epoch: ConnectionEpoch::initial(),
        turn_id: TurnId::initial(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"proj"),
        compatibility_key: config.compatibility_key_for(&domain).expect("compat key"),
        delivered_injection_ids: BTreeSet::new(),
        authorization_domain: domain,
        initiator: CopilotInitiator::User,
        billing_mode: CopilotBillingMode::Individual,
        integration_id: COPILOT_CHAT_INTEGRATION_ID.to_owned(),
        now_unix_ms: 1_700_000_000_000,
        continuation_ttl_ms: Some(3_600_000),
    }
}

fn build_brokered_provider(
    base_url: &str,
    dialect: CopilotApiDialect,
    secret_token: &str,
) -> (CopilotProvider, Arc<ScopedHttpCredentialBroker>) {
    let fence = LiveEpochFence::initial();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(fence).expect("broker"));
    let affinity = ProviderAccountAffinity::new("copilot-acct").expect("affinity");
    let handle = SecretHandleId::new("copilot-session-test").expect("handle");

    let parsed = Url::parse(base_url).expect("parse url");
    let origin = canonical_origin(&parsed).expect("origin");
    let entry = BrokerSecretEntry::new(
        handle.clone(),
        secret_token,
        vec![origin],
        vec!["/chat/completions".to_owned(), "/responses".to_owned()],
    )
    .expect("secret entry")
    .with_credential_scope(oms_contracts::CredentialScope {
        provider_instance: PROVIDER_MODULE_ID.to_owned(),
        account: affinity.clone(),
    })
    .with_allowed_methods(["POST"])
    .with_max_redirect_policy(RedirectPolicy::DenyAll);
    broker.register_secret(entry).expect("register secret");

    let config = CopilotConfig::new(CopilotHost::Public, "gpt-5.4", affinity, handle)
        .with_api_base_url_override(base_url)
        .with_dialect(dialect);
    let broker_clone = Arc::clone(&broker);
    let broker_trait: Arc<dyn HttpCredentialBroker> = broker_clone;
    let provider = CopilotProvider::new(config, broker_trait)
        .expect("create provider")
        .with_epoch_provider(Arc::new(broker.epochs().clone()));
    (provider, broker)
}

fn sample_plan(text: &str) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::initial(),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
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
// Streaming SSE Parsing: Text, Reasoning, Tool Calls, UTF-8, B4 Correlation
// ============================================================================

#[tokio::test]
async fn chat_sse_streams_reasoning_multibyte_text_and_chunked_tool_calls() {
    let sse_full = concat!(
        "data: {\"id\":\"chatcmpl-99\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_text\":\"Think step 1. \",\"reasoning_opaque\":\"sig_opaque_1\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-99\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Step 2.\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-99\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello 🦀 café\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-99\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"type\":\"function\",\"function\":{\"name\":\"search_code\",\"arguments\":\"{\\\"query\\\":\\\"\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-99\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"copilot\\\"}\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-99\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":45,\"prompt_tokens_details\":{\"cached_tokens\":80},\"completion_tokens_details\":{\"reasoning_tokens\":18}}}\n\n",
        "data: [DONE]\n\n"
    );

    // Deliberately split raw bytes across multi-byte UTF-8 boundaries (3-byte / 4-byte codepoints).
    let raw_bytes = sse_full.as_bytes();
    let chunks: Vec<&[u8]> = raw_bytes.chunks(17).collect();

    let ctx = sample_parse_context(CopilotApiDialect::ChatCompletions);
    let alloc = LogicalCallIdAllocator::default();
    let (tx, mut rx) = mpsc::channel(64);
    let captured_thinking = Arc::new(Mutex::new(String::new()));
    let thinking_clone = Arc::clone(&captured_thinking);
    let cb: oms_provider_copilot::ThinkingCallback = Arc::new(move |delta| {
        thinking_clone
            .lock()
            .expect("lock thinking")
            .push_str(delta);
    });

    let outcome = parse_copilot_sse_chunks(chunks, &ctx, &alloc, &tx, Some(&cb))
        .await
        .expect("parse chat SSE");

    assert_eq!(outcome.turn.response_id.as_deref(), Some("chatcmpl-99"));
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(outcome.turn.usage.input_tokens, 120);
    assert_eq!(outcome.turn.usage.output_tokens, 45);
    assert_eq!(outcome.turn.usage.cached_input_tokens, 80);
    assert_eq!(outcome.turn.usage.reasoning_tokens, 18);
    assert_eq!(
        *captured_thinking.lock().expect("lock"),
        "Think step 1. Step 2."
    );
    assert_eq!(outcome.turn.tool_calls.len(), 1);
    assert_eq!(outcome.turn.tool_calls[0].tool_name, "search_code");
    assert_eq!(
        outcome.turn.tool_calls[0]
            .provider_call_id
            .as_ref()
            .map(oms_contracts::ProviderCallId::as_str),
        Some("call_abc")
    );
    assert_eq!(
        outcome.turn.tool_calls[0].arguments_json,
        json!({ "query": "copilot" })
    );
    assert_eq!(
        outcome.turn.tool_calls[0].execution_owner,
        ExecutionOwner::Host
    );
    assert!(outcome.turn.assistant_content.iter().any(|block| {
        matches!(
            block,
            ContentBlock::Reasoning { text, signature }
                if text == "Think step 1. Step 2." && signature.as_deref() == Some("sig_opaque_1")
        )
    }));
    assert!(outcome.turn.assistant_content.iter().any(|block| {
        matches!(block, ContentBlock::Text { text } if text == "Hello 🦀 café")
    }));

    drop(tx);
    let mut saw_reasoning = 0usize;
    let mut saw_text = String::new();
    let mut saw_arg_deltas = String::new();
    let mut saw_proposed = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            ProviderEvent::ReasoningDelta { .. } => saw_reasoning += 1,
            ProviderEvent::TextDelta { delta } => saw_text.push_str(&delta),
            ProviderEvent::ToolCallArgumentsDelta { delta_json, .. } => {
                saw_arg_deltas.push_str(&delta_json);
            }
            ProviderEvent::ToolCallProposed(_) => saw_proposed += 1,
            _ => {}
        }
    }
    assert_eq!(saw_reasoning, 2);
    assert_eq!(saw_text, "Hello 🦀 café");
    assert_eq!(saw_arg_deltas, "{\"query\":\"copilot\"}");
    assert_eq!(saw_proposed, 1);
}

#[tokio::test]
async fn responses_sse_streams_reasoning_text_tool_calls_and_mints_continuation() {
    let sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_copilot_77\"}}\n\n",
        "event: response.reasoning_summary_text.delta\n",
        "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Planning tool call\"}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Checking file...\"}\n\n",
        "event: response.output_item.added\n",
        "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_item_1\",\"call_id\":\"call_resp_1\",\"name\":\"fs_stat\",\"arguments\":\"\"}}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":1,\"item_id\":\"fc_item_1\",\"delta\":\"{\\\"path\\\":\\\"Cargo.toml\\\"}\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_copilot_77\",\"status\":\"completed\",\"usage\":{\"input_tokens\":50,\"output_tokens\":20,\"output_tokens_details\":{\"reasoning_tokens\":7}}}}\n\n"
    );

    let ctx = sample_parse_context(CopilotApiDialect::Responses);
    let alloc = LogicalCallIdAllocator::default();
    let (tx, _rx) = mpsc::channel(64);
    let outcome = parse_copilot_stream(sse.as_bytes(), &ctx, &alloc, &tx, None)
        .await
        .expect("parse responses SSE");

    assert_eq!(outcome.turn.response_id.as_deref(), Some("resp_copilot_77"));
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(outcome.turn.tool_calls.len(), 1);
    assert_eq!(outcome.turn.tool_calls[0].tool_name, "fs_stat");
    assert_eq!(
        outcome.turn.tool_calls[0].arguments_json,
        json!({ "path": "Cargo.toml" })
    );
    let cont = outcome
        .turn
        .continuation
        .expect("responses turn must mint continuation");
    assert_eq!(
        cont.previous_response_id.as_deref(),
        Some("resp_copilot_77")
    );
}

#[tokio::test]
async fn duplicate_native_tool_call_ids_fail_closed_before_proposing_any_tool_call() {
    let bad_sse = concat!(
        "data: {\"id\":\"chatcmpl-dup\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_dup\",\"type\":\"function\",\"function\":{\"name\":\"tool_a\",\"arguments\":\"{}\"}},{\"index\":1,\"id\":\"call_dup\",\"type\":\"function\",\"function\":{\"name\":\"tool_b\",\"arguments\":\"{}\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-dup\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let ctx = sample_parse_context(CopilotApiDialect::ChatCompletions);
    let alloc = LogicalCallIdAllocator::default();
    let (tx, mut rx) = mpsc::channel(32);

    let err = parse_copilot_stream(bad_sse.as_bytes(), &ctx, &alloc, &tx, None)
        .await
        .expect_err("duplicate native IDs must fail closed");
    assert!(matches!(
        err,
        CopilotError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            ..
        }
    ));

    drop(tx);
    while let Some(ev) = rx.recv().await {
        assert!(
            !matches!(
                ev,
                ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
            ),
            "must never propose tool calls on B4 violation"
        );
    }
}

#[tokio::test]
async fn refusal_and_content_filter_turns_are_isolated() {
    let refusal_sse = concat!(
        "data: {\"id\":\"chatcmpl-ref\",\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"Cannot comply\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-ref\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"refusal\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let ctx = sample_parse_context(CopilotApiDialect::ChatCompletions);
    let alloc = LogicalCallIdAllocator::default();
    let (tx, mut rx) = mpsc::channel(32);

    let outcome = parse_copilot_stream(refusal_sse.as_bytes(), &ctx, &alloc, &tx, None)
        .await
        .expect("refusal isolated cleanly");
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(outcome.turn.assistant_content.len(), 0);
    assert_eq!(outcome.turn.tool_calls.len(), 0);
    assert_eq!(outcome.turn.replay_attachments.len(), 0);
    assert!(outcome.turn.continuation.is_none());

    drop(tx);
    let mut saw_refusal_diag = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, ProviderEvent::RefusalDiagnostic { .. }) {
            saw_refusal_diag = true;
        }
    }
    assert!(saw_refusal_diag);
}

#[tokio::test]
async fn refused_and_content_filtered_payloads_suppress_all_deltas_and_thinking_callbacks() {
    use oms_provider_copilot::{ThinkingCallback, parse_copilot_body};

    let alloc = LogicalCallIdAllocator::default();
    let thinking_hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&thinking_hits);
    let cb: ThinkingCallback = Arc::new(move |_delta: &str| {
        hits_cb.fetch_add(1, Ordering::SeqCst);
    });

    // 1. Chat JSON with finish_reason="content_filter" + content + reasoning + refusal + tool_calls.
    let chat_filtered = serde_json::to_vec(&json!({
        "id": "chatcmpl-cf",
        "choices": [{
            "index": 0,
            "finish_reason": "content_filter",
            "message": {
                "role": "assistant",
                "content": "blocked output",
                "reasoning_text": "blocked thought",
                "refusal": "policy filter",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_blocked",
                    "type": "function",
                    "function": { "name": "shell", "arguments": "{\"cmd\":\"rm\"}" }
                }]
            }
        }]
    }))
    .expect("serialize chat filtered");
    let chat_ctx = sample_parse_context(CopilotApiDialect::ChatCompletions);
    let (tx, mut rx) = mpsc::channel(32);
    let outcome = parse_copilot_body(&chat_filtered, &chat_ctx, &alloc, &tx, Some(&cb))
        .await
        .expect("chat content_filter isolated");
    assert_eq!(
        outcome.turn.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert_eq!(outcome.turn.assistant_content.len(), 0);
    assert_eq!(outcome.turn.tool_calls.len(), 0);
    drop(tx);
    while let Some(ev) = rx.recv().await {
        assert!(
            !matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            ),
            "filtered Chat JSON must not emit assistant deltas: {ev:?}"
        );
    }

    // 2. Chat JSON content array where refusal appears AFTER text and thinking parts.
    let chat_array_refusal = serde_json::to_vec(&json!({
        "id": "chatcmpl-arr-ref",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": [
                    { "type": "thinking", "thinking": "hidden thought" },
                    { "type": "text", "text": "leaked text" },
                    { "type": "refusal", "refusal": "cannot comply" }
                ]
            }
        }]
    }))
    .expect("serialize chat array refusal");
    let (tx, mut rx) = mpsc::channel(32);
    let outcome = parse_copilot_body(&chat_array_refusal, &chat_ctx, &alloc, &tx, Some(&cb))
        .await
        .expect("chat array refusal isolated");
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(outcome.turn.assistant_content.len(), 0);
    drop(tx);
    while let Some(ev) = rx.recv().await {
        assert!(
            !matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            ),
            "refused Chat content array must not emit assistant deltas: {ev:?}"
        );
    }

    // 3. Responses JSON with status="incomplete" + content_filter + reasoning + output_text.
    let resp_ctx = sample_parse_context(CopilotApiDialect::Responses);
    let resp_filtered = serde_json::to_vec(&json!({
        "id": "resp-cf",
        "status": "incomplete",
        "incomplete_details": { "reason": "content_filter" },
        "output": [
            { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "blocked summary" }] },
            { "type": "message", "content": [{ "type": "output_text", "text": "blocked text" }] }
        ]
    }))
    .expect("serialize responses filtered");
    let (tx, mut rx) = mpsc::channel(32);
    let outcome = parse_copilot_body(&resp_filtered, &resp_ctx, &alloc, &tx, Some(&cb))
        .await
        .expect("responses content_filter isolated");
    assert_eq!(
        outcome.turn.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert_eq!(outcome.turn.assistant_content.len(), 0);
    drop(tx);
    while let Some(ev) = rx.recv().await {
        assert!(
            !matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            ),
            "filtered Responses JSON must not emit assistant deltas: {ev:?}"
        );
    }

    // 4. Responses SSE where text/reasoning/tool deltas arrive AFTER response.refusal.delta.
    let resp_sse = concat!(
        "event: response.created\n",
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-sse-ref\"}}\n\n",
        "event: response.refusal.delta\n",
        "data: {\"type\":\"response.refusal.delta\",\"delta\":\"policy refusal\"}\n\n",
        "event: response.refusal.done\n",
        "data: {\"type\":\"response.refusal.done\",\"refusal\":\"policy refusal\"}\n\n",
        "event: response.output_text.delta\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"post-refusal text\"}\n\n",
        "event: response.reasoning_text.delta\n",
        "data: {\"type\":\"response.reasoning_text.delta\",\"delta\":\"post-refusal thought\"}\n\n",
        "event: response.function_call_arguments.delta\n",
        "data: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":0,\"delta\":\"{\\\"a\\\":1}\"}\n\n",
        "event: response.completed\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-sse-ref\",\"status\":\"completed\",\"output\":[]}}\n\n",
    );
    let (tx, mut rx) = mpsc::channel(32);
    let outcome = parse_copilot_stream(resp_sse.as_bytes(), &resp_ctx, &alloc, &tx, Some(&cb))
        .await
        .expect("responses SSE refusal isolated");
    assert_eq!(outcome.turn.finish_reason, ProviderFinishReason::Refusal);
    assert_eq!(outcome.turn.assistant_content.len(), 0);
    assert_eq!(outcome.turn.tool_calls.len(), 0);
    drop(tx);
    let mut saw_refusal = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, ProviderEvent::RefusalDiagnostic { .. }) {
            saw_refusal = true;
        }
        assert!(
            !matches!(
                ev,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            ),
            "Responses SSE after refusal must not emit assistant deltas: {ev:?}"
        );
    }
    assert!(saw_refusal);
    assert_eq!(
        thinking_hits.load(Ordering::SeqCst),
        0,
        "thinking callback must never fire for refused or content-filtered payloads"
    );
}

// ============================================================================
// Pre-Delta 429 / 503 Retry, Post-Delta Non-Retry, Empty Completion, Identity Fallback
// ============================================================================

#[tokio::test]
async fn pre_delta_429_and_503_retry_with_retry_after_and_succeed_cleanly() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let attempts = Arc::new(AtomicUsize::new(0));
    let server_attempts = Arc::clone(&attempts);
    let captured_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let server_bodies = Arc::clone(&captured_bodies);

    let server = tokio::spawn(async move {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_request(&mut stream).await;
            let seq = server_attempts.fetch_add(1, Ordering::AcqRel) + 1;
            let parsed_body: Value = serde_json::from_slice(&req.body).expect("body JSON");
            server_bodies.lock().expect("lock").push(parsed_body);
            assert_eq!(
                req.headers.get("authorization").map(String::as_str),
                Some("Bearer copilot-live-session-secret")
            );
            assert_eq!(
                req.headers.get("x-initiator").map(String::as_str),
                Some("user")
            );
            match seq {
                1 => {
                    write_http_json(
                        &mut stream,
                        "429 Too Many Requests",
                        &[("Retry-After", "2")],
                        &json!({ "error": { "code": "rate_limit_exceeded", "message": "slow down" } }),
                    )
                    .await;
                }
                2 => {
                    write_http_json(
                        &mut stream,
                        "503 Service Unavailable",
                        &[],
                        &json!({ "error": { "code": "overloaded", "message": "try again" } }),
                    )
                    .await;
                }
                _ => {
                    write_chunked_sse(
                        &mut stream,
                        &[
                            b"data: {\"id\":\"chatcmpl-retry-ok\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Recovered\"}}]}\n\n",
                            b"data: {\"id\":\"chatcmpl-retry-ok\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                            b"data: [DONE]\n\n",
                        ],
                    )
                    .await;
                }
            }
        }
    });

    let recorded_sleeps = Arc::new(Mutex::new(Vec::<Duration>::new()));
    let sleeps_clone = Arc::clone(&recorded_sleeps);

    let (provider, _broker) = build_brokered_provider(
        &base_url,
        CopilotApiDialect::ChatCompletions,
        "copilot-live-session-secret",
    );
    let provider = provider
        .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)))
        .with_retry_policy(RetryPolicy::new(
            4,
            Duration::from_millis(25),
            Duration::from_secs(5),
            Duration::from_secs(30),
            2,
        ))
        .with_retry_sleep(move |delay| {
            let log = Arc::clone(&sleeps_clone);
            async move {
                log.lock().expect("lock sleeps").push(delay);
            }
        });

    let options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_sampling(
            SamplingParams::new()
                .with_temperature(0.2)
                .expect("temp")
                .with_max_output_tokens(512)
                .expect("max_tokens"),
        )
        .expect("sampling");

    let (tx, mut rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_with_options(sample_plan("Retry test").with_options(options), tx)
        .await
        .expect("retries recover from 429 and 503");

    assert_eq!(attempts.load(Ordering::Acquire), 3);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered".to_owned()
        }]
    );

    {
        let sleeps = recorded_sleeps.lock().expect("lock sleeps");
        assert_eq!(sleeps.len(), 2);
        assert_eq!(sleeps[0], Duration::from_secs(2));
        assert!(sleeps[1] >= Duration::from_millis(25));
    }

    // Confirm ModelRequestOptions reached the live HTTP server.
    {
        let bodies = captured_bodies.lock().expect("lock bodies");
        assert_eq!(bodies[2]["service_tier"], json!("priority"));
        assert_eq!(bodies[2]["temperature"], json!(0.2));
        assert_eq!(bodies[2]["max_tokens"], json!(512));
    }

    // Zero duplicate RequestAcknowledged events.
    let mut ack_count = 0usize;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, ProviderEvent::RequestAcknowledged { .. }) {
            ack_count += 1;
        }
    }
    assert_eq!(ack_count, 1);

    server.await.expect("server done");
}

#[tokio::test]
async fn identity_denial_falls_back_from_chat_to_cli_and_remembers_working_surface() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let seen_ids = Arc::new(Mutex::new(Vec::<String>::new()));
    let server_seen_ids = Arc::clone(&seen_ids);

    let server = tokio::spawn(async move {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let req = read_request(&mut stream).await;
            let integration_id = req
                .headers
                .get("copilot-integration-id")
                .cloned()
                .unwrap_or_default();
            server_seen_ids
                .lock()
                .expect("lock")
                .push(integration_id.clone());

            if integration_id == COPILOT_CHAT_INTEGRATION_ID {
                write_http_json(
                    &mut stream,
                    "400 Bad Request",
                    &[],
                    &json!({ "error": { "code": "model_not_supported", "message": "chat surface blocked" } }),
                )
                .await;
            } else {
                write_chunked_sse(
                    &mut stream,
                    &[
                        b"data: {\"id\":\"chatcmpl-cli\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK via CLI\"}}]}\n\n",
                        b"data: {\"id\":\"chatcmpl-cli\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                        b"data: [DONE]\n\n",
                    ],
                )
                .await;
            }
        }
    });

    let (provider, _broker) =
        build_brokered_provider(&base_url, CopilotApiDialect::ChatCompletions, "tok");

    // Turn 1: starts with `copilot-chat`, denied with 400 `model_not_supported`, retries once as
    // `copilot-developer-cli`, succeeds and learns `copilot-developer-cli`.
    let (tx1, _rx1) = mpsc::channel(32);
    let out1 = provider
        .stream_turn_detailed(sample_plan("Turn 1"), tx1)
        .await
        .expect("turn 1 succeeds via CLI fallback");
    assert_eq!(out1.integration_id, COPILOT_CLI_INTEGRATION_ID);
    assert_eq!(
        provider.learned_integration_id().as_deref(),
        Some(COPILOT_CLI_INTEGRATION_ID)
    );

    // Turn 2: immediately starts with learned `copilot-developer-cli` (no wasted 400 round-trip!).
    let (tx2, _rx2) = mpsc::channel(32);
    let out2 = provider
        .stream_turn_detailed(sample_plan("Turn 2"), tx2)
        .await
        .expect("turn 2 starts at learned CLI identity");
    assert_eq!(out2.integration_id, COPILOT_CLI_INTEGRATION_ID);

    assert_eq!(
        *seen_ids.lock().expect("lock"),
        vec![
            COPILOT_CHAT_INTEGRATION_ID.to_owned(),
            COPILOT_CLI_INTEGRATION_ID.to_owned(),
            COPILOT_CLI_INTEGRATION_ID.to_owned(),
        ]
    );

    server.await.expect("server done");
}

#[tokio::test]
async fn empty_completion_retries_without_duplicate_events_or_orphan_replay_blobs() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let server = tokio::spawn(async move {
        // Attempt 1: benign empty stop completion (no deltas).
        let (mut stream1, _) = listener.accept().await.expect("accept 1");
        let _ = read_request(&mut stream1).await;
        write_chunked_sse(
            &mut stream1,
            &[
                b"data: {\"id\":\"chatcmpl-empty\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;

        // Attempt 2: real text reply.
        let (mut stream2, _) = listener.accept().await.expect("accept 2");
        let _ = read_request(&mut stream2).await;
        write_chunked_sse(
            &mut stream2,
            &[
                b"data: {\"id\":\"chatcmpl-real\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Actual answer\"}}]}\n\n",
                b"data: {\"id\":\"chatcmpl-real\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                b"data: [DONE]\n\n",
            ],
        )
        .await;
    });

    let replay_store = Arc::new(InMemoryReplayPayloadStore::new());
    let replay_clone = Arc::clone(&replay_store);
    let replay_store_trait: Arc<dyn ReplayPayloadStore> = replay_clone;
    let (provider, _broker) =
        build_brokered_provider(&base_url, CopilotApiDialect::ChatCompletions, "tok");
    let provider = provider
        .with_replay_store(replay_store_trait)
        .with_retry_sleep(|_| async {});

    let (tx, mut rx) = mpsc::channel(32);
    let result = provider
        .stream_turn(sample_plan("Answer please"), tx)
        .await
        .expect("empty completion retry succeeds");
    assert_eq!(result.response_id.as_deref(), Some("chatcmpl-real"));
    assert_eq!(result.replay_attachments.len(), 1);
    assert_eq!(replay_store.len(), 1);
    assert!(replay_store.contains(&result.replay_attachments[0].payload_ref));

    let mut acks = 0usize;
    let mut completed = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            ProviderEvent::RequestAcknowledged { .. } => acks += 1,
            ProviderEvent::Completed(_) => completed += 1,
            _ => {}
        }
    }
    assert_eq!(acks, 1);
    assert_eq!(completed, 1);

    server.await.expect("server done");
}

#[tokio::test]
async fn cancel_signal_aborts_retry_cleanly() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let (cancel_tx, cancel) = CancelSignal::channel();

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _ = read_request(&mut stream).await;
        write_http_json(
            &mut stream,
            "503 Service Unavailable",
            &[],
            &json!({ "error": { "message": "busy" } }),
        )
        .await;
    });

    let (provider, _broker) =
        build_brokered_provider(&base_url, CopilotApiDialect::ChatCompletions, "tok");
    let provider = provider
        .with_cancel_signal(cancel)
        .with_retry_sleep(move |_| {
            let sig = cancel_tx.clone();
            async move {
                sig.send(true).expect("signal cancel");
            }
        });

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn(sample_plan("Cancel me"), tx)
        .await
        .expect_err("must cancel");
    assert!(matches!(err, SdkError::Cancelled(_)));

    server.await.expect("server done");
}

#[tokio::test]
async fn post_delta_stream_failure_never_retries() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let attempts = Arc::new(AtomicUsize::new(0));
    let server_attempts = Arc::clone(&attempts);

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let _ = read_request(&mut stream).await;
        server_attempts.fetch_add(1, Ordering::AcqRel);
        // Send one valid text delta, then terminate the TCP connection mid-chunked-body!
        stream
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("write headers");
        let first_chunk = b"data: {\"id\":\"chatcmpl-drop\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial\"}}]}\n\n";
        let header = format!("{:x}\r\n", first_chunk.len());
        stream.write_all(header.as_bytes()).await.expect("len");
        stream.write_all(first_chunk).await.expect("chunk");
        stream.write_all(b"\r\n").await.expect("crlf");
        stream.flush().await.expect("flush");
        drop(stream);
    });

    let (provider, _broker) =
        build_brokered_provider(&base_url, CopilotApiDialect::ChatCompletions, "tok");
    let provider = provider
        .with_retry_policy(RetryPolicy::new(
            4,
            Duration::from_millis(10),
            Duration::from_secs(1),
            Duration::from_secs(10),
            2,
        ))
        .with_retry_sleep(|_| async {});

    let (tx, mut rx) = mpsc::channel(32);
    let err = provider
        .stream_turn(sample_plan("Drop after delta"), tx)
        .await
        .expect_err("mid-stream disconnect must fail without retrying");
    assert!(
        matches!(err, SdkError::ConnectionLost(_) | SdkError::Internal(_)),
        "unexpected error: {err:?}"
    );
    // Strict R9/R13 invariant: never re-dispatch once a delta has been emitted downstream!
    assert_eq!(attempts.load(Ordering::Acquire), 1);

    let mut saw_partial = false;
    while let Some(ev) = rx.recv().await {
        if matches!(ev, ProviderEvent::TextDelta { ref delta } if delta == "Partial") {
            saw_partial = true;
        }
    }
    assert!(saw_partial);

    server.await.expect("server done");
}

#[tokio::test]
async fn responses_expired_continuation_falls_back_once_to_full_history() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let captured_bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let server_bodies = Arc::clone(&captured_bodies);

    let server = tokio::spawn(async move {
        // Request 1 (turn 1): mints resp_prev_1
        let (mut s1, _) = listener.accept().await.expect("accept 1");
        let r1 = read_request(&mut s1).await;
        server_bodies
            .lock()
            .expect("lock")
            .push(serde_json::from_slice(&r1.body).expect("json"));
        write_chunked_sse(
            &mut s1,
            &[
                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_prev_1\"}}\n\n",
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"First reply\"}\n\n",
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_prev_1\",\"status\":\"completed\"}}\n\n",
            ],
        )
        .await;

        // Request 2 (turn 2 incremental continuation): server lost resp_prev_1 -> 404
        let (mut s2, _) = listener.accept().await.expect("accept 2");
        let r2 = read_request(&mut s2).await;
        server_bodies
            .lock()
            .expect("lock")
            .push(serde_json::from_slice(&r2.body).expect("json"));
        write_http_json(
            &mut s2,
            "404 Not Found",
            &[],
            &json!({ "error": { "code": "previous_response_not_found", "message": "previous_response expired" } }),
        )
        .await;

        // Request 3 (turn 2 automatic full-history fallback): succeeds
        let (mut s3, _) = listener.accept().await.expect("accept 3");
        let r3 = read_request(&mut s3).await;
        server_bodies
            .lock()
            .expect("lock")
            .push(serde_json::from_slice(&r3.body).expect("json"));
        write_chunked_sse(
            &mut s3,
            &[
                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_fresh_2\"}}\n\n",
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Fallback reply\"}\n\n",
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_fresh_2\",\"status\":\"completed\"}}\n\n",
            ],
        )
        .await;
    });

    let (provider, _broker) =
        build_brokered_provider(&base_url, CopilotApiDialect::Responses, "tok");
    let provider = provider.with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));

    // Turn 1
    let (tx1, _rx1) = mpsc::channel(32);
    let turn1 = provider
        .stream_turn(sample_plan("First prompt"), tx1)
        .await
        .expect("turn 1");
    let continuation = turn1.continuation.expect("turn 1 continuation");

    // Turn 2 with continuation -> 404 -> automatic full-history fallback
    let mut plan2 = sample_plan("First prompt");
    plan2.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::initial(),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Text {
            text: "First reply".to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_100,
        injection_receipts: Vec::new(),
    });
    plan2.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::initial(),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Follow up".to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_200,
        injection_receipts: Vec::new(),
    });
    plan2.continuation = Some(continuation);

    let (tx2, _rx2) = mpsc::channel(32);
    let turn2 = provider
        .stream_turn(plan2, tx2)
        .await
        .expect("turn 2 recovers via full-history fallback");
    assert_eq!(turn2.response_id.as_deref(), Some("resp_fresh_2"));

    {
        let bodies = captured_bodies.lock().expect("lock bodies");
        assert_eq!(bodies.len(), 3);
        assert_eq!(bodies[1]["previous_response_id"], json!("resp_prev_1"));
        assert_eq!(bodies[1]["input"].as_array().expect("delta").len(), 1);
        assert!(bodies[2].get("previous_response_id").is_none());
        assert_eq!(bodies[2]["input"].as_array().expect("full").len(), 3);
    }

    server.await.expect("server done");
}

#[tokio::test]
async fn conflicting_tool_call_id_and_truncated_arguments_fail_closed() {
    let ctx = sample_parse_context(CopilotApiDialect::ChatCompletions);
    let alloc = LogicalCallIdAllocator::default();

    // 1. Conflicting native id across chunks for the same tool_calls index.
    let conflicting_sse = concat!(
        "data: {\"id\":\"chatcmpl-c1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_first\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-c1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_second\",\"function\":{\"arguments\":\"\\\"a.rs\\\"}\"}}]}}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx1, _rx1) = mpsc::channel(16);
    let err1 = parse_copilot_stream(conflicting_sse.as_bytes(), &ctx, &alloc, &tx1, None)
        .await
        .expect_err("conflicting native IDs must fail closed");
    assert!(matches!(
        err1,
        CopilotError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::ConflictingCallId,
            ..
        }
    ));

    // 2. Truncated JSON arguments on finish_reason == "length".
    let truncated_sse = concat!(
        "data: {\"id\":\"chatcmpl-trunc\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_trunc\",\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"unclosed\"}}]}}]}\n\n",
        "data: {\"id\":\"chatcmpl-trunc\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let (tx2, _rx2) = mpsc::channel(16);
    let err2 = parse_copilot_stream(truncated_sse.as_bytes(), &ctx, &alloc, &tx2, None)
        .await
        .expect_err("cut-off tool arguments must fail closed");
    assert!(matches!(err2, CopilotError::MalformedResponse(_)));
}

#[tokio::test]
async fn non_streaming_json_fallback_parses_chat_and_responses_cleanly() {
    let chat_json = serde_json::to_vec(&json!({
        "id": "chatcmpl-json-1",
        "choices": [{
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "reasoning_text": "Checking syntax",
                "content": "All good."
            }
        }],
        "usage": { "prompt_tokens": 12, "completion_tokens": 5 }
    }))
    .expect("serialize chat");
    let chat_ctx = sample_parse_context(CopilotApiDialect::ChatCompletions);
    let alloc = LogicalCallIdAllocator::default();
    let (tx1, _rx1) = mpsc::channel(16);
    let chat_out =
        oms_provider_copilot::parse_copilot_body(&chat_json, &chat_ctx, &alloc, &tx1, None)
            .await
            .expect("parse chat json");
    assert_eq!(
        chat_out.turn.response_id.as_deref(),
        Some("chatcmpl-json-1")
    );
    assert_eq!(chat_out.turn.finish_reason, ProviderFinishReason::Stop);

    let resp_json = serde_json::to_vec(&json!({
        "id": "resp-json-2",
        "status": "completed",
        "output": [
            { "type": "reasoning", "summary": [{ "text": "Plan step" }] },
            { "type": "message", "content": [{ "type": "output_text", "text": "Done." }] }
        ],
        "usage": { "input_tokens": 20, "output_tokens": 8 }
    }))
    .expect("serialize responses");
    let resp_ctx = sample_parse_context(CopilotApiDialect::Responses);
    let (tx2, _rx2) = mpsc::channel(16);
    let resp_out =
        oms_provider_copilot::parse_copilot_body(&resp_json, &resp_ctx, &alloc, &tx2, None)
            .await
            .expect("parse responses json");
    assert_eq!(resp_out.turn.response_id.as_deref(), Some("resp-json-2"));
    assert!(resp_out.turn.continuation.is_some());
}

#[tokio::test]
async fn explicit_integration_id_override_never_falls_back_on_forbidden_and_provider_reports_id_and_constraints()
 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let hits = Arc::new(AtomicUsize::new(0));
    let server_hits = Arc::clone(&hits);

    let server = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.expect("accept");
        let req = read_request(&mut stream).await;
        server_hits.fetch_add(1, Ordering::AcqRel);
        assert_eq!(
            req.headers
                .get("copilot-integration-id")
                .map(String::as_str),
            Some("custom-pinned-surface")
        );
        write_http_json(
            &mut stream,
            "403 Forbidden",
            &[],
            &json!({ "error": { "code": "forbidden", "message": "denied" } }),
        )
        .await;
    });

    let fence = LiveEpochFence::initial();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(fence).expect("broker"));
    let affinity = ProviderAccountAffinity::new("copilot-acct").expect("affinity");
    let handle = SecretHandleId::new("copilot-pinned").expect("handle");
    let origin = canonical_origin(&Url::parse(&base_url).expect("url")).expect("origin");
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                "tok",
                vec![origin],
                vec!["/chat/completions".to_owned()],
            )
            .expect("entry")
            .with_credential_scope(oms_contracts::CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: affinity.clone(),
            })
            .with_allowed_methods(["POST"]),
        )
        .expect("register");

    let config = CopilotConfig::new(CopilotHost::Public, "gpt-5.4", affinity, handle)
        .with_api_base_url_override(&base_url)
        .with_integration_id_override("custom-pinned-surface");
    let broker_clone = Arc::clone(&broker);
    let broker_trait: Arc<dyn HttpCredentialBroker> = broker_clone;
    let provider = CopilotProvider::new(config, broker_trait)
        .expect("provider")
        .with_epoch_provider(Arc::new(broker.epochs().clone()));

    assert_eq!(provider.provider_id(), "github-copilot");
    let constraints = provider
        .projection_constraints(&sample_plan("Check constraints"))
        .await
        .expect("constraints");
    assert!(constraints.estimated_input_cost > 0);

    let (tx, _rx) = mpsc::channel(16);
    let err = provider
        .stream_turn(sample_plan("Pinned surface"), tx)
        .await
        .expect_err("explicit pin must not fall back on 403");
    assert!(
        matches!(
            err,
            SdkError::ProviderRejected {
                status: 403,
                retryable: false,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "expected non-retryable 403 ProviderRejected, got {err:?}"
    );
    assert_eq!(hits.load(Ordering::Acquire), 1);

    server.await.expect("server done");
}

#[tokio::test]
async fn sse_and_json_provider_errors_scrub_copilot_session_hmac_and_github_tokens() {
    let secret_session = "tid=leak_tid_111;exp=1799999999;sku=copilot_pro;hmac=leak_hmac_222";
    let secret_oauth = "gho_leak_oauth_333";
    let alloc = LogicalCallIdAllocator::default();

    // 1. Chat Completions SSE error frame
    let chat_sse_err = format!(
        "data: {}\n\n",
        json!({
            "error": {
                "code": format!("bad_{secret_oauth}"),
                "message": format!("Authorization: Bearer {secret_session} rejected {secret_oauth}")
            }
        })
    );
    let (tx1, _rx1) = mpsc::channel(16);
    let err1 = parse_copilot_stream(
        chat_sse_err.as_bytes(),
        &sample_parse_context(CopilotApiDialect::ChatCompletions),
        &alloc,
        &tx1,
        None,
    )
    .await
    .expect_err("chat SSE error");

    // 2. Responses SSE `error` event
    let resp_sse_err = format!(
        "event: error\ndata: {}\n\n",
        json!({
            "type": "error",
            "error": {
                "code": format!("code_{secret_session}"),
                "message": format!("failed with {secret_session}")
            }
        })
    );
    let (tx2, _rx2) = mpsc::channel(16);
    let err2 = parse_copilot_stream(
        resp_sse_err.as_bytes(),
        &sample_parse_context(CopilotApiDialect::Responses),
        &alloc,
        &tx2,
        None,
    )
    .await
    .expect_err("responses SSE error");

    // 3. Responses SSE `response.failed` event
    let resp_failed_err = format!(
        "event: response.failed\ndata: {}\n\n",
        json!({
            "type": "response.failed",
            "response": {
                "error": {
                    "code": "auth_failed",
                    "message": format!("invalid hmac=leak_hmac_222 and {secret_oauth}")
                }
            }
        })
    );
    let (tx3, _rx3) = mpsc::channel(16);
    let err3 = parse_copilot_stream(
        resp_failed_err.as_bytes(),
        &sample_parse_context(CopilotApiDialect::Responses),
        &alloc,
        &tx3,
        None,
    )
    .await
    .expect_err("responses failed event");

    // 4. Non-streaming JSON error body
    let json_err = serde_json::to_vec(&json!({
        "error": {
            "code": format!("err_{secret_oauth}"),
            "message": format!("Bearer {secret_session} rejected")
        }
    }))
    .expect("serialize json error");
    let (tx4, _rx4) = mpsc::channel(16);
    let err4 = oms_provider_copilot::parse_copilot_body(
        &json_err,
        &sample_parse_context(CopilotApiDialect::ChatCompletions),
        &alloc,
        &tx4,
        None,
    )
    .await
    .expect_err("json body error");

    for err in [err1, err2, err3, err4] {
        assert!(matches!(err, CopilotError::ProviderError { .. }));
        let rendered = format!("{err} | {err:?}");
        assert!(!rendered.contains("leak_tid_111"), "leaked tid: {rendered}");
        assert!(
            !rendered.contains("leak_hmac_222"),
            "leaked hmac: {rendered}"
        );
        assert!(
            !rendered.contains(secret_oauth),
            "leaked gho token: {rendered}"
        );
    }
}

#[tokio::test]
async fn responses_continuation_falls_back_to_full_history_after_identity_denial_switch() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let captured = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let server_captured = Arc::clone(&captured);

    let server = tokio::spawn(async move {
        // Turn 1: succeeds on copilot-chat and mints resp_prev_403.
        let (mut s1, _) = listener.accept().await.expect("accept 1");
        let r1 = read_request(&mut s1).await;
        server_captured.lock().expect("lock").push((
            r1.headers
                .get("copilot-integration-id")
                .cloned()
                .unwrap_or_default(),
            serde_json::from_slice(&r1.body).expect("json 1"),
        ));
        write_chunked_sse(
            &mut s1,
            &[
                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_prev_403\"}}\n\n",
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Turn 1\"}\n\n",
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_prev_403\",\"status\":\"completed\"}}\n\n",
            ],
        )
        .await;

        // Turn 2 Req 1 (copilot-chat + continuation): 403 identity denial.
        let (mut s2, _) = listener.accept().await.expect("accept 2");
        let r2 = read_request(&mut s2).await;
        server_captured.lock().expect("lock").push((
            r2.headers
                .get("copilot-integration-id")
                .cloned()
                .unwrap_or_default(),
            serde_json::from_slice(&r2.body).expect("json 2"),
        ));
        write_http_json(
            &mut s2,
            "403 Forbidden",
            &[],
            &json!({ "error": { "code": "forbidden", "message": "chat surface denied" } }),
        )
        .await;

        // Turn 2 Req 2 (copilot-developer-cli + continuation): 404 previous_response_not_found.
        let (mut s3, _) = listener.accept().await.expect("accept 3");
        let r3 = read_request(&mut s3).await;
        server_captured.lock().expect("lock").push((
            r3.headers
                .get("copilot-integration-id")
                .cloned()
                .unwrap_or_default(),
            serde_json::from_slice(&r3.body).expect("json 3"),
        ));
        write_http_json(
            &mut s3,
            "404 Not Found",
            &[],
            &json!({ "error": { "code": "previous_response_not_found", "message": "previous_response expired" } }),
        )
        .await;

        // Turn 2 Req 3 (copilot-developer-cli + full canonical history): succeeds!
        let (mut s4, _) = listener.accept().await.expect("accept 4");
        let r4 = read_request(&mut s4).await;
        server_captured.lock().expect("lock").push((
            r4.headers
                .get("copilot-integration-id")
                .cloned()
                .unwrap_or_default(),
            serde_json::from_slice(&r4.body).expect("json 4"),
        ));
        write_chunked_sse(
            &mut s4,
            &[
                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_recovered_403_404\"}}\n\n",
                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Recovered after 403 then 404\"}\n\n",
                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_recovered_403_404\",\"status\":\"completed\"}}\n\n",
            ],
        )
        .await;
    });

    let (provider, _broker) =
        build_brokered_provider(&base_url, CopilotApiDialect::Responses, "tok");
    let provider = provider.with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));

    let (tx1, _rx1) = mpsc::channel(32);
    let turn1 = provider
        .stream_turn(sample_plan("First prompt"), tx1)
        .await
        .expect("turn 1");
    let continuation = turn1.continuation.expect("turn 1 continuation");

    let mut plan2 = sample_plan("First prompt");
    plan2.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::initial(),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Text {
            text: "Turn 1".to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_100,
        injection_receipts: Vec::new(),
    });
    plan2.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::initial(),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Follow up".to_owned(),
        }],
        created_at_unix_ms: 1_700_000_000_200,
        injection_receipts: Vec::new(),
    });
    plan2.continuation = Some(continuation);

    let (tx2, _rx2) = mpsc::channel(32);
    let outcome2 = provider
        .stream_turn_detailed(plan2, tx2)
        .await
        .expect("turn 2 must fall back to full history after 403 switch -> 404");
    assert_eq!(
        outcome2.turn.response_id.as_deref(),
        Some("resp_recovered_403_404")
    );
    assert_eq!(outcome2.integration_id, COPILOT_CLI_INTEGRATION_ID);
    assert_eq!(
        provider.learned_integration_id().as_deref(),
        Some(COPILOT_CLI_INTEGRATION_ID)
    );

    {
        let log = captured.lock().expect("lock");
        assert_eq!(log.len(), 4);
        assert_eq!(log[1].0, COPILOT_CHAT_INTEGRATION_ID);
        assert_eq!(log[1].1["previous_response_id"], json!("resp_prev_403"));
        assert_eq!(log[2].0, COPILOT_CLI_INTEGRATION_ID);
        assert_eq!(log[2].1["previous_response_id"], json!("resp_prev_403"));
        assert_eq!(log[3].0, COPILOT_CLI_INTEGRATION_ID);
        assert!(log[3].1.get("previous_response_id").is_none());
        assert_eq!(log[3].1["input"].as_array().expect("full input").len(), 3);
    }

    server.await.expect("server done");
}

#[tokio::test]
async fn responses_continuation_falls_back_to_full_history_after_401_session_refresh() {
    use oms_auth::{
        CredentialSecret, CredentialStore, OAuthTokenSecret, ProviderId, SecretString,
        VaultKeyLocator,
    };
    use oms_platform_user::vault::{MasterKeyBytes, MasterKeyStore, VaultError};
    use oms_provider_copilot::{Clock, CopilotEndpoints, CopilotSessionManager, SystemClock};

    struct LocalKeyStore {
        key: Mutex<Option<MasterKeyBytes>>,
    }

    impl MasterKeyStore for LocalKeyStore {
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

    let base_ms = SystemClock.now_unix_ms().saturating_add(3_600_000);
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(base_ms));
    let store = Arc::new(
        CredentialStore::open_in_memory(
            Arc::new(LocalKeyStore {
                key: Mutex::new(Some(MasterKeyBytes::from_array([0x55; 32]))),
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
                SecretString::new("gho_401_then_404_secret").expect("secret"),
            )),
            false,
        )
        .expect("upsert");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");
    let server_base_url = base_url.clone();

    let captured_responses = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
    let server_captured = Arc::clone(&captured_responses);
    let exchange_seq = Arc::new(AtomicUsize::new(0));
    let server_exchanges = Arc::clone(&exchange_seq);

    let server = tokio::spawn(async move {
        // Expected sequence:
        // 1. Exchange #1 (gen-1)
        // 2. Turn 1 /responses (gen-1) -> 200 SSE minting resp_prev_401
        // 3. Turn 2 /responses (gen-1, continuation) -> 401 Unauthorized
        // 4. Exchange #2 (gen-2)
        // 5. Turn 2 /responses (gen-2, continuation) -> 404 previous_response_not_found
        // 6. Turn 2 /responses (gen-2, full history) -> 200 SSE
        let mut resp_hit = 0usize;
        for _ in 0..6 {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = Vec::with_capacity(4096);
            let header_end = loop {
                let mut tmp = [0u8; 1024];
                let read_len = stream.read(&mut tmp).await.expect("read");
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
            let path = request_line
                .split_whitespace()
                .nth(1)
                .unwrap_or("")
                .to_owned();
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
                stream.read_exact(&mut rest).await.expect("read body");
                body.extend_from_slice(&rest);
            }

            if path == "/copilot_internal/v2/token" {
                let seq = server_exchanges.fetch_add(1, Ordering::AcqRel) + 1;
                let exp_secs = (base_ms / 1_000) + 1_800;
                write_http_json(
                    &mut stream,
                    "200 OK",
                    &[],
                    &json!({
                        "token": format!("tid=resp_gen_{seq};exp={exp_secs};hmac=mac_{seq}"),
                        "expires_at": exp_secs,
                        "refresh_in": 1500,
                        "endpoints": { "api": server_base_url }
                    }),
                )
                .await;
            } else {
                resp_hit += 1;
                let auth = headers.get("authorization").cloned().unwrap_or_default();
                let parsed: Value = serde_json::from_slice(&body).expect("responses JSON");
                server_captured.lock().expect("lock").push((auth, parsed));
                match resp_hit {
                    1 => {
                        write_chunked_sse(
                            &mut stream,
                            &[
                                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_prev_401\"}}\n\n",
                                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Turn 1\"}\n\n",
                                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_prev_401\",\"status\":\"completed\"}}\n\n",
                            ],
                        )
                        .await;
                    }
                    2 => {
                        write_http_json(
                            &mut stream,
                            "401 Unauthorized",
                            &[],
                            &json!({ "error": { "code": "token_expired", "message": "expired" } }),
                        )
                        .await;
                    }
                    3 => {
                        write_http_json(
                            &mut stream,
                            "404 Not Found",
                            &[],
                            &json!({ "error": { "code": "previous_response_not_found", "message": "previous_response expired" } }),
                        )
                        .await;
                    }
                    _ => {
                        write_chunked_sse(
                            &mut stream,
                            &[
                                b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_recovered_401_404\"}}\n\n",
                                b"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Recovered after 401 then 404\"}\n\n",
                                b"event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_recovered_401_404\",\"status\":\"completed\"}}\n\n",
                            ],
                        )
                        .await;
                    }
                }
            }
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
            .with_clock(Arc::clone(&clock)),
    );

    let config = CopilotConfig::for_session_manager(
        CopilotHost::Public,
        "gpt-5.4",
        meta.account_affinity.clone(),
    )
    .with_dialect(CopilotApiDialect::Responses);
    let provider = CopilotProvider::with_session_manager(config, Arc::clone(&manager))
        .expect("provider")
        .with_clock(Arc::clone(&clock));

    let (tx1, _rx1) = mpsc::channel(32);
    let turn1 = provider
        .stream_turn(sample_plan("First prompt"), tx1)
        .await
        .expect("turn 1");
    let continuation = turn1.continuation.expect("turn 1 continuation");

    let mut plan2 = sample_plan("First prompt");
    plan2.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::initial(),
        role: MessageRole::Assistant,
        content: vec![ContentBlock::Text {
            text: "Turn 1".to_owned(),
        }],
        created_at_unix_ms: base_ms,
        injection_receipts: Vec::new(),
    });
    plan2.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::initial(),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "Follow up".to_owned(),
        }],
        created_at_unix_ms: base_ms + 1,
        injection_receipts: Vec::new(),
    });
    plan2.continuation = Some(continuation);

    let (tx2, _rx2) = mpsc::channel(32);
    let turn2 = provider
        .stream_turn(plan2, tx2)
        .await
        .expect("turn 2 must fall back to full history after 401 refresh -> 404");
    assert_eq!(turn2.response_id.as_deref(), Some("resp_recovered_401_404"));

    {
        let log = captured_responses.lock().expect("lock");
        assert_eq!(log.len(), 4);
        // Turn 2 Req 1: gen-1 + continuation
        assert!(log[1].0.contains("resp_gen_1"));
        assert_eq!(log[1].1["previous_response_id"], json!("resp_prev_401"));
        // Turn 2 Req 2: gen-2 + continuation (after 401 refresh)
        assert!(log[2].0.contains("resp_gen_2"));
        assert_eq!(log[2].1["previous_response_id"], json!("resp_prev_401"));
        // Turn 2 Req 3: gen-2 + full history (after 404 continuation expired)
        assert!(log[3].0.contains("resp_gen_2"));
        assert!(log[3].1.get("previous_response_id").is_none());
        assert_eq!(log[3].1["input"].as_array().expect("full input").len(), 3);
    }

    server.await.expect("server done");
}

#[tokio::test]
async fn provider_stream_turn_maps_rate_limit_context_overflow_in_stream_and_token_exchange_errors_to_provider_rejected()
 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let attempts = Arc::new(AtomicUsize::new(0));
    let server_attempts = Arc::clone(&attempts);

    let server = tokio::spawn(async move {
        // 1. HTTP 429 with Retry-After: 120 (exceeds policy max_delay -> fails fast in 1 attempt).
        let (mut s1, _) = listener.accept().await.expect("accept 1");
        let _ = read_request(&mut s1).await;
        server_attempts.fetch_add(1, Ordering::AcqRel);
        write_http_json(
            &mut s1,
            "429 Too Many Requests",
            &[("Retry-After", "120")],
            &json!({ "error": { "code": "rate_limit_exceeded", "message": "slow down" } }),
        )
        .await;

        // 2. HTTP 400 with `model_max_prompt_tokens_exceeded` -> context_overflow = true.
        let (mut s2, _) = listener.accept().await.expect("accept 2");
        let _ = read_request(&mut s2).await;
        write_http_json(
            &mut s2,
            "400 Bad Request",
            &[],
            &json!({
                "error": {
                    "code": "model_max_prompt_tokens_exceeded",
                    "message": "prompt token count exceeds model limit"
                }
            }),
        )
        .await;

        // 3. In-stream Chat SSE error frame (`server_error`) -> retryable ProviderRejected.
        let (mut s3, _) = listener.accept().await.expect("accept 3");
        let _ = read_request(&mut s3).await;
        write_chunked_sse(
            &mut s3,
            &[
                b"data: {\"error\":{\"code\":\"server_error\",\"message\":\"upstream backend error\"}}\n\n",
            ],
        )
        .await;

        // 4. In-stream Responses `response.failed` with `context_length_exceeded` -> context_overflow = true.
        let (mut s4, _) = listener.accept().await.expect("accept 4");
        let _ = read_request(&mut s4).await;
        write_chunked_sse(
            &mut s4,
            &[
                b"event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"too many tokens\"}}}\n\n",
            ],
        )
        .await;
    });

    let (chat_provider, _broker1) =
        build_brokered_provider(&base_url, CopilotApiDialect::ChatCompletions, "tok");
    let chat_provider = chat_provider
        .with_retry_policy(RetryPolicy::new(
            4,
            Duration::from_millis(10),
            Duration::from_secs(5),
            Duration::from_secs(20),
            0,
        ))
        .with_retry_sleep(|_| async {});

    // 1. 429 with Retry-After: 120 -> ProviderRejected { status: 429, retryable: true, retry_after: Some(120s) }
    let (tx1, _rx1) = mpsc::channel(16);
    let err_429 = chat_provider
        .stream_turn(sample_plan("Rate limited"), tx1)
        .await
        .expect_err("429 with 120s Retry-After must fail fast");
    assert!(
        matches!(
            err_429,
            SdkError::ProviderRejected {
                status: 429,
                retryable: true,
                retry_after: Some(delay),
                context_overflow: false,
                ..
            } if delay == Duration::from_secs(120)
        ),
        "expected retryable 429 ProviderRejected with 120s retry_after, got {err_429:?}"
    );
    assert_eq!(attempts.load(Ordering::Acquire), 1);

    // 2. 400 model_max_prompt_tokens_exceeded -> ProviderRejected { status: 400, context_overflow: true }
    let (tx2, _rx2) = mpsc::channel(16);
    let err_overflow = chat_provider
        .stream_turn(sample_plan("Too long"), tx2)
        .await
        .expect_err("400 prompt overflow must fail");
    assert!(
        matches!(
            err_overflow,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: true,
                ..
            }
        ),
        "expected 400 context_overflow ProviderRejected, got {err_overflow:?}"
    );

    // 3. In-stream SSE error -> ProviderRejected { status: 500, retryable: true }
    let (tx3, _rx3) = mpsc::channel(16);
    let err_stream = chat_provider
        .stream_turn(sample_plan("Stream error"), tx3)
        .await
        .expect_err("in-stream SSE error must fail");
    assert!(
        matches!(
            err_stream,
            SdkError::ProviderRejected {
                status: 500,
                retryable: true,
                retry_after: None,
                context_overflow: false,
                ..
            }
        ),
        "expected 500 retryable ProviderRejected for SSE error, got {err_stream:?}"
    );

    // 4. In-stream Responses `response.failed` context_length_exceeded -> ProviderRejected { status: 400, context_overflow: true }
    let (resp_provider, _broker2) =
        build_brokered_provider(&base_url, CopilotApiDialect::Responses, "tok");
    let (tx4, _rx4) = mpsc::channel(16);
    let err_resp_overflow = resp_provider
        .stream_turn(sample_plan("Responses stream overflow"), tx4)
        .await
        .expect_err("response.failed context_length_exceeded must fail");
    assert!(
        matches!(
            err_resp_overflow,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                retry_after: None,
                context_overflow: true,
                ..
            }
        ),
        "expected 400 context_overflow ProviderRejected, got {err_resp_overflow:?}"
    );

    // 5. A refused token exchange maps to ProviderRejected with its retry metadata.
    let exchange_503 = SdkError::from(CopilotError::TokenExchangeFailed {
        status: 503,
        message: "service unavailable".to_owned(),
        retryable: true,
        retry_after: None,
    });
    assert!(matches!(
        exchange_503,
        SdkError::ProviderRejected {
            status: 503,
            retryable: true,
            retry_after: None,
            context_overflow: false,
            ..
        }
    ));

    server.await.expect("server done");
}

#[tokio::test]
async fn silent_server_timeout_never_retries_and_delivers_early_request_acknowledged() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind server");
    let addr = listener.local_addr().expect("addr");
    let base_url = format!("http://{addr}");

    let attempts = Arc::new(AtomicUsize::new(0));
    let server_attempts = Arc::clone(&attempts);
    let release = Arc::new(tokio::sync::Notify::new());
    let server_release = Arc::clone(&release);

    let server = tokio::spawn(async move {
        let mut silent_streams = Vec::new();
        loop {
            // Keep accepting, so that a repeated request is counted and does not only time out.
            let (mut stream, _) = tokio::select! {
                accepted = listener.accept() => accepted.expect("accept silent server"),
                () = server_release.notified() => break,
            };
            let _ = read_request(&mut stream).await;
            server_attempts.fetch_add(1, Ordering::AcqRel);
            // Acknowledge with 200 + `response.created`, then stay silent past `timeout_ms`.
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
                )
                .await
                .expect("write headers");
            let created = b"event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_silent_1\"}}\n\n";
            let chunk_hdr = format!("{:x}\r\n", created.len());
            stream.write_all(chunk_hdr.as_bytes()).await.expect("len");
            stream.write_all(created).await.expect("created");
            stream.write_all(b"\r\n").await.expect("crlf");
            stream.flush().await.expect("flush");
            silent_streams.push(stream);
        }
    });

    let fence = LiveEpochFence::initial();
    let broker = Arc::new(ScopedHttpCredentialBroker::new(fence).expect("broker"));
    let affinity = ProviderAccountAffinity::new("copilot-acct").expect("affinity");
    let handle = SecretHandleId::new("copilot-silent-handle").expect("handle");
    let origin = canonical_origin(&Url::parse(&base_url).expect("url")).expect("origin");
    broker
        .register_secret(
            BrokerSecretEntry::new(
                handle.clone(),
                "tok",
                vec![origin],
                vec!["/responses".to_owned()],
            )
            .expect("entry")
            .with_credential_scope(oms_contracts::CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: affinity.clone(),
            })
            .with_allowed_methods(["POST"]),
        )
        .expect("register");

    let config = CopilotConfig::new(CopilotHost::Public, "gpt-5.4", affinity, handle)
        .with_dialect(CopilotApiDialect::Responses)
        .with_api_base_url_override(&base_url)
        .with_timeout_ms(1_000);
    let broker_clone = Arc::clone(&broker);
    let broker_trait: Arc<dyn HttpCredentialBroker> = broker_clone;
    let provider = CopilotProvider::new(config, broker_trait)
        .expect("provider")
        .with_epoch_provider(Arc::new(broker.epochs().clone()))
        .with_retry_policy(RetryPolicy::new(
            4,
            Duration::from_millis(10),
            Duration::from_secs(1),
            Duration::from_secs(10),
            0,
        ))
        .with_retry_sleep(|_| async {});

    let (tx, mut rx) = mpsc::channel(16);
    let mut turn = provider.stream_turn(sample_plan("Think silently"), tx);
    let first_event = tokio::select! {
        biased;
        event = rx.recv() => event,
        result = &mut turn => panic!("the turn ended before the acknowledgement: {result:?}"),
    };
    assert!(
        matches!(
            &first_event,
            Some(ProviderEvent::RequestAcknowledged {
                response_id: Some(id),
                ..
            }) if id == "resp_silent_1"
        ),
        "RequestAcknowledged from response.created must be forwarded immediately, got {first_event:?}"
    );

    let err = turn
        .await
        .expect_err("silent server must time out without retrying");
    release.notify_one();

    assert!(
        matches!(err, SdkError::TimedOut(_)),
        "expected SdkError::TimedOut, got {err:?}"
    );
    assert_eq!(
        attempts.load(Ordering::Acquire),
        1,
        "timed-out request must never be retried"
    );

    server.await.expect("server done");
}
