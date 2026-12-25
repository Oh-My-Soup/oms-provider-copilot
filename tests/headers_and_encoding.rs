//! Integration tests for GitHub Copilot `X-Initiator` header rules, required editor/plugin
//! headers, RFC-0001 6-identity separation, multimodal `ImageRef` encoding (Chat Completions &
//! Responses), and Wave 0 `ModelRequestOptions`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, LogicalCallId, MessageRole, ModelRequestOptions,
    PromptCacheRoutingKey, ProviderAccountAffinity, ProviderCallId, ProviderRequestPlan, RunId,
    SamplingParams, SecretHandleId, ServiceTier, SessionId, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_provider_copilot::{
    COPILOT_API_VERSION, COPILOT_CHAT_INTEGRATION_ID, COPILOT_CLI_INTEGRATION_ID,
    COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION, COPILOT_HARNESS_ID,
    COPILOT_OPENAI_INTENT, COPILOT_USER_AGENT, CopilotAccountBilling, CopilotApiDialect,
    CopilotBillingMode, CopilotConfig, CopilotError, CopilotHost, CopilotInitiator,
    CopilotReasoningEffort, EncodeOptions, EnterpriseHost, ImageEncodeError,
    InMemoryImagePayloadResolver, encode_copilot_request_with_options, estimate_premium_requests,
    infer_copilot_initiator, parse_initiator_header_override,
};
use oms_provider_support::{MAX_INLINE_IMAGE_BYTES, encode_base64};
use oms_sdk::SdkError;

fn make_plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::initial(),
        attempt_id: AttemptId::initial(),
        model: "gpt-5.4".to_owned(),
        messages,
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

fn msg(entry_id: u64, role: MessageRole, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: entry_id.checked_sub(1).filter(|id| *id > 0),
        turn_id: TurnId::initial(),
        role,
        content,
        created_at_unix_ms: 1_700_000_000_000,
        injection_receipts: Vec::new(),
    }
}

fn static_config(host: CopilotHost, dialect: CopilotApiDialect) -> CopilotConfig {
    CopilotConfig::new(
        host,
        "gpt-4.1",
        ProviderAccountAffinity::new("copilot-acct").expect("affinity"),
        SecretHandleId::new("copilot-handle-static").expect("handle"),
    )
    .with_dialect(dialect)
}

fn sample_tool_result() -> ToolResultBlock {
    ToolResultBlock {
        logical_call_id: LogicalCallId::initial(),
        provider_call_id: Some(ProviderCallId::new("call_native_1").expect("call id")),
        provider_item_id: None,
        tool_name: "read_file".to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: "file contents".to_owned(),
                }],
                details_json: serde_json::json!({}),
                is_error: false,
                artifacts: Vec::new(),
            },
        },
    }
}

// ============================================================================
// X-Initiator & Premium Request Rules
// ============================================================================

#[test]
fn initiator_inference_distinguishes_user_prompts_from_agent_and_tool_turns() {
    assert_eq!(infer_copilot_initiator(&[]), CopilotInitiator::User);

    let user_turn = vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Explain this function".to_owned(),
        }],
    )];
    assert_eq!(infer_copilot_initiator(&user_turn), CopilotInitiator::User);

    let tool_turn = vec![
        msg(
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Read README.md".to_owned(),
            }],
        ),
        msg(
            2,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(sample_tool_result())],
        ),
    ];
    assert_eq!(infer_copilot_initiator(&tool_turn), CopilotInitiator::Agent);

    let assistant_last = vec![msg(
        1,
        MessageRole::Assistant,
        vec![ContentBlock::Text {
            text: "Continuing...".to_owned(),
        }],
    )];
    assert_eq!(
        infer_copilot_initiator(&assistant_last),
        CopilotInitiator::Agent
    );

    // User message whose final content block is a ToolResult (Anthropic-style tool result block)
    // is also classified as agent-initiated.
    let inline_tool_result_turn = vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::ToolResult(sample_tool_result())],
    )];
    assert_eq!(
        infer_copilot_initiator(&inline_tool_result_turn),
        CopilotInitiator::Agent
    );

    let caller_headers = BTreeMap::from([("x-InItIaToR".to_owned(), " AGENT ".to_owned())]);
    assert_eq!(
        parse_initiator_header_override(&caller_headers),
        Some(CopilotInitiator::Agent)
    );

    let request_billed = CopilotAccountBilling {
        mode: CopilotBillingMode::Individual,
        token_based_billing: Some(false),
        sku: None,
        copilot_plan: None,
    };
    assert_eq!(
        estimate_premium_requests(CopilotInitiator::User, &request_billed, Some(3), false),
        Some(3)
    );
    assert_eq!(
        estimate_premium_requests(CopilotInitiator::User, &request_billed, Some(0), true),
        Some(1)
    );
    assert_eq!(
        estimate_premium_requests(CopilotInitiator::Agent, &request_billed, Some(3), false),
        Some(0)
    );

    let credit_billed = CopilotAccountBilling {
        mode: CopilotBillingMode::Business,
        token_based_billing: Some(true),
        sku: None,
        copilot_plan: None,
    };
    assert_eq!(
        estimate_premium_requests(CopilotInitiator::User, &credit_billed, Some(1), false),
        None
    );
}

// ============================================================================
// Required Copilot Editor/Plugin Headers & RFC-0001 6-Identity Separation
// ============================================================================

#[test]
fn copilot_headers_emit_required_editor_plugin_identity_and_initiator_fields() {
    let plan = make_plan(vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Hello".to_owned(),
        }],
    )]);

    // 1. Public personal/business defaults to `copilot-chat`.
    let public_cfg = static_config(CopilotHost::Public, CopilotApiDialect::ChatCompletions);
    let encoded =
        encode_copilot_request_with_options(&public_cfg, &plan, &EncodeOptions::new(1_000))
            .expect("encode public chat");
    assert_eq!(
        encoded.endpoint_url,
        "https://api.githubcopilot.com/chat/completions"
    );
    assert_eq!(encoded.initiator, CopilotInitiator::User);
    assert_eq!(encoded.integration_id, COPILOT_CHAT_INTEGRATION_ID);
    assert!(!encoded.has_vision_input);
    assert_eq!(
        encoded.headers.get("user-agent").map(String::as_str),
        Some(COPILOT_USER_AGENT)
    );
    assert_eq!(
        encoded.headers.get("editor-version").map(String::as_str),
        Some(COPILOT_EDITOR_VERSION)
    );
    assert_eq!(
        encoded
            .headers
            .get("editor-plugin-version")
            .map(String::as_str),
        Some(COPILOT_EDITOR_PLUGIN_VERSION)
    );
    assert_eq!(
        encoded
            .headers
            .get("copilot-integration-id")
            .map(String::as_str),
        Some(COPILOT_CHAT_INTEGRATION_ID)
    );
    assert_eq!(
        encoded
            .headers
            .get("copilot-harness-id")
            .map(String::as_str),
        Some(COPILOT_HARNESS_ID)
    );
    assert_eq!(
        encoded.headers.get("openai-intent").map(String::as_str),
        Some(COPILOT_OPENAI_INTENT)
    );
    assert_eq!(
        encoded
            .headers
            .get("x-github-api-version")
            .map(String::as_str),
        Some(COPILOT_API_VERSION)
    );
    assert_eq!(
        encoded.headers.get("x-initiator").map(String::as_str),
        Some("user")
    );
    assert_eq!(
        encoded
            .headers
            .get("x-interaction-type")
            .map(String::as_str),
        Some("conversation-user")
    );
    assert!(!encoded.headers.contains_key("copilot-vision-request"));
    assert!(!encoded.headers.contains_key("authorization"));

    // 2. Enterprise deployment defaults to `copilot-developer-cli` and `copilot-api.<ghe>`.
    let ghe_cfg = static_config(
        CopilotHost::enterprise(EnterpriseHost::parse("corp.ghe.com").expect("ghe")),
        CopilotApiDialect::Responses,
    )
    .with_initiator_override(CopilotInitiator::Agent);
    let ghe_encoded =
        encode_copilot_request_with_options(&ghe_cfg, &plan, &EncodeOptions::new(1_000))
            .expect("encode enterprise responses");
    assert_eq!(
        ghe_encoded.endpoint_url,
        "https://copilot-api.corp.ghe.com/responses"
    );
    assert_eq!(ghe_encoded.integration_id, COPILOT_CLI_INTEGRATION_ID);
    assert_eq!(
        ghe_encoded.headers.get("x-initiator").map(String::as_str),
        Some("agent")
    );
    assert_eq!(
        ghe_encoded
            .headers
            .get("x-interaction-type")
            .map(String::as_str),
        Some("conversation-agent")
    );

    // 3. Explicit integration_id_override rejects CR/LF control characters fail-closed.
    let bad_override = public_cfg
        .clone()
        .with_integration_id_override("copilot-chat\r\nX-Injected: 1");
    assert!(matches!(
        bad_override.validate(),
        Err(CopilotError::InvalidConfig(_))
    ));

    // 4. RFC-0001 6-identity separation rejects cache_routing_key colliding with secret_handle
    //    and AuthorizationDomain mismatches.
    let mut colliding_plan = plan.clone();
    colliding_plan.cache_routing_key =
        Some(PromptCacheRoutingKey::new("copilot-handle-static").expect("key"));
    assert!(matches!(
        encode_copilot_request_with_options(&public_cfg, &colliding_plan, &EncodeOptions::new(1)),
        Err(CopilotError::InvalidCacheRoutingKey(_))
    ));

    let pinned_cfg = public_cfg
        .with_authorization_domain(AuthorizationDomain::new("domain-other").expect("other"));
    assert!(matches!(
        encode_copilot_request_with_options(&pinned_cfg, &plan, &EncodeOptions::new(1)),
        Err(CopilotError::AuthorizationDomainMismatch { .. })
    ));
}

// ============================================================================
// Multimodal ImageRef Encoding & Validation
// ============================================================================

#[test]
fn multimodal_image_ref_encodes_for_chat_and_responses_and_sets_vision_header() {
    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload-bytes".to_vec();
    let digest = ContentDigest::sha256_of(&png_bytes);
    let blob_ref = BlobRef::from_sha256_digest(&digest);
    let expected_data_uri = format!("data:image/png;base64,{}", encode_base64(&png_bytes));

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), png_bytes.clone());

    let plan = make_plan(vec![msg(
        1,
        MessageRole::User,
        vec![
            ContentBlock::Text {
                text: "Describe this screenshot".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: "image/png".to_owned(),
            },
        ],
    )]);

    // Chat Completions dialect -> `image_url` block + `copilot-vision-request: true`.
    let chat_cfg = static_config(CopilotHost::Public, CopilotApiDialect::ChatCompletions);
    let chat_encoded = encode_copilot_request_with_options(
        &chat_cfg,
        &plan,
        &EncodeOptions::new(1_000).with_image_resolver(&resolver),
    )
    .expect("encode chat image");
    assert!(chat_encoded.has_vision_input);
    assert_eq!(
        chat_encoded
            .headers
            .get("copilot-vision-request")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(
        chat_encoded.body["messages"][0]["content"][0],
        serde_json::json!({ "type": "text", "text": "Describe this screenshot" })
    );
    assert_eq!(
        chat_encoded.body["messages"][0]["content"][1],
        serde_json::json!({
            "type": "image_url",
            "image_url": { "url": expected_data_uri }
        })
    );

    // Responses dialect -> `input_image` block + `copilot-vision-request: true`.
    let resp_cfg = static_config(CopilotHost::Public, CopilotApiDialect::Responses);
    let resp_encoded = encode_copilot_request_with_options(
        &resp_cfg,
        &plan,
        &EncodeOptions::new(1_000).with_image_resolver(&resolver),
    )
    .expect("encode responses image");
    assert!(resp_encoded.has_vision_input);
    assert_eq!(
        resp_encoded
            .headers
            .get("copilot-vision-request")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(
        resp_encoded.body["input"][0]["content"][1],
        serde_json::json!({
            "type": "input_image",
            "image_url": expected_data_uri
        })
    );

    // Degraded placeholder fallback cases (do not wedge subsequent session turns):
    // 1. Disallowed/unsupported MIME (SVG, BMP, v3 application/octet-stream) -> text placeholder
    //    without setting `copilot-vision-request`.
    for unsupported_mime in ["image/svg+xml", "image/bmp", "application/octet-stream"] {
        let unsupported_plan = make_plan(vec![msg(
            1,
            MessageRole::User,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: unsupported_mime.to_owned(),
            }],
        )]);
        let encoded_chat = encode_copilot_request_with_options(
            &chat_cfg,
            &unsupported_plan,
            &EncodeOptions::new(1_000).with_image_resolver(&resolver),
        )
        .expect("unsupported MIME must degrade to placeholder");
        assert!(!encoded_chat.has_vision_input);
        assert!(!encoded_chat.headers.contains_key("copilot-vision-request"));
        assert_eq!(
            encoded_chat.body["messages"][0]["content"],
            serde_json::json!(format!("[image_ref: {unsupported_mime} {blob_ref}]"))
        );
    }

    // 2. Missing resolver degrades to text placeholder in both Chat Completions and Responses.
    let no_resolver_chat =
        encode_copilot_request_with_options(&chat_cfg, &plan, &EncodeOptions::new(1_000))
            .expect("missing resolver degrades to placeholder in chat");
    assert!(!no_resolver_chat.has_vision_input);
    assert!(
        !no_resolver_chat
            .headers
            .contains_key("copilot-vision-request")
    );
    assert_eq!(
        no_resolver_chat.body["messages"][0]["content"],
        serde_json::json!(format!(
            "Describe this screenshot\n[image_ref: image/png {blob_ref}]"
        ))
    );
    let no_resolver_resp =
        encode_copilot_request_with_options(&resp_cfg, &plan, &EncodeOptions::new(1_000))
            .expect("missing resolver degrades to placeholder in responses");
    assert!(!no_resolver_resp.has_vision_input);
    assert_eq!(
        no_resolver_resp.body["input"][0]["content"][1],
        serde_json::json!({
            "type": "input_text",
            "text": format!("[image_ref: image/png {blob_ref}]")
        })
    );

    // 3. Empty payload degrades to text placeholder.
    let empty_bytes: Vec<u8> = Vec::new();
    let empty_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&empty_bytes));
    let mut empty_resolver = InMemoryImagePayloadResolver::new();
    empty_resolver.insert(empty_ref.clone(), empty_bytes);
    let empty_plan = make_plan(vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: empty_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);
    let empty_encoded = encode_copilot_request_with_options(
        &chat_cfg,
        &empty_plan,
        &EncodeOptions::new(1_000).with_image_resolver(&empty_resolver),
    )
    .expect("empty image payload degrades to placeholder");
    assert!(!empty_encoded.has_vision_input);
    assert_eq!(
        empty_encoded.body["messages"][0]["content"],
        serde_json::json!(format!("[image_ref: image/png {empty_ref}]"))
    );

    // 4. Oversized payload (> 20 MiB) degrades to text placeholder.
    let huge_bytes = vec![0xAB; MAX_INLINE_IMAGE_BYTES + 1];
    let huge_ref = BlobRef::from_sha256_digest(&ContentDigest::sha256_of(&huge_bytes));
    let mut huge_resolver = InMemoryImagePayloadResolver::new();
    huge_resolver.insert(huge_ref.clone(), huge_bytes);
    let huge_plan = make_plan(vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: huge_ref.clone(),
            media_type: "image/jpeg".to_owned(),
        }],
    )]);
    let huge_encoded = encode_copilot_request_with_options(
        &chat_cfg,
        &huge_plan,
        &EncodeOptions::new(1_000).with_image_resolver(&huge_resolver),
    )
    .expect("oversized image payload degrades to placeholder");
    assert!(!huge_encoded.has_vision_input);
    assert_eq!(
        huge_encoded.body["messages"][0]["content"],
        serde_json::json!(format!("[image_ref: image/jpeg {huge_ref}]"))
    );

    // Fail-closed integrity error cases:
    // 5. Digest mismatch fails closed.
    let mut bad_resolver = InMemoryImagePayloadResolver::new();
    bad_resolver.insert(blob_ref.clone(), b"tampered-bytes".to_vec());
    assert!(matches!(
        encode_copilot_request_with_options(
            &chat_cfg,
            &plan,
            &EncodeOptions::new(1_000).with_image_resolver(&bad_resolver),
        ),
        Err(CopilotError::ImageEncode(ImageEncodeError::DigestMismatch(
            _
        )))
    ));

    // 6. Non-content-addressed BlobRef fails closed (with or without resolver) and maps to
    //    SdkError::InvalidArgument.
    let opaque_ref = BlobRef::new("blob:opaque-image").expect("valid opaque blob ref");
    let mut opaque_resolver = InMemoryImagePayloadResolver::new();
    opaque_resolver.insert(opaque_ref.clone(), png_bytes);
    let opaque_plan = make_plan(vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::ImageRef {
            blob_ref: opaque_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    for opts in [
        EncodeOptions::new(1_000).with_image_resolver(&opaque_resolver),
        EncodeOptions::new(1_000),
    ] {
        let opaque_err = encode_copilot_request_with_options(&chat_cfg, &opaque_plan, &opts)
            .expect_err("non-sha256 image ref must fail closed");
        assert!(matches!(
            opaque_err,
            CopilotError::ImageEncode(ImageEncodeError::NotContentAddressed { .. })
        ));
        assert!(matches!(
            SdkError::from(opaque_err),
            SdkError::InvalidArgument(_)
        ));
    }
}

// ============================================================================
// Wave 0 ModelRequestOptions Mapping
// ============================================================================

#[test]
fn model_request_options_map_sampling_and_service_tier_across_both_dialects() {
    let plan = make_plan(vec![msg(
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Write a haiku".to_owned(),
        }],
    )]);

    let sampling = SamplingParams::new()
        .with_temperature(0.3)
        .expect("temp")
        .with_top_p(0.9)
        .expect("top_p")
        .with_max_output_tokens(2048)
        .expect("max_tokens")
        .with_stop_sequences(vec!["END".to_owned()])
        .expect("stops");

    let model_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(sampling)
        .expect("sampling");

    let chat_cfg = static_config(CopilotHost::Public, CopilotApiDialect::ChatCompletions)
        .with_reasoning_effort(CopilotReasoningEffort::Medium);
    let chat_encoded = encode_copilot_request_with_options(
        &chat_cfg,
        &plan,
        &EncodeOptions::new(1_000).with_model_options(&model_options),
    )
    .expect("encode chat options");
    assert_eq!(chat_encoded.body["temperature"], serde_json::json!(0.3));
    assert_eq!(chat_encoded.body["top_p"], serde_json::json!(0.9));
    assert_eq!(chat_encoded.body["max_tokens"], serde_json::json!(2048));
    assert_eq!(chat_encoded.body["stop"], serde_json::json!(["END"]));
    assert_eq!(
        chat_encoded.body["service_tier"],
        serde_json::json!("priority")
    );
    assert_eq!(
        chat_encoded.body["reasoning_effort"],
        serde_json::json!("medium")
    );

    let resp_cfg = static_config(CopilotHost::Public, CopilotApiDialect::Responses)
        .with_reasoning_effort(CopilotReasoningEffort::High);
    let slow_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Slow)
        .with_sampling(
            SamplingParams::new()
                .with_temperature(0.1)
                .expect("temp")
                .with_max_output_tokens(4096)
                .expect("max_tokens"),
        )
        .expect("sampling");
    let resp_encoded = encode_copilot_request_with_options(
        &resp_cfg,
        &plan,
        &EncodeOptions::new(1_000).with_model_options(&slow_options),
    )
    .expect("encode responses options");
    assert_eq!(
        resp_encoded.body["max_output_tokens"],
        serde_json::json!(4096)
    );
    assert_eq!(resp_encoded.body["temperature"], serde_json::json!(0.1));
    assert_eq!(resp_encoded.body["service_tier"], serde_json::json!("flex"));
    assert_eq!(
        resp_encoded.body["reasoning"],
        serde_json::json!({ "effort": "high" })
    );

    // Unsupported sampling parameters fail closed as SdkError::InvalidArgument (CS-34):
    // 1. `top_k` is unsupported in both Chat Completions and Responses dialects.
    let top_k_options = ModelRequestOptions::new()
        .with_sampling(SamplingParams::new().with_top_k(40).expect("top_k"))
        .expect("sampling");
    for cfg in [&chat_cfg, &resp_cfg] {
        let err = encode_copilot_request_with_options(
            cfg,
            &plan,
            &EncodeOptions::new(1_000).with_model_options(&top_k_options),
        )
        .expect_err("top_k must fail closed");
        let sdk_err = SdkError::from(err);
        assert!(
            matches!(sdk_err, SdkError::InvalidArgument(ref msg) if msg.contains("top_k")),
            "expected InvalidArgument naming top_k, got {sdk_err:?}"
        );
    }

    // 2. `stop_sequences` is unsupported in Responses dialect.
    let stop_err = encode_copilot_request_with_options(
        &resp_cfg,
        &plan,
        &EncodeOptions::new(1_000).with_model_options(&model_options),
    )
    .expect_err("Responses must reject stop_sequences fail-closed");
    let stop_sdk_err = SdkError::from(stop_err);
    assert!(
        matches!(stop_sdk_err, SdkError::InvalidArgument(ref msg) if msg.contains("stop_sequences")),
        "expected InvalidArgument naming stop_sequences, got {stop_sdk_err:?}"
    );
}

#[test]
fn out_of_order_parallel_tool_results_preserve_canonical_order_across_turn_local_split() {
    use oms_contracts::{ConnectionEpoch, Continuation, ExecutionOwner, ToolCallSpec};
    use oms_provider_copilot::encode_copilot_request;

    let call_a = LogicalCallId::new(10);
    let call_b = LogicalCallId::new(11);
    let native_a = ProviderCallId::new("call_native_A").expect("native a");
    let native_b = ProviderCallId::new("call_native_B").expect("native b");

    let make_result = |logical_call_id: LogicalCallId,
                       native_id: ProviderCallId,
                       text: &str|
     -> ToolResultBlock {
        ToolResultBlock {
            logical_call_id,
            provider_call_id: Some(native_id),
            provider_item_id: None,
            tool_name: "read_file".to_owned(),
            outcome: ToolOutcome::Completed {
                output: ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: text.to_owned(),
                    }],
                    details_json: serde_json::json!({}),
                    is_error: false,
                    artifacts: Vec::new(),
                },
            },
        }
    };

    let messages = vec![
        msg(
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Run two tools in parallel".to_owned(),
            }],
        ),
        msg(
            2,
            MessageRole::Assistant,
            vec![
                ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: call_a,
                    provider_call_id: Some(native_a.clone()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "read_file".to_owned(),
                    arguments_json: serde_json::json!({ "path": "a.rs" }),
                }),
                ContentBlock::ToolCall(ToolCallSpec {
                    logical_call_id: call_b,
                    provider_call_id: Some(native_b.clone()),
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: "read_file".to_owned(),
                    arguments_json: serde_json::json!({ "path": "b.rs" }),
                }),
            ],
        ),
        // Steering user message forces `turn_local_position` to split right before entry 3!
        msg(
            3,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Also prioritize file A".to_owned(),
            }],
        ),
        // Tool results arrive out of order: B before A.
        msg(
            4,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(make_result(
                call_b, native_b, "result-B",
            ))],
        ),
        msg(
            5,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(make_result(
                call_a, native_a, "result-A",
            ))],
        ),
    ];

    // 1. Chat Completions must carry expected_call_order across the turn-local split.
    let chat_plan = make_plan(messages.clone());
    let chat_cfg = static_config(CopilotHost::Public, CopilotApiDialect::ChatCompletions);
    let chat_encoded =
        encode_copilot_request(&chat_cfg, &chat_plan, 1_700_000_000_000).expect("encode chat");
    let chat_tool_ids: Vec<&str> = chat_encoded.body["messages"]
        .as_array()
        .expect("chat messages")
        .iter()
        .filter(|item| item["role"] == "tool")
        .filter_map(|item| item["tool_call_id"].as_str())
        .collect();
    assert_eq!(chat_tool_ids, vec!["call_native_A", "call_native_B"]);

    // 2. Responses full-history must carry expected_call_order across the turn-local split.
    let resp_cfg = static_config(CopilotHost::Public, CopilotApiDialect::Responses);
    let resp_full = encode_copilot_request(&resp_cfg, &chat_plan, 1_700_000_000_000)
        .expect("encode responses full");
    let resp_full_ids: Vec<&str> = resp_full.body["input"]
        .as_array()
        .expect("responses full input")
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .filter_map(|item| item["call_id"].as_str())
        .collect();
    assert_eq!(resp_full_ids, vec!["call_native_A", "call_native_B"]);

    // 3. Responses continuation (`acknowledged_input = [1]`, previous reply = entry 2 so
    //    `delta_start = 2`, `known = [1, 2]`, `earlier = []`, `current = [3, 4, 5]`) must fall
    //    back to `known`'s last assistant call order.
    let prefix_plan = make_plan(messages[..1].to_vec());
    let prefix_encoded =
        encode_copilot_request(&resp_cfg, &prefix_plan, 1_700_000_000_000).expect("prefix encode");
    let mut cont_plan = make_plan(messages);
    cont_plan.continuation = Some(Continuation {
        connection_epoch: ConnectionEpoch::initial(),
        remote_conversation_id: None,
        previous_response_id: Some("resp_prev_split".to_owned()),
        acknowledged_input: vec![1],
        projection_digest: prefix_encoded.next_projection_digest,
        delivered_injection_ids: Some(prefix_encoded.delivered_injection_ids),
        expires_at_unix_ms: Some(1_800_000_000_000),
    });

    let resp_cont = encode_copilot_request_with_options(
        &resp_cfg,
        &cont_plan,
        &EncodeOptions::new(1_700_000_000_000).with_connection_epoch(ConnectionEpoch::initial()),
    )
    .expect("encode responses continuation");
    assert_eq!(
        resp_cont.body["previous_response_id"],
        serde_json::json!("resp_prev_split")
    );
    let resp_cont_ids: Vec<&str> = resp_cont.body["input"]
        .as_array()
        .expect("responses cont input")
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .filter_map(|item| item["call_id"].as_str())
        .collect();
    assert_eq!(resp_cont_ids, vec!["call_native_A", "call_native_B"]);
}
