//! Chat Completions (`/chat/completions`) request body encoder for GitHub Copilot.

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionOwner, LogicalCallId, MessageRole,
    ModelRequestOptions, ProviderCallId, ProviderRequestPlan, SamplingParams, ToolCallSpec,
    ToolDescriptor, ToolResultBlock,
};
use oms_provider_support::{
    ImagePayloadResolver, ResolvedContributions, encode_tool_outcome, extract_host_call_order,
    join_instructions, scrub_error_label, turn_local_position,
};
use serde_json::{Map, Value, json};

use super::{
    request::{effective_model, encode_image_ref, image_placeholder_text, wire_service_tier},
    tool_results::order_native_tool_results,
};
use crate::{
    config::CopilotConfig,
    error::{CopilotError, MalformedCorrelationKind},
};

/// Map a canonical [`ToolDescriptor`] to an OpenAI-compatible Chat Completions function tool.
pub fn encode_chat_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": desc.tool_id,
            "description": desc.description,
            "parameters": desc.input_schema_json,
        }
    })
}

pub(super) fn encode_chat_completions_body(
    config: &CopilotConfig,
    plan: &ProviderRequestPlan,
    contributions: &ResolvedContributions,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    image_resolver: Option<&dyn ImagePayloadResolver>,
    model_options: Option<&ModelRequestOptions>,
) -> Result<(Value, bool), CopilotError> {
    let mut wire_messages: Vec<Value> = Vec::new();

    if let Some(instr) = join_instructions(
        config.instructions_override.as_deref(),
        &contributions.system,
    ) {
        wire_messages.push(json!({
            "role": "system",
            "content": instr,
        }));
    }

    let user_message = |text: &String| json!({ "role": "user", "content": text });
    wire_messages.extend(contributions.prefix.iter().map(user_message));

    let (earlier, current) = plan
        .messages
        .split_at_checked(turn_local_position(&plan.messages))
        .unwrap_or((&plan.messages, &[]));
    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let earlier_has_images = encode_chat_message_slice(
        earlier,
        config.strip_thinking_history,
        call_id_by_logical,
        image_resolver,
        &mut expected_call_order,
        &mut wire_messages,
    )?;
    wire_messages.extend(contributions.turn_local.iter().map(user_message));
    let current_has_images = encode_chat_message_slice(
        current,
        config.strip_thinking_history,
        call_id_by_logical,
        image_resolver,
        &mut expected_call_order,
        &mut wire_messages,
    )?;
    let encoded_any_image = earlier_has_images || current_has_images;

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(effective_model(config, plan).to_owned()),
    );
    body.insert("messages".to_owned(), Value::Array(wire_messages));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if config.stream && config.include_stream_usage {
        body.insert(
            "stream_options".to_owned(),
            json!({ "include_usage": true }),
        );
    }

    let sampling = model_options.and_then(|opts| opts.sampling.as_ref());

    let effective_max_tokens = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_output_tokens);
    if let Some(max_tokens) = effective_max_tokens {
        body.insert("max_tokens".to_owned(), json!(max_tokens));
    }

    if let Some(sampling) = sampling {
        if sampling.top_k().is_some() {
            return Err(CopilotError::InvalidConfig(
                "Copilot Chat Completions API does not support `top_k` sampling parameter"
                    .to_owned(),
            ));
        }
        if let Some(temperature) = sampling.temperature() {
            body.insert("temperature".to_owned(), json!(temperature));
        }
        if let Some(top_p) = sampling.top_p() {
            body.insert("top_p".to_owned(), json!(top_p));
        }
        if !sampling.stop_sequences().is_empty() {
            body.insert("stop".to_owned(), json!(sampling.stop_sequences()));
        }
    }

    if let Some(tier) = model_options.and_then(|opts| wire_service_tier(opts.service_tier)) {
        body.insert("service_tier".to_owned(), Value::String(tier.to_owned()));
    }

    if let Some(effort) = config.reasoning_effort {
        body.insert(
            "reasoning_effort".to_owned(),
            Value::String(effort.as_str().to_owned()),
        );
    }

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> =
            plan.tools.iter().map(encode_chat_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok((Value::Object(body), encoded_any_image))
}

enum ChatContentPart {
    Text(String),
    Image(Value),
}

fn encode_chat_message_slice(
    messages: &[CanonicalMessage],
    strip_thinking_history: bool,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    image_resolver: Option<&dyn ImagePayloadResolver>,
    expected_call_order: &mut Vec<(LogicalCallId, Option<ProviderCallId>)>,
    out_messages: &mut Vec<Value>,
) -> Result<bool, CopilotError> {
    let mut encoded_any_image = false;
    let mut idx: usize = 0;

    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let role_str = if msg.role == MessageRole::User {
                    "user"
                } else {
                    "system"
                };

                let mut parts: Vec<ChatContentPart> = Vec::new();
                let mut has_images = false;
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            parts.push(ChatContentPart::Text(text.clone()));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            if let Some(encoded) =
                                encode_image_ref(blob_ref, media_type, image_resolver)?
                            {
                                parts.push(ChatContentPart::Image(
                                    encoded.to_openai_chat_image_url_block(),
                                ));
                                has_images = true;
                                encoded_any_image = true;
                            } else {
                                parts.push(ChatContentPart::Text(image_placeholder_text(
                                    blob_ref, media_type,
                                )));
                            }
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            parts.push(ChatContentPart::Text(format!(
                                "[artifact: {display_label} ({media_type})]"
                            )));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            parts.push(ChatContentPart::Text(format!("[redacted: {reason}]")));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                    }
                }

                if has_images {
                    let wire_parts: Vec<Value> = parts
                        .into_iter()
                        .map(|part| match part {
                            ChatContentPart::Text(text) => {
                                json!({ "type": "text", "text": text })
                            }
                            ChatContentPart::Image(image_block) => image_block,
                        })
                        .collect();
                    out_messages.push(json!({
                        "role": role_str,
                        "content": wire_parts,
                    }));
                } else if !parts.is_empty() || inline_tool_results.is_empty() {
                    let text_segments: Vec<String> = parts
                        .into_iter()
                        .filter_map(|part| match part {
                            ChatContentPart::Text(text) => Some(text),
                            ChatContentPart::Image(_) => None,
                        })
                        .collect();
                    out_messages.push(json!({
                        "role": role_str,
                        "content": text_segments.join("\n"),
                    }));
                }

                if !inline_tool_results.is_empty() {
                    emit_ordered_chat_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        expected_call_order,
                        out_messages,
                    )?;
                }
                idx = idx.saturating_add(1);
            }

            MessageRole::Assistant => {
                *expected_call_order = extract_host_call_order(msg);
                let mut text_segments: Vec<String> = Vec::new();
                let mut reasoning_segments: Vec<String> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_segments.push(text.clone());
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                        ContentBlock::Reasoning { text, signature } => {
                            if !strip_thinking_history && signature.is_none() && !text.is_empty() {
                                reasoning_segments.push(text.clone());
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_segments
                                .push(format!("[artifact: {display_label} ({media_type})]"));
                        }
                    }
                }

                let mut encoded_tool_calls: Vec<Value> = Vec::with_capacity(function_calls.len());
                for spec in function_calls {
                    let native_call_id = call_id_by_logical
                        .get(&spec.logical_call_id)
                        .or(spec.provider_call_id.as_ref())
                        .map(|id| id.as_str().trim())
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| CopilotError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                                scrub_error_label(&spec.tool_name),
                                spec.logical_call_id
                            ),
                        })?;

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|error| CopilotError::Json(error.to_string()))?;

                    encoded_tool_calls.push(json!({
                        "id": native_call_id,
                        "type": "function",
                        "function": {
                            "name": spec.tool_name,
                            "arguments": arguments_str,
                        }
                    }));
                }

                let joined_text = text_segments.join("\n");
                if !joined_text.is_empty()
                    || !encoded_tool_calls.is_empty()
                    || !reasoning_segments.is_empty()
                {
                    let mut asst_obj = Map::new();
                    asst_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                    if joined_text.is_empty() && !encoded_tool_calls.is_empty() {
                        asst_obj.insert("content".to_owned(), Value::Null);
                    } else {
                        asst_obj.insert("content".to_owned(), Value::String(joined_text));
                    }
                    if !reasoning_segments.is_empty() {
                        asst_obj.insert(
                            "reasoning_content".to_owned(),
                            Value::String(reasoning_segments.join("\n")),
                        );
                    }
                    if !encoded_tool_calls.is_empty() {
                        asst_obj.insert("tool_calls".to_owned(), Value::Array(encoded_tool_calls));
                    }
                    out_messages.push(Value::Object(asst_obj));
                }

                idx = idx.saturating_add(1);
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx = idx.saturating_add(1);
                }
                emit_ordered_chat_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    expected_call_order,
                    out_messages,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(encoded_any_image)
}

fn emit_ordered_chat_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_messages: &mut Vec<Value>,
) -> Result<(), CopilotError> {
    for (native_id, result) in
        order_native_tool_results(results, call_id_by_logical, expected_call_order)?
    {
        out_messages.push(json!({
            "role": "tool",
            "tool_call_id": native_id,
            "content": encode_tool_outcome(&result.outcome),
        }));
    }
    Ok(())
}
