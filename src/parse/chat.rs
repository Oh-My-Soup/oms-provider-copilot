//! Chat Completions (`/chat/completions`) wire parser for GitHub Copilot.

use oms_contracts::ProviderEvent;
use oms_provider_support::{SseFrame, ThinkingCallback, parse_chat_token_usage};
use serde_json::Value;

use super::{
    ParseContext,
    stream::{
        AttemptEventSink, CopilotStreamAccumulator, PendingToolCall, ReplyEnd, emit_thinking_delta,
        ensure_acknowledged, wire_index,
    },
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{CopilotError, ERROR_FORMAT, MalformedCorrelationKind, scrub_copilot_error_label},
};

pub(super) async fn process_chat_sse_frame(
    frame: &SseFrame<'_>,
    acc: &mut CopilotStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, CopilotError> {
    let trimmed = frame.data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.seen_any_frame = true;
        if acc.finish_reason_raw.is_none() {
            acc.reply_end = ReplyEnd::OnlyDoneMarker;
        }
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        CopilotError::MalformedResponse(format!("invalid Copilot Chat SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) =
            ERROR_FORMAT.read_error(payload.get("error"), "Copilot Chat SSE error");
        return Err(CopilotError::ProviderError { code, message });
    }

    ingest_chat_chunk(&payload, acc, ctx, id_alloc, sink, thinking_cb).await?;
    Ok(false)
}

pub(super) async fn ingest_chat_chunk(
    payload: &Value,
    acc: &mut CopilotStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), CopilotError> {
    if acc.response_id.is_none() {
        if let Some(id) = payload
            .get("id")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
        {
            acc.response_id = Some(id.to_owned());
        }
    }
    ensure_acknowledged(acc, ctx, sink).await?;

    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(finish_reason) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|text| !text.is_empty())
            {
                acc.finish_reason_raw = Some(finish_reason.to_owned());
            }
            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                ingest_chat_delta(acc, delta, id_alloc, sink, thinking_cb).await?;
            }
        }
    }

    Ok(())
}

async fn ingest_chat_delta(
    acc: &mut CopilotStreamAccumulator,
    obj: &Value,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), CopilotError> {
    if let Some(refusal) = obj.get("refusal").and_then(Value::as_str) {
        if !refusal.is_empty() {
            acc.refusal_buf.push_str(refusal);
            acc.had_refusal = true;
        }
    }

    if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            if part.get("type").and_then(Value::as_str) == Some("refusal") {
                if let Some(refusal) = part
                    .get("refusal")
                    .or_else(|| part.get("text"))
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                {
                    acc.refusal_buf.push_str(refusal);
                    acc.had_refusal = true;
                }
            }
        }
    }

    // Never emit assistant text, reasoning, or tool-call deltas once the turn is refused or
    // content-filtered (`R10`): finalization isolates the turn completely.
    if acc.is_isolated() {
        return Ok(());
    }

    if let Some(opaque) = obj
        .get("reasoning_opaque")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
    {
        acc.reasoning_signature = Some(opaque.to_owned());
    }

    // 1. Copilot reasoning deltas (`reasoning_text`, `reasoning_content`, or `reasoning`).
    let reasoning_delta = obj
        .get("reasoning_text")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .or_else(|| {
            obj.get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        })
        .or_else(|| {
            obj.get("reasoning")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        });

    if let Some(delta_text) = reasoning_delta {
        emit_thinking_delta(acc, delta_text, sink, thinking_cb).await?;
    }

    // 2. Visible `delta.content` (string or typed content-part array).
    if let Some(content_str) = obj.get("content").and_then(Value::as_str) {
        if !content_str.is_empty() {
            acc.text_buf.push_str(content_str);
            sink.emit_delta(ProviderEvent::TextDelta {
                delta: content_str.to_owned(),
            })
            .await?;
        }
    } else if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            let part_type = part.get("type").and_then(Value::as_str).unwrap_or("text");
            match part_type {
                "thinking" | "reasoning" => {
                    if let Some(text) = part
                        .get("thinking")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                    {
                        emit_thinking_delta(acc, text, sink, thinking_cb).await?;
                    }
                }
                "refusal" => {}
                _ => {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            acc.text_buf.push_str(text);
                            sink.emit_delta(ProviderEvent::TextDelta {
                                delta: text.to_owned(),
                            })
                            .await?;
                        }
                    }
                }
            }
        }
    }

    // 3. Streamed `delta.tool_calls` reassembled by `index`.
    if let Some(tc_arr) = obj.get("tool_calls").and_then(Value::as_array) {
        for (arr_pos, tc_item) in tc_arr.iter().enumerate() {
            let index = tc_item
                .get("index")
                .and_then(Value::as_u64)
                .map_or(Ok(arr_pos), wire_index)?;
            let raw_id = tc_item
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let fn_obj = tc_item.get("function");
            let fn_name = fn_obj
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let fn_args_delta = fn_obj
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("");

            let logical_id = if let Some(existing) = acc.tool_calls.get_mut(&index) {
                let existing_id = existing
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                let incoming_id = raw_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                match (existing_id, incoming_id) {
                    (Some(ex), Some(inc)) if ex != inc => {
                        return Err(CopilotError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::ConflictingCallId,
                            logical_call_ids: vec![existing.logical_call_id],
                            native_call_id: Some(scrub_copilot_error_label(inc)),
                            detail: format!(
                                "streamed tool_calls[{index}] ({}) supplied conflicting native id `{}` (previously `{}`); batch rejected before execution",
                                existing.logical_call_id,
                                scrub_copilot_error_label(inc),
                                scrub_copilot_error_label(ex)
                            ),
                        });
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
                if !fn_name.is_empty() {
                    if existing.tool_name.is_empty() {
                        fn_name.clone_into(&mut existing.tool_name);
                    } else {
                        let is_redundant_full_name_repeat = existing.tool_name == fn_name
                            && (incoming_id.is_some()
                                || (fn_name.len() > 1
                                    && (!existing.arguments_buf.is_empty()
                                        || !fn_args_delta.is_empty())));
                        if !is_redundant_full_name_repeat {
                            existing.tool_name.push_str(fn_name);
                        }
                    }
                }
                existing.arguments_buf.push_str(fn_args_delta);
                existing.logical_call_id
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.tool_calls.insert(
                    index,
                    PendingToolCall {
                        logical_call_id,
                        raw_call_id: raw_id,
                        raw_item_id: None,
                        tool_name: fn_name.to_owned(),
                        arguments_buf: fn_args_delta.to_owned(),
                        final_arguments: None,
                    },
                );
                logical_call_id
            };

            if !fn_args_delta.is_empty() {
                sink.emit_delta(ProviderEvent::ToolCallArgumentsDelta {
                    logical_call_id: logical_id,
                    delta_json: fn_args_delta.to_owned(),
                })
                .await?;
            }
        }
    }

    Ok(())
}
