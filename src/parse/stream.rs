//! Entry points for SSE and JSON responses of both dialects, and the state they collect.

use std::{
    collections::{BTreeMap, HashMap},
    iter,
};

use oms_contracts::{LogicalCallId, ProviderEvent, TokenUsage};
use oms_provider_support::{ReplayPayloadStore, SseDecoder, SseFrame, ThinkingCallback};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    CopilotTurnOutcome, ParseContext,
    chat::{ingest_chat_chunk, process_chat_sse_frame},
    finish::{StagedTurnOutcome, finalize_copilot_turn_staged},
    responses::{ingest_responses_object, process_responses_sse_frame},
};
use crate::{
    config::{CopilotApiDialect, LogicalCallIdAllocator},
    error::{CopilotError, ERROR_FORMAT},
};

#[derive(Debug, Clone)]
pub(super) struct PendingToolCall {
    pub(super) logical_call_id: LogicalCallId,
    pub(super) raw_call_id: Option<String>,
    pub(super) raw_item_id: Option<String>,
    pub(super) tool_name: String,
    pub(super) arguments_buf: String,
    pub(super) final_arguments: Option<String>,
}

impl PendingToolCall {
    /// JSON text of the arguments: the complete ones, or else the streamed fragments.
    pub(super) fn arguments(&self) -> &str {
        self.final_arguments
            .as_deref()
            .unwrap_or(&self.arguments_buf)
            .trim()
    }
}

/// How a stream terminated.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReplyEnd {
    #[default]
    Normal,
    /// `[DONE]` arrived without a finish reason or final response event.
    OnlyDoneMarker,
}

#[derive(Debug, Default)]
pub(super) struct CopilotStreamAccumulator {
    acknowledged: bool,
    pub(super) response_id: Option<String>,
    pub(super) finish_reason_raw: Option<String>,
    pub(super) usage: Option<TokenUsage>,
    pub(super) reasoning_buf: String,
    pub(super) reasoning_signature: Option<String>,
    pub(super) text_buf: String,
    pub(super) tool_calls: BTreeMap<usize, PendingToolCall>,
    pub(super) item_id_to_index: HashMap<String, usize>,
    pub(super) refusal_buf: String,
    pub(super) had_refusal: bool,
    pub(super) seen_any_frame: bool,
    pub(super) reply_end: ReplyEnd,
}

impl CopilotStreamAccumulator {
    pub(super) fn is_isolated(&self) -> bool {
        self.had_refusal
            || matches!(
                self.finish_reason_raw.as_deref(),
                Some("content_filter" | "refusal")
            )
    }

    pub(super) fn next_tool_index(&self) -> Result<usize, CopilotError> {
        self.tool_calls.keys().next_back().map_or(Ok(0), |last| {
            last.checked_add(1).ok_or_else(|| {
                CopilotError::MalformedResponse(format!("no tool_call index is left after {last}"))
            })
        })
    }

    pub(super) fn ingest_refusal_part(&mut self, part: &Value) {
        if part.get("type").and_then(Value::as_str) != Some("refusal") {
            return;
        }
        self.had_refusal = true;
        if self.refusal_buf.is_empty() {
            if let Some(refusal) = part
                .get("refusal")
                .or_else(|| part.get("text"))
                .and_then(Value::as_str)
            {
                self.refusal_buf.push_str(refusal);
            }
        }
    }

    pub(super) fn ingest_responses_status(
        &mut self,
        response: &Value,
        is_incomplete_event: bool,
        is_cancelled_event: bool,
    ) {
        let status = response
            .get("status")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty());
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty());

        if reason == Some("content_filter") || status == Some("content_filter") {
            self.finish_reason_raw = Some("content_filter".to_owned());
        } else if reason == Some("refusal") || status == Some("refusal") {
            self.finish_reason_raw = Some("refusal".to_owned());
        } else if is_cancelled_event || status == Some("cancelled") || reason == Some("cancelled") {
            self.finish_reason_raw = Some("cancelled".to_owned());
        } else if matches!(status, Some(other) if other != "completed" && other != "incomplete")
            || matches!(
                reason,
                Some(other) if !matches!(other, "max_output_tokens" | "length" | "max_tokens")
            )
        {
            self.finish_reason_raw = Some("error".to_owned());
        } else if is_incomplete_event || status == Some("incomplete") || reason.is_some() {
            self.finish_reason_raw = Some("length".to_owned());
        }
    }
}

/// Parse a Copilot SSE stream split across arbitrary raw byte chunks (safely reassembling
/// multi-byte UTF-8 sequences across chunk boundaries) for either `ChatCompletions` or
/// `Responses` dialect.
pub async fn parse_copilot_sse_chunks<'a, I>(
    chunks: I,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<CopilotTurnOutcome, CopilotError>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut decoder = SseDecoder::new();
    let mut parser = CopilotFrameParser::new(ctx, id_alloc, event_tx, thinking_cb, None);

    for chunk in chunks {
        decoder.push(chunk);
        let frames =
            iter::from_fn(|| decoder.next_frame().transpose()).collect::<Result<Vec<_>, _>>()?;
        for frame in frames {
            if parser.push(&frame).await? {
                return parser.finish().await;
            }
        }
    }
    if let Some(frame) = decoder.finish()? {
        parser.push(&frame).await?;
    }
    parser.finish().await
}

/// Tracks `RequestAcknowledged` deferral and whether any observable assistant delta has been
/// emitted downstream during a single streaming attempt (`R9`, `R13`).
pub(super) struct AttemptEventSink<'a> {
    event_tx: &'a mpsc::Sender<ProviderEvent>,
    defer_acknowledgement: bool,
    pending_ack: Option<ProviderEvent>,
    ack_sent: bool,
    emitted_any_delta: bool,
}

impl<'a> AttemptEventSink<'a> {
    pub(super) const fn new_immediate(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            defer_acknowledgement: false,
            pending_ack: None,
            ack_sent: false,
            emitted_any_delta: false,
        }
    }

    pub(super) const fn new_retry_aware(event_tx: &'a mpsc::Sender<ProviderEvent>) -> Self {
        Self {
            event_tx,
            defer_acknowledgement: true,
            pending_ack: None,
            ack_sent: false,
            emitted_any_delta: false,
        }
    }

    pub(super) const fn emitted_any_delta(&self) -> bool {
        self.emitted_any_delta
    }

    pub(super) fn take_pending_ack(&mut self) -> Option<ProviderEvent> {
        self.pending_ack.take()
    }

    pub(super) const fn sender(&self) -> &'a mpsc::Sender<ProviderEvent> {
        self.event_tx
    }

    pub(super) async fn note_acknowledged(
        &mut self,
        response_id: Option<String>,
        acknowledged_at_unix_ms: u64,
    ) -> Result<(), CopilotError> {
        if self.ack_sent || self.pending_ack.is_some() {
            return Ok(());
        }
        let event = ProviderEvent::RequestAcknowledged {
            response_id,
            acknowledged_at_unix_ms,
        };
        if self.defer_acknowledgement {
            self.pending_ack = Some(event);
            Ok(())
        } else {
            self.ack_sent = true;
            send_event(self.event_tx, event).await
        }
    }

    pub(super) async fn emit_delta(&mut self, event: ProviderEvent) -> Result<(), CopilotError> {
        if let Some(ack) = self.pending_ack.take() {
            self.ack_sent = true;
            send_event(self.event_tx, ack).await?;
        }
        self.emitted_any_delta = true;
        send_event(self.event_tx, event).await
    }
}

/// Incremental SSE frame parser for one Copilot reply.
pub(crate) struct CopilotFrameParser<'a> {
    ctx: &'a ParseContext,
    id_alloc: &'a LogicalCallIdAllocator,
    sink: AttemptEventSink<'a>,
    thinking_cb: Option<&'a ThinkingCallback>,
    replay_store: Option<&'a dyn ReplayPayloadStore>,
    acc: CopilotStreamAccumulator,
    is_done: bool,
}

impl<'a> CopilotFrameParser<'a> {
    pub(crate) fn new(
        ctx: &'a ParseContext,
        id_alloc: &'a LogicalCallIdAllocator,
        event_tx: &'a mpsc::Sender<ProviderEvent>,
        thinking_cb: Option<&'a ThinkingCallback>,
        replay_store: Option<&'a dyn ReplayPayloadStore>,
    ) -> Self {
        Self {
            ctx,
            id_alloc,
            sink: AttemptEventSink::new_immediate(event_tx),
            thinking_cb,
            replay_store,
            acc: CopilotStreamAccumulator::default(),
            is_done: false,
        }
    }

    /// Construct a retry-aware frame parser that defers `RequestAcknowledged` until the first
    /// observable delta or terminal commit so discarded pre-delta retries emit zero duplicates.
    pub(crate) fn new_retry_aware(
        ctx: &'a ParseContext,
        id_alloc: &'a LogicalCallIdAllocator,
        event_tx: &'a mpsc::Sender<ProviderEvent>,
        thinking_cb: Option<&'a ThinkingCallback>,
    ) -> Self {
        Self {
            ctx,
            id_alloc,
            sink: AttemptEventSink::new_retry_aware(event_tx),
            thinking_cb,
            replay_store: None,
            acc: CopilotStreamAccumulator::default(),
            is_done: false,
        }
    }

    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.sink.emitted_any_delta()
    }

    pub(crate) async fn push(&mut self, frame: &SseFrame<'_>) -> Result<bool, CopilotError> {
        self.is_done = process_sse_frame(
            frame,
            &mut self.acc,
            self.ctx,
            self.id_alloc,
            &mut self.sink,
            self.thinking_cb,
        )
        .await?;
        Ok(self.is_done)
    }

    pub(crate) fn finish_staged(mut self) -> Result<StagedTurnOutcome, CopilotError> {
        if !self.acc.seen_any_frame {
            return Err(CopilotError::MalformedResponse(
                "Copilot SSE stream contained zero data frames".to_owned(),
            ));
        }
        if !self.is_done && self.acc.finish_reason_raw.is_none() {
            return Err(CopilotError::MalformedResponse(
                "Copilot SSE stream ended before the reply was complete".to_owned(),
            ));
        }
        finalize_copilot_turn_staged(self.acc, self.ctx, self.sink.take_pending_ack())
    }

    pub(crate) async fn finish(self) -> Result<CopilotTurnOutcome, CopilotError> {
        let event_tx = self.sink.sender();
        let replay_store = self.replay_store;
        let staged = self.finish_staged()?;
        staged.commit(event_tx, replay_store).await
    }
}

/// Parse a complete Copilot SSE byte payload.
pub async fn parse_copilot_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<CopilotTurnOutcome, CopilotError> {
    parse_copilot_sse_chunks(iter::once(sse_bytes), ctx, id_alloc, event_tx, thinking_cb).await
}

/// Parse a non-streaming Copilot JSON response (`application/json`) for either wire dialect.
pub async fn parse_copilot_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<CopilotTurnOutcome, CopilotError> {
    let mut sink = AttemptEventSink::new_immediate(event_tx);
    let staged =
        parse_copilot_body_with_sink(json_bytes, ctx, id_alloc, &mut sink, thinking_cb).await?;
    staged.commit(event_tx, None).await
}

pub(crate) async fn parse_copilot_body_staged(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> (Result<StagedTurnOutcome, CopilotError>, bool) {
    let mut sink = AttemptEventSink::new_retry_aware(event_tx);
    let result =
        parse_copilot_body_with_sink(json_bytes, ctx, id_alloc, &mut sink, thinking_cb).await;
    (result, sink.emitted_any_delta())
}

async fn parse_copilot_body_with_sink(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<StagedTurnOutcome, CopilotError> {
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        CopilotError::MalformedResponse(format!("invalid Copilot JSON response body: {error}"))
    })?;

    if !payload.is_object() {
        return Err(CopilotError::MalformedResponse(
            "expected top-level JSON object for Copilot body".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|error| !error.is_null()) {
        let (code, message) = ERROR_FORMAT.read_error(payload.get("error"), "Copilot API error");
        return Err(CopilotError::ProviderError { code, message });
    }

    let mut acc = CopilotStreamAccumulator {
        seen_any_frame: true,
        ..CopilotStreamAccumulator::default()
    };

    match ctx.dialect {
        CopilotApiDialect::ChatCompletions => {
            ingest_chat_chunk(&payload, &mut acc, ctx, id_alloc, sink, thinking_cb).await?;
        }
        CopilotApiDialect::Responses => {
            ingest_responses_object(&payload, &mut acc, ctx, id_alloc, sink, thinking_cb).await?;
        }
    }

    finalize_copilot_turn_staged(acc, ctx, sink.take_pending_ack())
}

async fn process_sse_frame(
    frame: &SseFrame<'_>,
    acc: &mut CopilotStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, CopilotError> {
    match ctx.dialect {
        CopilotApiDialect::ChatCompletions => {
            process_chat_sse_frame(frame, acc, ctx, id_alloc, sink, thinking_cb).await
        }
        CopilotApiDialect::Responses => {
            process_responses_sse_frame(frame, acc, ctx, id_alloc, sink, thinking_cb).await
        }
    }
}

pub(super) fn wire_index(value: u64) -> Result<usize, CopilotError> {
    usize::try_from(value).map_err(|_| {
        CopilotError::MalformedResponse(format!("Copilot tool_call index {value} is out of range"))
    })
}

pub(super) async fn emit_thinking_delta(
    acc: &mut CopilotStreamAccumulator,
    delta: &str,
    sink: &mut AttemptEventSink<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), CopilotError> {
    if delta.is_empty() {
        return Ok(());
    }
    acc.reasoning_buf.push_str(delta);
    if let Some(callback) = thinking_cb {
        callback(delta);
    }
    sink.emit_delta(ProviderEvent::ReasoningDelta {
        delta: delta.to_owned(),
    })
    .await
}

pub(super) async fn ensure_acknowledged(
    acc: &mut CopilotStreamAccumulator,
    ctx: &ParseContext,
    sink: &mut AttemptEventSink<'_>,
) -> Result<(), CopilotError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        sink.note_acknowledged(acc.response_id.clone(), ctx.now_unix_ms)
            .await?;
    }
    Ok(())
}

pub(super) async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), CopilotError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| CopilotError::StreamReceiverClosed)
}
