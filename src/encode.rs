//! GitHub Copilot request encoder supporting both OpenAI-compatible Chat Completions
//! (`/chat/completions`) and Responses (`/responses`) wire dialects, Copilot editor/plugin
//! headers, `X-Initiator: user | agent` inference, `Copilot-Vision-Request`, multimodal
//! `ImageRef` encoding, and Wave 0 `ModelRequestOptions` (RFC-0001 §4.4 Slot 1, R9–R11, B4).

pub use oms_provider_support::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, encode_tool_outcome,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};

mod chat;
mod continuation;
mod images;
mod request;
mod responses;
mod tool_results;

pub use chat::encode_chat_tool_descriptor;
pub use images::{
    COPILOT_MAX_IMAGE_BYTES, COPILOT_MAX_REQUEST_IMAGE_BASE64_BYTES, COPILOT_MAX_REQUEST_IMAGES,
};
pub use request::{
    EncodeOptions, EncodedCopilotRequest, FallbackReason, RequestReplayStrategy,
    compute_projection_digest, effective_model, encode_copilot_request,
    encode_copilot_request_with_options, validate_authorization_domain,
};
pub use responses::encode_responses_tool_descriptor;
