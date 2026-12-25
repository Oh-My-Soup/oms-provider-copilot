//! Choice and encoding of the images that fit into one request.

use std::collections::HashMap;

use oms_contracts::{BlobRef, CanonicalMessage, ContentBlock, MessageRole};
use oms_provider_support::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadResolver,
    resolve_and_encode_image_ref_with_limit,
};

use crate::error::CopilotError;

/// Maximum size of one image before base64 encoding (`CS-37`).
///
/// GitHub documents the limit as `capabilities.limits.vision.max_prompt_image_size` of a model, with
/// a default of 3 MiB:
/// <https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference>
pub const COPILOT_MAX_IMAGE_BYTES: usize = 3 * 1024 * 1024;

/// Maximum number of images in one request (`CS-37`).
///
/// GitHub documents the limit as `capabilities.limits.vision.max_prompt_images` of a model, without
/// one number for all models:
/// <https://docs.github.com/en/copilot/how-tos/copilot-sdk/features/image-input>
/// Gemini models list 10 and refuse more. Other models list less, but accept at least 32:
/// <https://github.com/animeshkundu/github-router/blob/main/docs/multimodal.md>
pub const COPILOT_MAX_REQUEST_IMAGES: usize = 10;

/// Maximum base64 size of all images in one request (`CS-37`).
///
/// GitHub documents no limit for a request. This one keeps a request with text and tools below
/// 20 MB, which is the smallest documented limit of the model vendors behind Copilot:
/// <https://ai.google.dev/gemini-api/docs/image-understanding>
pub const COPILOT_MAX_REQUEST_IMAGE_BASE64_BYTES: usize = 16 * 1024 * 1024;

/// Position of a message in the plan, and of an image in its content.
type ImageSlot = (usize, usize);

/// Encoded images of a request. An image that is not in here is sent as placeholder text.
#[derive(Debug, Default)]
pub(super) struct RequestImages {
    encoded: HashMap<ImageSlot, EncodedImageBlock>,
}

impl RequestImages {
    /// Encode the images of `messages` from `first_message` on, newest first, within
    /// [`COPILOT_MAX_REQUEST_IMAGES`] and [`COPILOT_MAX_REQUEST_IMAGE_BASE64_BYTES`].
    ///
    /// An image that does not fit takes nothing from older images. Integrity failures
    /// ([`ImageEncodeError::NotContentAddressed`] and [`ImageEncodeError::DigestMismatch`]) are
    /// errors (`CS-34`).
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        first_message: usize,
        resolver: Option<&dyn ImagePayloadResolver>,
    ) -> Result<Self, CopilotError> {
        for (_, blob_ref, _) in newest_images(messages, first_message) {
            require_content_address(blob_ref)?;
        }

        let mut encoded = HashMap::new();
        let Some(resolver) = resolver else {
            return Ok(Self { encoded });
        };

        let mut remaining_base64 = COPILOT_MAX_REQUEST_IMAGE_BASE64_BYTES;
        for (slot, blob_ref, media_type) in newest_images(messages, first_message) {
            if encoded.len() >= COPILOT_MAX_REQUEST_IMAGES {
                break;
            }

            let max_bytes = COPILOT_MAX_IMAGE_BYTES.min(remaining_base64 / 4 * 3);
            if let Some(image) = encode_image_ref(blob_ref, media_type, resolver, max_bytes)? {
                remaining_base64 = remaining_base64.saturating_sub(image.base64_data().len());
                encoded.insert(slot, image);
            }
        }
        Ok(Self { encoded })
    }

    /// Remove and return the image at `block` of `message`, if it is sent.
    pub(super) fn take(&mut self, message: usize, block: usize) -> Option<EncodedImageBlock> {
        self.encoded.remove(&(message, block))
    }
}

/// Images that the encoders send, newest first.
fn newest_images(
    messages: &[CanonicalMessage],
    first_message: usize,
) -> impl Iterator<Item = (ImageSlot, &BlobRef, &str)> {
    messages
        .iter()
        .enumerate()
        .skip(first_message)
        .rev()
        .filter(|(_, message)| {
            matches!(
                message.role,
                MessageRole::System | MessageRole::Developer | MessageRole::User
            )
        })
        .flat_map(|(message_index, message)| {
            let blocks = message.content.iter().enumerate().rev();
            blocks.filter_map(move |(block_index, block)| match block {
                ContentBlock::ImageRef {
                    blob_ref,
                    media_type,
                } => Some(((message_index, block_index), blob_ref, media_type.as_str())),
                _ => None,
            })
        })
}

fn require_content_address(blob_ref: &BlobRef) -> Result<(), CopilotError> {
    if blob_ref.sha256_digest()?.is_some() {
        return Ok(());
    }
    Err(CopilotError::ImageEncode(
        ImageEncodeError::NotContentAddressed {
            blob_ref: blob_ref.clone(),
        },
    ))
}

/// Load and encode one image of at most `max_bytes`.
///
/// Returns `None` for an unsupported media type and for a payload that is missing, empty or too
/// large, so that such an image does not block the later turns of the session.
fn encode_image_ref(
    blob_ref: &BlobRef,
    media_type: &str,
    resolver: &dyn ImagePayloadResolver,
    max_bytes: usize,
) -> Result<Option<EncodedImageBlock>, CopilotError> {
    match resolve_and_encode_image_ref_with_limit(blob_ref, media_type, resolver, max_bytes, None) {
        Ok(image) => Ok(Some(image)),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. },
        ) => Ok(None),
        Err(
            error @ (ImageEncodeError::DigestMismatch(_)
            | ImageEncodeError::NotContentAddressed { .. }),
        ) => Err(CopilotError::ImageEncode(error)),
    }
}
