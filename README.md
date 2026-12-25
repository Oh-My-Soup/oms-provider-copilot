# oms-provider-copilot

Opt-in GitHub Copilot provider for [OMS](https://github.com/Oh-My-Soup/oms-next) (Slot 1, `provider_id = "github-copilot"`).

## Capabilities

- **GitHub Device-Code OAuth & Short-Lived Session Token Exchange**: Integrates with `oms-auth` (`CredentialStore`, RFC 8628 Device Authorization Grant) and exchanges encrypted GitHub OAuth credentials at `copilot_internal/v2/token` into short-lived Copilot session tokens registered directly inside `ScopedHttpCredentialBroker` (`R19`). Zero raw tokens are stored in provider structs or `Debug` output.
- **Expiry-Aware Single-Flight Auto-Refresh**: Caches non-secret session leases (`SecretHandleId`, resolved API endpoint, billing mode, expiry), coalesces concurrent refresh callers, revokes superseded handles, and recovers pre-delta HTTP `401` responses with a forced session refresh.
- **Public GitHub & GitHub Enterprise**: Supports `github.com` and validated `enterprise_host` deployments with strict HTTPS-only host validation (rejecting `http://`, embedded userinfo, path traversal, queries, fragments, and non-FQDN targets).
- **Copilot Headers & Billing-Mode Routing**: Emits required editor/plugin/integration headers (`Editor-Version`, `Editor-Plugin-Version`, `Copilot-Integration-Id`, `Copilot-Harness-Id`, `Openai-Intent`, `X-GitHub-Api-Version`), detects `individual | business | enterprise` billing modes and `token_based_billing`, infers `X-Initiator: user | agent` (`X-Interaction-Type: conversation-user | conversation-agent`), sets `Copilot-Vision-Request: true` on multimodal turns, and retries once across `copilot-chat` / `copilot-developer-cli` on identity denial.
- **Dual Wire Dialects & Wave 0 Parity**: OpenAI-compatible Chat Completions (`/chat/completions`) and Responses (`/responses`) streaming SSE + JSON parsing, RFC-0001 B4 native call-ID correlation, bounded pre-delta transient HTTP and empty-completion retries, multimodal `ImageRef` base64 encoding, and `Provider::stream_turn_with_options` (`ModelRequestOptions`).
- **Image Limits**: One request has at most 10 images, 3 MiB for each and 16 MiB for all of them after base64 encoding. The newest images are sent first. For the others, and for images that are missing or have an unsupported type, the model gets a line of text that names the image. An image whose content does not match its digest is an error.
- **Lost Connections**: A request is only repeated when the connection is lost before a response starts. After that, the turn ends with an error, because GitHub may still run and bill the first request.

## Development

Requires Rust 1.100.1. Clone `oms-auth`, `oms-contracts`, `oms-engine`, and `oms-platform` alongside this repository.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)
