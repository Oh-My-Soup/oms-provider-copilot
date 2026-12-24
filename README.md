# oms-provider-copilot

Opt-in GitHub Copilot provider for [OMS](https://github.com/Oh-My-Soup/oms-next) (Slot 1, `provider_id = "github-copilot"`).

## Capabilities

- **GitHub Device-Code OAuth & Short-Lived Session Token Exchange**: Integrates with `oms-auth` (`CredentialStore`, RFC 8628 Device Authorization Grant) and exchanges encrypted GitHub OAuth credentials at `copilot_internal/v2/token` into short-lived Copilot session tokens registered directly inside `ScopedHttpCredentialBroker` (`R19`). Zero raw tokens are stored in provider structs or `Debug` output.
- **Expiry-Aware Single-Flight Auto-Refresh**: Caches non-secret session leases (`SecretHandleId`, resolved API endpoint, billing mode, expiry), coalesces concurrent refresh callers, revokes superseded handles, and recovers pre-delta HTTP `401` responses with a forced session refresh.
- **Public GitHub & GitHub Enterprise**: Supports `github.com` and validated `enterprise_host` deployments with strict HTTPS-only host validation (rejecting `http://`, embedded userinfo, path traversal, queries, fragments, and non-FQDN targets).
- **Copilot Headers & Billing-Mode Routing**: Emits required editor/plugin/integration headers (`Editor-Version`, `Editor-Plugin-Version`, `Copilot-Integration-Id`, `Copilot-Harness-Id`, `Openai-Intent`, `X-GitHub-Api-Version`), detects `individual | business | enterprise` billing modes and `token_based_billing`, infers `X-Initiator: user | agent` (`X-Interaction-Type: conversation-user | conversation-agent`), sets `Copilot-Vision-Request: true` on multimodal turns, and retries once across `copilot-chat` / `copilot-developer-cli` on identity denial.
- **Dual Wire Dialects & Wave 0 Parity**: OpenAI-compatible Chat Completions (`/chat/completions`) and Responses (`/responses`) streaming SSE + JSON parsing, RFC-0001 B4 native call-ID correlation, bounded pre-delta transient HTTP and empty-completion retries (`execute_pre_delta_with_retry`), fail-closed multimodal `ImageRef` base64 encoding, and `Provider::stream_turn_with_options` (`ModelRequestOptions`).

## Development

Requires Rust 1.100.1. Clone `oms-auth`, `oms-contracts`, `oms-engine`, and `oms-platform` alongside this repository.

```bash
cargo test --all-features
```

## License

[MIT](LICENSE)
