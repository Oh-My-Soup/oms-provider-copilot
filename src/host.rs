//! GitHub.com and GitHub Enterprise host validation and endpoint resolution
//! (fail-closed HTTPS-only, rejecting HTTP, embedded userinfo, path traversal, and untrusted hosts).

use std::{fmt, net::IpAddr, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize};
use url::{Host, Url};

use crate::{config::CopilotApiDialect, error::CopilotError};

/// Public GitHub web/OAuth hostname.
pub const GITHUB_PUBLIC_HOST: &str = "github.com";

/// Public GitHub REST API base URL.
pub const GITHUB_PUBLIC_API_BASE_URL: &str = "https://api.github.com";

/// Canonical personal GitHub Copilot inference API base URL.
pub const COPILOT_PUBLIC_API_BASE_URL: &str = "https://api.githubcopilot.com";

/// Individual plan GitHub Copilot inference API base URL.
pub const COPILOT_INDIVIDUAL_API_BASE_URL: &str = "https://api.individual.githubcopilot.com";

/// Business plan GitHub Copilot inference API base URL.
pub const COPILOT_BUSINESS_API_BASE_URL: &str = "https://api.business.githubcopilot.com";

/// Enterprise plan GitHub Copilot inference API base URL.
pub const COPILOT_ENTERPRISE_API_BASE_URL: &str = "https://api.enterprise.githubcopilot.com";

/// Public `github.com` OAuth client ID (minimal `read:user` consent grant, matching upstream).
pub const OPENCODE_OAUTH_CLIENT_ID: &str = "Ov23li8tweQw6odWQebz";

/// GitHub Enterprise OAuth client ID (GitHub-owned Copilot CLI client registered on private GHE).
pub const COPILOT_CLI_OAUTH_CLIENT_ID: &str = "Ov23ctDVkRmgkPke0Mmm";

/// OAuth scope requested during GitHub Copilot RFC 8628 device authorization.
pub const COPILOT_OAUTH_SCOPE: &str = "read:user";

/// GitHub REST path used to exchange a GitHub OAuth token for a short-lived Copilot session token.
pub const COPILOT_TOKEN_EXCHANGE_PATH: &str = "/copilot_internal/v2/token";

/// GitHub REST path used to inspect Copilot plan, endpoints, and billing mode metadata.
pub const COPILOT_USER_ACCOUNT_PATH: &str = "/copilot_internal/user";

/// Maximum DNS hostname length per RFC 1035 (`CS-37`).
const MAX_DNS_HOSTNAME_BYTES: usize = 253;

/// Maximum single DNS label length per RFC 1035 (`CS-37`).
const MAX_DNS_LABEL_BYTES: usize = 63;

/// Returns `true` when `host` is one of the canonical public GitHub hostnames.
pub fn is_public_github_host(host: &str) -> bool {
    matches!(
        host.trim().to_ascii_lowercase().as_str(),
        "github.com" | "www.github.com" | "api.github.com"
    )
}

/// Returns `true` when `host` is `githubcopilot.com` or a subdomain thereof.
pub fn is_githubcopilot_host(host: &str) -> bool {
    let lower = host.trim().to_ascii_lowercase();
    lower == "githubcopilot.com" || lower.ends_with(".githubcopilot.com")
}

/// Strictly validated GitHub Enterprise hostname (e.g. `"company.ghe.com"`).
///
/// Enforces fail-closed HTTPS/host validation:
/// - Accepts either a bare FQDN (`company.ghe.com`) or an `https://company.ghe.com[/]` URL.
/// - Rejects `http://` and all non-`https://` schemes.
/// - Rejects embedded URL userinfo (`user@host`, `user:pass@host`).
/// - Rejects any URL path, traversal (`..`, `%2e`, `%2f`, `%5c`, `\`), query, or fragment.
/// - Rejects non-443 ports, IP literals, `localhost`, single-label hosts, and public `github.com`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct EnterpriseHost(String);

impl EnterpriseHost {
    /// Parse and strictly validate a GitHub Enterprise hostname or `https://` origin.
    pub fn parse(raw: &str) -> Result<Self, CopilotError> {
        let host = parse_strict_https_fqdn(raw)?;
        if is_public_github_host(&host) {
            return Err(CopilotError::InvalidEnterpriseHost(
                "public GitHub host is not a GitHub Enterprise host; use CopilotHost::Public"
                    .to_owned(),
            ));
        }
        Ok(Self(host))
    }

    /// Borrow the canonical lowercase DNS hostname (e.g. `"company.ghe.com"`).
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Canonical `https://{host}` web/OAuth origin for this GitHub Enterprise instance.
    pub fn oauth_origin(&self) -> String {
        format!("https://{}", self.0)
    }

    /// RFC 8628 device authorization endpoint (`https://{host}/login/device/code`).
    pub fn device_code_url(&self) -> String {
        format!("https://{}/login/device/code", self.0)
    }

    /// OAuth access token polling endpoint (`https://{host}/login/oauth/access_token`).
    pub fn access_token_url(&self) -> String {
        format!("https://{}/login/oauth/access_token", self.0)
    }

    /// GitHub Enterprise REST API base URL (`https://api.{host}`, or `https://{host}` when already
    /// prefixed with `api.`).
    pub fn github_api_base_url(&self) -> String {
        if self.0.starts_with("api.") {
            format!("https://{}", self.0)
        } else {
            format!("https://api.{}", self.0)
        }
    }

    /// Short-lived Copilot session token exchange URL (`.../copilot_internal/v2/token`).
    pub fn token_exchange_url(&self) -> String {
        format!(
            "{}{COPILOT_TOKEN_EXCHANGE_PATH}",
            self.github_api_base_url()
        )
    }

    /// Copilot account/billing probe URL (`.../copilot_internal/user`).
    pub fn user_account_url(&self) -> String {
        format!("{}{COPILOT_USER_ACCOUNT_PATH}", self.github_api_base_url())
    }

    /// Default Copilot inference API base URL (`https://copilot-api.{host}`, or `https://{host}`
    /// when already prefixed with `copilot-api.`).
    pub fn default_copilot_api_base_url(&self) -> String {
        if self.0.starts_with("copilot-api.") {
            format!("https://{}", self.0)
        } else {
            format!("https://copilot-api.{}", self.0)
        }
    }
}

impl fmt::Display for EnterpriseHost {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl FromStr for EnterpriseHost {
    type Err = CopilotError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse(raw)
    }
}

impl<'de> Deserialize<'de> for EnterpriseHost {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw).map_err(serde::de::Error::custom)
    }
}

/// Target GitHub deployment for Copilot authentication and inference.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(tag = "deployment", rename_all = "snake_case")]
pub enum CopilotHost {
    /// Public `github.com` / `api.github.com` / `api.githubcopilot.com`.
    #[default]
    Public,
    /// Validated GitHub Enterprise Cloud / Server deployment (`enterprise_host`).
    Enterprise { enterprise_host: EnterpriseHost },
}

impl CopilotHost {
    /// Construct a [`CopilotHost::Enterprise`] from a validated [`EnterpriseHost`].
    pub const fn enterprise(enterprise_host: EnterpriseHost) -> Self {
        Self::Enterprise { enterprise_host }
    }

    /// Resolve an optional raw enterprise host string:
    /// - `None` or blank -> [`CopilotHost::Public`]
    /// - Public GitHub (`github.com`, `https://github.com`, `api.github.com`, `www.github.com`,
    ///   strictly validated for HTTPS/no userinfo/no traversal) -> [`CopilotHost::Public`]
    /// - Valid enterprise host -> [`CopilotHost::Enterprise`]
    pub fn from_optional_enterprise(raw: Option<&str>) -> Result<Self, CopilotError> {
        let Some(trimmed) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(Self::Public);
        };
        let host = parse_strict_https_fqdn(trimmed)?;
        if is_public_github_host(&host) {
            return Ok(Self::Public);
        }
        Ok(Self::Enterprise {
            enterprise_host: EnterpriseHost(host),
        })
    }

    /// Borrow the validated [`EnterpriseHost`] when targeting GitHub Enterprise.
    pub const fn enterprise_host(&self) -> Option<&EnterpriseHost> {
        match self {
            Self::Public => None,
            Self::Enterprise { enterprise_host } => Some(enterprise_host),
        }
    }

    /// Returns `true` when targeting a GitHub Enterprise deployment.
    pub const fn is_enterprise(&self) -> bool {
        matches!(self, Self::Enterprise { .. })
    }

    /// OAuth client ID for the RFC 8628 device authorization flow.
    ///
    /// Public `github.com` uses the narrow-consent `OpenCode` app; private GitHub Enterprise
    /// registries require the GitHub-owned Copilot CLI client.
    pub const fn oauth_client_id(&self) -> &'static str {
        match self {
            Self::Public => OPENCODE_OAUTH_CLIENT_ID,
            Self::Enterprise { .. } => COPILOT_CLI_OAUTH_CLIENT_ID,
        }
    }

    /// RFC 8628 device authorization URL.
    pub fn device_code_url(&self) -> String {
        match self {
            Self::Public => format!("https://{GITHUB_PUBLIC_HOST}/login/device/code"),
            Self::Enterprise { enterprise_host } => enterprise_host.device_code_url(),
        }
    }

    /// OAuth access token URL.
    pub fn access_token_url(&self) -> String {
        match self {
            Self::Public => format!("https://{GITHUB_PUBLIC_HOST}/login/oauth/access_token"),
            Self::Enterprise { enterprise_host } => enterprise_host.access_token_url(),
        }
    }

    /// GitHub REST API base URL (`https://api.github.com` or `https://api.{enterprise_host}`).
    pub fn github_api_base_url(&self) -> String {
        match self {
            Self::Public => GITHUB_PUBLIC_API_BASE_URL.to_owned(),
            Self::Enterprise { enterprise_host } => enterprise_host.github_api_base_url(),
        }
    }

    /// Short-lived Copilot session token exchange URL (`.../copilot_internal/v2/token`).
    pub fn token_exchange_url(&self) -> String {
        format!(
            "{}{COPILOT_TOKEN_EXCHANGE_PATH}",
            self.github_api_base_url()
        )
    }

    /// Copilot account/billing probe URL (`.../copilot_internal/user`).
    pub fn user_account_url(&self) -> String {
        format!("{}{COPILOT_USER_ACCOUNT_PATH}", self.github_api_base_url())
    }

    /// Default Copilot inference API base URL.
    pub fn default_copilot_api_base_url(&self) -> String {
        match self {
            Self::Public => COPILOT_PUBLIC_API_BASE_URL.to_owned(),
            Self::Enterprise { enterprise_host } => enterprise_host.default_copilot_api_base_url(),
        }
    }

    /// Validate a Copilot inference API base URL advertised by `/copilot_internal/v2/token` or
    /// `/copilot_internal/user` against this deployment's trust boundary.
    ///
    /// Enforces HTTPS-only, rejects embedded userinfo, path traversal, queries, and fragments,
    /// and ensures the destination hostname belongs to `*.githubcopilot.com` (or the configured
    /// [`EnterpriseHost`] domain for Enterprise deployments).
    pub fn validate_advertised_api_endpoint(&self, raw_url: &str) -> Result<String, CopilotError> {
        let parsed = validate_https_endpoint_url(raw_url)?;
        let Some(host) = parsed.host_str() else {
            return Err(CopilotError::InvalidEndpointUrl(
                "Copilot API endpoint is missing a hostname".to_owned(),
            ));
        };
        if !self.is_allowed_copilot_api_host(host) {
            return Err(CopilotError::InvalidEndpointUrl(format!(
                "Copilot API endpoint host `{host}` is outside the authorized Copilot trust domain"
            )));
        }
        Ok(normalized_url_without_trailing_slash(&parsed))
    }

    fn is_allowed_copilot_api_host(&self, host: &str) -> bool {
        let lower = host.to_ascii_lowercase();
        match self {
            Self::Public => is_githubcopilot_host(&lower),
            Self::Enterprise { enterprise_host } => {
                let base = enterprise_host.as_str();
                lower == base
                    || lower
                        .strip_suffix(base)
                        .is_some_and(|prefix| prefix.ends_with('.'))
                    || is_githubcopilot_host(&lower)
            }
        }
    }
}

/// Complete resolved endpoint bundle for [`crate::CopilotSessionManager`].
///
/// Production instances created via [`Self::for_host`] strictly enforce HTTPS-only GitHub and
/// Copilot hosts. Local integration tests may construct loopback-confined endpoints via
/// [`Self::loopback_for_testing`], which ONLY permits `http://127.0.0.1:<port>`,
/// `http://[::1]:<port>`, or `https://...` origins and never weakens [`EnterpriseHost`] rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopilotEndpoints {
    host: CopilotHost,
    github_api_base_url: String,
    default_copilot_api_base_url: String,
    allow_loopback_http: bool,
}

impl CopilotEndpoints {
    /// Construct production HTTPS-only endpoints for `host`.
    pub fn for_host(host: CopilotHost) -> Self {
        let github_api_base_url = host.github_api_base_url();
        let default_copilot_api_base_url = host.default_copilot_api_base_url();
        Self {
            host,
            github_api_base_url,
            default_copilot_api_base_url,
            allow_loopback_http: false,
        }
    }

    /// Construct endpoints pinned to local loopback HTTP (or HTTPS) URLs for offline end-to-end
    /// tests against local mock HTTP servers.
    ///
    /// Rejects non-loopback plain HTTP URLs, embedded userinfo, path traversal, queries, and
    /// fragments fail-closed.
    pub fn loopback_for_testing(
        host: CopilotHost,
        github_api_base_url: &str,
        default_copilot_api_base_url: &str,
    ) -> Result<Self, CopilotError> {
        let github_url = validate_https_or_loopback_url(github_api_base_url)?;
        let copilot_url = validate_https_or_loopback_url(default_copilot_api_base_url)?;
        Ok(Self {
            host,
            github_api_base_url: normalized_url_without_trailing_slash(&github_url),
            default_copilot_api_base_url: normalized_url_without_trailing_slash(&copilot_url),
            allow_loopback_http: true,
        })
    }

    /// Borrow the underlying [`CopilotHost`] deployment metadata.
    pub const fn host(&self) -> &CopilotHost {
        &self.host
    }

    /// Base URL for GitHub REST endpoints (`https://api.github.com` or `https://api.{ghe}`).
    pub fn github_api_base_url(&self) -> &str {
        &self.github_api_base_url
    }

    /// Full URL for short-lived Copilot session token exchange (`.../copilot_internal/v2/token`).
    pub fn token_exchange_url(&self) -> String {
        format!("{}{COPILOT_TOKEN_EXCHANGE_PATH}", self.github_api_base_url)
    }

    /// Full URL for Copilot account/billing probe (`.../copilot_internal/user`).
    pub fn user_account_url(&self) -> String {
        format!("{}{COPILOT_USER_ACCOUNT_PATH}", self.github_api_base_url)
    }

    /// Default Copilot inference API base URL when the session response omits `endpoints.api`.
    pub fn default_copilot_api_base_url(&self) -> &str {
        &self.default_copilot_api_base_url
    }

    /// Validate a Copilot API endpoint URL advertised by the token exchange or account probe.
    pub fn validate_advertised_api_endpoint(&self, raw_url: &str) -> Result<String, CopilotError> {
        if self.allow_loopback_http {
            let parsed = validate_https_or_loopback_url(raw_url)?;
            if parsed.scheme() == "http" {
                return Ok(normalized_url_without_trailing_slash(&parsed));
            }
        }
        self.host.validate_advertised_api_endpoint(raw_url)
    }
}

/// Resolve a validated Copilot inference API base URL into the full endpoint URL for `dialect`.
///
/// GitHub Copilot serves `/chat/completions` and `/responses` directly at the root of
/// `api.githubcopilot.com` (and `/v1/chat/completions` or `/v1/responses` when the base URL
/// explicitly ends in `/v1`).
pub fn resolve_copilot_endpoint(base_url: &str, dialect: CopilotApiDialect) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    match dialect {
        CopilotApiDialect::ChatCompletions => {
            if trimmed.ends_with("/chat/completions") {
                trimmed.to_owned()
            } else {
                format!("{trimmed}/chat/completions")
            }
        }
        CopilotApiDialect::Responses => {
            if trimmed.ends_with("/responses") {
                trimmed.to_owned()
            } else {
                format!("{trimmed}/responses")
            }
        }
    }
}

/// Validate an explicit Copilot API base URL override on [`crate::CopilotConfig`].
///
/// Always permits validated `https://` URLs without userinfo/traversal/query/fragment, and also
/// permits `http://127.0.0.1:<port>` / `http://[::1]:<port>` solely for local loopback testing.
pub fn validate_copilot_base_url_override(raw: &str) -> Result<String, CopilotError> {
    let parsed = validate_https_or_loopback_url(raw)?;
    Ok(normalized_url_without_trailing_slash(&parsed))
}

fn parse_strict_https_fqdn(raw: &str) -> Result<String, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not be empty".to_owned(),
        ));
    }
    if trimmed
        .bytes()
        .any(|byte| byte == 0 || byte.is_ascii_control() || byte.is_ascii_whitespace())
    {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not contain whitespace or control bytes".to_owned(),
        ));
    }
    if trimmed.contains('@') {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not contain embedded URL userinfo".to_owned(),
        ));
    }
    if trimmed.contains('\\') || trimmed.contains('?') || trimmed.contains('#') {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not contain backslashes, query parameters, or fragments"
                .to_owned(),
        ));
    }
    if contains_traversal_markers(trimmed) {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not contain path traversal sequences".to_owned(),
        ));
    }

    let candidate = if let Some((scheme, rest)) = trimmed.split_once("://") {
        if !scheme.eq_ignore_ascii_case("https") {
            return Err(CopilotError::InvalidEnterpriseHost(format!(
                "enterprise_host scheme `{}` is forbidden; only https is allowed",
                scheme.to_ascii_lowercase()
            )));
        }
        if rest.is_empty() {
            return Err(CopilotError::InvalidEnterpriseHost(
                "enterprise_host is missing a hostname".to_owned(),
            ));
        }
        trimmed.to_owned()
    } else {
        if trimmed.contains('/') {
            return Err(CopilotError::InvalidEnterpriseHost(
                "enterprise_host must be a bare hostname or https:// origin without a path"
                    .to_owned(),
            ));
        }
        format!("https://{trimmed}")
    };

    let parsed = Url::parse(&candidate).map_err(|_| {
        CopilotError::InvalidEnterpriseHost("enterprise_host is not a valid HTTPS host".to_owned())
    })?;

    if parsed.scheme() != "https" {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must use https".to_owned(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not contain embedded URL userinfo".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not include query parameters or fragments".to_owned(),
        ));
    }
    if parsed.path() != "" && parsed.path() != "/" {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not include a URL path".to_owned(),
        ));
    }
    if let Some(port) = parsed.port() {
        if port != 443 {
            return Err(CopilotError::InvalidEnterpriseHost(format!(
                "enterprise_host non-standard port `{port}` is forbidden; expected standard HTTPS (443)"
            )));
        }
    }

    let Some(Host::Domain(domain)) = parsed.host() else {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must be a DNS domain name, not an IP address".to_owned(),
        ));
    };

    let normalized = domain.to_ascii_lowercase();
    validate_fqdn(&normalized)?;
    Ok(normalized)
}

fn validate_fqdn(hostname: &str) -> Result<(), CopilotError> {
    if hostname.is_empty() || hostname.len() > MAX_DNS_HOSTNAME_BYTES {
        return Err(CopilotError::InvalidEnterpriseHost(format!(
            "enterprise_host length must be 1..={MAX_DNS_HOSTNAME_BYTES}"
        )));
    }
    if hostname == "localhost"
        || hostname.ends_with(".localhost")
        || hostname.ends_with('.')
        || hostname.starts_with('.')
        || !hostname.contains('.')
    {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must be a fully-qualified non-local domain name".to_owned(),
        ));
    }
    if hostname.parse::<IpAddr>().is_ok() {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must not be an IP address".to_owned(),
        ));
    }

    let labels: Vec<&str> = hostname.split('.').collect();
    for label in &labels {
        if label.is_empty() || label.len() > MAX_DNS_LABEL_BYTES {
            return Err(CopilotError::InvalidEnterpriseHost(
                "enterprise_host contains an empty or overlong DNS label".to_owned(),
            ));
        }
        if label.starts_with('-') || label.ends_with('-') {
            return Err(CopilotError::InvalidEnterpriseHost(
                "enterprise_host DNS labels must not start or end with '-'".to_owned(),
            ));
        }
        if !label
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(CopilotError::InvalidEnterpriseHost(
                "enterprise_host DNS labels may contain only ASCII letters, digits, and '-'"
                    .to_owned(),
            ));
        }
    }

    // Reject all-numeric final TLD (prevents obfuscated IPv4 literals).
    if labels
        .last()
        .is_some_and(|tld| tld.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return Err(CopilotError::InvalidEnterpriseHost(
            "enterprise_host must have a non-numeric top-level domain".to_owned(),
        ));
    }

    Ok(())
}

fn validate_https_endpoint_url(raw: &str) -> Result<Url, CopilotError> {
    let parsed = parse_common_endpoint_url(raw)?;
    if parsed.scheme() != "https" {
        return Err(CopilotError::InvalidEndpointUrl(format!(
            "endpoint scheme `{}` is forbidden; expected https",
            parsed.scheme()
        )));
    }
    Ok(parsed)
}

fn validate_https_or_loopback_url(raw: &str) -> Result<Url, CopilotError> {
    let parsed = parse_common_endpoint_url(raw)?;
    match parsed.scheme() {
        "https" => Ok(parsed),
        "http" if is_loopback_url(&parsed) => Ok(parsed),
        other => Err(CopilotError::InvalidEndpointUrl(format!(
            "endpoint scheme `{other}` is forbidden for non-loopback hosts; expected https"
        ))),
    }
}

fn parse_common_endpoint_url(raw: &str) -> Result<Url, CopilotError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL must not be empty".to_owned(),
        ));
    }
    if trimmed
        .bytes()
        .any(|byte| byte == 0 || byte.is_ascii_control() || byte.is_ascii_whitespace())
    {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL must not contain whitespace or control bytes".to_owned(),
        ));
    }
    if trimmed.contains('\\') || contains_traversal_markers(trimmed) {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL must not contain backslashes or path traversal sequences".to_owned(),
        ));
    }

    let parsed = Url::parse(trimmed)
        .map_err(|_| CopilotError::InvalidEndpointUrl("invalid Copilot endpoint URL".to_owned()))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL must not contain embedded URL userinfo".to_owned(),
        ));
    }
    if parsed.host_str().is_none() {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL is missing a host".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL must not include query parameters or fragments".to_owned(),
        ));
    }
    if parsed.path().split('/').any(|seg| seg == "..") {
        return Err(CopilotError::InvalidEndpointUrl(
            "endpoint URL must not contain path traversal segments".to_owned(),
        ));
    }
    Ok(parsed)
}

fn is_loopback_url(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(addr)) => addr.is_loopback(),
        Some(Host::Ipv6(addr)) => addr.is_loopback(),
        Some(Host::Domain(_)) | None => false,
    }
}

fn contains_traversal_markers(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    lower.contains("..") || lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c")
}

fn normalized_url_without_trailing_slash(url: &Url) -> String {
    url.as_str().trim_end_matches('/').to_owned()
}
