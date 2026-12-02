// SPDX-License-Identifier: AGPL-3.0-only

//! Request identity extraction for rate limiting.

/// Resolve a stable rate-limit identity from request headers, TCP peer
/// address, and whether bearer authentication is enforced on the server.
///
/// Precedence:
/// 1. `Authorization: Bearer <token>` — only when `auth_verified` is `true`
///    (meaning `require_auth_middleware` has already validated the token;
///    otherwise an unauthenticated caller could rotate random bearer headers
///    to mint fresh rate-limit buckets).
/// 2. First entry of `X-Forwarded-For` — only when `peer` is a loopback
///    socket (`127.0.0.0/8` or `::1`), i.e. a local reverse proxy forwarding
///    to Atlas. Direct non-loopback network clients cannot forge XFF to
///    bypass per-IP limits.
/// 3. Socket peer IP (`peer:<ip>`, or `peer:unknown` if unavailable).
pub fn extract_identity_for_request(
    headers: &axum::http::HeaderMap,
    peer: Option<std::net::SocketAddr>,
    auth_verified: bool,
) -> String {
    use axum::http::header;
    if auth_verified
        && let Some(v) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        && let Some(tok) = v.strip_prefix("Bearer ")
    {
        let tok = tok.trim();
        if !tok.is_empty() {
            // Hash the token so we don't retain sensitive data in the map
            // keys or Prometheus labels (if ever exposed).
            return format!("bearer:{}", hash_token(tok));
        }
    }
    if peer.is_some_and(|addr| addr.ip().is_loopback())
        && let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok())
        && let Some(first) = xff.split(',').next()
    {
        let first = first.trim();
        if !first.is_empty() {
            return format!("xff:{first}");
        }
    }
    match peer {
        Some(addr) => format!("peer:{}", addr.ip()),
        None => "peer:unknown".to_string(),
    }
}

/// Resolve a stable identity assuming bearer tokens have been verified.
pub fn extract_identity(
    headers: &axum::http::HeaderMap,
    peer: Option<std::net::SocketAddr>,
) -> String {
    extract_identity_for_request(headers, peer, true)
}

/// FNV-1a 64-bit hash. Avoids pulling a crypto dep; unnecessary here since
/// we only need a stable opaque label, not collision resistance.
fn hash_token(tok: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in tok.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
