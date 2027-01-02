pub mod http;
pub mod identity;
pub mod plex;
pub mod serve;
mod stream;
pub mod ws;

use axum::{
    Router,
    extract::{DefaultBodyLimit, Request, State},
    http::{StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
    routing::{any, get, post},
};

use crate::GatewayState;
use crate::worker::MAX_CLIENT_FRAME_BYTES;

/// The gateway's own paths are under `/_pie/`; every other path, of any
/// method, is relayed to the driver its route mounts ([`serve::relay`]).
pub fn router(state: GatewayState) -> Router {
    Router::new()
        .route("/_pie/run", post(http::generate)) // REST + SSE, one-shot
        .route("/_pie/ws", get(ws::ws)) // WebSocket, multi-turn
        .route("/_pie/health", get(serve::health))
        .route(
            "/_pie/policy/sessions/{session}/hints",
            post(plex::session_props),
        )
        .route(
            "/_pie/policy/sessions/{session}/close",
            post(plex::session_close),
        )
        .route("/_pie/policy/memory-budget", post(plex::memory_budget))
        // The gateway's own namespace: a path in it no route above names is
        // the gateway's 404, never a driver's.
        .route("/_pie", any(serve::unknown))
        .route("/_pie/", any(serve::unknown))
        .route("/_pie/{*rest}", any(serve::unknown))
        .fallback(serve::relay)
        // A request is as large here as over the socket.
        .layer(DefaultBodyLimit::max(MAX_CLIENT_FRAME_BYTES))
        .with_state(state)
}

/// A request goes on only with Authorization: Bearer <token>, the scheme
/// in any case. The hash comparison takes constant time.
pub(super) async fn authorized(
    State(token): State<blake3::Hash>,
    request: Request,
    next: Next,
) -> Response {
    let given = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|value| value.as_bytes().split_at_checked(7))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case(b"Bearer "));
    if given.is_some_and(|(_, given)| blake3::hash(given) == token) {
        return next.run(request).await;
    }
    StatusCode::UNAUTHORIZED.into_response()
}
