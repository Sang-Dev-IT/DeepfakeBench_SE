//! Refuse requests a web page should not be able to make to a server on this machine.
//!
//! * `Host`: while bound to loopback only loopback names are accepted, which stops DNS
//!   rebinding (a foreign domain re-pointed at 127.0.0.1 would otherwise be same-origin).
//! * `Origin`: state-changing requests must come from this server's own pages.

use crate::state::AppState;
use axum::{
    extract::{Request, State},
    http::{header, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::json;

/// `127.0.0.1:8080` -> `127.0.0.1`, `[::1]:80` -> `[::1]`.
fn host_name(host: &str) -> &str {
    if host.starts_with('[') {
        host.find(']').map_or(host, |end| &host[..=end])
    } else {
        host.split(':').next().unwrap_or(host)
    }
}

fn is_loopback_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("localhost") || name == "[::1]" || name == "127.0.0.1"
}

fn bound_to_loopback(bind: &str) -> bool {
    bind == "::1" || bind.eq_ignore_ascii_case("localhost") || bind.starts_with("127.")
}

fn same_origin(origin: &str, host: &str) -> bool {
    origin
        .strip_prefix("http://")
        .or_else(|| origin.strip_prefix("https://"))
        .is_some_and(|authority| authority.eq_ignore_ascii_case(host))
}

fn refuse(reason: &str) -> Response {
    (StatusCode::FORBIDDEN, Json(json!({ "error": reason }))).into_response()
}

pub async fn local_only(State(state): State<AppState>, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
    if let Some(host) = host {
        let name = host_name(host);
        if bound_to_loopback(&state.cfg.bind) && !is_loopback_name(name) && name != state.cfg.bind {
            return refuse("unexpected Host header");
        }
    }
    let read_only = matches!(*request.method(), Method::GET | Method::HEAD);
    if !read_only {
        if let Some(origin) = headers.get(header::ORIGIN) {
            let allowed = origin
                .to_str()
                .ok()
                .zip(host)
                .is_some_and(|(origin, host)| same_origin(origin, host));
            if !allowed {
                return refuse("cross-site request");
            }
        }
    }
    next.run(request).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_names_drop_the_port() {
        assert_eq!(host_name("127.0.0.1:8080"), "127.0.0.1");
        assert_eq!(host_name("[::1]:80"), "[::1]");
        assert_eq!(host_name("localhost"), "localhost");
    }

    #[test]
    fn only_loopback_binds_restrict_the_host() {
        assert!(bound_to_loopback("127.0.0.1"));
        assert!(bound_to_loopback("::1"));
        assert!(!bound_to_loopback("0.0.0.0"));
        assert!(!bound_to_loopback("192.168.1.5"));
    }
}
