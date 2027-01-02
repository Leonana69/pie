use super::*;
use client::client::Client;

async fn statuses(rig: &Rig, auth: Option<&str>) -> Vec<u16> {
    let mut headers = vec![JSON, ("X-Pie-Identity", "u")];
    headers.extend(auth.map(|a| ("Authorization", a)));
    let mut out = Vec::new();
    for (method, path) in [
        ("POST", "/_pie/run"),
        ("GET", "/_pie/health"),
        ("POST", "/_pie/policy/sessions/s/hints"),
        ("POST", "/_pie/policy/sessions/s/close"),
        ("POST", "/_pie/policy/memory-budget"),
        ("GET", "/_pie"),
        ("GET", "/_pie/"),
        ("GET", "/_pie/no/such"),
        ("GET", "/v1/models"),
    ] {
        out.push(send(rig, method, path, &headers, b"{}").await.status);
    }
    for path in ["/_pie/ws", "/live"] {
        let (_, head) = socket_head(rig, path, auth).await;
        out.push(String::from_utf8_lossy(&head[9..12]).parse().unwrap());
    }
    out
}

#[tokio::test]
async fn a_token_file_closes_every_client_route_to_requests_without_it() {
    let open = statuses(&rig(&["alpha"]).await, None).await;
    assert!(open.iter().all(|status| *status != 401), "{open:?}");
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("token");
    std::fs::write(&file, "secret\n").unwrap();
    let config = |path: &std::path::Path| {
        gateway::Config::parse(&format!("auth_token_file = {path:?}")).unwrap()
    };
    let gated = rig_of(&["alpha"], config(&file)).await;
    for auth in [None, Some("Bearer wrong"), Some("bearer secret")] {
        let expected = if auth == Some("bearer secret") {
            open.clone()
        } else {
            vec![401; open.len()]
        };
        assert_eq!(statuses(&gated, auth).await, expected);
    }
    let url = format!("ws://{}/_pie/ws", gated.listen_addr);
    for token in [None, Some("wrong"), Some("secret")] {
        assert_eq!(
            Client::connect_with_token(&url, "u", token).await.is_ok(),
            token == Some("secret")
        );
    }
    let held = gated
        .blobs
        .hold("text/plain", bytes::Bytes::from_static(b"held body"));
    let path = format!("/_pie/blobs/{}", held.reference().hash);
    let reply = send(&gated, "GET", &path, &[], b"").await;
    assert_eq!(reply.status, 200);
    assert_eq!(reply.body, b"held body");
    std::fs::write(&file, " \n").unwrap();
    for refused in [file, dir.path().join("missing")] {
        let ctrl = EmbeddedControl(controller::embed(controller::Config::default()));
        let why = gateway::bind(config(&refused), ctrl)
            .await
            .err()
            .unwrap()
            .to_string();
        assert!(why.contains(&*refused.to_string_lossy()), "{why}");
    }
}
