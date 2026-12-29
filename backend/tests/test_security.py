"""Request limits, client IPs, body size, security headers, CORS and the docs switch."""

import importlib

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

import app.main as main_module
from app import deps
from app.config import get_settings
from app.security import RateLimiter, Rule, client_ip
from tests.test_api import ok_answerer, use_answerer

ORIGIN = "http://localhost:5173"


@pytest.fixture
def client():
    deps.get_limiter.cache_clear()
    yield TestClient(main_module.app)
    main_module.app.dependency_overrides.clear()
    deps.get_limiter.cache_clear()


# ---- RateLimiter ------------------------------------------------------------------------


def test_allows_up_to_the_limit_then_says_when_to_retry():
    rl = RateLimiter({"ask": [Rule(3, 60)]})
    assert [rl.check("ask", "1.1.1.1", now=t) for t in (0, 1, 2)] == [None, None, None]
    assert rl.check("ask", "1.1.1.1", now=10) == 50  # oldest request (t=0) expires at t=60


def test_window_slides():
    rl = RateLimiter({"ask": [Rule(2, 60)]})
    rl.check("ask", "ip", now=0)
    rl.check("ask", "ip", now=30)
    assert rl.check("ask", "ip", now=59) is not None
    assert rl.check("ask", "ip", now=60) is None  # the t=0 request has left the window


def test_limits_are_per_ip_and_per_bucket():
    rl = RateLimiter({"ask": [Rule(1, 60)], "retrieve": [Rule(1, 60)]})
    assert rl.check("ask", "a", now=0) is None
    assert rl.check("ask", "b", now=0) is None
    assert rl.check("retrieve", "a", now=0) is None
    assert rl.check("ask", "a", now=1) is not None


def test_global_cap_holds_however_many_ips_are_used():
    rl = RateLimiter({"ask": [Rule(100, 60), Rule(3, 86_400, per_ip=False)]})
    results = [rl.check("ask", f"10.0.0.{i}", now=i) for i in range(5)]
    assert results[:3] == [None, None, None]
    assert all(r is not None for r in results[3:])


def test_refused_requests_do_not_use_up_the_other_limits():
    rl = RateLimiter({"ask": [Rule(1, 60), Rule(10, 86_400, per_ip=False)]})
    rl.check("ask", "a", now=0)
    for t in range(1, 6):
        assert rl.check("ask", "a", now=t) is not None  # refused by the per-IP rule
    assert len(rl._hits[("ask", 1, "*")]) == 1  # the global count only has the one allowed


def test_memory_is_bounded():
    rl = RateLimiter({"ask": [Rule(5, 60), Rule(10_000, 60, per_ip=False)]}, max_keys=100)
    for i in range(1000):
        rl.check("ask", f"ip-{i}", now=0)
    assert len(rl._hits) <= 101
    assert len(rl._hits[("ask", 1, "*")]) == 1000  # the global count survives the pruning


# ---- client_ip ----------------------------------------------------------------------------


def make_request(xff: str | None = None, host: str = "9.9.9.9") -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    return Request({"type": "http", "headers": headers, "client": (host, 1234)})


def test_client_ip_without_proxy_uses_the_socket_and_ignores_the_header():
    assert client_ip(make_request("6.6.6.6"), trusted_hops=0) == "9.9.9.9"


def test_client_ip_behind_one_proxy_takes_the_entry_the_proxy_added():
    # a client can put anything in the header; only the last entry comes from our proxy
    assert client_ip(make_request("6.6.6.6, 1.2.3.4"), trusted_hops=1) == "1.2.3.4"


def test_client_ip_falls_back_when_the_header_is_missing():
    assert client_ip(make_request(None), trusted_hops=1) == "9.9.9.9"


# ---- the API ------------------------------------------------------------------------------


def test_ask_is_limited_per_minute_with_retry_after(client):
    use_answerer(ok_answerer())
    limit = get_settings().ask_per_ip_per_minute
    for _ in range(limit):
        assert (
            client.post("/ask", json={"question": "Can players wear jewellery?"}).status_code == 200
        )
    r = client.post("/ask", json={"question": "Can players wear jewellery?"})
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) > 0
    assert "Too many requests" in r.json()["detail"]


def test_health_is_not_limited(client):
    for _ in range(50):
        assert client.get("/health").status_code == 200


def test_oversized_body_is_refused_before_it_is_read(client):
    use_answerer(ok_answerer())
    big = "x" * (get_settings().max_body_bytes + 1)
    r = client.post("/ask", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413


def test_security_headers_on_every_reply(client):
    r = client.get("/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["Content-Security-Policy"].startswith("default-src 'none'")
    assert r.headers["Cache-Control"] == "no-store"
    assert "Strict-Transport-Security" in r.headers


def test_cors_allows_the_site_and_nobody_else(client):
    ok = client.options(
        "/ask",
        headers={
            "Origin": ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == ORIGIN

    evil = client.options(
        "/ask",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in evil.headers


def test_docs_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("ENABLE_DOCS", "false")
    get_settings.cache_clear()
    try:
        module = importlib.reload(main_module)
        c = TestClient(module.app)
        assert c.get("/docs").status_code == 404
        assert c.get("/openapi.json").status_code == 404
        assert c.get("/health").status_code == 200
    finally:
        monkeypatch.delenv("ENABLE_DOCS")
        get_settings.cache_clear()
        importlib.reload(main_module)
