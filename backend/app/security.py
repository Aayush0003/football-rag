"""Protection for the public API: request limits, client IPs, body size and security headers.

The limits live in memory. That is correct here because the service runs as a single instance
(Cloud Run max-instances=1); with several instances each would keep its own counts.
"""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass

from fastapi import Request


@dataclass(frozen=True)
class Rule:
    limit: int
    window_s: float
    per_ip: bool = True  # False: one shared count for everyone (a global cap)


class RateLimiter:
    """Sliding-window counters. `check` records the request if it is allowed."""

    def __init__(self, rules: dict[str, list[Rule]], max_keys: int = 50_000):
        self.rules = rules
        self.max_keys = max_keys
        self._hits: dict[tuple[str, int, str], deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, bucket: str, ip: str, now: float | None = None) -> int | None:
        """None if allowed (and counted); otherwise seconds until the caller may retry."""
        now = time.monotonic() if now is None else now
        rules = self.rules.get(bucket, [])
        with self._lock:
            queues = []
            for i, rule in enumerate(rules):
                key = (bucket, i, ip if rule.per_ip else "*")
                q = self._hits.setdefault(key, deque())
                while q and q[0] <= now - rule.window_s:
                    q.popleft()
                if len(q) >= rule.limit:
                    return max(1, math.ceil(q[0] + rule.window_s - now))
                queues.append(q)
            for q in queues:  # count only once every rule allows it
                q.append(now)
            if len(self._hits) > self.max_keys:
                self._prune(now)
        return None

    def _prune(self, now: float) -> None:
        longest = max((r.window_s for rs in self.rules.values() for r in rs), default=0)
        for key in [k for k, q in self._hits.items() if not q or q[-1] <= now - longest]:
            del self._hits[key]
        if (
            len(self._hits) > self.max_keys
        ):  # still too many: forget per-IP counts, keep global ones
            for key in [k for k in self._hits if k[2] != "*"]:
                del self._hits[key]


def rules_from_settings(s) -> dict[str, list[Rule]]:
    return {
        "ask": [
            Rule(s.ask_per_ip_per_minute, 60),
            Rule(s.ask_per_ip_per_day, 86_400),
            Rule(s.ask_global_per_day, 86_400, per_ip=False),
        ],
        "retrieve": [
            Rule(s.retrieve_per_ip_per_minute, 60),
            Rule(s.retrieve_global_per_day, 86_400, per_ip=False),
        ],
    }


def client_ip(request: Request, trusted_hops: int) -> str:
    """The caller's IP.

    Behind a proxy, X-Forwarded-For is "<whatever the client sent>, ..., <ip the proxy saw>".
    Only the entries added by our own proxies can be trusted, so count `trusted_hops` from the
    right. With no proxy (local runs), use the socket address.
    """
    if trusted_hops > 0:
        parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")]
        parts = [p for p in parts if p]
        if len(parts) >= trusted_hops:
            return parts[-trusted_hops]
    return request.client.host if request.client else "unknown"


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "cross-origin",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
}
# The API only returns JSON, so it needs no scripts, styles or frames at all.
API_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
DOCS_PATHS = ("/docs", "/redoc", "/openapi.json")  # Swagger UI loads its own scripts
