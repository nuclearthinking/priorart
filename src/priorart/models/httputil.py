from __future__ import annotations

import atexit
import threading
import time
from urllib.parse import urlsplit

import httpx

CONNECT_TIMEOUT_SECONDS = 3.0
COOLDOWN_SECONDS = 30.0


class BudgetExhaustedError(Exception):
    """The shared search deadline passed before this request could start."""


class ProviderCooldownError(Exception):
    """The provider origin recently timed out or refused connections."""


# Single source for client catch-alls: a network or payload-shape failure must
# degrade to a warning, never to an uncaught exception. A budget exhaustion or
# cooldown short-circuit is the same kind of recoverable condition for callers.
REQUEST_ERRORS = (
    httpx.HTTPError,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    BudgetExhaustedError,
    ProviderCooldownError,
)

_TRANSPORT_COOLDOWN_ERRORS = (
    httpx.TimeoutException,
    httpx.ConnectError,
    httpx.NetworkError,
)

_local = threading.local()
_client_lock = threading.Lock()
_client: httpx.Client | None = None
_cooldown_lock = threading.Lock()
_cooldown_until: dict[str, float] = {}


def set_deadline(deadline: float | None) -> None:
    """Arm (or clear) the per-thread monotonic deadline for model calls."""
    _local.deadline = deadline


def _clamp_timeout(timeout: float) -> float:
    deadline = getattr(_local, "deadline", None)
    if deadline is None:
        return timeout
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BudgetExhaustedError("search deadline exhausted before the model call")
    return min(timeout, remaining)


def _http_client() -> httpx.Client:
    """Return the shared pooled HTTP client, creating it lazily."""
    global _client  # noqa: PLW0603 - module-scoped connection pool
    with _client_lock:
        if _client is None or _client.is_closed:
            _client = httpx.Client(
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16)
            )
        return _client


def close_http_client() -> None:
    """Close the shared pooled HTTP client if it was created."""
    global _client
    with _client_lock:
        client, _client = _client, None
    if client is not None and not client.is_closed:
        client.close()


atexit.register(close_http_client)


def reset_cooldowns() -> None:
    """Clear all provider cooldown windows."""
    with _cooldown_lock:
        _cooldown_until.clear()


def _origin_of(url: str) -> str:
    parsed = urlsplit(url)
    return f"{parsed.scheme}://{parsed.netloc}" if parsed.netloc else url


def auth_headers(api_key: str | None) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def post_json(
    url: str,
    body: dict,
    api_key: str | None,
    timeout: float,
    *,
    use_cooldown: bool = True,
) -> dict:
    origin = _origin_of(url)
    if use_cooldown:
        with _cooldown_lock:
            until = _cooldown_until.get(origin)
        if until is not None and time.monotonic() < until:
            raise ProviderCooldownError(
                f"provider {origin} is in cooldown after a recent transport failure"
            )
    effective = _clamp_timeout(timeout)
    request_timeout = httpx.Timeout(effective, connect=min(CONNECT_TIMEOUT_SECONDS, effective))
    try:
        response = _http_client().post(
            url, json=body, headers=auth_headers(api_key), timeout=request_timeout
        )
    except _TRANSPORT_COOLDOWN_ERRORS:
        if use_cooldown:
            with _cooldown_lock:
                _cooldown_until[origin] = time.monotonic() + COOLDOWN_SECONDS
        raise
    if use_cooldown:
        with _cooldown_lock:
            _cooldown_until.pop(origin, None)
    response.raise_for_status()
    return response.json()
