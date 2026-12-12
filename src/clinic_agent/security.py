"""Who may call what: the voice worker authenticates with a shared token; a browser sees only its own call."""

from __future__ import annotations

import hashlib
import hmac

from . import config

_VIEW_SECRET = (config.WORKER_TOKEN or "local-dev").encode()


def worker_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {config.WORKER_TOKEN}"} if config.WORKER_TOKEN else {}


def is_worker(authorization: str | None, client_host: str | None) -> bool:
    """With a token set, the worker must send it. Without one (local development), only this machine may call."""
    if not config.WORKER_TOKEN:
        return client_host in ("127.0.0.1", "::1", "localhost")
    return hmac.compare_digest(authorization or "", f"Bearer {config.WORKER_TOKEN}")


def view_key(call_id: str) -> str:
    """Given to the browser that started the call; required to read that call's dashboard."""
    return hmac.new(_VIEW_SECRET, call_id.encode(), hashlib.sha256).hexdigest()[:24]


def can_view(call_id: str, key: str | None) -> bool:
    return bool(key) and hmac.compare_digest(key, view_key(call_id))
