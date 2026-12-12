"""Access rules on the Clinic API: only the worker drives calls, and a browser sees only its own call."""

import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CLINIC_DB", str(tmp_path / "t.db"))
    monkeypatch.setenv("CLINIC_WORKER_TOKEN", "t0ken")
    from clinic_agent import api, config, security

    importlib.reload(config), importlib.reload(security)
    api = importlib.reload(api)

    async def no_ref(*a, **k):
        return ""

    for name in ("doctors_block", "visit_types_block", "directory_block", "calendar_block"):
        if hasattr(api.desk, name):
            monkeypatch.setattr(api.desk, name, no_ref)
    return TestClient(api.app), api


W = {"Authorization": "Bearer t0ken"}


def test_call_routes_need_the_worker_token(client):
    c, _ = client
    assert c.post("/api/calls", json={"call_id": "a"}).status_code == 401
    assert c.post("/api/calls/a/end").status_code == 401
    assert c.post("/api/calls/a/transcript", json={}).status_code == 401


def test_call_ids_cannot_be_reused_and_ended_calls_refuse_tools(client):
    c, api = client
    api.store.start_call("a")
    assert c.post("/api/calls", json={"call_id": "a"}, headers=W).status_code == 409
    api.store.end_call("a")
    r = c.post("/api/calls/a/tools/find_slots", json={"args": {}}, headers=W)
    assert r.status_code == 409


def test_view_key_is_per_call(client):
    _, api = client
    k = api.security.view_key("a")
    assert api.security.can_view("a", k)
    assert not api.security.can_view("b", k)
    assert not api.security.can_view("a", None)


def test_without_a_token_only_this_machine_is_the_worker(monkeypatch):
    from clinic_agent import config, security

    monkeypatch.setattr(config, "WORKER_TOKEN", "")
    assert security.is_worker(None, "127.0.0.1")
    assert not security.is_worker(None, "203.0.113.5")


def test_a_session_that_never_becomes_a_call_frees_its_place(client, monkeypatch):
    _, api = client
    now = 1_000_000.0
    api._rooms.clear()
    for i in range(api.config.MAX_CONCURRENT_CALLS):
        api._rooms[f"clinic-old{i}"] = now - api.START_GRACE_SECONDS - 1  # handed out, never joined
    api._sessions_by_ip.clear(), api._sessions_today.clear()
    monkeypatch.setattr(api.time, "time", lambda: now)
    assert api._admit("1.2.3.4") == now
