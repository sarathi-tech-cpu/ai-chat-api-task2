import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

from app import main as api

client = TestClient(api.app)
VALID_HEADERS = {"x-api-key": api.API_KEY}
INVALID_HEADERS = {"x-api-key": "wrong_key"}


@pytest.fixture(autouse=True)
def clear_rate_limits():
    db = api.SessionLocal()
    db.query(api.RateLimitLog).delete()
    db.commit()
    db.close()


def test_root():
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_auth_missing_or_invalid_key():
    res_missing = client.get("/sessions")
    assert res_missing.status_code == 401

    res_invalid = client.get("/sessions", headers=INVALID_HEADERS)
    assert res_invalid.status_code == 401


def test_create_session_and_list():
    res = client.post("/sessions", json={"title": "Test Chat"}, headers=VALID_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert "id" in data
    assert data["title"] == "Test Chat"

    list_res = client.get("/sessions", headers=VALID_HEADERS)
    assert list_res.status_code == 200
    ids = [s["id"] for s in list_res.json()]
    assert data["id"] in ids


def test_session_isolation():
    s1 = client.post("/sessions", json={"title": "Session 1"}, headers=VALID_HEADERS).json()["id"]
    s2 = client.post("/sessions", json={"title": "Session 2"}, headers=VALID_HEADERS).json()["id"]

    with patch("app.main.stream_gemini", return_value=iter(["Hello ", "from S1"])):
        client.post(f"/sessions/{s1}/chat", json={"message": "Hi S1"}, headers=VALID_HEADERS)

    m1 = client.get(f"/sessions/{s1}/messages", headers=VALID_HEADERS).json()["messages"]
    m2 = client.get(f"/sessions/{s2}/messages", headers=VALID_HEADERS).json()["messages"]

    assert len(m1) == 2
    assert m1[0]["content"] == "Hi S1"
    assert len(m2) == 0


def test_session_not_found():
    res = client.get("/sessions/nonexistent_id/messages", headers=VALID_HEADERS)
    assert res.status_code == 404

    res_chat = client.post(
        "/sessions/nonexistent_id/chat",
        json={"message": "Hello"},
        headers=VALID_HEADERS,
    )
    assert res_chat.status_code == 404


def test_mocked_streaming_reply_and_tokens():
    s_id = client.post("/sessions", json={"title": "Stream Test"}, headers=VALID_HEADERS).json()["id"]

    with patch("app.main.stream_gemini", return_value=iter(["FastAPI ", "is ", "fast."])):
        res = client.post(
            f"/sessions/{s_id}/chat",
            json={"message": "Explain FastAPI"},
            headers=VALID_HEADERS,
        )

    assert res.status_code == 200
    assert res.text == "FastAPI is fast."

    history = client.get(f"/sessions/{s_id}/messages", headers=VALID_HEADERS).json()
    assert history["total_tokens"] > 0
    assert len(history["messages"]) == 2
    assert history["messages"][1]["content"] == "FastAPI is fast."


def test_rate_limiting():
    s_id = client.post("/sessions", json={"title": "Rate Limit Test"}, headers=VALID_HEADERS).json()["id"]

    with patch("app.main.stream_gemini", return_value=iter(["ok"])):
        for _ in range(api.RATE_LIMIT_PER_HOUR):
            r = client.post(
                f"/sessions/{s_id}/chat",
                json={"message": "ping"},
                headers=VALID_HEADERS,
            )
            assert r.status_code == 200

        blocked = client.post(
            f"/sessions/{s_id}/chat",
            json={"message": "one too many"},
            headers=VALID_HEADERS,
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers