from fastapi.testclient import TestClient

from ftt.web.app import create_app


def test_api_round_trip(store):
    client = TestClient(create_app(store.path))
    assert client.get("/").status_code == 200
    assert {p["id"] for p in client.get("/api/people").json()} >= {"jordan", "alex_chen"}
    r = client.post("/api/ask", json={"question": "what deadline did alex give me?", "asker": "jordan"}).json()
    assert r["status"] == "clarify" and len(r["clarify"]["candidates"]) == 2
    r = client.post("/api/ask", json={"question": "what deadline did alex give me?", "asker": "jordan",
                                       "choices": {"alex": "alex_chen"}}).json()
    assert r["status"] == "answered" and r["citations"] and "Nov 20" in r["text"]
    assert client.post("/api/ask", json={"question": "x", "asker": "nobody"}).json()["status"] == "abstain"
