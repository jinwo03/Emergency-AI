import time

from fastapi.testclient import TestClient

from server import main
from server.sessions import SessionStore

client = TestClient(main.app)
BODY = {"lat": 37.4979, "lon": 127.0276, "ktas": 3}


def test_api_key_required_when_set(monkeypatch):
    monkeypatch.setenv("APP_API_KEY", "secret")
    r = client.post("/v1/recommendations", json=BODY)
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"
    assert client.post("/v1/recommendations", json=BODY, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/v1/recommendations", json=BODY, headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/v1/hospitals/A1100010").status_code == 401
    assert client.get("/health").status_code == 200          # 상태 확인은 키 없이


def test_cors_allows_local_but_not_unknown_origin():
    pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-api-key,content-type"}
    ok = client.options("/v1/recommendations", headers={"Origin": "http://localhost:19006", **pre})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "http://localhost:19006"
    bad = client.options("/v1/recommendations", headers={"Origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in bad.headers


def test_sessions_survive_restart_and_expire(tmp_path):
    path = tmp_path / "s.json"
    s1 = SessionStore(path)
    s1.set("a", ["아파요"])
    assert SessionStore(path).get("a") == ["아파요"]           # 새로 띄워도 이어짐
    s2 = SessionStore(path, ttl_min=0)
    time.sleep(0.01)
    assert s2.get("a") is None and SessionStore(path).get("a") is None
    s1 = SessionStore(path)
    s1.set("b", ["x"])
    s1.pop("b")
    assert SessionStore(path).get("b") is None


def test_cors_allows_ngrok_skip_header_from_local_web_app():
    pre = {"Access-Control-Request-Method": "POST",
           "Access-Control-Request-Headers": "content-type,ngrok-skip-browser-warning,x-api-key"}
    ok = client.options("/v1/recommendations", headers={"Origin": "http://localhost:5500", **pre})
    assert ok.status_code == 200 and ok.headers["access-control-allow-origin"] == "http://localhost:5500"


def test_recommendations_include_er_tel_and_coordinates():
    r = client.post("/v1/recommendations", json=BODY)
    assert r.status_code == 200
    h = r.json()["hospitals"][0]
    assert {"er_tel", "tel", "lat", "lon"} <= set(h)
    assert isinstance(h["lat"], float) and isinstance(h["lon"], float)


def test_web_app_served_same_origin_without_key(tmp_path, monkeypatch):
    from fastapi import FastAPI
    (tmp_path / "index.html").write_text("<!doctype html><title>EA</title>", encoding="utf-8")
    web = FastAPI()
    assert main.mount_web(web, tmp_path)
    monkeypatch.setenv("APP_API_KEY", "secret")
    c = TestClient(web)
    page = c.get("/app/")
    assert page.status_code == 200 and "<title>EA</title>" in page.text
    root = c.get("/", follow_redirects=False)
    assert root.status_code in (302, 307) and root.headers["location"] == "/app/"


def test_web_app_skipped_when_folder_missing(tmp_path):
    from fastapi import FastAPI
    assert not main.mount_web(FastAPI(), tmp_path / "없음")
