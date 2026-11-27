"""되묻기 세션 저장소: session_id → 이전 발화 목록. 파일에 남겨 서버를 다시 켜도 이어진다.

- 파일: SESSIONS_PATH (기본 data/sessions.json). 쓸 때마다 임시 파일에 쓰고 바꿔 끼운다 (쓰다 꺼져도 깨지지 않게).
- TTL_MIN 분 동안 쓰지 않은 세션은 만료된다. 발화 원문이 남으므로 오래 보관하지 않는다.
- 요청은 스레드에서 처리되므로 잠금으로 보호한다.
"""
import json
import os
import threading
import time
from pathlib import Path

from egen import store

TTL_MIN = 30


def sessions_path() -> Path:
    return Path(os.getenv("SESSIONS_PATH") or store.DEFAULT_DB.parent / "sessions.json")


class SessionStore:
    def __init__(self, path: Path | None = None, ttl_min: float = TTL_MIN):
        self.path = path or sessions_path()
        self.ttl_s = ttl_min * 60
        self._lock = threading.Lock()
        self._data: dict[str, dict] = self._read()

    def _read(self) -> dict[str, dict]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    def _expire(self, now: float) -> bool:
        old = [k for k, v in self._data.items() if now - v["updated"] > self.ttl_s]
        for k in old:
            del self._data[k]
        return bool(old)

    def get(self, session_id: str) -> list[str] | None:
        with self._lock:
            if self._expire(time.time()):
                self._write()
            item = self._data.get(session_id)
            return list(item["history"]) if item else None

    def set(self, session_id: str, history: list[str]) -> None:
        with self._lock:
            now = time.time()
            self._expire(now)
            self._data[session_id] = {"history": history, "updated": now}
            self._write()

    def pop(self, session_id: str) -> None:
        with self._lock:
            if self._data.pop(session_id, None) is not None:
                self._write()
