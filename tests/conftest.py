"""테스트는 실제 수집 DB 대신 임시 DB + 고정 샘플 데이터를 사용한다."""
import os
import tempfile
from datetime import timedelta
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ["EGEN_DB_PATH"] = str(Path(_tmp) / "test.db")
# 안전 필터가 실제 정답 폴더 대신 빈 폴더를 읽게 한다 (필요한 테스트만 따로 채움)
os.environ["LABELS_DIR"] = str(Path(_tmp) / "labels")
# 실제 저장 모델 대신 없는 폴더 → 수용 확률이 필요한 테스트는 직접 바꿔 끼운다
os.environ["FULL_RISK_MODEL_DIR"] = str(Path(_tmp) / "no_model")
os.environ["ACCEPTANCE_REFRESH"] = "0"
os.environ["SESSIONS_PATH"] = str(Path(_tmp) / "sessions.json")
os.environ["APP_API_KEY"] = ""     # .env 값보다 먼저 비워 둔다 (키 검사는 test_server_security 에서만 켠다)
# 카카오 길찾기 키도 비운다: load_dotenv 는 이미 있는 환경변수를 덮지 않으므로 키가 있는 PC 에서도 실제 API 를 안 부른다
os.environ["KAKAO_REST_API_KEY"] = ""
# 계약 테스트는 LLM 없이도 같은 결과가 나와야 하므로 규칙 기반으로 고정 (LLM 품질은 별도 평가)
os.environ.setdefault("TRIAGE_BACKEND", "rule")

import pytest  # noqa: E402

from egen import store  # noqa: E402


@pytest.fixture(autouse=True)
def block_kakao_network(monkeypatch):
    """안전망: 실제 카카오 호스트로 나가는 requests 를 막고, 시도가 있었으면 테스트를 실패시킨다."""
    import requests.adapters
    from urllib.parse import urlparse

    hits = []
    send = requests.adapters.HTTPAdapter.send

    def guarded(self, request, *args, **kwargs):
        if "kakaomobility" in (urlparse(request.url).hostname or ""):
            hits.append(request.url)
            raise RuntimeError("테스트에서 실제 카카오 API 호출 금지")
        return send(self, request, *args, **kwargs)

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", guarded)
    yield
    assert not hits, f"실제 카카오 API 호출 시도: {hits}"


def _egen_dtm(dt) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


@pytest.fixture(autouse=True)
def sample_db():
    path = store.db_path()
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)

    now = store.now_kst()
    seen = store.iso(now)
    with store.connect() as conn:
        store.save_hospitals(conn, [
            {"hpid": "A1100010", "dutyName": "삼성서울병원", "dutyAddr": "서울특별시 강남구 일원로 81",
             "dutyTel1": "02-3410-2114", "dutyTel3": "02-3410-2114", "wgs84Lat": "37.4885", "wgs84Lon": "127.0867"},
            {"hpid": "A1100015", "dutyName": "강남세브란스병원", "dutyTel1": "02-2019-3114",
             "wgs84Lat": "37.4926", "wgs84Lon": "127.0462"},
            {"hpid": "A1100043", "dutyName": "강동경희대학교병원", "dutyTel1": "02-440-7114",
             "wgs84Lat": "37.5534", "wgs84Lon": "127.1574"},
        ], seen)
        store.save_bed_snapshots(conn, [
            {"hpid": "A1100010", "hvidate": _egen_dtm(now - timedelta(minutes=3)), "hvec": "5"},
            {"hpid": "A1100015", "hvidate": _egen_dtm(now - timedelta(minutes=12)), "hvec": "-2"},  # 과밀
            {"hpid": "A1100043", "hvidate": _egen_dtm(now - timedelta(minutes=1)), "hvec": "2"},
        ], seen)
        store.save_messages(conn, [
            {"hpid": "A1100010", "symBlkMsgTyp": "중증", "symTypCod": "Y0042", "symTypCodMag": "대동맥응급(복부)",
             "trtPrtCodMag": "외과", "symBlkMsg": "의료진 부족",
             "symBlkSttDtm": _egen_dtm(now - timedelta(hours=1)), "symBlkEndDtm": _egen_dtm(now + timedelta(days=1))},
            {"hpid": "A1100010", "symBlkMsgTyp": "중증", "symTypCod": "Y0131", "symTypCodMag": "수족지접합",
             "trtPrtCodMag": "정형외과", "symBlkMsg": "의료진 부족",
             "symBlkSttDtm": _egen_dtm(now - timedelta(hours=1)), "symBlkEndDtm": _egen_dtm(now + timedelta(days=1))},
            {"hpid": "A1100010", "symBlkMsgTyp": "응급", "symTypCod": "Y000", "symTypCodMag": "응급실",
             "symBlkMsg": "종료된 메시지",
             "symBlkSttDtm": _egen_dtm(now - timedelta(days=2)), "symBlkEndDtm": _egen_dtm(now - timedelta(days=1))},
        ], seen)
        store.log_run(conn, seen, "messages", ok=True)
    yield
