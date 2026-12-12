"""앱 ↔ 서버 연결부 (규칙 ①). 알고리즘은 algorithm 패키지의 함수만 호출한다.

실행: uvicorn server.main:app --host 0.0.0.0 --port 8000 --reload
문서: http://127.0.0.1:8000/docs

설정 (.env 또는 환경 변수)
- APP_API_KEY: 설정하면 /v1/* 요청에 X-API-Key 헤더가 같아야 한다 (틀리면 401). 비우면 검사하지 않는다 (내 PC 개발용).
  외부 주소(ngrok)로 열 때는 반드시 설정한다. scripts/run_public.ps1 은 없으면 시작하지 않는다.
- CORS_ORIGINS: 브라우저에서 부를 수 있는 출처 (쉼표로 구분). 기본은 localhost·127.0.0.1 만.
  폰 앱(네이티브)은 CORS 와 상관없다. 웹으로 띄운 앱 주소만 넣는다.
  웹앱(app/)은 파일로 직접 열면(file://) 출처가 null 이라 막힌다. app 폴더에서 python -m http.server 5500 으로 띄운다.
- SESSIONS_PATH: 되묻기 세션 파일 (기본 data/sessions.json, server.sessions)
- WEB_DIR: 웹앱(A 담당) 폴더. 기본은 저장소의 app/. 있으면 /app/ 으로 내보내고 / 는 /app/ 으로 보낸다.
  폰에서 ngrok 주소 하나로 화면과 API 를 같이 쓰게 하려는 것 (같은 출처라 CORS 없음, HTTPS 라 위치·음성 사용 가능).
  화면 파일은 키 없이 열리고, /v1/* 는 그대로 API 키가 필요하다.
"""
import logging
import os
import threading
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

import algorithm
from algorithm import acceptance
from contracts.schemas import (
    ErrorResponse,
    HospitalDetail,
    RecommendationRequest,
    RecommendationResponse,
    TriageRequest,
    TriageResponse,
    TriageStatus,
)
from server.sessions import SessionStore

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

KST = timezone(timedelta(hours=9))
log = logging.getLogger("server")

@asynccontextmanager
async def lifespan(_: FastAPI):
    # 수용 확률을 백그라운드에서 미리 계산 (새 병상 수집 뒤 첫 요청이 몇 초 기다리지 않게). 끄기: ACCEPTANCE_REFRESH=0
    if not os.getenv("APP_API_KEY"):
        log.warning("APP_API_KEY 가 없어 API 키를 검사하지 않습니다. 외부 주소로 열지 마세요.")
    if os.getenv("ACCEPTANCE_REFRESH", "1") != "0":
        acceptance.start_refresher()
    if os.getenv("WARMUP", "1") != "0":
        _start_warmup()
    yield


def _start_warmup() -> threading.Thread:
    """첫 추천이 느리지 않게 서버가 켜질 때 미리 준비해 둔다 (백그라운드, 서버 시작은 막지 않음). 끄기: WARMUP=0
    - 병원 메시지 해석표(엑셀) 읽기: 약 3~4초
    - 증상 분석 LLM 을 GPU에 올리기: 약 4초. 서버가 켜져 있는 동안 20분마다 다시 불러 내려가지 않게 한다
      (Ollama 는 30분 동안 안 쓰면 모델을 내려서, 한참 뒤 첫 요청이 다시 느려지기 때문)."""
    from algorithm import safety_filter, triage

    def run():
        try:
            safety_filter.answers()
        except Exception:
            log.warning("메시지 해석표 미리 읽기 실패", exc_info=True)
        stop = threading.Event()
        while True:
            triage.warm_up_llm()
            if stop.wait(20 * 60):
                break

    thread = threading.Thread(target=run, name="warmup", daemon=True)
    thread.start()
    return thread


app = FastAPI(title="Emergency-AI API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"],
    # ngrok-skip-browser-warning: 웹앱이 ngrok 무료 도메인의 안내 페이지를 건너뛰려고 붙이는 헤더
    allow_headers=["Content-Type", "X-API-Key", "ngrok-skip-browser-warning"],
)

ERROR_RESPONSES = {400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}, 404: {"model": ErrorResponse},
                   422: {"model": ErrorResponse}, 500: {"model": ErrorResponse},
                   503: {"model": ErrorResponse}}

_sessions = SessionStore()


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@app.exception_handler(ApiError)
async def _api_error(_: Request, exc: ApiError):
    return _error(exc.status, exc.code, exc.message)


@app.exception_handler(algorithm.DataUnavailableError)
async def _data_unavailable(_: Request, exc: algorithm.DataUnavailableError):
    return _error(503, "DATA_UNAVAILABLE", str(exc))


@app.exception_handler(RequestValidationError)
async def _validation_error(_: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    field = ".".join(str(p) for p in first["loc"][1:])
    return _error(422, "VALIDATION_ERROR", f"{field}: {first['msg']}")


@app.exception_handler(StarletteHTTPException)
async def _http_error(_: Request, exc: StarletteHTTPException):
    return _error(exc.status_code, "HTTP_ERROR", str(exc.detail))


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception):
    log.exception("unhandled error")
    return _error(500, "INTERNAL_ERROR", "서버 내부 오류")


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Security(_api_key_header)) -> None:
    expected = os.getenv("APP_API_KEY")
    if expected and not (key and secrets.compare_digest(key.encode(), expected.encode())):
        raise ApiError(401, "UNAUTHORIZED", "API 키가 없거나 틀립니다 (X-API-Key 헤더).")


v1 = APIRouter(dependencies=[Depends(require_api_key)])


@app.get("/health")
def health():
    return {"status": "ok"}


@v1.post("/v1/triage", response_model=TriageResponse, responses=ERROR_RESPONSES)
def triage(req: TriageRequest):
    if req.session_id is None:
        session_id = uuid.uuid4().hex
        history: list[str] = []
    elif (saved := _sessions.get(req.session_id)) is not None:
        session_id = req.session_id
        history = saved
    else:
        raise ApiError(404, "SESSION_NOT_FOUND", "세션이 만료되었거나 존재하지 않습니다. session_id 없이 다시 시작하세요.")

    result = algorithm.analyze_symptoms(req.text, req.age, list(history))

    if result.status == TriageStatus.need_more_info:
        _sessions.set(session_id, history + [req.text])
    else:
        _sessions.pop(session_id)

    return TriageResponse(**result.model_dump(), session_id=session_id)


@v1.post("/v1/recommendations", response_model=RecommendationResponse, responses=ERROR_RESPONSES)
def recommendations(req: RecommendationRequest):
    result = algorithm.rank_hospitals(req.lat, req.lon, req.ktas, req.departments, req.conditions, req.limit,
                                      age=req.age, patient_conditions=req.patient_conditions)
    return RecommendationResponse(**result.model_dump(), generated_at=datetime.now(KST))


@v1.get("/v1/hospitals/{hpid}", response_model=HospitalDetail, responses=ERROR_RESPONSES)
def hospital(hpid: str):
    detail = algorithm.get_hospital(hpid)
    if detail is None:
        raise ApiError(404, "HOSPITAL_NOT_FOUND", f"병원을 찾을 수 없습니다: {hpid}")
    return detail


app.include_router(v1)


@app.middleware("http")
async def _web_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/app"):
        # 휴대폰이 예전 app.js 를 계속 쓰지 않게: 매번 서버에 바뀌었는지 물어보게 한다(ETag 로 확인, 안 바뀌면 304)
        response.headers["Cache-Control"] = "no-cache"
        # 이 사이트 자신에게 마이크 사용을 명시적으로 허용
        response.headers["Permissions-Policy"] = "microphone=(self)"
    return response


def mount_web(target: FastAPI, folder: Path) -> bool:
    """웹앱 폴더를 /app/ 으로 내보낸다. index.html 이 없으면 아무것도 하지 않는다."""
    if not (folder / "index.html").is_file():
        return False
    target.mount("/app", StaticFiles(directory=folder, html=True), name="web")
    target.add_api_route("/", lambda: RedirectResponse("/app/"), include_in_schema=False)
    return True


WEB_DIR = Path(os.getenv("WEB_DIR") or Path(__file__).resolve().parent.parent / "app")
if not mount_web(app, WEB_DIR):
    log.info("웹앱 폴더가 없어 /app 을 열지 않습니다: %s", WEB_DIR)
