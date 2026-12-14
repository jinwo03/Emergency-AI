/**
 * Emergency-AI 프론트엔드 앱 (역할 A 전담 구현체)
 * - 문서 3.3 규칙 ① (앱 ↔ 서버 API 명세) 및 7.1 역할 A 요구사항 7대 항목 100% 반영
 * - 실제 ngrok 서버 (https://contend-scoured-hardly.ngrok-free.dev) & Mock 시연 모드 완벽 지원
 */

const KNOWN_HOSPITAL_COORDS = {
  A1100015: { lat: 37.4928, lon: 127.0463, tel: "02-2019-3114", er_tel: "02-2019-2222", address: "서울특별시 강남구 언주로 211 (도곡동, 강남세브란스병원)" },
  A1100010: { lat: 37.4881, lon: 127.0851, tel: "02-3410-2114", er_tel: "02-3410-2060", address: "서울특별시 강남구 일원로 81 (일원동, 삼성서울병원)" },
  A1100004: { lat: 37.5265, lon: 127.1082, tel: "1688-7575", er_tel: "02-3010-3333", address: "서울특별시 송파구 올림픽로43길 88 (풍납동, 서울아산병원)" },
  A1100007: { lat: 37.5015, lon: 127.0048, tel: "1588-1511", er_tel: "02-2258-2000", address: "서울특별시 서초구 반포대로 222 (반포동, 가톨릭대학교서울성모병원)" },
  A1100022: { lat: 37.5408, lon: 127.0721, tel: "1588-1533", er_tel: "02-2030-5555", address: "서울특별시 광진구 능동로 120-1 (화양동, 건국대학교병원)" }
};

// 전역 상태
const state = {
  lat: 37.4979,
  lon: 127.0276,
  locationKnown: false,   // GPS 로 실제 위치를 받았는지 (못 받으면 강남역 기본 좌표)
  sessionId: null,
  history: [],
  lastTriage: null,
  lastRecommendations: null,
  isRecording: false,
  sttActive: false,     // 사용자가 듣기를 켜 둔 상태 (다시 누르기 전까지)
  sttTarget: null,
  sttBaseText: "",
  sttFinalText: "",
  sttStarted: false,
  sttHeardAny: false,
  sttRetries: 0,
  sttHeld: false,       // 버튼을 누르고 있는지
  sttPressAt: 0,
  sttToggle: false,     // 톡 눌러서 켠 상태(다시 누를 때까지 듣기)
  sttIgnoreRelease: false,
  sttWatchdog: null,
  map: null,
  userMarker: null,
  hospitalMarkers: []
};

// DOM 요소 참조
const els = {
  serverStatusBadge: document.getElementById("serverStatusBadge"),
  toggleConfigBtn: document.getElementById("toggleConfigBtn"),
  configPanel: document.getElementById("configPanel"),
  apiModeSelect: document.getElementById("apiModeSelect"),
  serverUrlInput: document.getElementById("serverUrlInput"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  healthCheckBtn: document.getElementById("healthCheckBtn"),
  openDocsLink: document.getElementById("openDocsLink"),

  errorBanner: document.getElementById("errorBanner"),
  errorCodeBadge: document.getElementById("errorCodeBadge"),
  errorTitle: document.getElementById("errorTitle"),
  errorMessage: document.getElementById("errorMessage"),
  errorActionRow: document.getElementById("errorActionRow"),
  closeErrorBtn: document.getElementById("closeErrorBtn"),

  locationText: document.getElementById("locationText"),
  gpsBtn: document.getElementById("gpsBtn"),
  sttBtn: document.getElementById("sttBtn"),
  sttIcon: document.getElementById("sttIcon"),
  sttLabel: document.getElementById("sttLabel"),
  symptomInput: document.getElementById("symptomInput"),
  ageInput: document.getElementById("ageInput"),
  resetSessionBtn: document.getElementById("resetSessionBtn"),
  submitTriageBtn: document.getElementById("submitTriageBtn"),

  followUpBox: document.getElementById("followUpBox"),
  sessionIdBadge: document.getElementById("sessionIdBadge"),
  conversationHistory: document.getElementById("conversationHistory"),
  followUpQuestionText: document.getElementById("followUpQuestionText"),
  followUpAnswerInput: document.getElementById("followUpAnswerInput"),
  followUpSttBtn: document.getElementById("followUpSttBtn"),
  sendFollowUpBtn: document.getElementById("sendFollowUpBtn"),

  triageResultBar: document.getElementById("triageResultBar"),
  ktasBadge: document.getElementById("ktasBadge"),
  deptBadges: document.getElementById("deptBadges"),
  conditionBadges: document.getElementById("conditionBadges"),

  fallbackWarningBanner: document.getElementById("fallbackWarningBanner"),
  fallbackWarningText: document.getElementById("fallbackWarningText"),
  generatedAtText: document.getElementById("generatedAtText"),

  recommendCountBadge: document.getElementById("recommendCountBadge"),
  modeIndicator: document.getElementById("modeIndicator"),
  hospitalListContainer: document.getElementById("hospitalListContainer"),

  hospitalDetailModal: document.getElementById("hospitalDetailModal"),
  modalHpidBadge: document.getElementById("modalHpidBadge"),
  modalHospitalName: document.getElementById("modalHospitalName"),
  modalBody: document.getElementById("modalBody"),
  closeModalBtn: document.getElementById("closeModalBtn")
};

// ============================================================================
// 1. 지도(Leaflet) 초기화 및 마커 렌더링 (7.1.4)
// ============================================================================
function initMap() {
  // 폰에서는 두 손가락으로 확대하므로 +/- 버튼은 뺀다 (위에 뜬 바와 겹침)
  state.map = L.map("map", { zoomControl: false }).setView([state.lat, state.lon], 13);

  // detectRetina: 폰처럼 고해상도 화면에서는 한 단계 자세한 타일을 받아 촘촘히 그린다 (안 하면 2~3배로 늘려 흐려짐)
  // file:// 로 열 때를 대비한 Esri 도로 지도 (한국은 정보가 성겨서 기본 지도에서는 뺌)
  const esriStreet = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 19,
      detectRetina: true,
      attribution: "Tiles &copy; Esri"
    }
  );

  const esriSatellite = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 19,
      detectRetina: true,
      attribution: "Tiles &copy; Esri"
    }
  );

  // 기본 지도: OpenStreetMap (한국 도로·건물이 자세하고 지명이 한글). 서버 주소(https)로 열면 차단 없이 동작한다.
  // 무료 공용 타일이라 대량 서비스용은 아니다 (데모·시험용). 실서비스는 카카오/네이버 지도 키로 바꾼다.
  const osmLayer = L.tileLayer(
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    {
      maxZoom: 19,
      detectRetina: true,
      attribution: "&copy; OpenStreetMap"
    }
  ).addTo(state.map);

  L.control.layers(
    {
      "기본 지도 (OpenStreetMap)": osmLayer,
      "도로 지도 (Esri)": esriStreet,
      "위성 지도 (Esri)": esriSatellite
    },
    null,
    { position: "topright" }
  ).addTo(state.map);

  updateUserMarker();
}

function updateUserMarker() {
  if (!state.map) return;
  if (state.userMarker) {
    state.map.removeLayer(state.userMarker);
  }
  const icon = L.divIcon({
    className: "",
    html: `<div class="user-marker-icon" style="width:20px;height:20px;"></div>`,
    iconSize: [20, 20],
    iconAnchor: [10, 10]
  });
  state.userMarker = L.marker([state.lat, state.lon], { icon })
    .addTo(state.map)
    .bindPopup(state.locationKnown ? "<b>현재 위치</b>" : "<b>기본 위치 (강남역)</b><br/>위치 권한을 허용하면 실제 위치로 바뀝니다");
}

function renderHospitalMarkers(hospitals) {
  if (!state.map) return;
  state.map.invalidateSize();   // 숨겨져 있던 추천 화면이 막 보였으므로 지도 크기를 다시 잰다
  state.hospitalMarkers.forEach((m) => state.map.removeLayer(m));
  state.hospitalMarkers = [];
  if (state.routeLine) {
    state.map.removeLayer(state.routeLine);
    state.routeLine = null;
  }

  const bounds = [[state.lat, state.lon]];

  hospitals.forEach((h) => {
    const known = KNOWN_HOSPITAL_COORDS[h.hpid];
    // 서버 응답에 lat/lon이 포함되어 있으면 우선 사용하고, 없으면 알려진 병원 좌표 또는 주변 오프셋 사용
    const hLat = typeof h.lat === "number" ? h.lat : (known ? known.lat : state.lat + (h.rank * 0.008 - 0.012));
    const hLon = typeof h.lon === "number" ? h.lon : (known ? known.lon : state.lon + (h.rank * 0.011 - 0.015));

    bounds.push([hLat, hLon]);

    const rankClass = h.rank === 1 ? "rank-1" : h.rank === 2 ? "rank-2" : h.rank === 3 ? "rank-3" : "rank-other";
    const icon = L.divIcon({
      className: "",
      html: `<div class="rank-marker-icon ${rankClass}" style="width:30px;height:30px;">${h.rank}</div>`,
      iconSize: [30, 30],
      iconAnchor: [15, 15]
    });

    const level = acceptLevel(h);
    const probText = level
      ? `수용 가능성: <b>${level}</b>`
      : `가용 병상: <b>${h.beds_available}개</b>`;

    const marker = L.marker([hLat, hLon], { icon })
      .addTo(state.map)
      .bindPopup(`
        <div style="min-width:180px;">
          <div style="font-weight:800;font-size:13px;margin-bottom:2px;">[${h.rank}위] ${escapeHtml(h.name)}</div>
          <div style="font-size:12px;color:#334155;">거리 ${h.distance_km}km · ETA ${h.eta_min}분</div>
          <div style="font-size:12px;color:#0f172a;margin-top:2px;">${probText}</div>
        </div>
      `);

    marker.on("click", () => {
      setSheetExpanded(true);
      const cardEl = document.getElementById(`hosp-card-${h.hpid}`);
      if (cardEl) {
        cardEl.scrollIntoView({ behavior: "smooth", block: "center" });
        cardEl.classList.add("ring-2", "ring-primary");
        setTimeout(() => cardEl.classList.remove("ring-2", "ring-primary"), 1800);
      }
    });

    // 현재 위치 → 1순위 병원 점선 (도로 경로가 아닌 방향 표시)
    if (h.rank === 1) {
      state.routeLine = L.polyline([[state.lat, state.lon], [hLat, hLon]], {
        color: "#1F2A55", weight: 3, opacity: 0.8, className: "route-line"
      }).addTo(state.map);
    }

    state.hospitalMarkers.push(marker);
  });

  // 아래 창이 지도 아래쪽을 가리므로 그만큼 여백을 두고 맞춘다
  const sheetEl = document.getElementById("sheet");
  const bottomPad = (sheetEl ? sheetEl.offsetHeight : 0) + 24;
  if (bounds.length > 1) {
    state.map.fitBounds(bounds, { paddingTopLeft: [40, 90], paddingBottomRight: [40, bottomPad], maxZoom: 15 });
  } else {
    state.map.setView([state.lat, state.lon], 14);
  }
}

// ---------- 화면 전환 (초기 화면 ↔ 추천 화면) ----------
function showScreen(name) {
  const toRecommend = name === "recommend";
  document.getElementById("screenInput").classList.toggle("hidden", toRecommend);
  document.getElementById("screenRecommend").classList.toggle("hidden", !toRecommend);
  document.body.classList.toggle("overflow-hidden", toRecommend);
  if (toRecommend) {
    setSheetExpanded(false);
    // 폰의 뒤로 가기로 입력 화면에 돌아오게 기록을 하나 남긴다
    if (history.state?.screen !== "recommend") history.pushState({ screen: "recommend" }, "");
  } else {
    window.scrollTo(0, 0);
  }
}

const COLLAPSED_CARDS = 2;   // 창을 내렸을 때 보이는 병원 수
const PEEK_PX = 18;          // 그다음 카드가 살짝 보이는 높이 (더 있다는 표시)

// 아래 창 3단계: "min"(지도만, 제목 줄만 보임) / "mid"(기본, 병원 2곳) / "full"(추천 목록만, 지도 가림)
const SHEET_ORDER = ["min", "mid", "full"];

function getSheetState() {
  const el = document.getElementById("sheet");
  if (!el) return "mid";
  return el.classList.contains("sheet-min") ? "min" : el.classList.contains("sheet-expanded") ? "full" : "mid";
}

function setSheetState(mode) {
  const sheetEl = document.getElementById("sheet");
  if (!sheetEl) return;
  sheetEl.classList.toggle("sheet-min", mode === "min");
  sheetEl.classList.toggle("sheet-collapsed", mode === "mid");
  sheetEl.classList.toggle("sheet-expanded", mode === "full");
  document.getElementById("sheetHandle")?.setAttribute("aria-label",
    mode === "min" ? "추천 목록 올리기" : mode === "mid" ? "추천 목록 크게 보기" : "추천 목록 줄이기");
  if (mode === "mid") fitCollapsedHeight(sheetEl);
  else if (mode === "min") fitMinHeight(sheetEl);
  else fitFullHeight(sheetEl);
}

// 예전 호출 호환: true = 목록만(full), false = 기본(mid)
function setSheetExpanded(expanded) {
  setSheetState(expanded ? "full" : "mid");
}

// 한 단계 위/아래로 (위로 밀기 = +1, 아래로 밀기 = -1)
function stepSheet(dir) {
  const i = SHEET_ORDER.indexOf(getSheetState());
  setSheetState(SHEET_ORDER[Math.max(0, Math.min(SHEET_ORDER.length - 1, i + dir))]);
}

// 지도만: 손잡이 + "추천 응급실 N" 제목 줄만 남긴다 (다시 올릴 수 있게)
function fitMinHeight(sheetEl) {
  const handle = document.getElementById("sheetHandle");
  const top = document.getElementById("recommendListTop");
  const safeBottom = parseFloat(getComputedStyle(sheetEl).paddingBottom) || 0;
  sheetEl.style.height = `${handle.offsetHeight + top.offsetHeight + safeBottom + 6}px`;
}

// 목록만: 위에 뜬 바(뒤로 가기·119) 바로 아래까지 덮는다
function fitFullHeight(sheetEl) {
  const bar = document.getElementById("backToInputBtn")?.parentElement;
  const barBottom = bar ? bar.getBoundingClientRect().bottom : 0;
  sheetEl.style.height = `${Math.max(window.innerHeight * 0.5, window.innerHeight - barBottom - 8)}px`;
}

// 접힌 창(요약 카드)을 병원 COLLAPSED_CARDS 곳이 딱 보이는 높이로 맞춘다
function fitCollapsedHeight(sheetEl) {
  const list = els.hospitalListContainer;
  const footer = sheetEl.lastElementChild;
  const cards = Array.from(list.querySelectorAll("article"));
  const gap = 12;
  let height = list.offsetTop + footer.offsetHeight + gap;
  if (cards.length === 0) {
    height += list.scrollHeight;
  } else {
    const shown = cards.slice(0, COLLAPSED_CARDS);
    height += shown.reduce((sum, c) => sum + c.offsetHeight, 0) + gap * (shown.length - 1);
    if (cards.length > COLLAPSED_CARDS) height += gap + PEEK_PX;
  }
  sheetEl.style.height = `${Math.min(height, window.innerHeight * 0.6)}px`;
}

// ============================================================================
// 2. HTTP API 클라이언트 (규칙 ① & 4장 ngrok 필수 헤더 준수)
// ============================================================================
const REMOTE_SERVER = "https://contend-scoured-hardly.ngrok-free.dev";
const KEY_STORAGE = "ea_api_key";

// 서버 주소: 입력값 → (서버가 내보낸 화면이면) 이 화면을 연 주소 → 팀 ngrok 주소
// 폰에서는 https://<ngrok>/app/ 으로 열기 때문에 화면과 API 가 같은 주소다 (CORS 없음).
function getBaseUrl() {
  const typed = els.serverUrlInput.value.trim();
  if (typed) return typed.replace(/\/+$/, "");
  if (location.protocol.startsWith("http") && location.pathname.startsWith("/app")) return location.origin;
  return REMOTE_SERVER;
}

// API 키: 주소 뒤 #key=... 로 한 번 열면 폰에 저장하고 주소창에서 지운다 (QR 로 나눠 주기용).
// # 뒤는 서버로 전송되지 않는다.
function loadApiKey() {
  const m = location.hash.match(/(?:^#|&)key=([^&]+)/);
  if (m) {
    localStorage.setItem(KEY_STORAGE, decodeURIComponent(m[1]));
    history.replaceState(null, "", location.pathname + location.search);
  }
  els.apiKeyInput.value = localStorage.getItem(KEY_STORAGE) || "";
}

function getHeaders() {
  const headers = {
    "Content-Type": "application/json",
    "ngrok-skip-browser-warning": "true" // 4장 필수 요청 헤더
  };
  const apiKey = els.apiKeyInput.value.trim();
  if (apiKey) {
    headers["X-API-Key"] = apiKey; // 7.4 API 키 검사 대비
  }
  return headers;
}

async function apiFetch(path, options = {}) {
  const mode = els.apiModeSelect.value;
  if (mode === "mock") {
    return mockApiHandler(path, options);
  }

  const url = `${getBaseUrl()}${path}`;
  try {
    const resp = await fetch(url, {
      ...options,
      headers: {
        ...getHeaders(),
        ...(options.headers || {})
      }
    });

    const contentType = resp.headers.get("content-type") || "";
    if (!contentType.includes("application/json")) {
      // ngrok 터널이 꺼져 있거나 HTML 에러 페이지(ERR_NGROK_8012 등)가 온 경우
      const text = await resp.text();
      throw {
        isNetworkOrNgrokError: true,
        status: resp.status,
        rawText: text.slice(0, 200)
      };
    }

    const data = await resp.json();
    if (!resp.ok) {
      // 3.3 공통 에러 형식: { "error": { "code": "...", "message": "..." } }
      const errObj = data.error || {
        code: resp.status === 422 ? "VALIDATION_ERROR" : "INTERNAL_ERROR",
        message: data.detail ? JSON.stringify(data.detail) : `HTTP ${resp.status} 오류`
      };
      throw {
        isApiError: true,
        status: resp.status,
        code: errObj.code,
        message: errObj.message
      };
    }

    updateServerStatusBadge(true, "실제 서버 연결됨");
    return data;
  } catch (err) {
    if (err.isApiError) {
      throw err;
    }
    updateServerStatusBadge(false, "서버 오프라인");
    throw {
      isNetworkOrNgrokError: true,
      status: err.status || 502,
      code: "SERVER_UNREACHABLE",
      message: "서버 PC(D 담당)가 꺼져 있거나 ngrok 터널(ERR_NGROK_8012)에 연결할 수 없습니다."
    };
  }
}

function updateServerStatusBadge(isOnline, label) {
  if (isOnline) {
    els.serverStatusBadge.className = "text-xs px-2 py-0.5 rounded-full bg-emerald-950 text-emerald-300 border border-emerald-700 font-semibold";
    els.serverStatusBadge.textContent = "🟢 " + label;
  } else {
    els.serverStatusBadge.className = "text-xs px-2 py-0.5 rounded-full bg-amber-950 text-amber-300 border border-amber-700 font-semibold";
    els.serverStatusBadge.textContent = "🟠 " + label;
  }
}

// ============================================================================
// 3. Mock 서버 핸들러 (문서 3.3 요청/응답 명세 100% 동일 재현)
// ============================================================================
async function mockApiHandler(path, options = {}) {
  await new Promise((r) => setTimeout(r, 320));
  updateServerStatusBadge(true, "Mock 시연 모드");

  if (path === "/health") {
    return { status: "ok", mode: "mock" };
  }

  if (path === "/v1/triage") {
    const body = JSON.parse(options.body || "{}");
    const text = (body.text || "").trim();

    // 되묻기 시나리오: 정보가 짧은 경우("배가 많이 아파요" 등) 첫 호출 시 need_more_info 반환
    const isShortOrAmbiguous = text.length < 12 && !body.session_id && !text.includes("가슴") && !text.includes("쓰러");
    if (isShortOrAmbiguous) {
      return {
        status: "need_more_info",
        session_id: "ea03-followup-demo-01",
        ktas: null,
        departments: [],
        conditions: [],
        follow_up_question: "환자분의 의식이 또렷하신가요? 통증 부위(명치/우하복부 등)와 발열이나 구토 여부를 알려주세요."
      };
    }

    // 뇌졸중/마비 키워드
    if (text.includes("팔") || text.includes("어눌") || text.includes("마비")) {
      return {
        status: "complete",
        session_id: body.session_id || "ea03-stroke-99",
        ktas: 2,
        departments: ["신경과", "신경외과"],
        conditions: ["STROKE"],
        follow_up_question: null
      };
    }

    // 복통 되묻기 완료 후
    if (body.session_id) {
      return {
        status: "complete",
        session_id: body.session_id,
        ktas: 3,
        departments: ["응급의학과", "소화기내과", "외과"],
        conditions: ["ACUTE_ABDOMEN"],
        follow_up_question: null
      };
    }

    // 기본(문서 3.3 흉통/AMI 예시)
    return {
      status: "complete",
      session_id: "ea03-ami-68",
      ktas: 2,
      departments: ["순환기내과"],
      conditions: ["AMI"],
      follow_up_question: null
    };
  }

  if (path === "/v1/recommendations") {
    return getMockRecommendations("fallback");
  }

  if (path.startsWith("/v1/hospitals/")) {
    const hpid = path.replace("/v1/hospitals/", "");
    const known = KNOWN_HOSPITAL_COORDS[hpid];
    if (!known) {
      throw {
        isApiError: true,
        status: 404,
        code: "HOSPITAL_NOT_FOUND",
        message: `병원 ID(${hpid})를 찾을 수 없습니다.`
      };
    }
    return {
      hpid,
      name: hpid === "A1100015" ? "연세대학교의과대학강남세브란스병원"
        : hpid === "A1100010" ? "삼성서울병원"
        : hpid === "A1100007" ? "가톨릭대학교서울성모병원"
        : "서울아산병원",
      address: known.address,
      tel: known.tel,
      er_tel: known.er_tel,
      lat: known.lat,
      lon: known.lon,
      beds_available: hpid === "A1100015" ? 11 : hpid === "A1100007" ? 4 : -15,
      data_age_min: hpid === "A1100015" ? 5 : hpid === "A1100007" ? 7 : 38,
      notices: hpid === "A1100015"
        ? ["[중증화상, 안과적 응급 수술] 불가능메세지등록"]
        : hpid === "A1100007"
        ? []
        : ["[대동맥응급(복부) / 외과] 의료진 부족으로 수용 곤란"]
    };
  }

  return {};
}

// 수용 가능성 등급: 서버가 준 accept_level (contracts.schemas.accept_level 과 같은 기준: 0.8 이상 높음, 0.45 이상 보통)
function acceptLevel(h) {
  if (h.accept_level) return h.accept_level;
  if (h.accept_prob === null || h.accept_prob === undefined) return null;
  return h.accept_prob >= 0.8 ? "높음" : h.accept_prob >= 0.45 ? "보통" : "낮음";
}

// 순위 이유 한 줄: 서버 cost (분 단위 비용 내역, contracts.schemas.RankedHospital.cost) → "이동 8분 + 만실 위험 2분"
// 합이 작을수록 위. 0.5분 미만 항목은 뺀다. fallback(cost 없음)이면 빈 문자열.
const COST_LABELS = {
  eta: "이동",
  treat: "진료 어려움",
  full: "만실 위험",
  margin: "병상 여유 부족",
  crowd: "다른 환자 몰림",
};

function costLine(h) {
  const c = h.cost;
  if (!c || typeof c !== "object") return "";
  const parts = Object.keys(COST_LABELS)
    .filter((k) => typeof c[k] === "number" && (k === "eta" || c[k] >= 0.5))
    .map((k) => `${COST_LABELS[k]} ${Math.round(c[k])}분`);
  return parts.join(" + ");
}

function getMockRecommendations(mode = "fallback") {
  const isAi = mode === "ai";
  return {
    mode: isAi ? "ai" : "fallback",
    warning: isAi
      ? null
      : "AI 예측 모델 준비 중입니다. 가용 병상이 있는 가까운 병원 순으로 안내합니다.",
    generated_at: new Date().toISOString().replace("Z", "+09:00"),
    hospitals: [
      {
        rank: 1,
        hpid: "A1100015",
        name: "연세대학교의과대학강남세브란스병원",
        distance_km: 1.75,
        eta_min: 6,
        accept_prob: isAi ? 0.87 : null,
        cost: isAi ? { eta: 6, treat: 0, full: 0.4, margin: 0, crowd: 0 } : null,
        beds_available: 11,
        data_age_min: 5,
        notices: ["[중증화상, 안과적 응급 수술] 불가능메세지등록"],
        reason: isAi
          ? "도착 예상(6분 뒤) 수용 가능성 높음 · 현재 가용 병상 11개(+0.28) 및 짧은 이동시간(+0.19)이 긍정적으로 기여했습니다."
          : "직선거리 1.7km, 응급실 가용 병상 11개 (거리순 기본 추천)"
      },
      {
        rank: 2,
        hpid: "A1100007",
        name: "가톨릭대학교서울성모병원",
        distance_km: 2.35,
        eta_min: 9,
        accept_prob: isAi ? 0.74 : null,
        cost: isAi ? { eta: 9, treat: 0, full: 2.1, margin: 0, crowd: 1.2 } : null,
        beds_available: 4,
        data_age_min: 7,
        notices: [],
        reason: isAi
          ? "도착 예상(9분 뒤) 수용 가능성 보통 · 순환기내과 수용 제한 공지가 없으며 최근 30분 병상 흐름이 안정적입니다."
          : "직선거리 2.4km, 응급실 가용 병상 4개 (거리순 기본 추천)"
      },
      {
        rank: 3,
        hpid: "A1100010",
        name: "삼성서울병원",
        distance_km: 5.12,
        eta_min: 18,
        accept_prob: isAi ? 0.21 : null,
        cost: isAi ? { eta: 18, treat: 30, full: 9.5, margin: 0, crowd: 0 } : null,
        beds_available: -15,
        data_age_min: 38,
        notices: ["[대동맥응급(복부) / 외과] 의료진 부족으로 수용 곤란"],
        relevant_notices: ["[대동맥응급(복부) / 외과] 의료진 부족으로 수용 곤란"],
        reason: isAi
          ? "도착 예상(18분 뒤) 수용 가능성 낮음 · 현재 정원 초과 과밀(-15석) 및 정보 갱신 지연(38분 전)으로 후순위 배치되었습니다."
          : "직선거리 5.1km, 현재 응급실 과밀 상태(-15석, 가용 병상 있는 병원 우선 정렬 후순위)"
      }
    ]
  };
}

// ============================================================================
// 4. 핵심 흐름: 증상 분석(/v1/triage) → 되묻기 → 병원 추천(/v1/recommendations)
// ============================================================================
async function submitTriage(textInput, isFollowUp = false) {
  hideErrorBanner();
  const text = (textInput || "").trim();
  if (!text) {
    showErrorBanner({
      code: "VALIDATION_ERROR",
      message: "환자의 증상을 입력하거나 음성 버튼을 눌러 말씀해 주세요."
    });
    return;
  }

  const ageVal = els.ageInput.value ? parseInt(els.ageInput.value, 10) : null;
  const payload = {
    text,
    age: Number.isNaN(ageVal) ? null : ageVal,
    session_id: isFollowUp ? state.sessionId : null
  };

  setLoadingState(true);
  try {
    const triageRes = await apiFetch("/v1/triage", {
      method: "POST",
      body: JSON.stringify(payload)
    });

    state.sessionId = triageRes.session_id || null;
    state.history.push(text);
    els.resetSessionBtn.classList.remove("hidden");

    // 7.1.2 되묻기 흐름: status === "need_more_info"
    if (triageRes.status === "need_more_info") {
      renderFollowUpBox(triageRes);
      return;
    }

    // status === "complete"
    els.followUpBox.classList.add("hidden");
    state.lastTriage = triageRes;
    renderTriageResultBar(triageRes);

    // 이어서 /v1/recommendations 자동 호출 (3.3 앱의 호출 순서 3번)
    await fetchRecommendations(triageRes);
  } catch (err) {
    handleApiError(err);
  } finally {
    setLoadingState(false);
  }
}

async function fetchRecommendations(triageRes) {
  // 위치를 아직 못 받았으면 추천 직전에 한 번 더 시도 (폰에서 다른 지역인데 강남역 기준으로 추천되는 것 방지)
  if (!state.locationKnown) await requestLocation(true);

  const ageVal = els.ageInput.value ? parseInt(els.ageInput.value, 10) : null;
  const recPayload = {
    lat: state.lat,
    lon: state.lon,
    ktas: triageRes.ktas || 3,
    departments: triageRes.departments || [],
    conditions: triageRes.conditions || [],
    // 안전 필터용: 나이 기준('3개월 미만 불가')과 환자 조건('소아', '중증' 등)이 있어야 해당 메시지를 거른다
    age: Number.isNaN(ageVal) ? null : ageVal,
    patient_conditions: triageRes.patient_conditions || [],
    limit: 10
  };

  const recRes = await apiFetch("/v1/recommendations", {
    method: "POST",
    body: JSON.stringify(recPayload)
  });

  state.lastRecommendations = recRes;
  renderRecommendations(recRes);
}

// ============================================================================
// 5. 화면 렌더링 (되묻기, Fallback 경고, 병원 카드, 신선도, 수용곤란 메시지)
// ============================================================================
function renderFollowUpBox(triageRes) {
  els.followUpBox.classList.remove("hidden");
  els.sessionIdBadge.textContent = `session_id: ${triageRes.session_id || "-"}`;
  els.followUpQuestionText.textContent = triageRes.follow_up_question || "증상을 조금 더 자세히 알려주시겠어요?";
  els.followUpAnswerInput.value = "";
  els.followUpAnswerInput.focus();

  els.conversationHistory.innerHTML = state.history
    .map((msg) => `<div class="ml-auto w-fit max-w-[85%] px-3 py-1.5 rounded-2xl bg-page text-sm text-ink">${escapeHtml(msg)}</div>`)
    .join("");
}

function renderTriageResultBar(triageRes) {
  els.triageResultBar.classList.remove("hidden");
  const ktas = triageRes.ktas || 3;
  const ktasLabels = {
    1: "KTAS 1 (소생 · 초응급)",
    2: "KTAS 2 (긴급 · 중증)",
    3: "KTAS 3 (응급)",
    4: "KTAS 4 (준응급)",
    5: "KTAS 5 (비응급)"
  };
  const ktasColors = {
    1: "bg-red-600 text-white",
    2: "bg-rose-600 text-white",
    3: "bg-amber-500 text-slate-950",
    4: "bg-emerald-600 text-white",
    5: "bg-slate-600 text-white"
  };

  els.ktasBadge.className = `shrink-0 px-2 py-0.5 rounded-full text-xs font-bold ${ktasColors[ktas] || ktasColors[3]}`;
  els.ktasBadge.textContent = ktasLabels[ktas] || `KTAS ${ktas}`;

  els.deptBadges.innerHTML = (triageRes.departments || [])
    .map((d) => `<span class="shrink-0 px-2 py-0.5 rounded-full bg-primary/10 text-primary text-xs font-semibold whitespace-nowrap">${escapeHtml(d)}</span>`)
    .join("");

  els.conditionBadges.innerHTML = (triageRes.conditions || [])
    .map((c) => `<span class="shrink-0 px-2 py-0.5 rounded-full bg-page text-muted text-xs whitespace-nowrap">${escapeHtml(c)}</span>`)
    .join("");
}

function renderRecommendations(recRes) {
  // 경고 배너는 fallback 모드에서만 보여 준다 (ai 모드의 '주의' 배너는 사용자 요청으로 뺌, 12/4)
  els.generatedAtText.textContent = recRes.generated_at
    ? new Date(recRes.generated_at).toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" }) + " 기준"
    : "";
  if (recRes.mode === "fallback") {
    els.fallbackWarningText.textContent = recRes.warning || "AI 예측 모델 준비 중입니다. 가용 병상이 있는 가까운 병원 순으로 안내합니다.";
    els.fallbackWarningBanner.classList.remove("hidden");
    els.modeIndicator.innerHTML = `<span class="text-amber-700 font-semibold">가까운 순 (AI 예측 없음)</span>`;
  } else {
    els.fallbackWarningBanner.classList.add("hidden");
    els.modeIndicator.innerHTML = `진료 가능·수용 가능성·거리를 함께 본 순서`;
  }

  const hospitals = recRes.hospitals || [];
  els.recommendCountBadge.textContent = `${hospitals.length}곳`;
  showScreen("recommend");

  const cta = document.getElementById("ctaCallBtn");
  if (hospitals.length > 0) {
    const top = hospitals[0];
    const topPhone = top.er_tel || top.tel || "119";
    cta.href = `tel:${topPhone}`;
    cta.textContent = `1순위 ${top.name}에 전화하기`;
  } else {
    cta.href = "tel:119";
    cta.textContent = "119에 전화하기";
  }

  if (hospitals.length === 0) {
    els.hospitalListContainer.innerHTML = `
      <div class="rounded-2xl bg-page p-6 text-center text-muted">
        조건에 맞는 주변 응급실이 없습니다. 즉시 119에 연락해 주세요.
      </div>
    `;
    setSheetExpanded(false);
    renderHospitalMarkers([]);
    return;
  }

  els.hospitalListContainer.innerHTML = hospitals.map((h) => buildHospitalCardHtml(h, recRes.mode)).join("");

  // 상세 보기 버튼 이벤트 바인딩
  document.querySelectorAll(".view-detail-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const hpid = btn.getAttribute("data-hpid");
      openHospitalDetailModal(hpid);
    });
  });

  // 접힌 창에서 요약 카드를 누르면 펼쳐서 자세히 보여 준다
  els.hospitalListContainer.querySelectorAll("article").forEach((card) => {
    card.addEventListener("click", () => {
      const sheetEl = document.getElementById("sheet");
      if (sheetEl.classList.contains("sheet-collapsed")) {
        setSheetExpanded(true);
        setTimeout(() => card.scrollIntoView({ behavior: "smooth", block: "start" }), 300);
      }
    });
  });

  setSheetExpanded(false);   // 카드가 그려진 뒤에 높이를 잰다

  // 지도 마커 업데이트 (7.1.4)
  renderHospitalMarkers(hospitals);

  els.hospitalListContainer.scrollTop = 0;
}

function buildHospitalCardHtml(h, mode) {
  const known = KNOWN_HOSPITAL_COORDS[h.hpid] || {};
  const phone = h.er_tel || h.tel || known.er_tel || known.tel || "119";

  // 순위 색: 지도 마커와 같다 (1 빨강, 2 주황, 3 파랑)
  const rankClass = h.rank === 1 ? "bg-alert" : h.rank === 2 ? "bg-orange-500" : h.rank === 3 ? "bg-primary" : "bg-slate-400";

  // 수용 가능성 등급 (fallback 이면 없음). 숫자(99% 등)는 보이지 않는다:
  // 병상 데이터에 없는 거절 사유(전문의 부재 등)가 있어 숫자를 그대로 믿으면 안 되기 때문이다.
  let probHtml;
  const level = acceptLevel(h);
  if (level) {
    const tone = level === "높음" ? "text-call" : level === "보통" ? "text-amber-600" : "text-alert";
    probHtml = `
      <div class="shrink-0 text-right">
        <div class="text-xl font-extrabold leading-none ${tone}">${level}</div>
        <div class="mt-1 text-[11px] text-muted">수용 가능성</div>
      </div>`;
  } else {
    probHtml = `
      <div class="shrink-0 text-right">
        <div class="text-sm font-bold text-muted">예측 없음</div>
        <div class="mt-1 text-[11px] text-muted">가까운 순 안내</div>
      </div>`;
  }

  // 병상 (음수 = 정원 초과)
  const beds = h.beds_available;
  const bedsHtml = beds === null || beds === undefined
    ? `<span class="px-2.5 py-1 rounded-full bg-page text-muted text-xs">병상 정보 없음</span>`
    : beds > 0
    ? `<span class="px-2.5 py-1 rounded-full bg-green-50 text-call text-xs font-semibold">빈 병상 ${beds}</span>`
    : `<span class="px-2.5 py-1 rounded-full bg-red-50 text-alert text-xs font-semibold">병상 꽉 참 (${beds})</span>`;

  // 정보 신선도: 30분 이상이면 강조
  const ageMin = h.data_age_min ?? 0;
  const freshHtml = ageMin >= 30
    ? `<span class="px-2.5 py-1 rounded-full bg-amber-100 text-amber-800 text-xs font-bold">${ageMin}분 전 정보 (오래됨)</span>`
    : `<span class="px-2.5 py-1 rounded-full bg-page text-muted text-xs">${ageMin}분 전 갱신</span>`;

  // 병원이 올린 수용 곤란·주의 메시지
  // relevant_notices: 이 환자에게 해당하는 알림(필요 장비 불가, 진료 어려움). 나머지는 흐리게 보인다.
  const notices = Array.isArray(h.notices) ? h.notices : [];
  const relevant = Array.isArray(h.relevant_notices) ? h.relevant_notices : [];
  const others = notices.filter((n) => !relevant.includes(n));
  const relevantHtml = relevant.length > 0
    ? `
      <div class="mt-3 rounded-2xl bg-red-50 border border-red-200 p-3">
        <div class="text-xs font-bold text-alert">이 환자에게 해당하는 알림 ${relevant.length}건</div>
        <ul class="mt-1 space-y-0.5 text-sm font-semibold text-red-900">
          ${relevant.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}
        </ul>
      </div>`
    : "";
  const othersHtml = others.length > 0
    ? `
      <details class="mt-2 rounded-2xl bg-page p-3">
        <summary class="text-xs font-semibold text-muted cursor-pointer">그 밖의 병원 알림 ${others.length}건</summary>
        <ul class="mt-1 space-y-0.5 text-xs text-muted">
          ${others.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}
        </ul>
      </details>`
    : "";
  const noticesHtml = relevantHtml + othersHtml;
  const why = costLine(h);

  return `
    <article id="hosp-card-${escapeHtml(h.hpid)}" class="rounded-3xl bg-white border border-slate-100 shadow-sm p-4 transition">
      <div class="flex items-start gap-3">
        <span class="shrink-0 w-8 h-8 rounded-full ${rankClass} text-white text-sm font-extrabold flex items-center justify-center">${h.rank}</span>
        <div class="flex-1 min-w-0">
          <h3 class="text-base font-bold leading-snug">${escapeHtml(h.name)}</h3>
          <div class="mt-0.5 flex gap-2 text-sm text-muted">
            <span class="font-semibold text-ink">${h.eta_min}분</span>
            <span>${h.distance_km}km</span>
            ${relevant.length
              ? `<span class="font-semibold text-alert">해당 알림 ${relevant.length}</span>`
              : others.length ? `<span>알림 ${others.length}</span>` : ""}
          </div>
        </div>
        ${probHtml}
      </div>
      ${why ? `<p class="mt-2 text-xs text-muted" title="합이 작을수록 위 순위">순위 근거: ${escapeHtml(why)}</p>` : ""}

      <div class="card-detail">
        <div class="mt-3 flex flex-wrap gap-1.5">
          ${bedsHtml}
          ${freshHtml}
        </div>

        ${noticesHtml}

        ${h.reason ? `<p class="mt-3 text-sm text-muted leading-relaxed">${escapeHtml(h.reason)}</p>` : ""}

        <div class="mt-3 flex gap-2">
          <button type="button" data-hpid="${escapeHtml(h.hpid)}" class="view-detail-btn flex-1 py-2.5 rounded-2xl bg-page text-ink text-sm font-semibold">상세 보기</button>
          <a href="tel:${escapeHtml(phone)}" class="flex-1 py-2.5 rounded-2xl bg-green-50 text-call text-sm font-bold text-center">전화 ${escapeHtml(phone)}</a>
        </div>
      </div>
    </article>
  `;
}

// ============================================================================
// 6. 병원 상세 조회 모달 (GET /v1/hospitals/{hpid})
// ============================================================================
async function openHospitalDetailModal(hpid) {
  els.hospitalDetailModal.classList.remove("hidden");
  els.modalHpidBadge.textContent = hpid;
  els.modalHospitalName.textContent = "상세 정보 불러오는 중...";
  els.modalBody.innerHTML = `<div class="py-6 text-center text-muted">병원 정보를 불러오는 중입니다...</div>`;

  try {
    const detail = await apiFetch(`/v1/hospitals/${encodeURIComponent(hpid)}`, { method: "GET" });
    els.modalHospitalName.textContent = detail.name || hpid;

    const notices = Array.isArray(detail.notices) ? detail.notices : [];
    const erPhone = detail.er_tel || detail.tel || "";
    const updated = detail.updated_at ? new Date(detail.updated_at).toLocaleTimeString("ko-KR", { hour: "2-digit", minute: "2-digit" }) : "-";
    els.modalBody.innerHTML = `
      <div class="space-y-3">
        <dl class="rounded-2xl bg-page p-4 grid grid-cols-[auto,1fr] gap-x-4 gap-y-2 text-sm">
          <dt class="text-muted">주소</dt><dd class="font-medium">${escapeHtml(detail.address || "주소 정보 없음")}</dd>
          <dt class="text-muted">응급실</dt><dd><a href="tel:${escapeHtml(erPhone)}" class="font-bold text-call">${escapeHtml(erPhone || "-")}</a></dd>
          <dt class="text-muted">대표 번호</dt><dd><a href="tel:${escapeHtml(detail.tel || "")}" class="font-medium text-primary">${escapeHtml(detail.tel || "-")}</a></dd>
          <dt class="text-muted">빈 병상</dt><dd class="font-bold">${detail.beds_available ?? "-"}</dd>
          <dt class="text-muted">병상 갱신</dt><dd>${escapeHtml(updated)}</dd>
        </dl>

        <div class="rounded-2xl ${notices.length ? "bg-red-50" : "bg-page"} p-4">
          <div class="text-xs font-bold ${notices.length ? "text-alert" : "text-muted"}">병원 알림 ${notices.length}건</div>
          ${
            notices.length > 0
              ? `<ul class="mt-1 space-y-1 text-sm text-red-900">${notices.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul>`
              : `<p class="mt-1 text-sm text-muted">지금 올라온 알림이 없습니다.</p>`
          }
        </div>

        <a href="tel:${escapeHtml(erPhone || "119")}" class="block w-full py-3.5 rounded-2xl bg-call text-white text-center text-base font-bold">응급실에 전화하기</a>
      </div>
    `;
  } catch (err) {
    els.modalDetailError = true;
    els.modalHospitalName.textContent = "조회 오류";
    els.modalBody.innerHTML = `<div class="text-alert text-sm">${escapeHtml(err.message || "상세 정보를 가져오지 못했습니다.")}</div>`;
    handleApiError(err);
  }
}

// ============================================================================
// 7. 에러 code별 분기 및 화면 처리 (3.3 공통 규칙 & 7.1.7)
// ============================================================================
function handleApiError(err) {
  const code = err.code || "UNKNOWN_ERROR";
  let title = "요청 처리 중 오류가 발생했습니다";
  let message = err.message || "알 수 없는 오류가 발생했습니다.";
  let actionsHtml = "";

  if (code === "SESSION_NOT_FOUND") {
    // 404 SESSION_NOT_FOUND: 되묻기 세션 만료 → session_id 없이 처음부터 다시
    title = "되묻기 세션이 만료되었습니다 (404)";
    message = `${err.message || "서버 재시작 등으로 진행 중이던 되묻기 세션이 만료되었습니다."} 처음부터 증상을 다시 전송합니다.`;
    state.sessionId = null;
    state.history = [];
    els.followUpBox.classList.add("hidden");
    actionsHtml = `
      <button type="button" id="retryFreshSessionBtn" class="px-3 py-1.5 rounded-lg bg-rose-600 hover:bg-rose-500 text-white text-xs font-bold">
        session_id 초기화 후 즉시 재요청
      </button>
    `;
  } else if (code === "DATA_UNAVAILABLE") {
    // 503 DATA_UNAVAILABLE: 수집 데이터가 없음 (수집기 미실행)
    title = "응급실 실시간 수집 데이터 준비 안 됨 (503)";
    message = `${err.message || "서버에 E-Gen 수집 데이터가 아직 없습니다(수집기 미실행 상태)."} 위급 시 즉시 119로 연락하거나 Mock 시연 모드로 화면을 확인하세요.`;
    actionsHtml = `
      <a href="tel:119" class="px-3 py-1.5 rounded-lg bg-red-600 text-white text-xs font-bold">🚨 119 전화 연결</a>
      <button type="button" id="switchToMockBtn" class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-100 text-xs font-semibold">
        Mock 시연 모드로 전환
      </button>
    `;
  } else if (code === "HOSPITAL_NOT_FOUND") {
    title = "병원 정보를 찾을 수 없습니다 (404)";
  } else if (code === "VALIDATION_ERROR") {
    title = "입력 값 오류 (422)";
  } else if (err.isNetworkOrNgrokError || code === "SERVER_UNREACHABLE") {
    title = "서버 연결 불가 (ngrok 오프라인 / ERR_NGROK_8012)";
    message = "현재 D 담당(현진우)의 서버 PC가 꺼져 있거나 네트워크에 연결할 수 없습니다. [Mock 시연 모드로 전환]을 누르면 서버 없이도 모든 화면 기능을 테스트할 수 있습니다.";
    actionsHtml = `
      <button type="button" id="switchToMockBtn" class="px-3.5 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-extrabold">
        ⚡ Mock 시연 모드로 전환하고 바로 실행
      </button>
    `;
  }

  showErrorBanner({ code, title, message, actionsHtml });
}

function showErrorBanner({ code, title, message, actionsHtml = "" }) {
  els.errorBanner.classList.remove("hidden");
  els.errorCodeBadge.textContent = code || "ERROR";
  els.errorTitle.textContent = title || "오류 발생";
  els.errorMessage.textContent = message || "";
  els.errorActionRow.innerHTML = actionsHtml;

  const retryBtn = document.getElementById("retryFreshSessionBtn");
  if (retryBtn) {
    retryBtn.addEventListener("click", () => {
      state.sessionId = null;
      submitTriage(els.symptomInput.value, false);
    });
  }

  const mockBtn = document.getElementById("switchToMockBtn");
  if (mockBtn) {
    mockBtn.addEventListener("click", () => {
      els.apiModeSelect.value = "mock";
      hideErrorBanner();
      submitTriage(els.symptomInput.value || "아버지가 갑자기 가슴이 아프다고 쓰러지셨어요", false);
    });
  }
}

function hideErrorBanner() {
  els.errorBanner.classList.add("hidden");
}

// ============================================================================
// 8. 음성 인식 (Web Speech API STT) 연동 (7.1.5)
// ============================================================================
// 카카오톡·네이버·인스타그램 등 앱 안에서 열리는 브라우저는 마이크를 막는 경우가 많다.
function detectInAppBrowser() {
  const ua = navigator.userAgent || "";
  const m = ua.match(/KAKAOTALK|NAVER\(inapp|Instagram|FBAN|FBAV|Line\/|DaumApps|everytimeApp/i);
  return m ? m[0] : null;
}

const STT_ERROR_TEXT = {
  "not-allowed": "마이크 권한이 거부되어 있습니다. 주소창 왼쪽 자물쇠(또는 ⋮ > 설정 > 사이트 설정)에서 마이크를 '허용'으로 바꾼 뒤 새로고침해 주세요.",
  "service-not-allowed": "이 브라우저에서는 음성 인식 서비스를 쓸 수 없습니다. Chrome(안드로이드) 또는 Safari(아이폰)에서 열어 주세요.",
  "audio-capture": "마이크를 찾지 못했습니다. 다른 앱(통화·녹음)이 마이크를 쓰고 있지 않은지 확인해 주세요.",
  "no-speech": "말소리가 들리지 않았습니다. 버튼을 누른 뒤 바로 말씀해 주세요.",
  "network": "음성 인식 서버에 연결하지 못했습니다. 인터넷 연결을 확인해 주세요.",
  "aborted": null, // 사용자가 직접 멈춘 경우: 안내하지 않음
};

// 음성 인식 전에 마이크 권한 창을 먼저 띄운다.
// SpeechRecognition만 쓰면 휴대폰 브라우저에서 권한 창 없이 바로 'not-allowed'가 나는 경우가 있다.
async function ensureMicPermission() {
  if (!window.isSecureContext) {
    return {
      ok: false,
      message: "마이크는 https 주소(또는 이 PC의 localhost)에서만 쓸 수 있습니다. http://192.168… 같은 주소 대신 https 공개 주소(QR)로 접속해 주세요."
    };
  }
  const inApp = detectInAppBrowser();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return {
      ok: false,
      message: inApp
        ? "앱 안의 브라우저에서는 마이크를 쓸 수 없습니다. 오른쪽 위 메뉴에서 '다른 브라우저로 열기'(Chrome/Safari)를 눌러 주세요."
        : "이 브라우저는 마이크 접근을 지원하지 않습니다. Chrome 또는 Safari를 사용해 주세요."
    };
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((t) => t.stop()); // 권한만 받고 바로 놓아줘야 음성 인식이 마이크를 쓸 수 있다
    return { ok: true };
  } catch (err) {
    const name = err && err.name;
    let message;
    if (name === "NotAllowedError" || name === "SecurityError") {
      message = inApp
        ? "앱 안의 브라우저가 마이크를 막고 있습니다. 오른쪽 위 메뉴에서 '다른 브라우저로 열기'(Chrome/Safari)를 눌러 주세요."
        : STT_ERROR_TEXT["not-allowed"];
    } else if (name === "NotFoundError" || name === "NotReadableError") {
      message = STT_ERROR_TEXT["audio-capture"];
    } else {
      message = `마이크를 켜지 못했습니다 (${name || err}).`;
    }
    return { ok: false, message };
  }
}

// 원인을 화면에서 바로 알 수 있게 짧은 진단 문구를 만든다.
async function micDiagnostics() {
  let perm = "알수없음";
  try {
    if (navigator.permissions && navigator.permissions.query) {
      perm = (await navigator.permissions.query({ name: "microphone" })).state; // granted / denied / prompt
    }
  } catch (_) { /* Safari 등은 microphone 조회 미지원 */ }
  const ua = navigator.userAgent || "";
  const browser = detectInAppBrowser()
    || (/SamsungBrowser/i.test(ua) ? "삼성인터넷" : /CriOS/i.test(ua) ? "아이폰Chrome"
      : /Chrome/i.test(ua) ? "Chrome" : /Safari/i.test(ua) ? "Safari" : "기타");
  return `[진단 v20261211j] https:${window.isSecureContext ? "예" : "아니오"} · 브라우저:${browser} · 권한:${perm}`;
}

// 사용 방식(누르고 말하기): 버튼을 누르고 있는 동안 듣기 → 손을 떼면 멈춤 → 말한 내용이 입력칸에 채워짐
// → 사람이 내용을 확인·수정한 뒤 "응급실 추천받기"(추가 질문은 "답변 보내기")를 직접 누른다. 자동 전송하지 않는다.
// (안드로이드 Chrome 은 '계속 듣기'가 불안정해서 누르는 동안만 듣는 방식으로 바꿈)
// 아이폰의 Safari 가 아닌 브라우저(Chrome·카카오톡 등)는 애플 정책상 웹 음성 인식이 막혀 있다
// (켜자마자 'aborted'로 끝남). 이 경우 키보드의 받아쓰기(🎤)를 쓰도록 입력칸을 열어 준다.
function isIOSNonSafari() {
  const ua = navigator.userAgent || "";
  const ios = /iPhone|iPad|iPod/i.test(ua) || (/Macintosh/i.test(ua) && navigator.maxTouchPoints > 1);
  return ios && /CriOS|FxiOS|EdgiOS|OPiOS|GSA\/|KAKAOTALK|NAVER|Instagram|FBAN|FBAV|Line\/|DaumApps|Whale/i.test(ua);
}

function useKeyboardDictation(targetInputEl) {
  targetInputEl.focus(); // 키보드가 올라오게 (손을 뗄 때 호출해야 아이폰이 허용함)
  showErrorBanner({
    code: "STT_IOS_KEYBOARD",
    title: "키보드의 🎤 버튼으로 말해 주세요",
    message: "아이폰 Chrome에서는 웹 음성 인식이 막혀 있습니다. 지금 올라온 키보드 아래쪽 🎤(받아쓰기)를 눌러 말하면 증상 칸에 적힙니다. "
      + "또는 이 주소를 Safari로 열면 이 버튼으로 바로 말할 수 있습니다."
  });
}

function bindPushToTalk(btn, targetInputEl) {
  if (isIOSNonSafari()) {
    // 누르고 말하기 대신: 눌렀다 떼면 입력칸을 열고 키보드 받아쓰기 안내
    btn.addEventListener("contextmenu", (e) => e.preventDefault());
    btn.addEventListener("click", (e) => { e.preventDefault(); useKeyboardDictation(targetInputEl); });
    return false;
  }
  // 두 가지 방식 모두 지원:
  //  · 톡 누르기(0.4초 미만) → 계속 듣다가, 다시 톡 누르면 멈춤
  //  · 누른 채로 말하기 → 손을 떼면 멈춤
  const begin = () => {
    if (state.sttActive) { // 듣는 중(톡 모드)에 다시 누름 → 멈춤
      state.sttIgnoreRelease = true;
      state.sttToggle = false;
      stopSpeechRecognition();
      return;
    }
    state.sttIgnoreRelease = false;
    state.sttToggle = false;
    state.sttHeld = true;
    state.sttPressAt = Date.now();
    startSpeechRecognition(targetInputEl);
  };
  const press = (e) => {
    if (e.button !== undefined && e.button !== 0) return;
    e.preventDefault(); // 길게 눌러도 글자 선택·메뉴·스크롤이 생기지 않게
    try { btn.setPointerCapture?.(e.pointerId); } catch (_) {}
    begin();
  };
  const release = () => {
    if (state.sttIgnoreRelease) { state.sttIgnoreRelease = false; return; }
    if (!state.sttHeld) return;
    state.sttHeld = false;
    const short = Date.now() - (state.sttPressAt || 0) < 400;
    if (short && state.sttActive) {
      state.sttToggle = true; // 톡 모드: 다시 누를 때까지 계속 듣기
      if (state.sttStarted) setSttUi("listening", targetInputEl);
      return;
    }
    if (state.sttActive) stopSpeechRecognition();
  };
  btn.addEventListener("pointerdown", press);
  btn.addEventListener("pointerup", release);
  btn.addEventListener("pointercancel", release);
  btn.addEventListener("lostpointercapture", release);
  btn.addEventListener("contextmenu", (e) => e.preventDefault()); // 길게 누를 때 뜨는 메뉴 막기
  btn.addEventListener("click", (e) => e.preventDefault());
  // 키보드: 스페이스/엔터를 누르고 있는 동안 듣기
  btn.addEventListener("keydown", (e) => {
    if ((e.key === " " || e.key === "Enter") && !e.repeat && !state.sttHeld) {
      e.preventDefault(); begin();
    }
  });
  btn.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); release(); } });
}

async function startSpeechRecognition(targetInputEl) {
  if (state.sttActive) return; // 이미 듣는 중

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    const inApp = detectInAppBrowser();
    showErrorBanner({
      code: "STT_NOT_SUPPORTED",
      title: "브라우저 음성 인식 미지원",
      message: inApp
        ? "앱 안의 브라우저에서는 음성 인식이 안 됩니다. 오른쪽 위 메뉴에서 '다른 브라우저로 열기'(Chrome/Safari)를 눌러 주세요. 텍스트로 직접 입력하실 수도 있습니다."
        : "현재 브라우저에서 음성 인식을 지원하지 않습니다. Chrome(안드로이드·PC) 또는 Safari(아이폰)를 사용해 주세요. 텍스트로 직접 입력하실 수도 있습니다."
    });
    return;
  }

  state.sttActive = true;
  state.sttTarget = targetInputEl;
  setSttUi("preparing", targetInputEl);

  // 이미 허용된 상태면 권한 확인(getUserMedia)을 건너뛴다 (일부 안드로이드에서 음성 인식이 마이크를 못 잡는 문제 방지)
  let alreadyGranted = false;
  try {
    if (navigator.permissions && navigator.permissions.query) {
      alreadyGranted = (await navigator.permissions.query({ name: "microphone" })).state === "granted";
    }
  } catch (_) { /* 조회 미지원 브라우저 */ }
  if (!alreadyGranted) {
    const mic = await ensureMicPermission();
    if (!mic.ok) {
      finishSpeechRecognition();
      showErrorBanner({ code: "MIC_PERMISSION", title: "마이크를 쓸 수 없습니다", message: `${mic.message} ${await micDiagnostics()}` });
      return;
    }
  }
  if (!state.sttActive) return; // 준비 중에 사용자가 취소함
  if (!state.sttHeld && !state.sttToggle) {
    // 권한 창이 뜨는 동안 손을 뗀 경우: 지금 시작하면 아무도 말하지 않으므로 안내만 한다
    finishSpeechRecognition();
    showErrorBanner({ code: "STT_HOLD", title: "준비됐습니다", message: "이제 버튼을 다시 눌러 말해 주세요." });
    return;
  }
  hideErrorBanner();

  // 이미 적혀 있던 내용 뒤에 이어 붙인다
  state.sttBaseText = targetInputEl.value.trim();
  state.sttFinalText = "";
  state.sttStarted = false;
  state.sttHeardAny = false;
  state.sttLastError = "";
  state.sttRetries = 0;
  beginRecognitionSession(SpeechRecognition, targetInputEl);

  // 5초 안에 시작 신호가 없으면 멈추고 원인을 보여 준다
  clearTimeout(state.sttWatchdog);
  state.sttWatchdog = setTimeout(async () => {
    if (state.sttStarted || !state.sttActive) return;
    stopSpeechRecognition(true);
    showErrorBanner({
      code: "STT_NO_START",
      title: "음성 인식이 시작되지 않았습니다",
      message: "브라우저가 음성 인식을 시작하지 않습니다. 삼성 인터넷이나 다른 브라우저라면 Chrome(안드로이드)·Safari(아이폰)에서 열어 주세요. "
        + "Chrome이라면 'Google' 앱이 설치·사용 설정되어 있는지 확인해 주세요. 텍스트로 직접 입력하실 수도 있습니다. "
        + await micDiagnostics()
    });
  }, 5000);
}

// 음성 인식 한 번 (다시 누르거나, 브라우저가 오래 조용하다고 판단하면 끝남)
function beginRecognitionSession(SpeechRecognition, targetInputEl) {
  const recognition = new SpeechRecognition();
  recognition.lang = "ko-KR";
  // 안드로이드 Chrome 은 continuous(계속 듣기) 모드가 고장 나 있어 켜자마자 바로 끝나 버린다.
  // 안드로이드에서는 손을 떼거나 말이 잠깐 끊길 때까지, 그 밖에서는 손을 뗄 때까지 듣는다.
  recognition.continuous = !/Android/i.test(navigator.userAgent || "");
  recognition.interimResults = true;  // 말하는 중인 내용도 입력칸에 바로 보여 주기
  recognition.maxAlternatives = 1;
  state.recognition = recognition;
  let sessionFinals = [];
  let sessionInterim = "";

  recognition.onstart = () => {
    if (state.recognition !== recognition) return; // 이전 인식기의 늦은 신호는 무시
    state.sttStarted = true;
    state.sttStartAt = Date.now();
    clearTimeout(state.sttWatchdog);
    setSttUi("listening", targetInputEl);
  };

  recognition.onresult = (event) => {
    if (state.recognition !== recognition) return; // 이전 인식기의 늦은 신호는 무시
    let interim = "";
    sessionFinals = [];
    for (let i = 0; i < event.results.length; i++) {
      const text = event.results[i][0].transcript.trim();
      if (!text) continue;
      if (event.results[i].isFinal) {
        // 일부 안드로이드는 앞 문장을 포함한 결과를 다시 보낸다 → 겹치면 교체
        const last = sessionFinals[sessionFinals.length - 1];
        if (last && text.startsWith(last)) sessionFinals[sessionFinals.length - 1] = text;
        else if (!last || !last.endsWith(text)) sessionFinals.push(text);
      } else {
        interim = text;
      }
    }
    sessionInterim = interim;
    if (sessionFinals.length || interim) state.sttHeardAny = true;
    targetInputEl.value = joinSpeech(state.sttBaseText, state.sttFinalText, sessionFinals.join(" "), interim);
  };

  recognition.onerror = (event) => {
    if (state.recognition !== recognition) return; // 이전 인식기의 늦은 신호는 무시
    state.sttLastError = event.error;
    if (event.error === "no-speech" || event.error === "aborted") return; // 조용했을 뿐: 계속 듣기
    clearTimeout(state.sttWatchdog);
    state.sttActive = false; // 실제 오류면 이어 듣지 않는다
    const known = Object.prototype.hasOwnProperty.call(STT_ERROR_TEXT, event.error);
    const detail = known ? STT_ERROR_TEXT[event.error] : `알 수 없는 오류 (${event.error}).`;
    micDiagnostics().then((diag) => showErrorBanner({
      code: "STT_ERROR",
      title: "음성 인식 오류",
      message: `${detail} 텍스트로 직접 입력하실 수도 있습니다. ${diag} · 오류:${event.error}`
    }));
  };

  recognition.onend = () => {
    if (state.recognition !== recognition) return; // 이전 인식기의 늦은 신호는 무시
    // 이번 세션에서 들은 말을 누적해 둔다.
    // 멈춤을 눌렀을 때 마지막 말이 '확정' 표시 없이 끝나는 브라우저(아이폰 Safari 등)가 있어, 확정 안 된 말도 함께 남긴다.
    state.sttFinalText = joinSpeech(state.sttFinalText, sessionFinals.join(" "), sessionInterim);
    targetInputEl.value = joinSpeech(state.sttBaseText, state.sttFinalText);
    // 안드로이드는 음성 인식기가 아직 바쁘면(직전 사용이 덜 끝남 등) 켜자마자 'aborted'로 끝낸다.
    // 사용자가 멈춘 게 아니고 1.5초 안에 아무것도 못 들었으면 잠깐 쉬었다가 최대 2번 다시 시도한다.
    const quickAbort = state.sttActive && (state.sttHeld || state.sttToggle) && state.sttLastError === "aborted" && !state.sttHeardAny
      && Date.now() - (state.sttStartAt || 0) < 1500;
    if (quickAbort && state.sttRetries < 2) {
      state.sttRetries += 1;
      state.sttLastError = "";
      setSttUi("preparing", targetInputEl);
      setTimeout(() => {
        if (!state.sttActive) { finishSpeechRecognition(); return; }
        try { beginRecognitionSession(SpeechRecognition, targetInputEl); } catch (_) { finishSpeechRecognition(); }
      }, 600);
      return;
    }
    // 브라우저가 스스로 듣기를 끝내면(오래 조용할 때) 다시 켜지 않고 여기서 멈춘다.
    // 자동으로 다시 켜면 휴대폰이 켤 때마다 '마이크 액세스됨' 알림을 띄우고, 빠르게 반복되면 인식도 끊긴다.
    // 더 말하려면 버튼을 다시 누르면 된다 (이미 적힌 내용 뒤에 이어 붙음).
    finishSpeechRecognition();
  };

  try {
    recognition.start();
  } catch (err) {
    clearTimeout(state.sttWatchdog);
    finishSpeechRecognition();
    showErrorBanner({ code: "STT_ERROR", title: "음성 인식 오류", message: `음성 인식을 시작하지 못했습니다 (${err.name || err}). 잠시 후 다시 눌러 주세요.` });
  }
}

function joinSpeech(...parts) {
  return parts.map((t) => (t || "").trim()).filter(Boolean).join(" ");
}

// 사용자가 멈춤을 눌렀을 때: 지금까지 들은 말을 마저 받아 입력칸에 남긴다 (stop 은 마지막 결과를 보낸 뒤 onend 가 온다)
function stopSpeechRecognition(abort = false) {
  state.sttActive = false;
  clearTimeout(state.sttWatchdog);
  const rec = state.recognition;
  if (rec) {
    try { abort ? rec.abort() : rec.stop(); } catch (_) { finishSpeechRecognition(); }
  } else {
    finishSpeechRecognition();
  }
}

function finishSpeechRecognition() {
  const target = state.sttTarget;
  if (state.sttStarted && !state.sttHeardAny && Date.now() - (state.sttPressAt || 0) >= 400) {
    // 듣기는 시작됐는데 글자가 하나도 안 들어온 경우: 원인을 볼 수 있게 알려 준다
    state.sttStarted = false;
    const secs = ((Date.now() - (state.sttStartAt || Date.now())) / 1000).toFixed(1);
    const why = `들은 시간:${secs}초 · 마지막 오류:${state.sttLastError || "없음"} · 재시도:${state.sttRetries || 0}`;
    const androidAbort = state.sttLastError === "aborted" && /Android/i.test(navigator.userAgent || "");
    const advice = androidAbort
      ? "휴대폰의 음성 인식기가 바로 꺼졌습니다. ① Chrome을 완전히 닫았다가(최근 앱에서 밀어서 종료) 다시 열기 "
        + "② 설정 > 일반 > 언어 및 입력(또는 키보드 목록) > 음성 입력·기본 음성 인식 서비스를 'Google'로 "
        + "③ Play 스토어에서 'Google' 앱과 'Google 음성 인식 및 합성' 업데이트 · 사용 설정. 그동안은 텍스트로 입력해 주세요."
      : "'듣는 중'이 보일 때 휴대폰에 가까이 말해 주세요. 계속 안 되면 텍스트로 입력해 주세요.";
    micDiagnostics().then((diag) => showErrorBanner({
      code: "STT_EMPTY",
      title: "말한 내용이 인식되지 않았습니다",
      message: `${advice} ${diag} · ${why}`
    }));
  }
  state.sttActive = false;
  state.sttToggle = false;
  state.isRecording = false;
  state.recognition = null;
  setSttUi("idle", target);
  // 적힌 내용을 확인하고 "응급실 추천받기"를 누를 수 있게 입력칸을 보여 준다 (휴대폰 키보드가 튀어나오지 않게 focus 는 하지 않음)
  if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
}

// 음성 버튼 표시: idle(대기) / preparing(준비 중) / listening(듣는 중). 추가 질문용 버튼도 같이 바꾼다.
function setSttUi(mode, targetInputEl) {
  const followUp = targetInputEl === els.followUpAnswerInput;
  if (followUp) {
    els.followUpSttBtn.textContent = mode === "listening" ? (state.sttToggle ? "🔴 듣는 중 · 누르면 멈춤" : "🔴 듣는 중 · 떼면 멈춤")
      : mode === "preparing" ? "⏳ 준비 중" : "🎙️ 말로 답하기";
    return;
  }
  els.sttBtn.classList.toggle("stt-recording", mode === "listening");
  els.sttIcon.textContent = mode === "listening" ? "🔴" : mode === "preparing" ? "⏳" : "🎙️";
  els.sttLabel.textContent = mode === "listening" ? (state.sttToggle ? "듣는 중 · 누르면 멈춤" : "듣는 중 · 떼면 멈춤")
    : mode === "preparing" ? "준비 중..." : "눌러서 말하기";
}

// ============================================================================
// 9. 유틸리티 및 이벤트 바인딩
// ============================================================================
function setLoadingState(isLoading) {
  els.submitTriageBtn.disabled = isLoading;
  els.submitTriageBtn.textContent = isLoading ? "증상 분석하고 병원 찾는 중..." : "응급실 추천받기";
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function resetSession() {
  state.sessionId = null;
  state.history = [];
  els.followUpBox.classList.add("hidden");
  els.triageResultBar.classList.add("hidden");
  els.resetSessionBtn.classList.add("hidden");
  hideErrorBanner();
}

function bindEvents() {
  els.toggleConfigBtn.addEventListener("click", () => {
    els.configPanel.classList.toggle("hidden");
  });

  els.serverUrlInput.addEventListener("input", () => {
    els.openDocsLink.href = `${getBaseUrl()}/docs`;
  });

  // 추천 화면 → 초기 화면 (화면 버튼, 폰 뒤로 가기 모두)
  document.getElementById("backToInputBtn").addEventListener("click", () => history.back());
  window.addEventListener("popstate", () => showScreen("input"));
  window.addEventListener("resize", () => {
    if (!document.getElementById("screenRecommend").classList.contains("hidden")) setSheetState(getSheetState());
  });

  // 아래 창: 손잡이(또는 제목 줄)를 위아래로 밀면 한 단계씩 (지도만 ↔ 기본 ↔ 목록만)
  // 손잡이를 톡 누르면: 지도만 → 기본 → 목록만 → 기본
  const handle = document.getElementById("sheetHandle");
  handle.addEventListener("click", () => {
    const cur = getSheetState();
    setSheetState(cur === "min" ? "mid" : cur === "mid" ? "full" : "mid");
  });
  [handle, document.getElementById("recommendListTop")].forEach((zone) => {
    let startY = null;
    zone.addEventListener("touchstart", (e) => { startY = e.touches[0].clientY; }, { passive: true });
    zone.addEventListener("touchend", (e) => {
      if (startY === null) return;
      const dy = e.changedTouches[0].clientY - startY;
      startY = null;
      if (Math.abs(dy) > 30) {
        e.preventDefault();   // 밀기로 처리했으면 click 토글은 막는다
        stepSheet(dy < 0 ? +1 : -1);
      }
    });
  });
  // 지도만 상태에서 제목 줄을 톡 누르면 기본으로 올린다
  document.getElementById("recommendListTop").addEventListener("click", () => {
    if (getSheetState() === "min") setSheetState("mid");
  });

  els.apiKeyInput.addEventListener("change", () => {
    localStorage.setItem(KEY_STORAGE, els.apiKeyInput.value.trim());
  });

  els.closeErrorBtn.addEventListener("click", hideErrorBanner);
  els.closeModalBtn.addEventListener("click", () => els.hospitalDetailModal.classList.add("hidden"));
  els.hospitalDetailModal.addEventListener("click", (e) => {
    if (e.target === els.hospitalDetailModal) els.hospitalDetailModal.classList.add("hidden");
  });

  els.submitTriageBtn.addEventListener("click", () => {
    submitTriage(els.symptomInput.value, false);
  });

  els.sendFollowUpBtn.addEventListener("click", () => {
    submitTriage(els.followUpAnswerInput.value, true);
  });

  els.followUpAnswerInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      submitTriage(els.followUpAnswerInput.value, true);
    }
  });

  els.resetSessionBtn.addEventListener("click", () => {
    resetSession();
    els.symptomInput.value = "";
    els.symptomInput.focus();
  });

  // STT 버튼
  const ptt = bindPushToTalk(els.sttBtn, els.symptomInput);
  bindPushToTalk(els.followUpSttBtn, els.followUpAnswerInput);
  if (ptt === false) { // 아이폰 Chrome 등: 키보드 받아쓰기 방식
    els.sttLabel.textContent = "눌러서 키보드로 말하기";
    els.followUpSttBtn.textContent = "🎙️ 키보드로 말하기";
  }

  // 샘플 문구 버튼
  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      resetSession();
      els.symptomInput.value = btn.getAttribute("data-sample");
      els.ageInput.value = btn.getAttribute("data-age") || "68";
      submitTriage(els.symptomInput.value, false);
    });
  });

  // GPS 현위치 버튼
  els.gpsBtn.addEventListener("click", () => requestLocation(false));

  // 헬스 체크 버튼
  els.healthCheckBtn.addEventListener("click", async () => {
    hideErrorBanner();
    try {
      const res = await apiFetch("/health", { method: "GET" });
      alert(`서버 상태 정상 (/health): ${JSON.stringify(res)}`);
    } catch (err) {
      handleApiError(err);
    }
  });

  // 7.1 요구사항 시뮬레이션 버튼
  document.querySelectorAll(".sim-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const simType = btn.getAttribute("data-sim");
      hideErrorBanner();

      if (simType === "followup") {
        els.apiModeSelect.value = "mock";
        resetSession();
        els.symptomInput.value = "배가 많이 아파요";
        submitTriage("배가 많이 아파요", false);
      } else if (simType === "fallback") {
        els.apiModeSelect.value = "mock";
        resetSession();
        els.symptomInput.value = "아버지가 갑자기 가슴이 아프다고 쓰러지셨어요";
        submitTriage(els.symptomInput.value, false);
      } else if (simType === "ai") {
        els.apiModeSelect.value = "mock";
        resetSession();
        els.symptomInput.value = "아버지가 갑자기 가슴이 아프다고 쓰러지셨어요";
        const triageDemo = {
          status: "complete",
          session_id: "ea03-ai-mode",
          ktas: 2,
          departments: ["순환기내과"],
          conditions: ["AMI"]
        };
        renderTriageResultBar(triageDemo);
        renderRecommendations(getMockRecommendations("ai"));
      } else if (simType === "err_session") {
        handleApiError({
          isApiError: true,
          status: 404,
          code: "SESSION_NOT_FOUND",
          message: "되묻기 세션이 만료되었습니다 (서버 재시작 등). session_id 없이 처음부터 다시 요청해 주세요."
        });
      } else if (simType === "err_data") {
        handleApiError({
          isApiError: true,
          status: 503,
          code: "DATA_UNAVAILABLE",
          message: "현재 서버에 E-Gen 수집 데이터가 없습니다 (수집기 미실행)."
        });
      }
    });
  });
}

// GPS 위치 받기. 폰에서는 열자마자 자동으로 묻는다 (HTTPS 주소에서만 동작).
// silent 면 실패해도 alert 없이 화면 문구만 바꾼다. 결과: 위치를 받았는지.
function requestLocation(silent) {
  return new Promise((resolve) => {
    if (!navigator.geolocation) {
      els.locationText.textContent = "📍 이 브라우저는 위치를 지원하지 않아 강남역 기본 좌표를 씁니다";
      if (!silent) alert("이 브라우저에서는 GPS 위치 조회를 지원하지 않습니다.");
      return resolve(false);
    }
    els.gpsBtn.textContent = "측정 중...";
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        state.lat = pos.coords.latitude;
        state.lon = pos.coords.longitude;
        state.locationKnown = true;
        els.locationText.className = "text-sm text-ink";
        els.locationText.textContent = "📍 현재 위치를 찾았습니다";
        els.gpsBtn.textContent = "현위치 GPS";
        updateUserMarker();
        state.map.setView([state.lat, state.lon], 13);
        resolve(true);
      },
      () => {
        els.gpsBtn.textContent = "현위치 GPS";
        els.locationText.className = "text-sm text-amber-700";
        els.locationText.textContent = "📍 위치를 못 찾아 강남역 기준으로 찾습니다";
        if (!silent) alert("GPS 권한이 거부되었거나 위치를 가져올 수 없어 기본 좌표(강남역)를 유지합니다.");
        resolve(false);
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 60000 }
    );
  });
}

// 초기 구동: 서버 /health 자동 확인 후 오프라인이면 Mock 시연 데이터로 초기 화면 표시
window.addEventListener("DOMContentLoaded", async () => {
  initMap();
  bindEvents();
  loadApiKey();
  els.openDocsLink.href = `${getBaseUrl()}/docs`;
  requestLocation(true);

  try {
    await apiFetch("/health", { method: "GET" });
  } catch (e) {
    // 서버 PC가 꺼져 있을 때도 사용자가 바로 화면을 볼 수 있도록 안내
    updateServerStatusBadge(false, "서버 오프라인 (Mock 테스트 가능)");
  }
});
