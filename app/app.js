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
  sessionId: null,
  history: [],
  lastTriage: null,
  lastRecommendations: null,
  isRecording: false,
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
  sttSubLabel: document.getElementById("sttSubLabel"),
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
  state.map = L.map("map").setView([state.lat, state.lon], 13);

  // API 키가 필요 없고 file:// 환경에서도 403 차단 없이 안정적으로 동작하는 Esri 기본 도로 지도
  const esriStreet = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 19,
      attribution: "Tiles &copy; Esri"
    }
  ).addTo(state.map);

  const esriSatellite = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    {
      maxZoom: 19,
      attribution: "Tiles &copy; Esri"
    }
  );

  const osmLayer = L.tileLayer(
    "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap"
    }
  );

  L.control.layers(
    {
      "기본 지도 (Esri)": esriStreet,
      "위성 지도 (Esri)": esriSatellite,
      "OpenStreetMap (로컬서버용)": osmLayer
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
    html: `<div class="user-marker-icon" style="width:32px;height:32px;">현위치</div>`,
    iconSize: [32, 32],
    iconAnchor: [16, 16]
  });
  state.userMarker = L.marker([state.lat, state.lon], { icon })
    .addTo(state.map)
    .bindPopup("<b>현재 환자 위치</b><br/>(" + state.lat.toFixed(4) + ", " + state.lon.toFixed(4) + ")");
}

function renderHospitalMarkers(hospitals) {
  if (!state.map) return;
  state.hospitalMarkers.forEach((m) => state.map.removeLayer(m));
  state.hospitalMarkers = [];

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

    const probText = h.accept_prob !== null && h.accept_prob !== undefined
      ? `수용 확률: <b>${Math.round(h.accept_prob * 100)}%</b>`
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
      const cardEl = document.getElementById(`hosp-card-${h.hpid}`);
      if (cardEl) {
        cardEl.scrollIntoView({ behavior: "smooth", block: "center" });
        cardEl.classList.add("ring-2", "ring-blue-400");
        setTimeout(() => cardEl.classList.remove("ring-2", "ring-blue-400"), 1800);
      }
    });

    state.hospitalMarkers.push(marker);
  });

  if (bounds.length > 1) {
    state.map.fitBounds(bounds, { padding: [35, 35], maxZoom: 14 });
  }
}

// ============================================================================
// 2. HTTP API 클라이언트 (규칙 ① & 4장 ngrok 필수 헤더 준수)
// ============================================================================
function getBaseUrl() {
  return (els.serverUrlInput.value || "https://contend-scoured-hardly.ngrok-free.dev").replace(/\/+$/, "");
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
        beds_available: 11,
        data_age_min: 5,
        notices: ["[중증화상, 안과적 응급 수술] 불가능메세지등록"],
        reason: isAi
          ? "도착 예상(6분 뒤) 수용 확률 87% · 현재 가용 병상 11개(+0.28) 및 짧은 이동시간(+0.19)이 긍정적으로 기여했습니다."
          : "직선거리 1.7km, 응급실 가용 병상 11개 (거리순 기본 추천)"
      },
      {
        rank: 2,
        hpid: "A1100007",
        name: "가톨릭대학교서울성모병원",
        distance_km: 2.35,
        eta_min: 9,
        accept_prob: isAi ? 0.74 : null,
        beds_available: 4,
        data_age_min: 7,
        notices: [],
        reason: isAi
          ? "도착 예상(9분 뒤) 수용 확률 74% · 순환기내과 수용 제한 공지가 없으며 최근 30분 병상 흐름이 안정적입니다."
          : "직선거리 2.4km, 응급실 가용 병상 4개 (거리순 기본 추천)"
      },
      {
        rank: 3,
        hpid: "A1100010",
        name: "삼성서울병원",
        distance_km: 5.12,
        eta_min: 18,
        accept_prob: isAi ? 0.21 : null,
        beds_available: -15,
        data_age_min: 38,
        notices: ["[대동맥응급(복부) / 외과] 의료진 부족으로 수용 곤란"],
        reason: isAi
          ? "도착 예상(18분 뒤) 수용 확률 21% · 현재 정원 초과 과밀(-15석) 및 정보 갱신 지연(38분 전)으로 후순위 배치되었습니다."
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
  const recPayload = {
    lat: state.lat,
    lon: state.lon,
    ktas: triageRes.ktas || 3,
    departments: triageRes.departments || [],
    conditions: triageRes.conditions || [],
    limit: 5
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
    .map((msg, idx) => `<div class="px-2.5 py-1 rounded bg-indigo-950/90 border border-indigo-800/60">보호자 발화 ${idx + 1}: "${escapeHtml(msg)}"</div>`)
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

  els.ktasBadge.className = `px-2.5 py-1 rounded-lg text-xs font-extrabold ${ktasColors[ktas] || ktasColors[3]}`;
  els.ktasBadge.textContent = ktasLabels[ktas] || `KTAS ${ktas}`;

  els.deptBadges.innerHTML = (triageRes.departments || [])
    .map((d) => `<span class="px-2 py-0.5 rounded-md bg-blue-950 text-blue-300 border border-blue-800 text-xs font-semibold">진료과: ${escapeHtml(d)}</span>`)
    .join("");

  els.conditionBadges.innerHTML = (triageRes.conditions || [])
    .map((c) => `<span class="px-2 py-0.5 rounded-md bg-purple-950 text-purple-300 border border-purple-800 text-xs font-mono font-semibold">질환코드: ${escapeHtml(c)}</span>`)
    .join("");
}

function renderRecommendations(recRes) {
  // 7.1.3 mode === "fallback" 일 때 경고 배너 눈에 띄게 표시
  if (recRes.mode === "fallback") {
    els.fallbackWarningBanner.classList.remove("hidden");
    els.fallbackWarningText.textContent = recRes.warning || "AI 예측 모델 준비 중입니다. 가용 병상이 있는 가까운 병원 순으로 안내합니다.";
    els.generatedAtText.textContent = recRes.generated_at ? `생성 시각: ${recRes.generated_at}` : "";
    els.modeIndicator.innerHTML = `<span class="text-amber-400 font-semibold">⚠️ Fallback 모드 (거리·가용병상 순)</span>`;
  } else {
    els.fallbackWarningBanner.classList.add("hidden");
    els.modeIndicator.innerHTML = `<span class="text-emerald-400 font-semibold">🤖 AI 도착 시점 수용 확률 예측 모드</span>`;
  }

  const hospitals = recRes.hospitals || [];
  els.recommendCountBadge.textContent = `${hospitals.length}개 병원`;

  if (hospitals.length === 0) {
    els.hospitalListContainer.innerHTML = `
      <div class="rounded-2xl bg-slate-900 border border-slate-800 p-6 text-center text-slate-400">
        조건에 맞는 주변 응급실이 없습니다. 즉시 119에 연락해 주세요.
      </div>
    `;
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

  // 지도 마커 업데이트 (7.1.4)
  renderHospitalMarkers(hospitals);
}

function buildHospitalCardHtml(h, mode) {
  const known = KNOWN_HOSPITAL_COORDS[h.hpid] || {};
  const phone = h.er_tel || h.tel || known.er_tel || known.tel || "119";

  // 1) 순위 배지 색상
  const rankBadgeClass = h.rank === 1
    ? "bg-red-600 text-white shadow-md shadow-red-600/30"
    : h.rank === 2
    ? "bg-orange-600 text-white"
    : h.rank === 3
    ? "bg-blue-600 text-white"
    : "bg-slate-700 text-slate-200";

  // 2) 도착 시점 수용 확률 (accept_prob: 0~1 또는 fallback 시 null)
  let probSectionHtml = "";
  if (h.accept_prob !== null && h.accept_prob !== undefined) {
    const pct = Math.round(h.accept_prob * 100);
    const colorClass = pct >= 70 ? "text-emerald-400 border-emerald-700 bg-emerald-950/60" : pct >= 40 ? "text-amber-300 border-amber-700 bg-amber-950/60" : "text-rose-300 border-rose-700 bg-rose-950/60";
    probSectionHtml = `
      <div class="px-3 py-1.5 rounded-xl border ${colorClass} text-right">
        <div class="text-[11px] opacity-80">${h.eta_min}분 뒤 도착 시 수용확률</div>
        <div class="text-lg font-black">${pct}%</div>
      </div>
    `;
  } else {
    probSectionHtml = `
      <div class="px-3 py-1.5 rounded-xl border border-slate-700 bg-slate-800/70 text-right">
        <div class="text-[11px] text-slate-400">수용 확률</div>
        <div class="text-xs font-semibold text-amber-300">Fallback (미산출)</div>
      </div>
    `;
  }

  // 3) 가용 병상 표시 (음수 = 정원 초과 과밀 - 3.1, 3.3절)
  const beds = h.beds_available;
  const bedsHtml = beds > 0
    ? `<span class="px-2.5 py-1 rounded-lg bg-emerald-950 text-emerald-300 border border-emerald-800 text-xs font-bold">🛏️ 가용 병상 ${beds}개</span>`
    : `<span class="px-2.5 py-1 rounded-lg bg-rose-950 text-rose-300 border border-rose-700 text-xs font-bold">🚨 병상 과밀 (${beds}석 / 정원초과)</span>`;

  // 4) 정보 신선도 data_age_min 표시 (30분 이상일 때 '정보가 오래됨' 강조 - 7.1.6)
  const ageMin = h.data_age_min ?? 0;
  const stalenessHtml = ageMin >= 30
    ? `<span class="px-2.5 py-1 rounded-lg bg-amber-500/20 text-amber-300 border-2 border-amber-500 text-xs font-extrabold animate-pulse">⚠️ 정보가 오래됨 (${ageMin}분 전 갱신)</span>`
    : `<span class="px-2.5 py-1 rounded-lg bg-slate-800 text-slate-300 border border-slate-700 text-xs">🟢 ${ageMin}분 전 갱신</span>`;

  // 5) 수용 곤란 메시지 notices 강조 표시 (7.1.3)
  const notices = Array.isArray(h.notices) ? h.notices : [];
  const noticesHtml = notices.length > 0
    ? `
      <div class="mt-2.5 p-2.5 rounded-xl bg-rose-950/75 border border-rose-700/80 space-y-1">
        <div class="text-xs font-extrabold text-rose-300 flex items-center gap-1">
          <span>⛔ 수용 곤란 · 주의 메시지 (${notices.length}건)</span>
        </div>
        <ul class="text-xs text-rose-100 space-y-0.5 list-disc list-inside">
          ${notices.map((n) => `<li class="font-medium">${escapeHtml(n)}</li>`).join("")}
        </ul>
      </div>
    `
    : `
      <div class="mt-2 text-xs text-emerald-400/90 font-medium">
        ✓ 현재 등록된 중증질환 수용 불가능 공지가 없습니다.
      </div>
    `;

  return `
    <article id="hosp-card-${escapeHtml(h.hpid)}" class="rounded-2xl bg-slate-900 border border-slate-800 hover:border-slate-700 p-4 sm:p-5 shadow-lg transition">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="flex items-start gap-3">
          <span class="inline-flex items-center justify-center w-9 h-9 rounded-xl font-black text-base ${rankBadgeClass}">
            ${h.rank}
          </span>
          <div>
            <div class="flex flex-wrap items-center gap-2">
              <h4 class="text-base sm:text-lg font-extrabold text-white">${escapeHtml(h.name)}</h4>
              <span class="text-xs font-mono text-slate-400">${escapeHtml(h.hpid)}</span>
            </div>
            <div class="flex flex-wrap items-center gap-3 mt-1 text-xs sm:text-sm text-slate-300">
              <span class="font-bold text-blue-300">🚗 예상 도착(ETA) ${h.eta_min}분</span>
              <span>·</span>
              <span>거리 ${h.distance_km}km</span>
            </div>
          </div>
        </div>

        ${probSectionHtml}
      </div>

      <!-- 병상 수 & 정보 신선도 배지 행 -->
      <div class="mt-3 flex flex-wrap items-center gap-2">
        ${bedsHtml}
        ${stalenessHtml}
      </div>

      <!-- 수용 곤란 메시지(notices) 강조 영역 -->
      ${noticesHtml}

      <!-- 추천 사유 (reason) -->
      <div class="mt-3 p-2.5 rounded-xl bg-slate-950/90 border border-slate-800 text-xs sm:text-sm text-slate-200">
        <span class="font-bold text-blue-400 mr-1">추천 사유:</span>
        <span>${escapeHtml(h.reason || "-")}</span>
      </div>

      <!-- 하단 액션 버튼: 전화 걸기(tel) & 병원 상세 정보 조회 (7.1.4) -->
      <div class="mt-3.5 pt-3 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
        <button type="button" data-hpid="${escapeHtml(h.hpid)}" class="view-detail-btn text-xs sm:text-sm px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold transition">
          📋 병원 상세 정보 (/v1/hospitals/${escapeHtml(h.hpid)})
        </button>

        <div class="flex items-center gap-2">
          <a href="tel:${escapeHtml(phone)}" class="inline-flex items-center gap-1.5 text-xs sm:text-sm px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-bold shadow-md shadow-emerald-600/20 transition">
            📞 응급실 전화 걸기 (${escapeHtml(phone)})
          </a>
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
  els.modalBody.innerHTML = `<div class="py-6 text-center text-slate-400">서버에서 병원 상세 정보를 조회하고 있습니다...</div>`;

  try {
    const detail = await apiFetch(`/v1/hospitals/${encodeURIComponent(hpid)}`, { method: "GET" });
    els.modalHospitalName.textContent = detail.name || hpid;

    const notices = Array.isArray(detail.notices) ? detail.notices : [];
    els.modalBody.innerHTML = `
      <div class="space-y-3">
        <div class="p-3 rounded-xl bg-slate-950 border border-slate-800 space-y-1.5 text-xs sm:text-sm">
          <div><span class="text-slate-400">주소:</span> <span class="font-medium text-white">${escapeHtml(detail.address || "주소 정보 없음")}</span></div>
          <div><span class="text-slate-400">대표 전화:</span> <a href="tel:${escapeHtml(detail.tel || "")}" class="text-blue-400 underline font-semibold">${escapeHtml(detail.tel || "-")}</a></div>
          <div><span class="text-slate-400">응급실 직통:</span> <a href="tel:${escapeHtml(detail.er_tel || detail.tel || "")}" class="text-emerald-400 underline font-bold">${escapeHtml(detail.er_tel || detail.tel || "-")}</a></div>
          <div><span class="text-slate-400">일반 가용 병상(hvec):</span> <span class="font-bold">${detail.beds_available ?? "-"}개</span></div>
          <div><span class="text-slate-400">정보 갱신 경과(data_age_min):</span> <span class="font-bold">${detail.data_age_min ?? "-"}분 전</span></div>
        </div>

        <div class="p-3 rounded-xl bg-rose-950/60 border border-rose-800/70 space-y-1">
          <div class="text-xs font-bold text-rose-300">수용 곤란 메시지 전체 목록 (${notices.length}건)</div>
          ${
            notices.length > 0
              ? `<ul class="text-xs text-rose-100 list-disc list-inside space-y-1">${notices.map((n) => `<li>${escapeHtml(n)}</li>`).join("")}</ul>`
              : `<p class="text-xs text-slate-300">현재 등록된 수용 곤란 메시지가 없습니다.</p>`
          }
        </div>

        <div class="flex justify-end gap-2 pt-2">
          <a href="tel:${escapeHtml(detail.er_tel || detail.tel || "119")}" class="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-xs sm:text-sm">
            📞 바로 전화 연결
          </a>
        </div>
      </div>
    `;
  } catch (err) {
    els.modalDetailError = true;
    els.modalHospitalName.textContent = "조회 오류";
    els.modalBody.innerHTML = `<div class="text-rose-300 text-sm">${escapeHtml(err.message || "상세 정보를 가져오지 못했습니다.")}</div>`;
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
function startSpeechRecognition(targetInputEl) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    showErrorBanner({
      code: "STT_NOT_SUPPORTED",
      title: "브라우저 음성 인식 미지원",
      message: "현재 브라우저에서 Web Speech API를 지원하지 않습니다. Chrome 또는 Edge 브라우저를 사용해 주세요."
    });
    return;
  }

  if (state.isRecording && state.recognition) {
    state.recognition.stop();
    return;
  }

  const recognition = new SpeechRecognition();
  recognition.lang = "ko-KR";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;
  state.recognition = recognition;

  recognition.onstart = () => {
    state.isRecording = true;
    els.sttBtn.classList.add("stt-recording");
    els.sttIcon.textContent = "🛑";
    els.sttLabel.textContent = "듣고 있습니다... 말씀하세요";
    els.sttSubLabel.textContent = "말씀이 끝나면 자동으로 입력됩니다";
  };

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    targetInputEl.value = transcript;
    if (targetInputEl === els.symptomInput) {
      submitTriage(transcript, false);
    } else if (targetInputEl === els.followUpAnswerInput) {
      submitTriage(transcript, true);
    }
  };

  recognition.onerror = (event) => {
    showErrorBanner({
      code: "STT_ERROR",
      title: "음성 인식 오류",
      message: `마이크 권한을 확인해 주세요 (${event.error}). 텍스트로 직접 입력하실 수도 있습니다.`
    });
  };

  recognition.onend = () => {
    state.isRecording = false;
    els.sttBtn.classList.remove("stt-recording");
    els.sttIcon.textContent = "🎙️";
    els.sttLabel.textContent = "눌러서 말하기 (음성)";
    els.sttSubLabel.textContent = "당황하셨다면 말로 설명하세요";
  };

  recognition.start();
}

// ============================================================================
// 9. 유틸리티 및 이벤트 바인딩
// ============================================================================
function setLoadingState(isLoading) {
  els.submitTriageBtn.disabled = isLoading;
  els.submitTriageBtn.textContent = isLoading ? "분석 및 추천 중..." : "응급실 추천받기 →";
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
  els.sttBtn.addEventListener("click", () => startSpeechRecognition(els.symptomInput));
  els.followUpSttBtn.addEventListener("click", () => startSpeechRecognition(els.followUpAnswerInput));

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
  els.gpsBtn.addEventListener("click", () => {
    if (!navigator.geolocation) {
      alert("이 브라우저에서는 GPS 위치 조회를 지원하지 않습니다.");
      return;
    }
    els.gpsBtn.textContent = "측정 중...";
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        state.lat = pos.coords.latitude;
        state.lon = pos.coords.longitude;
        els.locationText.textContent = `📍 현재 GPS 위치 (${state.lat.toFixed(4)}, ${state.lon.toFixed(4)})`;
        els.gpsBtn.textContent = "현위치 GPS";
        updateUserMarker();
        state.map.setView([state.lat, state.lon], 13);
      },
      () => {
        els.gpsBtn.textContent = "현위치 GPS";
        alert("GPS 권한이 거부되었거나 위치를 가져올 수 없어 기본 좌표(강남역)를 유지합니다.");
      }
    );
  });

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

// 초기 구동: 서버 /health 자동 확인 후 오프라인이면 Mock 시연 데이터로 초기 화면 표시
window.addEventListener("DOMContentLoaded", async () => {
  initMap();
  bindEvents();

  try {
    await apiFetch("/health", { method: "GET" });
  } catch (e) {
    // 서버 PC가 꺼져 있을 때도 사용자가 바로 화면을 볼 수 있도록 안내
    updateServerStatusBadge(false, "서버 오프라인 (Mock 테스트 가능)");
  }
});
