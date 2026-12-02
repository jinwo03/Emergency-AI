# Emergency-AI Frontend App (Role A)

ETA 기반 응급실 수용 확률 예측·추천 시스템 **Emergency-AI**의 프론트엔드 웹앱(역할 A 담당)입니다.
팀 공유 문서의 **규칙 ① (앱 ↔ 서버 API 명세)**과 **7.1 역할 A 요구사항**을 기준으로 구현되었습니다.

## 폴더 구성

- `index.html`: 메인 화면 UI (음성/텍스트 증상 입력, 되묻기 대화, Fallback 경고 배너, 지도, 추천 병원 카드, 상세 모달)
- `app.js`: 서버 API 통신(`ngrok-skip-browser-warning` 헤더 포함), 되묻기 세션 유지, Web Speech API(STT), Leaflet 지도 마커, 에러 코드별 분기 처리, Mock 시연 모드
- `styles.css`: 음성 녹음 펄스 애니메이션 및 지도 순위 마커 스타일

## 실행 방법

별도의 Node.js/Python 설치 없이 바로 실행할 수 있습니다.
1. `app/index.html` 파일을 Chrome 또는 Edge 브라우저로 엽니다.
2. 상단 우측 **`⚙️ 서버/테스트 설정`**을 열어 서버 주소(기본값: 팀 ngrok 주소) 또는 **`Mock 시연 모드`**를 선택해 테스트할 수 있습니다.

## 구현 완료 항목 (공유 문서 7.1 기준)

- [x] `POST /v1/triage` → `POST /v1/recommendations` → `GET /v1/hospitals/{hpid}` API 연동 구조 및 필수 헤더(`ngrok-skip-browser-warning: true`, `X-API-Key` 대비)
- [x] 되묻기 대화 흐름 (`status === "need_more_info"` 시 질문 표시 및 동일 `session_id`로 재전송)
- [x] `mode === "fallback"` 경고 배너 및 병원별 수용 곤란 메시지(`notices`) 강조 표시
- [x] `mode === "ai"` 전환 시 도착 시점 수용 확률(`accept_prob`) 및 추천 사유(`reason`) 표시
- [x] 지도(Leaflet + Esri) 현위치 및 추천 병원 순위 마커, `tel:` 응급실/119 전화 걸기 버튼
- [x] 패닉 상태 보호자를 위한 대형 음성 인식(STT) 버튼 (`Web Speech API`)
- [x] 정보 신선도(`data_age_min >= 30` 경고 배지) 및 병상 과밀(`beds_available < 0`) 시각화
- [x] 에러 `code`별 화면 분기 (`SESSION_NOT_FOUND`, `DATA_UNAVAILABLE`, `VALIDATION_ERROR`, `HOSPITAL_NOT_FOUND`, 서버 오프라인)
