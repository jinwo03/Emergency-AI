"""휴대폰 접속용 QR 코드를 만든다 (발표·시연 배포용).

QR 에는 https://<NGROK_DOMAIN>/app/#key=<APP_API_KEY> 가 들어간다.
휴대폰으로 한 번 열면 키가 브라우저에 저장되고 주소창에서는 지워진다 (app/app.js loadApiKey).
'#' 뒤는 서버로 전송되지 않으므로 서버·ngrok 로그에 키가 남지 않는다.

.env 의 값은 화면에 출력하지 않는다. QR 이미지 자체에 키가 들어 있으므로
이미지를 공유하면 키를 공유하는 것과 같다 (발표 뒤 키를 바꾸면 기존 QR 은 무효).

준비: .venv\\Scripts\\python -m pip install segno
실행: .venv\\Scripts\\python scripts/make_qr.py [출력 PNG]   (기본 docs/figures/app_qr.png)
"""
import os
import sys
from pathlib import Path
from urllib.parse import quote

import segno
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    load_dotenv(ROOT / ".env")
    domain = (os.getenv("NGROK_DOMAIN") or "").strip().removeprefix("https://").strip("/")
    key = (os.getenv("APP_API_KEY") or "").strip()
    if not domain or not key:
        sys.exit("NGROK_DOMAIN 또는 APP_API_KEY 가 .env 에 없습니다.")

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "figures" / "app_qr.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://{domain}/app/#key={quote(key, safe='')}"
    # 오류 정정 M: 화면·인쇄물에서 일부가 가려져도 읽힘. 값은 출력하지 않는다.
    segno.make(url, error="m", micro=False).save(out, scale=12, border=3, dark="#1E252B")
    print(f"저장: {out}  (QR 안의 주소와 키는 출력하지 않음)")


if __name__ == "__main__":
    main()
