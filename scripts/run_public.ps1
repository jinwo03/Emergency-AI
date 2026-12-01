# 서버를 ngrok 고정 주소로 외부에 연다 (데모·앱 연결용).
#
# 준비 (한 번만)
#   1. ngrok 계정의 무료 고정 도메인 확인: https://dashboard.ngrok.com/domains
#   2. ngrok config add-authtoken <토큰>     (토큰은 ngrok 설정 파일에 저장됨, 저장소에 넣지 않음)
#   3. .env 에 추가:
#        APP_API_KEY=<앱과 나눠 가질 임의의 긴 문자열>
#        NGROK_DOMAIN=<고정 도메인, 예: xxx.ngrok-free.app>
#
# 실행: powershell -ExecutionPolicy Bypass -File scripts/run_public.ps1
# 끄기: Ctrl+C (ngrok 이 끝나면 서버도 같이 끈다)
# 확인: python scripts/smoke_test.py --base https://<NGROK_DOMAIN>

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

# .env 값은 python-dotenv 로 읽는다. API 키 값은 출력하지 않고 있는지만 본다.
# 파이썬 코드에는 작은따옴표만 쓴다 (PowerShell 5.1 은 외부 프로그램 인자의 큰따옴표를 지운다).
$check = @'
import os, sys
from dotenv import load_dotenv
load_dotenv('.env')
if not os.getenv('APP_API_KEY'):
    sys.exit('APP_API_KEY 가 없습니다. 키 없이 외부에 열 수 없습니다 (.env 에 추가).')
print(os.getenv('NGROK_DOMAIN') or '')
'@
$domain = & $python -c $check
if ($LASTEXITCODE -ne 0) { exit 1 }
if (-not $domain) { Write-Error "NGROK_DOMAIN 이 없습니다 (.env 에 고정 도메인 추가)." }

$server = Start-Process -FilePath $python -ArgumentList "-m", "uvicorn", "server.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -PassThru -NoNewWindow
try {
    Start-Sleep -Seconds 3
    Write-Host "서버: http://127.0.0.1:8000  외부 주소: https://$domain"
    ngrok http 8000 --url "https://$domain"
}
finally {
    Stop-Process -Id $server.Id -ErrorAction SilentlyContinue
}
