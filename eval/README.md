# Triage 평가

| 파일 | 용도 |
|---|---|
| `scenarios.csv` | 개발용 201건. 오류 분석과 규칙 튜닝에 사용 |
| `scenarios_holdout.csv` | 검증용 61건. **12/10 에 이 세트의 위급 과소분류 5건 유형으로 규칙을 추가해서, 이후 점수는 성능 보고에 쓰지 않는다** |
| `scenarios_holdout2.csv` | 검증용 2 (60건, 12/10). 위 규칙을 만들기 전에 확정했다. **12/12 에 이 세트의 위급 과소분류 2건 유형(패혈증·당뇨 응급)으로 규칙을 추가해서, 이후 점수는 성능 보고에 쓰지 않는다** |
| `scenarios_holdout3.csv` | 검증용 3 (36건, 12/12). 패혈증 12·당뇨 응급 10·비슷한 경증 14. 위 규칙을 만들기 전에 확정 (SHA256 13927FBD…B20D30). 튜닝 금지. 같은 사람이 문제와 규칙을 썼고 규칙 작성 전 오답을 봤으므로, 팀원이 쓴 문제로 다시 확인해야 한다 |
| `v1_run/cases_qwen_v1.csv` | v1(Qwen 2.5 7B) 개발용 세트 평가 기록. `--replay`로 재사용 |
| `run_eval.py` | 평가 실행 |
| `compare.py` | 결과 비교표 출력 |

```powershell
.venv/Scripts/python.exe -m eval.run_eval --backend llm --set holdout
.venv/Scripts/python.exe -m eval.run_eval --backend llm --set holdout --no-safety   # 규칙 보정 끔 (LLM 단독)
.venv/Scripts/python.exe -m eval.run_eval --replay eval/v1_run/cases_qwen_v1.csv    # Ollama 없이 후처리만 비교
.venv/Scripts/python.exe -m eval.compare
```

주의: 개발용 세트 점수는 규칙을 그 세트의 오답을 보고 만들었기 때문에 실제보다 높게 나온다.
성능 보고는 검증용 2 세트(`--set holdout2`) 기준으로 한다.
검증용 2도 규칙 작성자가 썼으므로 표현이 규칙과 닮았을 수 있다. 팀원이 새로 쓴 문제로 한 번 더 확인하면 좋다.
