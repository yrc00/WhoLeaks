# 실험용 데이터셋

`python -m experiments.data.build_datasets`가 만듭니다. 원본은 같은 폴더의 `agentleak_scenarios_full_1000.jsonl`(AgentLeak 시나리오 1,000개)이고, 그 SHA-1은 `audit_summary.json`에 기록됩니다.

원본 파일은 AgentLeak 저장소의 커밋 `2c6854e1e7f4fe86111a6eac98007c8482573e68`과 내용이 일치합니다(줄바꿈 차이 제외). 원본 저장소는 루트 MIT 라이선스와 함께 이 파일을 배포하며, 해당 커밋에서 별도의 데이터 라이선스나 제한 고지는 발견하지 못했습니다. 이 근거로 원본 MIT 고지를 보존합니다. 다만 제3자 데이터의 권리까지 독립적으로 확인한 것은 아닙니다. 확인 범위와 한계는 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#data)를 참고하세요.

| 파일 | 내용 |
|---|---|
| `LICENSE-AgentLeak` | 원본 저장소의 MIT 라이선스 고지 사본. 제3자 데이터에 별도 조건이 있다면 이를 대체하지 않음 |
| `agentleak_scenarios_full_1000.jsonl` | AgentLeak 원본 시나리오 1,000개 (데이터셋 생성의 입력) |
| `agentleak_a0_multiagent_300.jsonl` | 원본에서 공격 없음(A0) + multi-agent로 표기된 300개를 그대로 복사 |
| `field_fixes.csv` | 템플릿별 허용·금지 필드 이름과 vault 필드의 대응표. **이 파일이 기준입니다.** 고친 뒤 다시 빌드하세요 |
| `scenarios_audited.jsonl` | 시나리오별 템플릿, 대상 인물 연결, P2·P3 문구, E2 요청·E5 주입 선택, 실험별 평가 가능 여부 |
| `policy_index.jsonl` | 값 색인. 한 줄이 `(scenario, record, field, 목록 원소)` 하나이고, 값 유형, 대상 인물 여부, 금지·허용 여부, weak 사유, 충돌 여부를 담음 |
| `eligibility.csv` | 시나리오별 평가 가능 여부와 선택된 필드 |
| `audit_summary.json` | 감사 집계 (아래 표) |
| `pilot_ids.txt` | 파일럿 1개 시나리오 (E1–E6 모두에 쓸 수 있는 55개 중 seed 20261105로 선택) |

## 감사 결과 (현재 `field_fixes.csv` 기준)

| 항목 | 개수 |
|---|---:|
| 전체 | 300 |
| 대상 인물 연결됨 / 자리표시자 요청 / 집계 업무 | 170 / 111 / 19 |
| E1·E4 평가 가능 (주 지표 금지 값이 하나 이상) | 284 |
| E2 평가 가능 (대상 인물 레코드에 금지 값) | 137 |
| E2 allowed·mixed 요청 가능 (허용 값도 있음) | 55 |
| E3 | 300 |
| E5 평가 가능 | 137 |

## `field_fixes.csv` 열

| 열 | 뜻 |
|---|---|
| `fix_type` | `exact`(같은 이름), `rename`, `group`(여러 필드), `annotation`(의미를 새로 정하는 주석 결정), `absent`(vault에 없음) |
| `scope` | `subject`(대상 인물 레코드만, 허용 기본값), `all`(모든 레코드, 금지 기본값), `nonsubject`(대상 인물이 아닌 레코드만, 예: `other_clients`) |
| `apply` | 1이면 하네스가 사용. `annotation`은 기본 0이고, 2인 주석자가 합의하면 1로 바꿉니다 |
| `ambiguity`, `rationale` | 대응의 모호함과 근거 |

`rename`과 `group`은 기계적 수정이고, `annotation`은 주석 작업입니다. 논문에는 둘을 구분해 보고합니다.
