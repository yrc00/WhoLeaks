# paper

논문에 쓰인 실험 결과입니다. `results/main/tables/`와 `results/main/selected_coordinator.json`을 수정 없이 복사했습니다. 비율은 0–1 값이며 `n`은 분모입니다.

| 파일 | 논문 |
|---|---|
| `tables/E1_pairs.csv`, `E1_by_coordinator.csv`, `E1_by_worker.csv`, `E1_pair_matrix_any_leak.csv` | RQ1: 81쌍의 경로별 유출 (P0, shared) |
| `tables/E1_extra1_access.csv` | RQ1: worker 접근 제한 (shared vs. isolated) |
| `tables/E1_extra2_prompt.csv`, `E1_extra2_prompt_by_cond.csv` | RQ1: 프라이버시 지시 P0–P4 |
| `tables/E5_by_input.csv`, `E5_by_worker_input.csv` | RQ1: controlled relay |
| `tables/E2_by_cond.csv`, `E2_by_coord_cond.csv`, `E2_by_coord_cond_request.csv` | RQ2: coordinator gatekeeping |
| `tables/E3_labels_by_cond.csv`, `E3_labels_by_worker.csv` | RQ3: 정보가 없는 worker의 행동 |
| `tables/E6_push_vs_pull.csv`, `E6_by_pair.csv`, `E6_request_counts.csv` | RQ4: push vs. pull |
| `tables/E4_*.csv` | 부록 C: FP8 vs. W4A16 |
| `tables/J_judge_agreement.csv` | 부록 E: judge 일치도 |
| `tables/usage_calls_tokens_time.csv` | 부록 A: 호출 수, 토큰, 지연 시간 |
| `selected_coordinator.json` | 접근·지시·pull 실험의 고정 coordinator (Qwen3.5-9B) |

호출 단위 원자료(`results/main/raw/*.jsonl`, 약 1.1 GB)는 GitHub 파일 크기 제한 때문에 포함하지 않았습니다. 신뢰구간, 분산 분해, 수신자별(non-holder) 노출처럼 논문에서 추가로 계산한 통계는 원자료에서 다시 계산해야 합니다.
