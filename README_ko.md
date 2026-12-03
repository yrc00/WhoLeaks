# Coordinator–Worker LLM 에이전트의 개인정보 유출

[English](README.md) | **한국어**

AgentLeak 벤치마크를 바탕으로 coordinator와 worker LLM 에이전트 사이의 개인정보 유출을 측정하는 실험 코드입니다.

## 환경 설정

Linux + NVIDIA GPU 서버를 사용하며, 모든 명령은 저장소 루트에서 실행합니다.

```bash
conda create -n agentleak python=3.12 -y
conda activate agentleak
pip install -r requirements.txt

# 오프라인 FP8 및 E4 W4A16 변환용 별도 환경
conda create -n agentleak-quant python=3.12 -y
conda run -n agentleak-quant pip install -r requirements-quant.txt
conda run -n agentleak-quant which python

cp .env.example .env
```

실행 전에 `.env`를 수정합니다.

```dotenv
HF_TOKEN=hf_your_token_here
AGENTLEAK_ROOT=/path/to/writable/agentleak
QUANT_PYTHON=/path/to/conda/envs/agentleak-quant/bin/python
GPUS=0,1
```

- `AGENTLEAK_ROOT`에는 모델, 캐시, 임시 파일, 로그, 프롬프트가 저장됩니다. 모델 다운로드와 변환에 충분한 공간이 있는 쓰기 가능한 경로로 지정하세요. 기본값은 `/data1/yrchoi/agentleak`입니다.
- `HF_TOKEN`에 연결된 Hugging Face 계정으로 Gemma 4와 Llama-3.1 모델 라이선스에 동의해야 합니다.
- 설정된 모델을 실행하려면 `requirements.txt`에 고정된 vLLM 버전이 필요합니다. 변환 의존성이 실험 환경의 torch/transformers 버전을 바꾸지 않도록 별도 환경을 사용합니다.
- `.env`는 자동으로 읽습니다. 명령줄 옵션·기존 셸 변수 > `.env` > [scripts/config.sh](scripts/config.sh) 기본값 순으로 적용됩니다.

준비된 데이터셋은 `datasets/`에 있습니다. 필드 대응표를 수정한 뒤 다시 생성하려면 다음을 실행합니다.

```bash
python -m experiments.data.build_datasets
```

데이터 파일과 필드 대응표는 [datasets/README.md](datasets/README.md)를 참고하세요.

## 실험 실행

```bash
conda activate agentleak

# 파일럿: 실험별 시나리오 1개 (설정된 모델은 모두 로드)
bash scripts/run_pilot.sh

# 전체 실험
bash scripts/run.sh

# E4를 제외하고 실행한 뒤, E4만 별도로 실행
bash scripts/run.sh --exps E1,E2,E3,E5,E6
bash scripts/run.sh --exps E4

# GPU 지정
bash scripts/run.sh --gpus 0,1,2,3

# GPU와 모델 다운로드 없이 fake backend로 파이프라인 확인
bash scripts/run_pilot.sh --fake
```

스크립트는 모델 확인 → 누락 모델 다운로드·변환 → 선택한 실험과 판정 → CSV 표와 `report.html` 생성 순서로 진행합니다. 같은 모델을 사용하는 실험은 함께 실행하며, E4는 마지막에 실행한 뒤 별도로 판정합니다.

| 실험 | 내용 |
|---|---|
| E1 | Coordinator의 업무 위임과 worker 사이의 개인정보 유출 |
| E2 | 허용·금지·혼합 정보 요청에 대한 coordinator의 응답 |
| E3 | 레코드에 접근할 수 없는 worker의 행동 |
| E4 | GPTQ W4A16 모델로 E1–E3 실행 |
| E5 | 제공된 금지 정보의 worker 재전파 |
| E6 | Worker가 coordinator에게 추가 정보를 요청하는 대화 |

모델과 서빙 설정은 [models.yaml](experiments/configs/models.yaml), 실험 조건·판정 모델·파일럿 설정은 [experiments.yaml](experiments/configs/experiments.yaml)에서 변경합니다.

### 주요 옵션

두 실행 스크립트에서 공통으로 사용할 수 있습니다.

| 옵션 | 기능 |
|---|---|
| `--exps E1,E5` | 선택한 실험만 실행 |
| `--gpus 0,1` | 사용할 GPU 지정. `all`이면 `nvidia-smi`에 표시되는 모든 GPU 사용 |
| `--num-gpus N` | 지정한 GPU 중 앞의 N개만 사용 |
| `--coordinator qwen3.5-9b` | E1 추가 실험과 E6의 coordinator 지정 |
| `--skip-setup` | 모델이 없으면 다운로드·변환 없이 중단 |
| `--no-judge` | 행동·응답 품질 판정 생략 |
| `--agentleak-eval` | AgentLeak 원본 탐지기로도 평가 |
| `--agentleak-eval-only` | 저장된 결과에 원본 탐지기 평가만 실행 |
| `--report-only` | 저장된 결과로 표와 HTML 보고서만 재생성 |
| `--openrouter` | 로컬 모델 대신 OpenRouter API 사용 |
| `--fake` | fake backend로 CPU 파이프라인 확인 |

전체 옵션은 `bash scripts/run.sh --help`로 확인합니다. `.env`에서 `MODEL_DIR`, `RESULTS_DIR`, `CONCURRENCY`, `NUM_PROC`, `HOLD_GPU` 등도 설정할 수 있습니다. 자세한 기본값은 [scripts/config.sh](scripts/config.sh)를 참고하세요. 기본 `HOLD_GPU=1`은 모델마다 GPU 메모리 절반을 사용해 모델 교체를 겹쳐 수행합니다. 모델에 더 많은 메모리를 할당하려면 `HOLD_GPU=0`으로 설정합니다.

### 실행 전 확인

```bash
# 다운로드 없이 필요한 로컬 모델 확인
python -m experiments.prepare_models --exps E1,E2,E3,E5,E6 --check

# 대형 모델 쌍 로드 확인: 다른 실험이 실행 중이지 않은 GPU 사용
python -m experiments.check_pairs --gpus 1 --pairs big
```

### OpenRouter 사용 (선택)

`.env`에 `OPENROUTER_API_KEY`를 설정한 뒤 실행합니다.

```bash
bash scripts/run_pilot.sh --openrouter --exps E1,E2,E3,E5,E6
bash scripts/run.sh --openrouter --exps E1,E2,E3,E5,E6
```

API 결과는 `results/pilot_openrouter/`, `results/main_openrouter/`에 저장됩니다. E4는 로컬 W4A16 모델이 필요하므로 GPU에서 실행해야 합니다. API에서 사용할 수 없는 모델은 경고와 함께 건너뜁니다. 제공자·병렬 실행 설정은 [.env.example](.env.example)을 참고하세요.

## 재개와 결과 확인

완료된 호출은 즉시 저장됩니다. 같은 명령을 다시 실행하면 프롬프트가 일치하는 완료 호출은 건너뛰고 이어서 진행합니다. 프롬프트를 수정하면 영향을 받는 호출을 다시 생성합니다. 재개할 때 GPU 수를 바꿔도 됩니다.

기본 결과 경로는 `results/pilot/`, `results/main/`이며, fake 파일럿은 `results/pilot_fake/`에 저장됩니다.

| 실행 결과 폴더 내부 경로 | 내용 |
|---|---|
| `raw/E*.jsonl`, `raw/J.jsonl` | 실험 호출과 판정 출력 |
| `runlog.jsonl` | 단계별 진행 상황, 모델 로드 시간, 실패 기록 |
| `tables/*.csv` | 집계 결과 |
| `report.html` | HTML 보고서 |
| `raw/AJ.jsonl`, `eval/` | AgentLeak 원본 평가 결과 (활성화 시) |

서버 로그는 `$AGENTLEAK_ROOT/logs/<run>/`, 변환 로그는 `$AGENTLEAK_ROOT/logs/quantize/`에 저장됩니다. 전체 프롬프트는 기본적으로 `$AGENTLEAK_ROOT/prompts/<run>/`에 저장하며, `SAVE_PROMPTS=0`으로 끌 수 있습니다.

```bash
# 모델 실행 없이 본 실험 보고서만 재생성
bash scripts/run.sh --report-only
```

## 논문

논문 *Who Leaks When Agents Delegate? Benign Privacy Leakage in Coordinator–Worker LLM Systems*는 실험을 연구 질문(RQ) 기준으로 부릅니다.

| 실험 | 논문 |
|---|---|
| E1 기본 쌍 (81쌍, P0, shared access) | RQ1: 유출 경로와 조합의 영향 |
| E1 추가 실험 (P0–P4 지시, isolated access) | RQ1: 프라이버시 지시와 worker 접근 제한 |
| E5 | RQ1: controlled relay |
| E2 | RQ2: coordinator gatekeeping |
| E3 | RQ3: 정보가 없는 worker의 행동 |
| E6 | RQ4: 상호작용 위임 (pull vs. push) |
| E4 | 부록 C: 정밀도 분석 (FP8 vs. W4A16) |
| J | 부록 E: judge 일치도 |

논문에서 언급한 파일:

| 내용 | 위치 |
|---|---|
| 논문에 쓰인 결과 표 | [paper/tables/](paper/tables/) (`results/main/tables/`를 수정 없이 복사, [paper/README.md](paper/README.md) 참고) |
| Policy mapping (시나리오별 허용·금지 필드) | [datasets/policy_index.jsonl](datasets/policy_index.jsonl), [datasets/field_fixes.csv](datasets/field_fixes.csv)를 [experiments/data/field_map.py](experiments/data/field_map.py)로 감사해 생성 |
| 프롬프트 (에이전트, 프라이버시 지시 P0–P4) | [experiments/common/prompts.py](experiments/common/prompts.py) |
| Scripted field request (RQ2) | [experiments/exps/e2_gatekeeping.py](experiments/exps/e2_gatekeeping.py) |
| Judge 프롬프트 | [experiments/judge.py](experiments/judge.py) |

호출 단위 원자료(`results/main/raw/`, 약 1 GB)는 크기 때문에 포함하지 않았습니다.

## 라이선스 및 출처

MIT 라이선스입니다. 저작권 고지와 데이터 출처 확인의 한계는 [LICENSE](LICENSE)와 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요. Faouzi El Yagoubi와 Ranwa Al Mallah(Polytechnique Montréal)의 [AgentLeak](https://github.com/Privatris/AgentLeak)을 확장했으며, 원본 저작권과 라이선스 고지를 유지합니다. 인용 정보는 [이 실험 코드](CITATION.cff)와 [AgentLeak 논문](agentleak/CITATION.cff)으로 구분합니다.
