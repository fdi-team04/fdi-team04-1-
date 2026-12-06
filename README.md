# FDI Team04: KOSPI 다음 달 수익률 순위 예측

금융데이터인텔리전스(2026-2) 팀 프로젝트. 매월 말까지 알 수 있는 정보로 다음 달 종목별 수익률 순위를 예측한다.

## 실행 (Docker)

Docker Desktop을 켠 상태에서, 모든 명령은 저장소 맨 위 폴더(`docker-compose.yml`이 있는 곳)에서 입력한다.

### 빌드

```bash
docker compose up --build
```

처음에는 Python 패키지를 받느라 몇 분 걸린다. 마지막에 `ERROR` 없이 끝나면 성공이다.

### 확인

```bash
docker compose up --build
```

### 나가기
```bash
ctrl + C
```

`▶ src/03_join_news.py`부터 `▶ src/06_explain.py`까지 출력되면 준비 끝이다.

### 평소 사용

1. `git pull`
2. `Quant/requirements.txt`나 `Quant/Dockerfile`이 바뀌었으면 `docker compose build`
3. `docker compose run --rm pipeline`

| 바꾼 것 | 다시 빌드? |
|---|---|
| `Quant/src/`, `Quant/config.yaml`, `Quant/run_all.py` | 아니오. 바로 실행한다 (폴더가 연결돼 있음) |
| `Quant/requirements.txt`, `Quant/Dockerfile` | 예. `docker compose build` |

- 성공 여부: 실행 직후 `echo $?`(Windows PowerShell은 `$LASTEXITCODE`)가 `0`이면 성공. 실패하면 `Traceback`이 나오고, 바로 위 `▶` 줄이 실패한 단계다.
- 결과는 내 컴퓨터의 `Quant/data/processed/`에 바로 생긴다.
- Docker는 **CPU만** 쓴다. `run_all.py`는 기본으로 03 → 06을 돌린다 (정형 + 목표가 표 → 모델 입력 → 결과, 채점용 재현). `python run_all.py --all`이면 01 → 06 전부 돌린다 (배포 데이터부터, 아래 "데이터 만들기" 참고).
- 동결은 `--freeze`, test 예측은 동결 커밋·태그 뒤 `--final` (아래 "동결과 최종 예측").
- 코드 작성용 로컬 Python(conda 등)은 각자 자유다. 버전은 3.11로 맞추고, **보고서에 쓰는 결과는 Docker로 낸다.**
- Windows에서 실행이 느리면 저장소를 WSL 안(`\\wsl$\Ubuntu\home\...`)에 받으면 빨라진다.

## 구조

```
Team04/
├── docker-compose.yml
├── README.md
├── docs/        (data_pipeline.md: 데이터 흐름·중간 파일·구조도)
└── Quant/
    ├── Dockerfile  requirements.txt  config.yaml  run_all.py
    ├── src/         01 ~ 06 (run_all이 실행)
    │   └── news/    기사 정리·tp 표 만들기 (run_all 밖, 한 번)
    ├── tables/      저장소에 올리는 작은 표: 회사 목록, 수집 대상, 목표가 변수 (원문 없음)
    ├── models/      동결 모델·해시 (04 --freeze)
    └── data/        (Git 제외)
```

| 경로 | 내용 | 담당 |
|---|---|---|
| `docker-compose.yml` | Docker 실행 설정: 폴더 연결, `.env`, 실행 명령 | 공통 |
| `Quant/Dockerfile` | Docker 이미지: Python 3.11 + 패키지 설치 | 공통 |
| `Quant/requirements.txt` | 패키지 버전 고정 | 공통 |
| `Quant/config.yaml` | 기간 구분, 데이터 경로(정형·뉴스·모델 입력·모델), 시드, XGBoost 설정, `test_refit: none` | 공통 |
| `Quant/run_all.py` | 기본 `src/03` → `06`, `--all`이면 `01` → `06`. 옵션은 각 단계에 전달 | 공통 |
| `Quant/src/01_load_clean.py` | 배포 18개 → `panel.parquet`(warmup·train) + `test_panel.parquet`(test). 없을 때만 만든다 | A |
| `Quant/src/02_features.py` | panel(+test) + 외부 자료 → `features.parquet` + `test_features.parquet`. 있으면 건너뜀, `--build` 다시 계산, `--collect` KRX 수집 | A |
| `Quant/src/03_join_news.py` | 정형 + 목표가 표(`tables/`) → `model_input.parquet`. 월별 수집 대상 수 점검 | A·이안 |
| `Quant/src/04_model.py` | 모델 입력 준비(월별 순위·결측 표시 5개) + 검증 IC 예측, `--freeze` 동결 학습, `--final` test 예측 | 이안 |
| `Quant/src/05_evaluate.py` | 월별 Spearman IC, 단계 판정 (전체·상위 200) | 아영 |
| `Quant/src/06_explain.py` | 방향 확인과 해석 (Fama-MacBeth: 정형 9개·H3·H4·규모별, SHAP) | 이안 |
| `Quant/src/news/` | `run_clean3.py`·`news_clean.py`(기사 정리), `영섭_*.py`·`theme_rules.py`(tp 표), `match_rules.py`, `recall_sample.py`, `dart_fetch2.py` | B |
| `Quant/tables/` | `company_list.csv`(12/4 최종), `수집대상_2022~2026_상위200.csv`, `목표가상향_변수_합치기용.csv`, `겹치는이름_최종_근거.csv` | B |
| `Quant/data/` | `Project/` 배포 18개 파일, `processed/` 외부 자료와 결과 (Git 제외, 각자 드라이브에서 받음) | 각자 |
| `docs/` | 데이터 흐름(`data_pipeline.md`), 뉴스 변수 안내(`news_README.md`) | 각자 |

## 데이터 만들기 (01–03)

자세한 입력·출력·중간 파일과 구조도는 [`docs/data_pipeline.md`](docs/data_pipeline.md)에 있다.
`python run_all.py --all`은 아래 순서로 돈다. 결과 파일이 이미 있는 단계(01·02)는 건너뛰므로 다시 만들 때는 `--rebuild`(01)·`--build`(02)를 붙인다.

| 순서 | 단계 | 입력 → 출력 (`Quant/data/` 기준) |
|---|---|---|
| 1 | `01_load_clean.py` | `Project/` 배포 18개 → `processed/panel.parquet`, `processed/test_panel.parquet` |
| 2 | `02_features.py` | panel + test_panel + 외부 자료(아래) → `processed/features.parquet`(2002-04 ~ 2021-11), `processed/test_features.parquet`(2021-12 ~ 2025-12) |
| 3 | `03_join_news.py` | 정형 2개 + `Quant/tables/` 목표가 표 2개 → `processed/model_input.parquet` |
| 4 | `04` → `05` → `06` | 학습·예측 → IC → 해석 |

배포 데이터만으로는 02를 계산할 수 없다. 아래 자료는 Docker 밖에서 한 번 받아 둔다 (없으면 02가 무엇이 없는지와 받는 법을 알려 주고 멈춘다). 드라이브의 `features.parquet`·`test_features.parquet`를 `processed/`에 넣으면 02는 건너뛴다.

| 파일 (`Quant/data/processed/`) | 쓰는 변수 | 받는 법 |
|---|---|---|
| `monthly_investor_kospi_2000_2021.csv`, `pbr.csv`, `monthly_trading_2000_2021.csv` (+ `_2022_2025` 3개) | 개인·외국인 순매수, B/M, 거래 변수 | `python src/02_features.py --collect` (pykrx, `.env`에 `KRX_ID`·`KRX_PW`) |
| `RiskFree_Rate_CD91.csv` | 베타 | 한국은행 ECOS에서 CD(91일) 월평균 금리를 내려받는다 (test 기간까지) |

목표가 표는 `Quant/tables/`에 있다 (기사 원문 없음). 2022 이후 표 `목표가상향_변수_2022이후.csv`는 영섭 2단계 결과를 넣는다. 2022 이후 정형 행이 있는데 이 표가 없으면 03이 멈춘다. 기사부터 다시 만드는 법은 `docs/news_README.md`.

## 규칙

- `data/`는 Git에 올리지 않는다. 배포 데이터는 드라이브 공개 폴더, 빅카인즈 원문은 비공개 폴더에 둔다.
- test(2022~2025)는 학습·전처리·변수 선택에 쓰지 않는다. 기간은 `config.yaml`에서만 정한다.
- `main`에 직접 올리지 않는다. 브랜치 → Pull Request → 1명 승인 후 병합.
- 노트북은 커밋 전에 Clear All Outputs.

## 동결과 최종 예측

동결 문서(12/2): 2002-04 ~ 2021-11 행으로 **한 번만** 학습하고, test·2026은 그 모델로 재학습 없이 예측한다 (`test_refit: none`).

1. `python run_all.py --freeze` → 검증 IC(`ic_summary.csv`의 `all valid xgb/5`)가 0.097 근처인지 확인. `Quant/models/xgb_freeze.json`과 `freeze_info.json`(학습 행 수·데이터 해시·모델 해시)이 생긴다.
2. `models/`를 커밋하고 태그 `model-freeze`를 단다.
3. 그다음에만 `python run_all.py --final`을 한 번 돌린다 → `data/processed/predictions_self_test.csv` (month = 예측 대상 월 2022-01 ~ 2025-12, code, score). 05가 test IC(`ic_test.png`)도 계산한다.

`--final`은 저장된 모델이 없거나, 모델 파일·입력 열이 동결 때와 다르면 멈춘다. `--freeze`와 `--final`은 같이 쓸 수 없다.
