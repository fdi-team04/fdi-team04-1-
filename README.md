# FDI Team04: KOSPI 다음 달 수익률 순위 예측

금융데이터인텔리전스(2026-2) 팀 프로젝트. 매월 말까지 알 수 있는 정보로 다음 달 종목별 수익률 순위를 예측한다.

## 재현: 최종 예측 다시 만들기

공식 최종 예측(`--final`)은 2026-12-12에 **한 번** 실행했다. 동결 모델(`Quant/models/`, 태그 `model-freeze`)을 재학습 없이 썼다. 아래 절차는 처음 보는 사람이 그 결과를 똑같이 다시 만들어 확인하는 점검이다. 동결 모델을 읽기만 하므로 제출 결과는 바뀌지 않는다. `--freeze`는 실행하지 않는다.

공식 실행은 test 정형 파일로 드라이브 12/9 `test_features.parquet`를 썼다. 이 절차는 그 파일을 받지 않고 02로 새로 만든다. 새로 만든 파일로도 예측이 바이트까지 같다.

### 1. 준비

- Docker Desktop을 켜 둔다. 명령은 모두 저장소 맨 위 폴더(`docker-compose.yml`이 있는 곳)에서 입력한다.
- 저장소를 받는다.

```bash
git clone https://github.com/fdi-team04/fdi-team04-1-.git
```

```bash
cd fdi-team04-1-
```

`main`에 아직 머지되기 전이면 브랜치를 바꾼다.

```bash
git checkout merge-test2-into-main
```

동결 모델(`Quant/models/`)과 뉴스 표(`Quant/tables/`)는 Git에 있으므로 따로 받지 않는다.

### 2. 드라이브에서 받을 파일 (10개, 약 46MB)

팀 드라이브: https://drive.google.com/drive/folders/10KvLOTPNMj8fSRgCIDSxibG9YGLlMwo_

```
팀 드라이브 (위 링크)
├── 정형 데이터/
│   ├── 01, 02 파일 출력 데이터/   features.parquet, panel.parquet, test_panel.parquet
│   ├── 외부 데이터 (2000-2021)/   monthly_investor_kospi_2000_2021.csv, monthly_trading_2000_2021.csv,
│   │                              pbr.csv, RiskFree_Rate_CD91.csv
│   └── 외부 데이터 (2022-2025)/   monthly_investor_kospi_2022_2025.csv, monthly_trading_2022_2025.csv,
│                                  pbr_2022_2025.csv
└── 최종실행결과/final_processed/   predictions_self_test.csv (공식 제출 파일, 6번에서 비교용)
```

받은 10개는 모두 `Quant/data/processed/`에 하위 폴더 없이 넣는다.

- 같은 폴더의 다른 파일(`test_features.parquet`, `train_investor_riskfree_pbr_trading.csv`, `test_investor_riskfree_pbr_trading.csv`)은 받지 않는다.
- 드라이브 맨 위의 `외부데이터` 폴더(DART·KRX)와 `정형 데이터/외부 데이터 (2026)`도 이 절차에서는 쓰지 않는다.
- `features.parquet`는 동결 모델을 학습한 파일 그대로다. 02로 다시 계산하면 값은 같아도 끝자리 차이로 순위 동점 처리가 달라진다 (아래 "동결과 최종 예측" 참고).
- 위 10개 말고는 넣지 않는다. 특히 예전에 만든 `test_features.parquet`가 있으면 02가 새로 만들지 않고 그 파일을 쓰므로 지운다.
- 배포 18개 파일(`Quant/data/Project/`)은 이 절차에서 쓰지 않는다. 패널 파일이 있으면 01이 건너뛴다.

### 3. `data/` 폴더 구조 (실행 전)

```
Quant/data/
└── processed/
    ├── panel.parquet
    ├── test_panel.parquet
    ├── features.parquet
    ├── monthly_investor_kospi_2000_2021.csv
    ├── monthly_investor_kospi_2022_2025.csv
    ├── pbr.csv
    ├── pbr_2022_2025.csv
    ├── monthly_trading_2000_2021.csv
    ├── monthly_trading_2022_2025.csv
    └── RiskFree_Rate_CD91.csv
```

### 4. 받은 파일 확인

`Quant/data` 폴더로 가서 해시 목록(`Quant/inputs_sha256.txt`)과 대조한다. 10줄이 모두 `OK`여야 한다.

```bash
cd Quant/data
```

macOS:

```bash
shasum -a 256 -c ../inputs_sha256.txt
```

Windows(Git Bash)·Linux:

```bash
sha256sum -c ../inputs_sha256.txt
```

Windows에서 Git Bash가 없으면 파일마다 해시를 보고 `inputs_sha256.txt`의 값과 눈으로 비교한다 (대소문자는 무시).
명령 프롬프트는 `certutil -hashfile 파일경로 SHA256`, PowerShell은 `Get-FileHash 파일경로`.

`FAILED`가 나온 파일은 드라이브에서 다시 받는다.

```bash
cd ../..
```

### 5. 실행

처음 한 번은 이미지를 만든다 (몇 분 걸린다).

```bash
docker compose build
```

최종 예측을 다시 만든다. 01 → 06을 모두 돌리며 3분쯤 걸린다 (Apple M 계열 CPU에서 약 2분 40초, 이미지 빌드 시간 제외).

```bash
docker compose run --rm pipeline python run_all.py --all --final
```

로그에서 확인할 줄:

- `[01] data/processed/panel.parquet 있음 → 건너뜀`, `[01] data/processed/test_panel.parquet 있음 → 건너뜀`
- `[02] features.parquet 있음 → 그대로 두고 test_features.parquet만 만든다`
- `[04] predictions_self_test.csv 저장: 예측 대상 월 2022-01 ~ 2025-12, 36,305행 (동결 모델, 재학습 없음)`
- `[04] 경고`로 시작하는 줄이 없어야 한다

02가 입출력 오류(`OSError`, `Input/output error` 등)로 멈추면 같은 명령을 한 번 더 실행한다. 그래도 멈추거나 6번 해시가 다르면 `Quant/data/processed/test_features.parquet`를 지우고 다시 실행한다.

### 6. 결과 확인

```bash
shasum -a 256 Quant/data/processed/predictions_self_test.csv
```

Windows 명령 프롬프트는 `certutil -hashfile Quant\data\processed\predictions_self_test.csv SHA256`, PowerShell은 `Get-FileHash Quant\data\processed\predictions_self_test.csv`(대문자로 나온다).

| 확인할 것 | 기대값 |
|---|---|
| `predictions_self_test.csv` sha256 | `28eca286378db4f159378441e3a302fd0bec638b8a544e83ba0c1b66f93b3656` |
| `predictions_self_test.csv` 행 수 | 36,305행 (헤더 제외), 열 `month, code, score` |
| `ic_summary.csv`의 `all,test,xgb/5` 평균 IC | 0.1309 (`0.13085102…`) |
| `ic_summary.csv`의 `all,valid,xgb/5` 평균 IC | 0.0971 |

공식 실행의 제출 파일은 드라이브 `최종실행결과/final_processed/predictions_self_test.csv`에 있다. 받아서 해시를 비교해도 된다.

- 2026-12-12 Apple M 계열(arm64) Docker에서 이 절차로 확인했다. 공식 실행 기록에는 x86 Docker에서도 같은 해시가 나왔다고 적혀 있다. 해시가 다르면 위 IC 값으로 대조한다 (CPU에 따라 소수점 끝자리가 달라질 수 있다).
- 처음부터 다시 하려면 `Quant/data/processed/`에서 2번의 10개 말고 생긴 파일을 지운다. 특히 `test_features.parquet`가 남아 있으면 02가 다시 만들지 않는다.
- 패널 파일을 넣지 않으면 01이 배포 18개 파일(`Quant/data/Project/`)로 패널을 새로 만든다. 이렇게 만든 패널은 드라이브 패널과 행·열이 같고, `test_panel`의 `market_cap` 439행만 맨 끝 자리(상대 오차 1e-16)가 다르다. 그래도 36,305행 중 2행의 점수가 달라져(최대 0.002) 해시가 달라진다(`fd3fff47…`, test IC 0.130849). 같은 해시를 내려면 드라이브의 패널 파일을 쓴다.

## 실행 (Docker)

Docker Desktop을 켠 상태에서, 모든 명령은 저장소 맨 위 폴더(`docker-compose.yml`이 있는 곳)에서 입력한다.

### 빌드

```bash
docker compose build pipeline
```
처음에는 Python 패키지를 받느라 몇 분 걸린다. 이 명령은 이미지만 빌드하고 파이프라인은 실행하지 않는다.

### 환경 켜기

```bash
docker compose up -d pipeline
```
컨테이너가 대기 상태로 켜진다. 파이프라인은 자동 실행되지 않는다.

### 파이프라인 실행
```bash
docker compose run --rm pipeline python run_all.py
```

특정 스크립트만 실행하려면 명령을 바꾼다. 예: `docker compose run --rm pipeline python src/compare_models.py`

### 환경 끄기
```bash
docker compose stop pipeline
```

### 평소 사용

1. `git pull`
2. `Quant/requirements.txt`나 `Quant/Dockerfile`이 바뀌었으면 `docker compose build`
3. 파이프라인이 필요할 때만 `docker compose run --rm pipeline python run_all.py`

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

## 실행 순서 (프로젝트 구조)

```
준비 (사람이 한 번) → 01 → 02 → 03 → 04 → 05 → 06 → 동결 (--freeze) → 최종 예측 (--final, 한 번)
```

- **준비**: 드라이브에서 `data/`에 자료를 넣고, 뉴스 표(`tables/`)를 만든다. `run_all.py` 밖에서 한 번 한다.
- **01 ~ 06**: `run_all.py`가 `src/0*.py`를 파일 이름 순서대로 실행한다. 결과가 이미 있는 01·02는 건너뛴다.
- **동결 → 최종 예측**: 아래 "동결과 최종 예측" 참고.

### 실행 명령

| Docker (저장소 맨 위 폴더) | 로컬 (`Quant` 폴더) | 도는 단계 | 언제 |
|---|---|---|---|
| `docker compose run --rm pipeline` | `python run_all.py` | 03 → 06 | 평소 (정형·뉴스 표가 있을 때) |
| `docker compose run --rm pipeline python run_all.py --all` | `python run_all.py --all` | 01 → 06 | 배포 데이터부터, 또는 `test_features.parquet`를 만들 때 |
| `docker compose run --rm pipeline python run_all.py --freeze` | `python run_all.py --freeze` | 03 → 06 + 동결 모델 저장 | 동결할 때 한 번 |
| `docker compose run --rm pipeline python run_all.py --final` | `python run_all.py --final` | 03 → 06 + test 예측 | 동결 커밋·태그 **뒤에** 한 번 |
| `docker compose run --rm pipeline python src/build_dataset_2026.py` | `python src/build_dataset_2026.py` | 2026 입력 `model_input_raw_2026` (2025-12 ~ 2026-05 행) | 2026 배포 자료가 생긴 뒤 (필요한 파일: 드라이브 `2026 평가 데이터/README_2026.md`) |

옵션은 각 단계에 그대로 전달된다 (`--all --rebuild`이면 01을 다시 만들고, `--all --build`이면 02를 다시 계산). 보고서에 쓰는 결과는 Docker로 낸다.

### 단계별 입력 → 출력

파일은 `Quant/data/processed/` 기준이다.

| 순서 | 파일 | 읽는 것 | 만드는 것 | 건너뛰기·옵션 |
|---|---|---|---|---|
| 01 | `src/01_load_clean.py` | `data/Project/` 배포 18개 | `panel.parquet` (warmup·train), `test_panel.parquet` (test) | 있으면 건너뜀. `--rebuild`로 다시 |
| 02 | `src/02_features.py` | panel·test_panel + 외부 자료 7개 | `features.parquet` (2002-04 ~ 2021-11), `test_features.parquet` (2021-12 ~ 2025-11, target 있는 행) | 있으면 건너뜀 (없는 것만 만듦). `--build` 다시 계산, `--collect` KRX 수집 |
| 03 | `src/03_join_news.py` | 정형 2개 + `tables/` 목표가 표 2개 | `model_input.parquet` | 2022 이후 행이 있는데 2022이후 뉴스 표가 없으면 멈춤 |
| 04 | `src/04_model.py` | `model_input.parquet` | `predictions.parquet` (검증 IC) / `--freeze`: `Quant/models/` / `--final`: `predictions_self_test.csv` | 필요한 열이 없으면 멈춤 |
| 05 | `src/05_evaluate.py` | `predictions.parquet` | `ic_monthly.csv`, `ic_summary.csv`, `ic_by_year.csv`, `ic_judge.csv`, `ic_valid.png` (`--final` 뒤 `ic_test.png`) | |
| 06 | `src/06_explain.py` | `model_input.parquet` | `explain_fm.csv`, `explain_shap.csv`, `explain_shap.png` | test 행은 쓰지 않음 |

자세한 중간 파일·구조도·결측 규칙은 [`docs/data_pipeline.md`](docs/data_pipeline.md)에 있다.

### 준비 1: 외부 자료 (02 입력)

배포 데이터만으로는 02를 계산할 수 없다. 아래 자료는 Docker 밖에서 한 번 받아 둔다 (없으면 02가 무엇이 없는지와 받는 법을 알려 주고 멈춘다). 드라이브의 `features.parquet`를 `processed/`에 넣으면 02는 train 계산을 건너뛴다.

| 파일 (`Quant/data/processed/`) | 쓰는 변수 | 받는 법 |
|---|---|---|
| `monthly_investor_kospi_2000_2021.csv`, `pbr.csv`, `monthly_trading_2000_2021.csv` (+ `_2022_2025` 3개) | 개인·외국인 순매수, B/M, 거래 변수 | 팀 드라이브 `정형 데이터/외부 데이터 (2000-2021)`, `(2022-2025)`. 직접 받으려면 `python src/02_features.py --collect` (pykrx·exchange_calendars 설치, `.env`에 `KRX_ID`·`KRX_PW`) |
| `RiskFree_Rate_CD91.csv` | 베타 | 팀 드라이브 `정형 데이터/외부 데이터 (2000-2021)` (2000-01 ~ 2025-12). 원천은 한국은행 ECOS CD(91일) 월평균 금리 |

### 준비 2: 뉴스 표 (03 입력)

목표가 표 2개는 `Quant/tables/`에 있다 (기사 원문 없음): train `목표가상향_변수_합치기용.csv`(2001-01 ~ 2021-12), 2022 이후 `목표가상향_변수_2022이후.csv`(2022-01 ~ 2026-06, 12/8 추가). 2022 이후 정형 행이 있는데 2022이후 표가 없으면 03이 멈춘다. 표를 기사부터 다시 만들 때만 아래 순서를 따른다 (자세한 법은 [`docs/news_README.md`](docs/news_README.md)).

| 순서 | 실행 (`Quant` 폴더) | 결과 |
|---|---|---|
| 1 | `python src/news/run_clean3.py <기사 엑셀 폴더> <출력 폴더>` | `articles_clean.csv` (원문 포함), `article_counts_code_month.csv` (종목·월 기사 수, 점검용) |
| 2 | `python src/news/영섭_테마스크리닝.py <출력 폴더>/articles_clean.csv --start=2022-01 --end=2026-06` | `theme_monthly.csv` (원문 없음) |
| 3 | `python src/news/영섭_목표가변수_2022이후.py <출력 폴더>/theme_monthly.csv <수집대상 폴더> 2022-01 2026-06` | `목표가상향_변수_2022이후.csv` → `tables/`로 옮김 |

- 2022 이후 기사는 신규 종목이 들어간 회사 목록으로 정리한다: 1번 앞에 `COMPANY_LIST=tables/company_list_최종.csv`를 붙인다 (기본값은 `company_list.csv`).
- 1번은 train과 같은 매칭 보정(`아영_정리보정.py`: 이름 사용 기간 + match_rules v2)을 거친다. 12/12 전 코드는 이 보정이 빠져 있어서 지주사 분할로 이름이 겹치는 종목(오리온, 종근당, BGF리테일, 우리금융지주 등)의 기사가 모두 빠졌다. 출력 폴더의 `deduped_names.pkl`이 있으면 엑셀을 다시 읽지 않고 빨리 끝난다.
- 3번의 `<수집대상 폴더>`는 `tables`다 (`수집대상_2022_상위200.csv` ~ `수집대상_2026_상위200.csv`, 영섭 작성).

## 파일 구조

### 저장소 (Git에 있음)

```
fdi-team04-1-/
├── README.md
├── docker-compose.yml               Docker 실행 설정 (Quant/를 컨테이너 /app에 연결)
├── .gitignore                       data/, .env, *.xlsx 제외
├── .gitattributes                   inputs_sha256.txt 줄바꿈을 LF로 고정 (Windows에서도 해시 대조가 되게)
├── docs/
│   ├── data_pipeline.md             데이터 흐름·중간 파일·구조도 (자세한 판)
│   └── news_README.md               뉴스 변수(tp_up) 만드는 법
└── Quant/
    ├── Dockerfile                   Python 3.11 + requirements.txt
    ├── requirements.txt             패키지 버전 고정
    ├── config.yaml                  기간, 경로, seed, XGBoost 설정, test_refit: none
    ├── run_all.py                   src/0*.py를 번호 순서로 실행
    ├── inputs_sha256.txt            재현 입력 10개의 sha256 (위 "재현" 절 4번)
    ├── src/
    │   ├── 01_load_clean.py         배포 18개 → panel
    │   ├── 02_features.py           panel + 외부 자료 → features
    │   ├── 03_join_news.py          정형 + 뉴스 표 → model_input
    │   ├── 04_model.py              검증 IC, --freeze, --final
    │   ├── 05_evaluate.py           월별 IC
    │   ├── 06_explain.py            Fama-MacBeth, SHAP
    │   ├── make_trading_days.py     (지금 쓰지 않음)
    │   └── news/                    뉴스 표 만들기 (run_all 밖)
    │       ├── run_clean3.py        기사 정리 (news_clean.py + 아영_정리보정.py)
    │       ├── 아영_정리보정.py       매칭 보정: 이름 사용 기간 + match_rules v2 후처리 (train과 같은 방식)
    │       ├── news_clean.py
    │       ├── 영섭_테마스크리닝.py   테마별 기사 수 (theme_rules.py 규칙)
    │       ├── theme_rules.py
    │       ├── 영섭_목표가변수만들기.py      train tp 표
    │       ├── 영섭_목표가변수_2022이후.py   2022 이후 tp 표
    │       ├── 영섭_수집대상만들기.py        수집 대상 상위 200
    │       ├── match_rules.py       매칭 규칙 v2 (아영_정리보정.py가 씀)
    │       ├── recall_sample.py, dart_fetch2.py   참고용
    │       └── 최종코드_안내_영섭.md
    ├── tables/                      작은 표 (원문 없음, Git에 올림)
    │   ├── company_list.csv         회사 목록 (12/4 최종, run_clean3 기본값)
    │   ├── company_list_최종.csv     위 목록 + 2022 이후 신규 33종목 (2022 이후 기사 정리용)
    │   ├── 겹치는이름_최종_근거.csv
    │   ├── 목표가상향_변수_합치기용.csv     03 입력 (2001-01 ~ 2021-12)
    │   ├── 목표가상향_변수_2022이후.csv     03 입력 (2022-01 ~ 2026-06)
    │   ├── 수집대상_2022~2026_상위200.csv  5개, 2022이후 tp 표 입력 (전년 12월 말 시총 상위 200)
    │   └── last_trading_days.csv    (지금 쓰지 않음)
    └── models/                      04 --freeze가 만듦. 동결 커밋에 포함
        ├── xgb_freeze.json          동결 모델
        └── freeze_info.json         학습 행 수, 데이터·모델 해시, 설정
```

### 데이터 (`Quant/data/`, Git 제외, 각자 준비)

`data/` 아래는 Git에 올라가지 않는다. 기사 원문이 든 파일도 여기에 둔다.

```
Quant/data/
├── Project/                         배포 18개 (드라이브 공개 폴더). 하위 폴더 없이 바로 넣음
│   ├── warmup_2000__*.csv           6개
│   ├── train_2001_2021__*.csv       6개
│   └── test_2022_2025__*.csv        6개
├── processed/
│   │  # 외부 자료 (02 입력, 드라이브 "정형 데이터/외부 데이터 (2000-2021)", "(2022-2025)")
│   ├── monthly_investor_kospi_2000_2021.csv,  monthly_investor_kospi_2022_2025.csv
│   ├── pbr.csv,  pbr_2022_2025.csv
│   ├── monthly_trading_2000_2021.csv,  monthly_trading_2022_2025.csv
│   ├── RiskFree_Rate_CD91.csv
│   │  # 01·02 결과 (드라이브 "정형 데이터/01, 02 파일 출력 데이터". 재현할 때는 panel·test_panel·features를 받아 넣는다: 위 "재현" 절)
│   ├── panel.parquet,  test_panel.parquet,  features.parquet
│   ├── test_features.parquet        02가 만듦 (--final에 쓴 드라이브 12/9 파일과 같은 값)
│   │  # 03 ~ 06 결과 (run_all이 만듦)
│   ├── model_input.parquet,  predictions.parquet,  predictions_self_test.csv (--final)
│   ├── ic_*.csv,  ic_valid.png,  ic_test.png (--final 뒤)
│   └── explain_fm.csv,  explain_shap.csv,  explain_shap.png
├── news/                            (선택) run_clean3 결과. 뉴스 표를 새로 만들 때만
│   ├── train/                       articles_clean.csv, article_counts_code_month.csv, deduped_names.pkl
│   └── 2022이후/                    같은 구성. train과 꼭 나눔 (캐시·결과 파일 이름이 같아 덮어씀)
└── archive/                         (선택) 쓰지 않는 옛 파일 보관. 코드는 읽지 않음
```

- 02를 `--build`로 다시 계산하면 `processed/`에 점검용 csv(`final_structured_data*.csv`, `train_*.csv`, `structured_data_*.csv` 등)가 생긴다. 다음 단계가 읽지 않으므로 지워도 된다.
- 드라이브의 `최종 정형 데이터`, `Archive` 폴더 파일은 어느 단계도 읽지 않으므로 넣지 않아도 된다.

### 파일별 역할과 담당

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
| `Quant/src/news/` | `run_clean3.py`·`news_clean.py`·`아영_정리보정.py`(기사 정리·매칭 보정), `영섭_*.py`·`theme_rules.py`(tp 표), `match_rules.py`, `recall_sample.py`, `dart_fetch2.py` | B |
| `Quant/tables/` | `company_list.csv`(12/4 최종), `company_list_최종.csv`(+2022 이후 신규), `목표가상향_변수_합치기용.csv`, `목표가상향_변수_2022이후.csv`, `겹치는이름_최종_근거.csv` | B |
| `Quant/models/` | 동결 모델과 해시 (`04 --freeze`) | 이안 |
| `Quant/data/` | `Project/` 배포 18개 파일, `processed/` 외부 자료와 결과 (Git 제외, 각자 드라이브에서 받음) | 각자 |
| `docs/` | 데이터 흐름(`data_pipeline.md`), 뉴스 변수 안내(`news_README.md`) | 각자 |

## 규칙

- `data/`는 Git에 올리지 않는다. 배포 데이터는 드라이브 공개 폴더, 빅카인즈 원문은 비공개 폴더에 둔다.
- test(2022~2025)는 학습·전처리·변수 선택에 쓰지 않는다. 기간은 `config.yaml`에서만 정한다.
- `main`에 직접 올리지 않는다. 브랜치 → Pull Request → 1명 승인 후 병합.
- 노트북은 커밋 전에 Clear All Outputs.

## 동결과 최종 예측

동결 문서(12/2): 2002-04 ~ 2021-11 행으로 **한 번만** 학습하고, test·2026은 그 모델로 재학습 없이 예측한다 (`test_refit: none`). 명령은 Docker 기준이고 저장소 맨 위 폴더에서 실행한다.

1. **검증**: `docker compose run --rm pipeline` → `ic_summary.csv`의 `all valid xgb/5` 평균 IC가 0.097 근처인지 확인 (12/7 로컬 실행 0.0971).
2. **동결**: `docker compose run --rm pipeline python run_all.py --freeze` → `Quant/models/xgb_freeze.json`과 `freeze_info.json`(학습 행 수·데이터 해시·모델 해시)이 생긴다. 이때 `data/processed/`에 `test_features.parquet`가 없어야 한다 (있으면 03이 2022이후 뉴스 표를 요구하며 멈춘다).
3. **기록**: `git add Quant/models/` → 커밋 → `git tag model-freeze` → 브랜치와 태그를 push.
4. **test 준비**: `docker compose run --rm pipeline python run_all.py --all`로 02가 `test_features.parquet`(2021-12 ~ 2025-11, target 있는 행)를 만든다. 2022이후 뉴스 표는 `tables/`에 있다.
5. **최종 예측**: `docker compose run --rm pipeline python run_all.py --final`을 **한 번** 돌린다 → `data/processed/predictions_self_test.csv` (month = 예측 대상 월 2022-01 ~ 2025-12, code, score). 05가 test IC(`ic_test.png`)도 계산한다.

### 동결 기록 (1~3단계 완료, 12/8)

| 항목 | 값 |
|---|---|
| 커밋·태그 | `0d492a6` (`model-freeze`), Docker로 학습 |
| 학습 데이터 | `features.parquet` (드라이브 `정형 데이터/01, 02 파일 출력 데이터`, 12/4 버전과 같은 값) + `tables/목표가상향_변수_합치기용.csv` |
| 학습 행 | 162,578행, 2002-04 ~ 2021-11 |
| 학습 데이터 해시 (sha256) | `a205a6ce75254f349629369337d9ef8bace5c5ef453b3484a858992d75484fce` |
| 모델 파일 해시 (sha256) | `212e9e95d101c7cd92b24f6b77b2193dd6393c537839a66530a96c80c3df12aa` |
| 검증 IC (`all valid xgb/5`) | 0.0971 (2011-01 ~ 2021-11, 131개월) |

`--final`은 저장된 모델이 없거나, 모델 파일·입력 열이 동결 때와 다르면 멈춘다. `--freeze`와 `--final`은 같이 쓸 수 없다. 학습 행이 동결 때와 다르면 멈추지 않고 경고만 한다. 02로 `features.parquet`를 다시 계산하면 값은 같아도 부동소수 끝자리 때문에 월별 순위의 동점 처리가 달라져 (mom·mom6 약 1,000행) 이 경고가 뜬다. 동결 학습 해시와 같게 하려면 드라이브 `features.parquet`(sha256 `204e38a7…`)를 쓴다. test는 02로 다시 만들어도 `--final` 입력·예측과 같다.

동결 뒤에는 변수, 모델 설정, seed, 학습 기간, 뉴스 규칙을 바꾸지 않는다 (동결 문서 5절). 비교 모델(LightGBM·랜덤포레스트)은 동결 문서 7절의 설정으로 한 번만 돌리고, 결과와 상관없이 모두 보고한다. 제출 모델은 XGBoost 그대로다.
