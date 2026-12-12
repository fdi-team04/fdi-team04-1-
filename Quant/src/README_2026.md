# 2026 예측 실행

2026년 1~6월 종목별 예측 점수(`predictions.csv`)를 만드는 절차. 동결 모델(`Quant/models/`)을 재학습 없이 그대로 쓴다.

```
교수님 2026 배포 6개 + 외부 자료 2026판 + tables/ 목표가 표
  → src/build_dataset_2026.py → model_input_raw_2026.parquet (변수 월 2025-12 ~ 2026-05)
  → src/predict_2026.py       → predictions.csv (예측 대상 월 2026-01 ~ 06)
```

## 1. 준비

- Docker Desktop을 켜 둔다. 명령은 모두 저장소 맨 위 폴더(`docker-compose.yml`이 있는 곳)에서 입력한다.
- 저장소를 받는다. 동결 모델(`Quant/models/`)과 목표가 표(`Quant/tables/목표가상향_변수_2022이후.csv`, 2026-06까지)는 Git에 있다.

## 2. 파일 넣기

```
Quant/data/
├── raw/                                         교수님 2026 배포 파일 6개
│   ├── test_2026__adjusted_monthly_return.csv
│   ├── test_2026__company_name.csv
│   ├── test_2026__isin.csv
│   ├── test_2026__raw_month_end_market_cap.csv
│   ├── test_2026__raw_month_end_price.csv
│   └── test_2026__raw_month_end_shares_outstanding.csv
└── processed/                                   외부 자료 5개 (ZIP에 이미 들어 있음)
    ├── monthly_investor_kospi_2026_01_2026_07.csv
    ├── monthly_trading_2026_01_2026_07.csv
    ├── pbr_2026.csv
    ├── RiskFree_Rate_CD91_2026.csv
    └── test_investor_riskfree_pbr_trading.csv   2022-01 ~ 2025-12 과거 자료 (24개월 베타·변동성 계산용)
```

외부 자료 5개는 이 ZIP의 `Quant/data/processed/`에 이미 들어 있다 (같은 파일: https://drive.google.com/drive/folders/1buTViE-Y8CRLBkn9RaNOndnt_m4Si_jV)

- 배포 파일은 test 배포 파일과 같은 형식이고, 이름이 `test_2026__항목.csv`여야 한다. 이름이 다르면 위 이름으로 바꿔서 넣는다.
- 배포 파일에 **2026-01 ~ 06 모든 달의 수익률**이 있어야 한다. 변수 월(t)의 정답은 다음 달 수익률이라, 6월 수익률이 없으면 5월 행이 빠지고 스크립트가 멈춘다 (train·test와 같은 행 규칙).
- 드라이브 폴더의 `목표가상향_변수_2022이후.csv`는 받지 않는다. 스크립트가 `Quant/tables/`의 같은 표를 읽는다.
- 배포 파일을 직접 넣는 대신 드라이브 폴더 링크로 받을 수도 있다: 1단계 명령 끝에 `--drive-url <폴더 링크>`를 붙인다 (`data/raw/`에 내려받는다).

## 3. 실행

처음 한 번은 이미지를 만든다.

```bash
docker compose build
```

1단계: 2026 입력을 만든다.

```bash
docker compose run --rm pipeline python src/build_dataset_2026.py
```

2단계: 동결 모델로 예측한다.

```bash
docker compose run --rm pipeline python src/predict_2026.py
```

Docker 없이 돌릴 때는 `Quant` 폴더에서 `python src/build_dataset_2026.py`, `python src/predict_2026.py` 순서로 실행한다 (`requirements.txt` 설치 후).

## 4. 결과 확인

| 파일 (`Quant/data/processed/`) | 내용 |
|---|---|
| `model_input_raw_2026.parquet` (+ `.csv`) | 1단계 출력. 변수 월 2025-12 ~ 2026-05, 정형 변수 + `target` + `tp_up`·`news_missing` |
| `predictions.csv` | 2단계 출력. 열 `month, code, score`, month = 예측 대상 월 2026-01 ~ 06 |

로그에서 확인할 줄:

- 1단계 끝: 월별 행 수와 `최종 데이터 크기`
- 2단계: `[2026] ... predictions.csv 저장: 예측 대상 월 2026-01 ~ 2026-06, N행 (동결 모델, 재학습 없음)`
- 2단계 끝 점검표: 월별 `종목 수`, `tp_up=1`(목표가 상향 종목 수), `결측률`(모델 변수 11개 중 비어 있어 0.5로 채운 칸 비율). 보고서 2026 예측 문단에 옮긴다.

1단계는 중간 파일(`test_panel_2026.parquet`, `test_features_2026.parquet`, `intermediate_2026/` 등)도 같은 폴더에 남긴다. 다시 돌릴 때 지우지 않아도 된다.

## 5. 멈출 때

| 메시지 | 원인 → 할 일 |
|---|---|
| `배포 데이터 누락 월`, `유효한 조정 수익률이 없는 월` | 배포 파일에 2026-01 ~ 06 중 빠진 달이 있다 → 배포 파일 확인 |
| `과거 데이터에 2025년 12월이 없습니다` | `test_investor_riskfree_pbr_trading.csv`가 없거나 옛 파일 → 드라이브에서 다시 받기 |
| `과거/신규 원천 스키마 불일치` | 2026 외부 자료와 과거 자료의 열이 다르다 → 드라이브 "2026 평가 데이터"의 파일인지 확인 |
| `기존 최종 스키마와 불일치` | `processed/`에 예전 `test_model_input_raw.parquet`가 있으면 열을 대조한다 → 그 파일을 지우고 다시 실행 |
| `최종 Feature 기간 불일치` | 정답 없는 행을 지운 뒤 어떤 변수 월이 비었다 (대개 6월 수익률 없음) → 배포 파일 확인 |
| `FileNotFoundError: ... model_input_raw_2026.parquet` | 1단계를 먼저 실행 |
| `동결 모델의 입력 열이 지금 코드와 다르다`, `해시가 freeze_info.json과 다르다` | `Quant/models/` 또는 04 코드가 동결 때와 다르다 → 저장소를 새로 받기 (모델은 고치지 않는다) |
