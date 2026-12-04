# Team04 파이프라인 한눈에 보기

이 문서는 현재 저장소(`Team04`) 기준으로 **어떤 코드가 어떤 파일을 읽고, 어떤 파일을 만들며, 그 파일이 다음 어디로 이어지는지**와 **현재 빠져 있거나 연결이 끊긴 항목**을 정리한 문서입니다.

---

## 1. 전체 파이프라인 흐름도

> - **실선(`-->`)**: 현재 `run_all.py` 파이프라인에서 실제로 읽고 쓰는 연결
> - **점선(`-.->`)**: 사전 수집·보조 스크립트 또는 아직 연결되지 않은 코드

```mermaid
flowchart LR
    %% 공통 설정
    CFG["Quant/config.yaml<br/>(기간·경로·XGB 설정)"]
    ENV[".env<br/>(KRX_ID, KRX_PW)"]

    %% 원천 데이터
    PROJ["Quant/data/Project/*.csv<br/>(warmup·train 12개 + test 6개)"]
    RAW_XLSX["빅카인즈 엑셀 (*.xlsx)<br/>(로컬 미보유·비공개)"]
    COMP["Quant/data/raw/UnStructured/company_list.csv<br/>(⚠️ 위치·열이름 불일치)"]
    RF["Quant/data/processed/RiskFree_Rate_CD91.csv<br/>(❌ 현재 없음)"]

    %% 사전/보조 스크립트
    MTD["Quant/src/make_trading_days.py<br/>(Docker 밖 1회 실행)"]
    RC3["Quant/src/run_clean3.py"]
    MR["Quant/src/match_rules.py<br/>(⚠️ 미연결)"]
    TR["Quant/src/theme_rules.py<br/>(⚠️ 미연결)"]

    %% 사전/중간 산출물
    LTD["Quant/tables/last_trading_days.csv<br/>(❌ 현재 없음)"]
    ART["Quant/data/processed/articles_clean.csv<br/>(❌ 없음, raw엔 _100만 존재)"]
    INV["Quant/data/processed/investor_revised.csv<br/>(❌ 현재 없음)"]
    PBR["Quant/data/processed/pbr.csv<br/>(❌ 현재 없음)"]

    %% 메인 파이프라인 01~06
    S01["01_load_clean.py<br/>(warmup·train만 읽음)"]
    PANEL["data/processed/panel.parquet<br/>(✅ 있음)"]
    S02["02_features.py<br/>(--collect / --v2)"]
    V2["data/processed/final_structured_data_v2.csv<br/>(✅ 있음, 2002-04~2021-11)"]
    S03["03_text_features.py"]
    TP["data/raw/Structured/tp_monthly.csv<br/>(✅ 있음, 2001-01~2021-12)"]
    S03B["03b_merge.py<br/>(임시 합치기)"]
    MINP["data/processed/model_input.csv<br/>(⏳ 미실행: run_all 시 생성)"]
    S04["04_model.py<br/>(학습·예측)"]
    PRED["data/processed/predictions.parquet<br/>(+ --final 시 prediction.csv)<br/>(⏳ 미실행)"]
    S05["05_evaluate.py<br/>(IC 평가·판정)"]
    ICOUT["ic_monthly/summary/by_year/judge.csv<br/>+ ic_valid.png<br/>(⏳ 미실행)"]
    S06["06_explain.py<br/>(Fama-MacBeth·SHAP)"]
    EXOUT["explain_fm.csv<br/>explain_shap.csv / .png<br/>(⏳ 미실행)"]

    %% 연결
    ENV -.-> MTD
    ENV -.-> S02
    MTD -.-> LTD
    RAW_XLSX -.-> RC3
    COMP -.-> RC3
    S03 -. "함수 import" .-> RC3
    RC3 -.-> ART

    PROJ -->|"warmup·train 12개"| S01 --> PANEL
    PANEL --> S02
    S02 -. "--collect" .-> INV
    S02 -. "--collect" .-> PBR
    INV -.-> S02
    PBR -.-> S02
    RF -.-> S02
    S02 -->|"--v2 (파일 있으면 스킵)"| V2

    ART -.-> S03
    LTD -.-> S03
    PROJ -->|"시총 3개 파일"| S03
    S03 -->|"입력 없으면 기존 파일 유지"| TP

    V2 --> S03B
    TP --> S03B
    S03B --> MINP

    MINP --> S04 --> PRED --> S05 --> ICOUT
    MINP --> S06 --> EXOUT
    S04 -. "prepare·STAGES 등 import" .-> S06

    CFG -.-> S01 & S02 & S03 & S03B & S04 & S05 & S06 & MTD
```

---

## 2. 실행 진입점 (`run_all.py` & `config.yaml`)

- [Quant/run_all.py](../Quant/run_all.py): `Quant/src/0*.py` 파일들을 이름순으로 실행합니다.
  - **기본 실행 (`python run_all.py`)**: `03b_merge.py` → `04_model.py` → `05_evaluate.py` → `06_explain.py`
  - **전체 실행 (`python run_all.py --all`)**: `01_load_clean.py` → `02_features.py` → `03_text_features.py` → `03b` → `04` → `05` → `06` (단, `panel.parquet`나 `final_structured_data_v2.csv`가 이미 있으면 `01`·`02`는 건너뜀)
  - **최종 예측 (`--final`)**: `04_model.py`가 `test` 구간(`2021-12`~)까지 예측하고 `prediction.csv`를 저장하도록 전달 (⚠️ 단, 현재 데이터 범위 문제로 아래 4번 참고)
- [Quant/config.yaml](../Quant/config.yaml): 기간(`warmup`, `train`, `valid`, `test`), 데이터 경로(`data_dir`, `provided_dir`, `articles`, `tp_table`, `structured`, `model_input`, `tables_dir`), 시드(`42`), XGBoost 하이퍼파라미터를 정의합니다.

---

## 3. 코드별 입력(참조) → 출력(생성) → 다음 참조처

### 3-1. 메인 파이프라인 (`Quant/src/01` ~ `06`)

| 단계 | 코드 | 읽는 파일 (입력/참조) | 만드는 파일 (출력) | 다음 참조처 |
|---|---|---|---|---|
| **01** | [01_load_clean.py](../Quant/src/01_load_clean.py) | `Quant/data/Project/` 중 `warmup_2000__*` 6개 + `train_2001_2021__*` 6개 (`test` 6개는 읽지 않음; 로컬에 없으면 `gdown` 다운로드 시도) | `Quant/data/processed/panel.parquet` (**✅ 있음**) | `02_features.py` |
| **02** | [02_features.py](../Quant/src/02_features.py) | • `--collect`: `panel.parquet`, `.env`(`KRX_ID`/`KRX_PW`), `pykrx` API<br>• `--v2`: `panel.parquet` + `investor_revised.csv`, `pbr.csv`, `RiskFree_Rate_CD91.csv` | • `--collect`: `investor_revised.csv`, `investor_failed_revised.csv`, `pbr.csv`<br>• `--v2`: `Quant/data/processed/final_structured_data_v2.csv` (**✅ 있음**, 31컬럼) | `03b_merge.py` |
| **03** | [03_text_features.py](../Quant/src/03_text_features.py) | `data/processed/articles_clean.csv` + `tables/last_trading_days.csv` + `data/Project/*__raw_month_end_market_cap.csv` 3개 (앞 두 파일 중 하나라도 없으면 새로 만들지 않음) | `Quant/data/raw/Structured/tp_monthly.csv` (**✅ 있음**) | `03b_merge.py` |
| **03b** | [03b_merge.py](../Quant/src/03b_merge.py) | `data/processed/final_structured_data_v2.csv` + `data/raw/Structured/tp_monthly.csv` (표가 없으면 정형만 저장) | `Quant/data/processed/model_input.csv` (**⏳ 실행 시 생성**) | `04_model.py`, `06_explain.py` |
| **04** | [04_model.py](../Quant/src/04_model.py) | `data/processed/model_input.csv` | `Quant/data/processed/predictions.parquet`<br>(`--final`이면 `prediction.csv` 추가) (**⏳ 실행 시 생성**) | `05_evaluate.py` |
| **05** | [05_evaluate.py](../Quant/src/05_evaluate.py) | `data/processed/predictions.parquet` | `ic_monthly.csv`, `ic_summary.csv`, `ic_by_year.csv`, `ic_judge.csv`, `ic_valid.png` (`test` 행 있으면 `ic_test.png`) (**⏳ 실행 시 생성**) | 최종 평가·보고 |
| **06** | [06_explain.py](../Quant/src/06_explain.py) | `data/processed/model_input.csv` + `04_model.py` (`prepare`, `STAGES`, `make_model` 등 동적 import) | `explain_fm.csv`, `explain_shap.csv`, `explain_shap.png` (**⏳ 실행 시 생성**) | 최종 해석·보고 |

### 3-2. 사전 수집·비정형 정리·보조 코드 (`Quant/src/`)

| 코드 | 읽는 파일 (입력/참조) | 만드는 파일 (출력) | 비고 |
|---|---|---|---|
| [make_trading_days.py](../Quant/src/make_trading_days.py) | `config.yaml`, `.env`, `pykrx` 코스피 지수(`1001`) | `Quant/tables/last_trading_days.csv` | Docker 밖에서 1회 실행 |
| [run_clean3.py](../Quant/src/run_clean3.py) | `<기사폴더>/*.xlsx`, `Quant/src/company_list.csv`, `03_text_features.py` | `<출력폴더>/articles_clean.csv`, `article_counts_code_month.csv`, `deduped_names.pkl`, `parts/*.pkl` | 빅카인즈 원문 엑셀 정리용 |
| [match_rules.py](../Quant/src/match_rules.py) | (호출 시 `company_list` DataFrame) | 없음 (함수 모듈) | **현재 어떤 코드도 import하지 않음** |
| [theme_rules.py](../Quant/src/theme_rules.py) | 없음 (키워드 사전 모듈) | 없음 (함수 모듈) | **현재 어떤 코드도 import하지 않음** |

---

## 4. 현재 없는 파일 및 문제점 정리

### A. 아직 실행하지 않아 없는 결과 파일 (`run_all.py` 실행 시 생성)
현재 `Quant/data/processed/`에는 `panel.parquet`, `final_structured_data_v2.csv`, `features.parquet`만 있으며, `03b`~`06`의 결과물은 아직 생성 전입니다.
- `Quant/data/processed/model_input.csv`
- `Quant/data/processed/predictions.parquet`
- `Quant/data/processed/ic_monthly.csv`, `ic_summary.csv`, `ic_by_year.csv`, `ic_judge.csv`, `ic_valid.png`
- `Quant/data/processed/explain_fm.csv`, `explain_shap.csv`, `explain_shap.png`

> 현재 `final_structured_data_v2.csv`와 `tp_monthly.csv`가 이미 존재하므로, 기본 실행(`python run_all.py` 또는 `docker compose run --rm pipeline`)은 검증 구간(`2011-01 ~ 2021-11`)까지 바로 동작합니다.

---

### B. 처음부터 다시 만들 때(`02 --v2`, `03`) 필요한데 현재 로컬에 없는 파일
완성본(`final_structured_data_v2.csv`, `tp_monthly.csv`)이 있어 기본 실행은 건너뛰지만, 처음부터 재생성하려면 아래 파일들이 없습니다.

1. `Quant/data/processed/investor_revised.csv` (`02_features.py --collect` 필요)
2. `Quant/data/processed/pbr.csv` (`02_features.py --collect` 필요)
3. `Quant/data/processed/RiskFree_Rate_CD91.csv` (한국은행 ECOS 수동 다운로드 필요)
4. `Quant/tables/last_trading_days.csv` (`Quant/tables/` 폴더 자체 없음, `make_trading_days.py` 필요)
5. `Quant/data/processed/articles_clean.csv` (`03_text_features.py` 입력. 현재는 `Quant/data/raw/UnStructured/articles_clean_100.csv`만 있음)

---

### C. 코드·데이터 간 빠진 연결 및 불일치 (중요)

1. **`--final` (test 2022~2025 예측) 경로 미연결**
   - `01_load_clean.py`가 `warmup`·`train` 12개 파일만 읽고 `test_2022_2025__*` 6개 파일은 읽지 않습니다.
   - `02_features.py`의 `clean_structured_v2()`가 `target` 결측 행을 제거하기 때문에, 현재 `Quant/data/processed/final_structured_data_v2.csv`는 `2002-04` ~ `2021-11`까지만 들어 있습니다.
   - `Quant/data/raw/Structured/tp_monthly.csv` 역시 마지막 달이 `2021-12`입니다.
   - 따라서 지금 `python run_all.py --final`을 실행하면 `04_model.py`의 `month >= "2021-12"` 조건에 걸리는 행이 없어 `prediction.csv`가 **0행(빈 파일)**으로 저장됩니다.

2. **`run_clean3.py`의 `company_list.csv` 경로 및 컬럼명 불일치**
   - `run_clean3.py`는 같은 폴더(`Quant/src/company_list.csv`)를 읽으려 하지만, 실제 파일은 `Quant/data/raw/UnStructured/company_list.csv`에 있습니다.
   - 또한 해당 CSV의 컬럼명이 `code,first_month,last_month,names`인데, `03_text_features.py`의 `load_name_dict()`는 `name` / `company_name` / `회사명` 컬럼만 찾도록 작성되어 있어 그대로 실행하면 오류가 발생합니다.

3. **`match_rules.py` 미연동**
   - [README.md](../README.md)에는 기사 정리 코드가 `match_rules.py`를 불러 쓴다고 되어 있으나, `run_clean3.py`와 `03_text_features.py` 모두 `match_rules.py`를 import하지 않고 `03_text_features.py` 안의 기존 `clean_news()` 로직을 사용하고 있습니다.

4. **문서/주석에는 적혀 있지만 저장소에 없는 파일**
   - `docs/news_missing_rule.md` ([docs/news_README.md](./news_README.md)에서 참조하지만 `docs/`에 없음)
   - `연습장/news/영섭_테마스크리닝.py`, `영섭_목표가변수만들기.py` (`docs/news_README.md`에서 참조하지만 레포에 없음; 기능은 `03_text_features.py`와 `theme_rules.py`로 부분 대체됨)
   - "예원님 합치기 코드": `03b_merge.py`가 임시 대체 중

5. **구버전·미사용 잔여 파일 및 함수 (혼동 주의)**
   - `Quant/data/raw/Structured/final_structured_data_v2.csv`: 11/25 구버전(27컬럼, `ivol`·`mom6` 없음). 실제 파이프라인은 `Quant/data/processed/final_structured_data_v2.csv`(11/29 신버전, 31컬럼)만 사용합니다.
   - `Quant/data/processed/features.parquet`: `02_features.py` 안에 `save_features()` 함수가 있지만 `main()`에서 호출되지 않으며 `03b`~`06`도 사용하지 않습니다.
   - `02_features.py`의 `feature_calculation_pipeline()`, `data_cleaning_pipeline()`, `industry_collect_pipeline()` 역시 현재 `main()` 실행 경로에서는 쓰이지 않는 구버전/별도 함수입니다.
