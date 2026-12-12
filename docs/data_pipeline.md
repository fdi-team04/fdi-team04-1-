# Team04 데이터 흐름: 필요한 데이터, 중간 파일, 구조도

이 문서는 `ian/merge-test2` 브랜치(12/6) 기준입니다. 01부터 06까지 한 줄로 이어지는 흐름, 각 단계가 읽고 만드는 파일, 사람이 미리 준비해야 하는 자료를 적었습니다.
이전 문서 `pipeline_overview.md`(v2·03b 기준)는 이 문서로 대체했습니다.

---

## 1. 한눈에 보기

```
01_load_clean   배포 18개 → panel.parquet + test_panel.parquet
02_features     panel(+test) + 외부 자료 → features.parquet + test_features.parquet
(run_all 밖)    run_clean3 → articles_clean → 영섭 2단계 → tables/ 목표가 변수 2개
03_join_news    정형 + 뉴스 → model_input.parquet
04_model        기본: 검증 IC / --freeze: 1회 학습·모델 저장 / --final: predictions_self_test.csv
05·06           IC 표·그림 / Fama-MacBeth·SHAP
```

| 실행 (Quant 폴더) | 도는 단계 | 언제 |
|---|---|---|
| `python run_all.py` | 03 → 06 | 평소. 정형·뉴스 표가 있으면 바로 결과까지 |
| `python run_all.py --all` | 01 → 06 | 배포 데이터부터. 결과 파일이 이미 있는 01·02는 건너뜀 |
| `python run_all.py --freeze` | 03 → 06 + 동결 모델 저장 | 동결할 때 한 번 |
| `python run_all.py --final` | 03 → 06 + test 예측 | 동결 커밋·태그 **뒤에** 한 번 |

Docker에서는 `docker compose run --rm pipeline python run_all.py [옵션]`으로 같은 명령을 씁니다.
옵션은 각 단계에 그대로 전달됩니다 (`--all --rebuild`이면 01이 다시 만들고, `--all --build`이면 02가 다시 계산).

---

## 2. 구조도

실선은 `run_all.py`가 실행하는 연결이고, 점선은 사람이 Docker 밖에서 한 번 돌리는 준비 단계입니다.

```mermaid
flowchart TD
    subgraph SRC["원천 자료 (사람이 준비)"]
        PROJ["data/Project/<br/>배포 18개 csv<br/>warmup·train 12 + test 6"]
        KRX["KRX (pykrx, .env 로그인)<br/>개인·외국인 순매수, PBR, 거래량"]
        ECOS["한국은행 ECOS<br/>CD(91일) 월평균 금리"]
        BIG["빅카인즈 기사 엑셀<br/>(원문, 드라이브 비공개)"]
    end

    subgraph EXT["data/processed/ 외부 자료"]
        INV["monthly_investor_kospi_2000_2021.csv<br/>monthly_investor_kospi_2022_2025.csv"]
        PBR["pbr.csv<br/>pbr_2022_2025.csv"]
        TRD["monthly_trading_2000_2021.csv<br/>monthly_trading_2022_2025.csv"]
        RF["RiskFree_Rate_CD91.csv"]
    end

    subgraph NEWS["뉴스 준비 (run_all 밖, src/news/)"]
        RC3["run_clean3.py<br/>(news_clean.py + 아영_정리보정.py + tables/company_list.csv)"]
        ART["articles_clean.csv<br/>(원문 포함, 드라이브)"]
        SCR["영섭_테마스크리닝.py<br/>(theme_rules.py)"]
        THM["theme_monthly.csv"]
        TP1["영섭_목표가변수만들기.py"]
        TP2["영섭_목표가변수_2022이후.py<br/>(수집대상_YYYY_상위200.csv, 드라이브)"]
    end

    subgraph TBL["tables/ (git에 올림, 원문 없음)"]
        NTR["목표가상향_변수_합치기용.csv<br/>2001-01 ~ 2021-12"]
        NTE["목표가상향_변수_2022이후.csv<br/>2022-01 ~ 2026-06"]
    end

    S01["01_load_clean.py"]
    PANEL["panel.parquet<br/>2000-01 ~ 2021-12"]
    TPANEL["test_panel.parquet<br/>2022-01 ~ 2025-12"]
    S02["02_features.py"]
    FEAT["features.parquet<br/>2002-04 ~ 2021-11"]
    TFEAT["test_features.parquet<br/>2021-12 ~ 2025-11"]
    S03["03_join_news.py"]
    MI["model_input.parquet"]
    S04["04_model.py"]
    PRED["predictions.parquet"]
    MODEL["models/xgb_freeze.json<br/>models/freeze_info.json"]
    SUB["predictions_self_test.csv"]
    S05["05_evaluate.py"]
    IC["ic_monthly / ic_summary / ic_by_year / ic_judge.csv<br/>ic_valid.png (ic_test.png)"]
    S06["06_explain.py"]
    EXP["explain_fm.csv<br/>explain_shap.csv / .png"]

    KRX -.->|"02 --collect"| INV & PBR & TRD
    ECOS -.->|"수동 다운로드"| RF
    BIG -.-> RC3 -.-> ART -.-> SCR -.-> THM
    THM -.-> TP1 -.-> NTR
    THM -.-> TP2 -.-> NTE

    PROJ --> S01 --> PANEL & TPANEL
    PANEL & TPANEL --> S02
    INV & PBR & TRD & RF --> S02
    S02 --> FEAT & TFEAT
    FEAT & TFEAT & NTR & NTE --> S03 --> MI
    MI --> S04 --> PRED --> S05 --> IC
    S04 -->|"--freeze"| MODEL
    MODEL -->|"--final"| S04
    S04 -->|"--final"| SUB
    MI --> S06 --> EXP
```

---

## 3. 미리 준비해야 하는 데이터

`data/`는 git에 올리지 않습니다. 아래 자료를 각자 드라이브에서 받거나 직접 만들어 둡니다.

### 3-1. 반드시 있어야 하는 것

| 자료 | 위치 (`Quant/` 기준) | 받는 법 | 쓰는 단계 |
|---|---|---|---|
| 배포 18개 파일 (warmup·train 12개 + test 6개) | `data/Project/` | 드라이브 공개 폴더. warmup·train이 없으면 01이 gdown으로 받음 | 01 |
| 목표가 변수 train 표 | `tables/목표가상향_변수_합치기용.csv` | **git에 있음** (영섭 2단계 결과, 49,985행) | 03 |
| 목표가 변수 2022이후 표 | `tables/목표가상향_변수_2022이후.csv` | ✅ git에 있음 (12/8, 2022-01 ~ 2026-06, 10,800행) | 03 (2022 이후 행이 있을 때) |

### 3-2. 02를 다시 계산할 때만 필요한 것

`features.parquet`·`test_features.parquet`가 이미 `data/processed/`에 있으면 02는 건너뛰므로 아래 자료는 없어도 됩니다.

| 파일 (`data/processed/`) | 내용 | 받는 법 |
|---|---|---|
| `monthly_investor_kospi_2000_2021.csv` | 개인·외국인 순매수 금액 (month, ticker, 개인, 외국인) | `python src/02_features.py --collect` |
| `pbr.csv` | PBR·BPS (Month, Stock_Code, PBR, BPS) | 같음 |
| `monthly_trading_2000_2021.csv` | 거래량·거래대금 (Month, Stock_Code, monthly_volume, monthly_trading_value) | 같음 |
| `monthly_investor_kospi_2022_2025.csv`, `pbr_2022_2025.csv`, `monthly_trading_2022_2025.csv` | 위 3개의 test 기간 | 같음 (`test_panel.parquet`이 있으면 함께 받음) |
| `RiskFree_Rate_CD91.csv` | CD(91일) 월평균 금리 (1열 월, 2열 연율 %) | 한국은행 ECOS에서 수동. ⚠ test 기간(2022~2025)까지 들어 있어야 test 베타가 나옴 |

`--collect`는 KRX 로그인이 필요해서 Docker 밖에서 돌립니다. 저장소 맨 위 `.env`에 `KRX_ID=…`, `KRX_PW=…`를 넣고, 이미 있는 파일은 건너뜁니다.

### 3-3. 뉴스 표를 다시 만들 때만 필요한 것 (run_all 밖)

| 자료 | 위치 | 비고 |
|---|---|---|
| 빅카인즈 기사 엑셀 | 드라이브 비공개 폴더 | 원문이라 git·제출물에 올리지 않음 |
| 회사 목록 | `tables/company_list.csv` (git에 있음), 2022 이후 기사는 `tables/company_list_최종.csv` (`COMPANY_LIST=`로 지정) | 12/4 최종본. 열: code, name, first_month, last_month, name_first, name_last. `_최종`은 2022 이후 신규 33종목 추가 |
| 2022~2026 수집 대상 | `수집대상_2022~2026_상위200.csv` (12/8 git에서 뺌, 드라이브) | 전년 12월 말 시총 상위 200. 2022이후 tp 표를 다시 만들 때만 필요 |
| 겹치는 이름 근거 | `tables/겹치는이름_최종_근거.csv` (git에 있음) | 회사명 기간을 정한 근거 (기록용) |

---

## 4. 단계별 입력 → 출력

### 4-1. run_all 단계 (`src/0*.py`)

| 단계 | 읽는 파일 | 만드는 파일 | 건너뛰는 조건 / 옵션 |
|---|---|---|---|
| **01** `01_load_clean.py` | `data/Project/` 배포 18개 | `data/processed/panel.parquet` (warmup·train), `test_panel.parquet` (test), `test_long.csv` | 파일이 있으면 건너뜀. `--rebuild`로 다시. test 파일 6개가 없으면 test_panel은 만들지 않고 train만 진행 |
| **02** `02_features.py` | panel(+test_panel), 3-2의 외부 자료 | `features.parquet`, `test_features.parquet` (+ 중간 csv, 5절) | 두 파일이 있으면 건너뜀. 하나만 없으면 없는 것만 만듦. `--build` 다시 계산, `--collect` KRX 수집 |
| **03** `03_join_news.py` | features(+test_features), `tables/` 목표가 변수 2개 | `model_input.parquet` | 2022 이후 행이 있는데 2022이후 뉴스 표가 없으면 멈춤 |
| **04** `04_model.py` | `model_input.parquet` | `predictions.parquet` / `--freeze`: `models/xgb_freeze.json`·`freeze_info.json` / `--final`: `predictions_self_test.csv` | 필요한 열이 없으면 멈춤 (건너뛰지 않음) |
| **05** `05_evaluate.py` | `predictions.parquet` | `ic_monthly.csv`, `ic_summary.csv`, `ic_by_year.csv`, `ic_judge.csv`, `ic_valid.png` (`--final` 뒤에는 `ic_test.png`도) | |
| **06** `06_explain.py` | `model_input.parquet` (+ 04의 함수) | `explain_fm.csv`, `explain_shap.csv`, `explain_shap.png` | test 행은 쓰지 않음 |

### 4-2. 뉴스 준비 (`src/news/`, Docker 밖, 한 번)

| 순서 | 실행 | 입력 → 출력 |
|---|---|---|
| 1 | `python src/news/run_clean3.py <기사 엑셀 폴더> <출력 폴더>` (2022 이후는 앞에 `COMPANY_LIST=tables/company_list_최종.csv`) | 엑셀 + 회사 목록, 매칭 보정(`아영_정리보정.py`: 이름 사용 기간 + match_rules v2) → `articles_clean.csv`, `article_counts_code_month.csv`, `deduped_names.pkl` |
| 2 | `python src/news/영섭_테마스크리닝.py articles_clean.csv` (train) / `… --start=2022-01 --end=2026-06` (2022 이후) | → `theme_monthly.csv` (회사×월 테마별 기사 수, 원문 없음) |
| 3a | `python src/news/영섭_목표가변수만들기.py theme_monthly.csv <정형 원자료>` | → `목표가상향_변수_합치기용.csv` → `tables/`로 복사. 정형 원자료는 Month·Stock_Code·market_cap·adjusted_monthly_return·target 열이 있는 파일 (02 `--build`가 남기는 `train_all_fts.csv`) |
| 3b | `python src/news/영섭_목표가변수_2022이후.py theme_monthly.csv <수집대상 폴더> 2022-01 2026-06` | `수집대상_*` → `목표가상향_변수_2022이후.csv` → `tables/`로 복사 |
| (참고) | `영섭_수집대상만들기.py`, `recall_sample.py`, `dart_fetch2.py`, `match_rules.py` | 수집 대상 만들기, 재현율 표본, DART 재무(판정에서 제외), 매칭 규칙 v2 |

`src/make_trading_days.py`와 `tables/last_trading_days.csv`(실제 거래일)는 지금 흐름에서 쓰지 않습니다. 동결 규칙의 월 배정은 "마지막 평일"이고, run_clean3와 영섭_테마스크리닝이 평일로 계산합니다.

---

## 5. 중간 파일

### 5-1. 단계 사이를 잇는 파일 (다음 단계가 읽음)

| 파일 (`data/processed/`) | 행 | 주요 열 |
|---|---|---|
| `panel.parquet` | 2000-01 ~ 2021-12, 종목×월 전체 | Month, Stock_Code, adjusted_monthly_return, company_name, isin, market_cap, end_price, shares_outstanding |
| `test_panel.parquet` | 2022-01 ~ 2025-12 | 위와 같음 |
| `features.parquet` | 2002-04 ~ 2021-11, target 있는 행 | month, code, 정형 원값(market_beta_24m, PBR, momentum_12_2, volatility_12m, shares_outstanding_growth_12m, **retail_nb, foreign_nb**, idiosyncratic_volatility_24m, momentum_6_2, …), 거래 변수(turnover, volume_surge, amihud_illiquidity), target, 결측 처리 표시 열 |
| `test_features.parquet` | 2021-12 ~ 2025-11, target 있는 행 (train과 같은 규칙, `--final`에 쓴 드라이브 12/9 파일과 같음) | 위와 같음 |
| `model_input.parquet` | features + test_features 전체 | 위 + news_missing, tp_up, n_tp_up, n_news, n_tp_down, n_earn_up_v1 |
| `predictions.parquet` | 검증 행 2011-01 ~ 2021-11 × 단계 6개 (+ `--final`이면 test 행) | month(행의 달), code, target, score, stage, news_missing |

### 5-2. 02가 계산 중에 남기는 점검용 csv

`--build` 때 각 함수가 중간 결과를 csv로 남깁니다. 다음 단계가 읽지 않으므로 지워도 됩니다. train과 test를 차례로 정리하므로 `structured_data_*_filled.csv` 등은 마지막(test) 결과로 덮입니다.

| 파일 | 만드는 함수 |
|---|---|
| `final_structured_data_with_trading.csv` | join_trading_data |
| `train_mmt.csv`, `train_vol.csv`, `train_shares_growth.csv`, `train_all_fts.csv` | 모멘텀, 변동성, 주식 수 증가율, target 계산 (test 기간까지 이어 붙인 전체) |
| `structured_data_target_cleaned.csv`, `structured_data_pbr_*.csv`, `structured_data_*_filled.csv` | 결측 처리 단계별 |
| `final_structured_data_type_converted.csv`, `_renamed.csv`, `_columns_dropped.csv` | 표시 열 정리 |
| `final_structured_data.csv`, `test_structured_data.csv` | parquet로 바꾸기 직전 (save_features 입력) |

---

## 6. 기간·행 규칙

| 항목 | 값 | 이유 |
|---|---|---|
| 행의 월(month) | t월 말까지 알 수 있는 정보 | target = t+1월 수익률 |
| 학습·검증 행 | 2002-04 ~ 2021-11 | 2002-04 전은 PBR 없음, 2021-12 행의 정답은 2022-01 수익률(test) |
| test 행 (`TEST_ROW` 이후) | 2021-12 ~ 2025-11 → 예측 대상 월 2022-01 ~ 2025-12 | 2025-12 행(→ 2026-01)은 test 밖이라 `predictions_self_test.csv`에서 뺌 |
| 검증 학습 | 매년 1월 재학습: Y년 행 ← 학습 시작 ~ (Y−1)년 11월 행 | 05의 검증 IC |
| 동결 모델 | 2002-04 ~ 2021-11 행으로 한 번 학습, test는 재학습 없음 (`test_refit: none`) | 동결 문서 12/2 |
| test 계산 | panel + test_panel을 이어 붙인 뒤 계산 | test만 계산하면 2022~2023 베타·모멘텀·변동성이 빈칸, 2021-12 행의 정답이 없음 |

## 7. 결측 규칙

| 단계 | 규칙 |
|---|---|
| 02 (예원) | PBR 0·결측 → 그달 중앙값(`pbr_median_imputed`), 주식 수 증가율 결측 → 0(`shares_growth_zero_imputed`), 개인·외국인 비율 결측 → 그달 중앙값(`retail_to_mcap_missing`·`foreign_to_mcap_missing`), 거래 변수 결측 → 그달 중앙값 |
| 03 | 뉴스 표에 없는 종목·월(수집 대상 밖): news_missing 1, tp_up·건수 0 |
| 04 | 11개 변수를 그달 순위(0~1)로, 남은 결측 0.5. 결측 표시 열은 5개만(beta, bm, mom, vol, issue). 02가 채운 칸은 되돌리지 않음 → 영섭 `train_ic_check.py --yewon`(IC 0.0971)과 같은 규칙 |

모델 입력 18열 = 순위 11개(beta, size, bm, rev, mom, vol, issue, retail_nb, foreign_nb, ivol, mom6) + tp_up, news_missing + 결측 표시 5개.

---

## 8. 동결 → 최종 예측 순서

1. `python run_all.py --freeze` → 05 출력의 `all valid xgb/5` 평균 IC가 0.097 근처인지 확인
2. `models/freeze_info.json`의 학습 행 수·해시를 README·보고서에 기록
3. `models/`를 커밋하고 태그 `model-freeze`를 단 뒤 push
4. 그다음에만 `python run_all.py --final` 한 번 → `data/processed/predictions_self_test.csv` (month = 예측 대상 월, code, score)

`--final`은 동결 모델·해시·입력 열이 동결 때와 다르면 멈추고, 학습 행이 바뀌었으면 경고합니다. `--freeze`와 `--final`을 같이 쓰면 멈춥니다.

---

## 9. 아직 남은 일 (12/12)

| 항목 | 내용 | 담당 |
|---|---|---|
| 2022이후 뉴스 표 | ⚠ **`--final` 전에 확인 필요.** 12/8 커밋본에서 1년 내내 기사 0건인 수집 대상이 해마다 10~12종목 (train 2017~2021은 0~2종목). 예: 오리온(271560, 2019~21 기사 920건 → 2022~ 0건), 한국콜마 514 → 0, NHN 489 → 0, 종근당 459 → 0, SK케미칼 428 → 0, 우리금융지주 427 → 0, BGF리테일·녹십자·코스맥스·풍산·영원무역도 0. 수집(검색어) 또는 이름 매칭 문제로 보이며, 이대로면 이 종목들은 news_missing 0·tp_up 0으로 들어간다. 12/12 원인 확인: run_clean3에 train 때 쓴 매칭 보정(`아영_정리보정.py`)이 빠져 있어, 지주사 분할로 이름이 겹치는 종목 기사가 모호 기사로 모두 빠졌다. 보정을 넣었으므로 **2022 이후 기사로 run_clean3 → 테마스크리닝 → 영섭_목표가변수_2022이후를 다시 돌려 표를 바꾼 뒤** `--final`. `--final` 뒤에는 표를 고쳐 다시 예측할 수 없다 | 영섭·이안 |
| CD91 금리 | ✅ 12/7 확인: 드라이브 `RiskFree_Rate_CD91.csv`가 2000-01 ~ 2025-12 (2026년분은 `RiskFree_Rate_CD91_2026.csv`) | 예원 |
| 02 계산 설정 | ✅ 12/12 해결. `build_features`의 고유변동성 호출에 예원 설정(초과수익률, 최소 12개월, ddof=1)을 명시. 12/12 Docker(고정 버전)로 다시 계산하면 train 162,578행·test 36,305행(정답 있는 행만)이 드라이브 예원 파일과 값이 같다 (1e-9 이내, market_cap만 부동소수 차이). 다만 학습 데이터 해시는 `ce9962f2…`로 동결 값(`a205a6ce…`)과 다르다: 값의 끝자리 차이로 동점 처리가 바뀌어 월별 순위가 mom 167행·mom6 799행에서 달라진다. 예원 PR #21판 02로 다시 계산해도 같은 `ce9962f2…`가 나온다. 그래서 `--final`(12/12)은 드라이브 `features.parquet`·`test_features.parquet`를 그대로 썼고, 이 코드로 다시 만든 test로 예측해도 제출 파일과 같다 (36,305행, test IC 0.1309). 그 전 코드로 만든 `test_features.parquet`는 지우고 다시 만든다 | 예원·이안 |
| 회사 목록 2022 추가분 | ✅ `company_list_최종.csv`(+33종목)로 12/8 커밋 | 영섭 |
| 매칭 보정 | ✅ 12/12 `src/news/아영_정리보정.py`를 넣고 run_clean3가 쓰게 함 (train과 같은 방식). 예시 제목 14건 매칭 확인. 남은 확인: train 기사로 다시 돌려 1,291,011건·train 표와 같은지 | 아영·영섭 |
| 제출 형식 | `predictions_self_test.csv` 열(month, code, score)이 공지 형식과 맞는지 확인. 2026 `predictions.csv`는 2026 자료가 생기면 추가 | 이안 |
| 비교 모델 | 동결 문서 7절 LightGBM·랜덤포레스트 test IC 보고 코드는 아직 없음 | 이안 |
