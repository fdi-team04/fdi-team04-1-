"""[03] 정형·뉴스 변수 결합 및 뉴스 결측치 처리 → 04·06 입력

입력  data/processed/features.parquet         02 출력 (config의 features: 2002-04 ~ 2021-11)
      data/processed/test_features.parquet    02 출력 (config의 test_features: 2021-12 ~, 있으면)
      tables/목표가상향_변수_합치기용.csv       영섭 2단계 tp 표 2001-01 ~ 2021-12 (config의 news_train)
      tables/목표가상향_변수_2022이후.csv       영섭 2단계 tp 표 2022-01 ~ (config의 news_test, 2022 이후 행이 있으면 필수)
출력  data/processed/model_input.parquet      (config의 model_input)

규칙(11/22 결측 규칙, fdi_join_news.ipynb): month·code로 왼쪽 결합, 달은 옮기지 않는다.
  표에 없는 칸(수집 대상 밖) = news_missing 1, tp_up·건수 0.
점검: ① 2022 이후 행이 있는데 news_test 파일이 없으면 멈춤 ② 월별 news_missing = 0 종목 수가 약 200개인지
"""

from pathlib import Path

import pandas as pd
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
QUANT = CONFIG_PATH.parent

NEWS_FILL_VALUES = {
    "news_missing": 1,
    "tp_up": 0,
    "n_tp_up": 0,
    "n_news": 0,
    "n_tp_down": 0,
    "n_earn_up_v1": 0,
}
TOP_N = 200            # 수집 대상: 전년 12월 말 시총 상위 200
WARN_BELOW = 150       # 그달 수집 대상 종목이 이보다 적으면 경고 (상장폐지·정답 없음으로 조금 줄어드는 것은 정상)


# ============================================================
# 1. Load Data
# ============================================================


def load_features(cfg: dict) -> pd.DataFrame:
    """02_features.py의 출력(features + 있으면 test_features)을 이어 붙인다."""
    data = Path(cfg["data_dir"])
    path = data / cfg["features"]
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist. Please run 02_features.py first.")
    parts = [pd.read_parquet(path)]
    test_path = data / cfg["test_features"]
    if test_path.is_file():
        parts.append(pd.read_parquet(test_path))
        print(f"[03] {test_path.name}도 붙인다")
    else:
        print(f"[03] {test_path} 없음 → train 행만")
    return pd.concat(parts, ignore_index=True)


def load_news_features(cfg: dict, need_test: bool) -> pd.DataFrame:
    """종목·월 단위로 집계된 뉴스 변수를 불러온다 (train 표 + 2022 이후 표)."""
    paths = [QUANT / cfg["news_train"]]
    test_path = QUANT / cfg["news_test"]
    if need_test:
        if not test_path.is_file():
            raise FileNotFoundError(
                f"[03] 2022년 이후 정형 행이 있는데 뉴스 파일이 없다: {test_path}\n"
                "  영섭 2단계(src/news/영섭_목표가변수_2022이후.py) 결과를 tables/에 넣는다.\n"
                "  뉴스 없이 합치면 2022 이후 행이 모두 news_missing = 1이 되어 test 예측이 틀어지므로 멈춘다."
            )
        paths.append(test_path)
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"뉴스 변수 파일이 존재하지 않습니다: {p}")
    return pd.concat([pd.read_csv(p, dtype={"code": "string"}, encoding="utf-8-sig") for p in paths],
                     ignore_index=True)


# ============================================================
# 2. Standardize and join data
# ============================================================


def normalize_join_keys(df: pd.DataFrame) -> pd.DataFrame:
    """month는 YYYY-MM, code는 6자리 문자열로 통일한다."""
    result = df.copy().rename(columns={"Month": "month", "Stock_Code": "code"})
    missing = [col for col in ["month", "code"] if col not in result.columns]
    if missing:
        raise ValueError(f"필수 결합 키가 없습니다: {missing}")

    months = result["month"].astype("string").str.strip()
    compact = months.str.fullmatch(r"\d{6}").fillna(False)
    months = months.where(~compact, months.str[:4] + "-" + months.str[4:])
    result["month"] = pd.to_datetime(months, errors="raise").dt.strftime("%Y-%m")
    result["code"] = (
        result["code"].astype("string").str.strip()
        .str.replace(r"^A(?=\d+$)", "", regex=True)
        .str.replace(r"^(\d+)\.0$", r"\1", regex=True)
        .str.zfill(6)
    )
    if result[["month", "code"]].isna().any().any() or result["code"].eq("000000").any():
        raise ValueError("결합 키에 결측값 또는 빈 종목코드가 있습니다.")
    return result


def merge_structured_news(structured: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    """정형 데이터의 모든 행을 유지하며 종목·월 뉴스 변수를 결합한다."""
    structured = normalize_join_keys(structured)
    news = normalize_join_keys(news)
    overlap = (set(structured.columns) & set(news.columns)) - {"month", "code"}
    if overlap:
        raise ValueError(f"결합 대상에 중복 변수명이 있습니다: {sorted(overlap)}")
    merged = structured.merge(
        news, on=["month", "code"], how="left",
        validate="one_to_one", indicator=True,
    )
    if len(merged) != len(structured):
        raise ValueError("결합 후 정형 데이터의 행 수가 바뀌었습니다.")

    total_count = len(merged)
    match_count = int(merged["_merge"].eq("both").sum())
    print(f"[merge_structured_news] 전체 행 수: {total_count:,}")
    print(f"[merge_structured_news] 매칭된 행 수: {match_count:,}")
    print(f"[merge_structured_news] 매칭되지 않은 행 수: {total_count - match_count:,}")
    print(f"[merge_structured_news] 매칭률: {match_count / total_count if total_count else 0:.2%}")
    return merged.drop(columns="_merge")


# ============================================================
# 3. Handle missing news features
# ============================================================


def fill_news_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """뉴스 변수만 결측 처리하고 정형 변수와 target은 유지한다."""

    news_cols = list(NEWS_FILL_VALUES)

    missing = [col for col in news_cols if col not in df.columns]

    if missing:
        raise ValueError(f"필수 뉴스 변수가 없습니다: {missing}")

    result = df.copy()

    # 뉴스 변수를 명시적으로 숫자형으로 변환
    for col in news_cols:
        result[col] = pd.to_numeric(
            result[col],
            errors="raise"
        )

    print("\n[결측치 처리 전]")
    print(result[news_cols].isna().sum())

    # 뉴스 변수별 결측치 처리
    result = result.fillna(value=NEWS_FILL_VALUES)
    result[news_cols] = result[news_cols].astype(int)

    print("\n[결측치 처리 후]")
    print(result[news_cols].isna().sum())

    # 결측치가 남아 있다면 실행 중단
    if result[news_cols].isna().any().any():
        raise ValueError("뉴스 변수에 결측치가 남아 있습니다.")

    return result


def check_news_coverage(df: pd.DataFrame) -> None:
    """월별 수집 대상 종목 수(news_missing = 0) 점검: 0개인 달이 있거나 200을 넘으면 멈춘다."""
    n = df.assign(cov=df["news_missing"].eq(0)).groupby("month")["cov"].sum()
    print(f"\n[03] 월별 수집 대상 종목 수(news_missing = 0): 최소 {n.min()}, 중앙값 {int(n.median())}, 최대 {n.max()}")
    for year, g in n.groupby(n.index.str[:4]):
        print(f"  {year}: {g.min()} ~ {g.max()}")
    zero, over, low = n[n == 0], n[n > TOP_N], n[(n > 0) & (n < WARN_BELOW)]
    if len(zero) or len(over):
        raise ValueError(
            f"[03] 뉴스 결합 점검 실패. 수집 대상이 0개인 달: {list(zero.index)} / {TOP_N}개 초과인 달: {list(over.index)}\n"
            "  0개 = 그 기간 뉴스 표가 없거나 month·code 형식이 다름, 초과 = 뉴스 표 중복"
        )
    if len(low):
        print(f"[03] 경고: 수집 대상이 {WARN_BELOW}개 미만인 달 {len(low)}개: {list(low.index)[:12]}")


# ============================================================
# 4. Main pipeline
# ============================================================


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        cfg = yaml.safe_load(config_file)

    structured = normalize_join_keys(load_features(cfg))
    news = load_news_features(cfg, need_test=bool((structured["month"] >= cfg["periods"]["test"][0]).any()))
    merged = merge_structured_news(structured, news)
    result = fill_news_missing_values(merged)
    check_news_coverage(result)

    output_file = Path(cfg["data_dir"]) / cfg["model_input"]
    output_file.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_file, index=False)
    print(f"[03_join_news.py] 출력 데이터 저장 완료: {output_file}")
    print(f"[03_join_news.py] 데이터 크기: {result.shape}, 기간 {result['month'].min()} ~ {result['month'].max()}")


if __name__ == "__main__":
    main()
