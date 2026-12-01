"""정형·뉴스 변수 결합 및 뉴스 결측치 처리

입력  data/processed/features.parquet
      data/processed/목표가상향_변수_합치기용.csv
출력  data/processed/model_input_raw.parquet

뉴스 변수는 fdi_join_news.ipynb의 결측치 처리 규칙을 따른다.
"""

from pathlib import Path

import pandas as pd
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"

NEWS_FILL_VALUES = {
    "news_missing": 1,
    "tp_up": 0,
    "n_tp_up": 0,
    "n_news": 0,
    "n_tp_down": 0,
    "n_earn_up_v1": 0,
}


# ============================================================
# 1. Load Data
# ============================================================


def load_features(proc: Path) -> pd.DataFrame:
    """02_features.py의 출력 데이터를 불러온다."""
    path = proc / "features.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist. Please run 02_features.py first.")
    return pd.read_parquet(path)


def load_news_features(proc: Path) -> pd.DataFrame:
    """종목·월 단위로 집계된 뉴스 변수를 불러온다."""
    path = proc / "목표가상향_변수_합치기용.csv"
    if not path.is_file():
        raise FileNotFoundError(f"뉴스 변수 파일이 존재하지 않습니다: {path}")
    return pd.read_csv(path, dtype={"code": "string"})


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
    """뉴스 변수만 지정된 값으로 대체하고 정형 변수와 target은 유지한다."""
    missing = [col for col in NEWS_FILL_VALUES if col not in df.columns]
    if missing:
        raise ValueError(f"필수 뉴스 변수가 없습니다: {missing}")
    result = df.copy().fillna(value=NEWS_FILL_VALUES)
    print("[fill_news_missing_values] 처리 후 뉴스 변수별 결측치 수:")
    print(result[list(NEWS_FILL_VALUES)].isna().sum())
    return result


# ============================================================
# 4. Main pipeline
# ============================================================


def main() -> None:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        cfg = yaml.safe_load(config_file)
    proc = Path(cfg["data_dir"]) / "processed"

    structured = load_features(proc)
    news = load_news_features(proc)
    merged = merge_structured_news(structured, news)
    result = fill_news_missing_values(merged)

    output_file = proc / "model_input_raw.parquet"
    result.to_parquet(output_file, index=False)
    print(f"[join_news.py] 출력 데이터 저장 완료: {output_file}")
    print(f"[join_news.py] 데이터 크기: {result.shape}")


if __name__ == "__main__":
    main()
