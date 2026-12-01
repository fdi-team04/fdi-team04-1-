"""[02] 정형 변수 계산 (정형 9개 + 고유변동성·6개월 모멘텀)   담당: A

입력  data/processed/panel.parquet                (01 출력)
      data/processed/investor_revised.csv, pbr.csv (KRX 수집: --collect), RiskFree_Rate_CD91.csv (ECOS 수동)
출력  data/processed/final_structured_data_v2.csv (03b·04 입력, structured_v2_pipeline)
실행  python src/02_features.py            v2가 없으면 만든다 (run_all.py --all도 같다)
      python src/02_features.py --v2       있어도 다시 만든다
      python src/02_features.py --collect  KRX 자료를 받는다 (Docker 밖, .env에 KRX_ID·KRX_PW)
"""

from pathlib import Path
from dotenv import load_dotenv
import os
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

import pandas as pd
import numpy as np
import time
import re
from tqdm.auto import tqdm
import yaml
import io
import zipfile
import requests
import xml.etree.ElementTree as ET


def _require_krx_credentials() -> None:
    if not os.getenv("KRX_ID") or not os.getenv("KRX_PW"):
        raise ValueError(
            "KRX_ID 또는 KRX_PW 환경 변수가 설정되지 않았습니다."
        )


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    cfg = yaml.safe_load(config_file)
RAW = Path(cfg["data_dir"]) / "raw"
PROC = Path(cfg["data_dir"]) / "processed"


# ============================================================
# 1. Collect & Load Data
# ============================================================

def load_long_data_from_local() -> pd.DataFrame:

    long_file = PROC / "panel.parquet"
    if not long_file.exists():
        raise FileNotFoundError(f"{long_file} does not exist. Please run the data processing pipeline first.")
    
    return pd.read_parquet(long_file)


def load_risk_free_rate_from_local() -> pd.DataFrame:
    
    risk_free_file = PROC / "RiskFree_Rate_CD91.csv"
    if not risk_free_file.exists():
        raise FileNotFoundError(f"{risk_free_file} does not exist. Please run the risk-free rate data collection pipeline first.")
        
    return pd.read_csv(risk_free_file)


def collect_pbr_bps(df, start_year=2000, end_year=2021):
    """
    기존 DataFrame의 Stock_Code에서 고유 종목 코드를 추출하고,
    매월 마지막에서 두 번째 한국 거래일의 PBR, BPS를 수집한다.

    Parameters
    ----------
    df : pd.DataFrame
        'Month', 'Stock_Code' 컬럼을 포함하는 기존 데이터셋
    start_year : int
        수집 시작 연도 (기본값: 2000)
    end_year : int
        수집 종료 연도 (기본값: 2021)

    Returns
    -------
    pd.DataFrame
        Month, Stock_Code, PBR, BPS
    """

    # 1. 중복 없는 종목 코드 추출
    tickers = set(
        df["Stock_Code"]
        .dropna()
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(6)
        .unique()
    )

    print(f"수집 대상 종목 수: {len(tickers)}")

    # 2. 수집 대상 월 생성
    months = pd.period_range(
        start=f"{start_year}-01",
        end=f"{end_year}-12",
        freq="M"
    )

    results = []
    failed_months = []

    # 3. 월별 PBR, BPS 수집
    _require_krx_credentials()
    from pykrx import stock
    for month in tqdm(months, desc="PBR/BPS 수집"):

        try:
            # 해당 월의 한국 거래일 목록
            business_days = stock.get_previous_business_days(
                year=month.year,
                month=month.month
            )

            if len(business_days) < 2:
                failed_months.append(str(month))
                continue

            # 마지막에서 두 번째 거래일
            target_date = pd.Timestamp(
                business_days[-2]
            ).strftime("%Y%m%d")

            # 전체 시장의 재무지표 일괄 조회
            data = stock.get_market_fundamental_by_ticker(
                date=target_date,
                market="ALL"
            )

            if data.empty:
                failed_months.append(str(month))
                continue

            # 4. 기존 데이터셋의 종목만 필터링
            data.index = data.index.astype(str).str.zfill(6)

            data = data[
                data.index.isin(tickers)
            ][["PBR", "BPS"]].copy()

            # 5. Month, Stock_Code 컬럼 추가
            data.index.name = "Stock_Code"
            data = data.reset_index()

            data["Month"] = str(month)

            results.append(data)

        except Exception as e:
            print(f"[ERROR] {month}: {e}")
            failed_months.append(str(month))

        time.sleep(0.5)

    # 6. 결과 통합
    if not results:
        print("수집된 데이터가 없습니다.")
        return pd.DataFrame(
            columns=["Month", "Stock_Code", "PBR", "BPS"]
        )

    result_df = pd.concat(results, ignore_index=True)

    result_df = result_df[
        ["Month", "Stock_Code", "PBR", "BPS"]
    ]

    result_df = (
        result_df
        .drop_duplicates(subset=["Month", "Stock_Code"])
        .sort_values(["Month", "Stock_Code"])
        .reset_index(drop=True)
    )

    # 7. 수집 결과 출력
    print("\n===== 수집 완료 =====")
    print(f"수집된 행 수: {len(result_df):,}")
    print(f"수집된 종목 수: {result_df['Stock_Code'].nunique()}")
    print(f"실패한 월 수: {len(failed_months)}")

    if failed_months:
        print("실패한 월:", failed_months)

    return result_df


def collect_monthly_investor_data(
    ticker_df,
    start_date="20000101",
    end_date="20211231",
    ticker_col="Stock_Code",
    sleep_sec=1.0,
    progress_every=50
):
    """
    기존 종목 데이터프레임을 입력받아 개별 종목의
    개인 및 외국인 월별 순매수 거래대금을 수집한다.

    매월 첫 거래일부터 마지막에서 두 번째 거래일까지의
    일별 순매수 거래대금을 합산한다.

    거래일 기준일 계산에는 exchange_calendars의
    한국거래소(XKRX) 캘린더를 사용한다.

    Parameters
    ----------
    ticker_df : pandas.DataFrame
        종목 목록이 들어 있는 데이터프레임.
    start_date : str
        조회 시작일 (YYYYMMDD).
    end_date : str
        조회 종료일 (YYYYMMDD).
    ticker_col : str
        종목코드가 들어 있는 컬럼명.
    sleep_sec : float
        종목별 조회 사이 대기 시간(초).
    progress_every : int
        진행 상황을 출력할 간격.

    Returns
    -------
    monthly_df : pandas.DataFrame
        month, ticker, 개인, 외국인 컬럼을 가진 월별 데이터.
    failed_df : pandas.DataFrame
        조회 실패 또는 빈 결과가 발생한 종목과 오류 내용.
    """

    import pandas as pd
    import exchange_calendars as xcals
    import time
    import re
    from tqdm.auto import tqdm

    # --------------------------------------------------
    # 1. 입력값 검사 및 종목코드 목록 생성
    # --------------------------------------------------

    if not isinstance(ticker_df, pd.DataFrame):
        raise TypeError(
            "ticker_df는 pandas DataFrame이어야 합니다."
        )

    if ticker_col not in ticker_df.columns:
        raise ValueError(
            f"'{ticker_col}' 컬럼이 존재하지 않습니다."
        )

    start = pd.to_datetime(start_date, format="%Y%m%d")
    end = pd.to_datetime(end_date, format="%Y%m%d")

    if start > end:
        raise ValueError(
            "start_date는 end_date보다 늦을 수 없습니다."
        )

    def normalize_ticker(value):
        """종목코드를 6자리 문자열로 변환한다."""

        if pd.isna(value):
            return None

        ticker = str(value).strip()

        # A005930 형식 처리
        if ticker.startswith("A") and ticker[1:].isdigit():
            ticker = ticker[1:]

        # 5930.0 형식 처리
        if re.fullmatch(r"\d+\.0", ticker):
            ticker = ticker[:-2]

        if ticker.isdigit():
            return ticker.zfill(6)

        return ticker if ticker else None

    tickers = (
        ticker_df[ticker_col]
        .apply(normalize_ticker)
        .dropna()
        .drop_duplicates()
        .tolist()
    )

    if not tickers:
        raise ValueError("유효한 종목코드가 없습니다.")

    print(f"총 조회 대상 종목 수: {len(tickers):,}")
    print(f"조회 기간: {start_date} ~ {end_date}")

    monthly_results = []
    failed_results = []

    _require_krx_credentials()

    try:
        from pykrx import stock

    except Exception as e:
        failed_results.extend(
            {
                "ticker": ticker,
                "error": f"pykrx 초기화 실패: {e!r}"
            }
            for ticker in tickers
        )

        monthly_df = pd.DataFrame(
            columns=["month", "ticker", "개인", "외국인"]
        )

        failed_df = pd.DataFrame(
            failed_results,
            columns=["ticker", "error"]
        )

        return monthly_df, failed_df

    # --------------------------------------------------
    # 2. 월별 마지막에서 두 번째 거래일 계산
    #    exchange_calendars 사용
    # --------------------------------------------------

    months = pd.period_range(
        start=start.to_period("M"),
        end=end.to_period("M"),
        freq="M"
    )

    # 한국거래소 거래일 캘린더 생성
    # 조회 범위의 양쪽에 여유 기간을 추가
    calendar = xcals.get_calendar(
        "XKRX",
        start=months[0].start_time - pd.Timedelta(days=31),
        end=months[-1].end_time.normalize()
            + pd.Timedelta(days=31)
    )

    cutoff_dates = {}

    for month in tqdm(months, desc="월별 거래일 기준일 계산"):

        try:
            # 해당 월의 실제 거래일 목록 조회
            business_days = calendar.sessions_in_range(
                month.start_time,
                month.end_time.normalize()
            )

            # 날짜 인덱스 정규화 및 시간대 제거
            business_days = (
                pd.DatetimeIndex(business_days)
                .tz_localize(None)
                .normalize()
                .dropna()
                .unique()
                .sort_values()
            )

            # 해당 월에 속하는 거래일만 유지
            business_days = business_days[
                business_days.to_period("M") == month
            ]

            if len(business_days) < 2:
                raise ValueError(
                    f"{month}: 거래일이 2일 미만입니다."
                )

            # 마지막에서 두 번째 거래일
            cutoff_dates[month] = business_days[-2]

        except Exception as e:
            raise RuntimeError(
                f"{month} 거래일 기준일 계산 실패: {e}"
            ) from e

    print(f"월별 기준일 생성 완료: {len(cutoff_dates):,}개월")

    # --------------------------------------------------
    # 3. 종목별 일별 순매수 데이터 조회
    # --------------------------------------------------

    progress = tqdm(
        total=len(tickers),
        desc="투자자 데이터 수집",
        unit="종목"
    )

    for i, ticker in enumerate(tickers, start=1):

        progress.set_postfix_str(f"현재 종목: {ticker}")

        try:
            # 종목당 전체 기간을 한 번에 조회
            daily_df = stock.get_market_trading_value_by_date(
                fromdate=start_date,
                todate=end_date,
                ticker=ticker,
                on="순매수",
                detail=True,
                freq="d"
            )

            if daily_df is None or daily_df.empty:
                failed_results.append({
                    "ticker": ticker,
                    "error": "조회 결과 없음"
                })
                continue

            # 개인과 외국인 컬럼 확인
            required_cols = ["개인", "외국인"]

            if not all(
                col in daily_df.columns
                for col in required_cols
            ):
                failed_results.append({
                    "ticker": ticker,
                    "error": (
                        f"필요한 컬럼 누락: "
                        f"{daily_df.columns.tolist()}"
                    )
                })
                continue

            # 개인과 외국인 데이터만 사용
            daily_df = daily_df[required_cols].copy()

            # 날짜 인덱스 변환
            daily_df.index = pd.to_datetime(
                daily_df.index,
                errors="raise"
            ).normalize()

            # 숫자형 변환
            daily_df = daily_df.apply(
                pd.to_numeric,
                errors="coerce"
            )

            # ------------------------------------------
            # 4. 매월 마지막에서 두 번째 거래일까지 유지
            # ------------------------------------------

            # 각 일별 관측치가 속하는 월
            daily_months = daily_df.index.to_period("M")

            # 각 관측치에 해당 월의 기준일 매핑
            daily_cutoffs = pd.DatetimeIndex(
                daily_months.map(cutoff_dates)
            )

            # 기준일이 존재하는지 확인
            if daily_cutoffs.isna().any():
                raise ValueError(
                    "일부 관측치의 월별 거래일 기준일이 없습니다."
                )

            # 마지막에서 두 번째 거래일까지만 유지
            daily_df = daily_df[
                (daily_df.index >= start)
                & (daily_df.index <= end)
                & (daily_df.index <= daily_cutoffs)
            ].copy()

            if daily_df.empty:
                failed_results.append({
                    "ticker": ticker,
                    "error": "거래일 기준 필터링 후 데이터 없음"
                })
                continue

            # ------------------------------------------
            # 5. 월별 순매수 거래대금 합계 계산
            # ------------------------------------------

            monthly = (
                daily_df
                .groupby(daily_df.index.to_period("M"))
                .sum(min_count=1)
            )

            monthly.index.name = "month"
            monthly = monthly.reset_index()

            # YYYY-MM 문자열로 변환
            monthly["month"] = monthly["month"].astype(str)

            # 종목코드 추가
            monthly["ticker"] = ticker

            # 컬럼 순서 정리
            monthly = monthly[
                ["month", "ticker", "개인", "외국인"]
            ]

            monthly_results.append(monthly)

        except Exception as e:
            failed_results.append({
                "ticker": ticker,
                "error": repr(e)
            })

        finally:
            # 요청 간 대기
            if sleep_sec > 0:
                time.sleep(sleep_sec)

            progress.update(1)

            if (
                progress_every > 0
                and i % progress_every == 0
            ) or i == len(tickers):

                progress.set_postfix(
                    성공=len(monthly_results),
                    실패=len(failed_results),
                    현재_종목=ticker
                )

    progress.close()

    # --------------------------------------------------
    # 6. 최종 데이터프레임 생성
    # --------------------------------------------------

    if monthly_results:
        monthly_df = pd.concat(
            monthly_results,
            ignore_index=True
        )

        monthly_df = (
            monthly_df
            .sort_values(["month", "ticker"])
            .reset_index(drop=True)
        )

    else:
        monthly_df = pd.DataFrame(
            columns=["month", "ticker", "개인", "외국인"]
        )

    failed_df = pd.DataFrame(
        failed_results,
        columns=["ticker", "error"]
    )

    # --------------------------------------------------
    # 7. 수집 결과 출력
    # --------------------------------------------------

    print("\n===== 수집 완료 =====")
    print(f"성공 종목 수: {len(monthly_results):,}")
    print(f"실패 종목 수: {len(failed_df):,}")
    print(f"최종 데이터 행 수: {len(monthly_df):,}")

    return monthly_df, failed_df


def load_investor_data_from_local() -> pd.DataFrame:

    investor_file = PROC / "investor_revised.csv"
    if not investor_file.exists():
        raise FileNotFoundError(f"{investor_file} does not exist. Please run the investor data collection pipeline first.")
    
    return pd.read_csv(
        investor_file,
        dtype={"ticker": "string"}
    )


def load_pbr_data_from_local() -> pd.DataFrame:

    pbr_file = PROC / "pbr.csv"
    if not pbr_file.exists():
        raise FileNotFoundError(f"{pbr_file} does not exist. Please run the PBR data collection pipeline first.")
    
    return pd.read_csv(pbr_file)


def collect_industry_data(
    api_key,
    input_df,
    output_path=PROC / "industry_data.csv",
    delay=1.0
):
    base_url = "https://opendart.fss.or.kr/api"

    # 1. 기존 데이터에서 고유 종목 추출
    stocks = input_df[["Stock_Code", "company_name"]].copy()
    
    stocks["Stock_Code"] = (
        stocks["Stock_Code"]
        .astype("string")
        .str.strip()
        .str.zfill(6)
    )
    
    stocks = (
        stocks.dropna(subset=["Stock_Code"])
        .drop_duplicates(subset="Stock_Code", keep="last")
        .reset_index(drop=True)
    )
    
    print(f"전체 수집 대상: {len(stocks):,}개 종목")

    # 2. 기존 수집 결과 불러오기
    columns = [
        "Stock_Code",
        "company_name",
        "corp_code",
        "induty_code",
        "collection_status"
    ]

    if os.path.exists(output_path):
        previous = pd.read_csv(output_path, dtype=str)

        previous = previous[
            (previous["collection_status"] == "success")
            & previous["induty_code"].notna()
        ]

        results = {
            row["Stock_Code"]: row
            for row in previous.to_dict("records")
            if row["Stock_Code"] in set(stocks["Stock_Code"])
        }

    else:
        results = {}

    print(f"기존 수집 완료: {len(results):,}개")

    # 모든 종목의 초기 상태 설정
    for row in stocks.to_dict("records"):
        code = row["Stock_Code"]

        if code not in results:
            results[code] = {
                "Stock_Code": code,
                "company_name": row["company_name"],
                "corp_code": None,
                "induty_code": None,
                "collection_status": "not_collected"
            }

    with requests.Session() as session:

        # 3. OpenDART 기업 고유번호 다운로드
        response = session.get(
            f"{base_url}/corpCode.xml",
            params={"crtfc_key": api_key},
            timeout=60
        )

        response.raise_for_status()

        if not zipfile.is_zipfile(io.BytesIO(response.content)):
            raise RuntimeError(
                f"기업 고유번호 다운로드 실패: {response.text}"
            )

        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            xml_data = z.read("CORPCODE.xml")

        root = ET.fromstring(xml_data)

        # 종목코드와 기업 고유번호 매핑
        corp_map = {}

        for item in root.findall("list"):
            stock_code = item.findtext("stock_code", "").strip()
            corp_code = item.findtext("corp_code", "").strip()

            if stock_code and corp_code:
                corp_map.setdefault(stock_code, set()).add(corp_code)

        # 4. 종목별 업종코드 수집
        try:
            for stock_code in tqdm(
                stocks["Stock_Code"],
                desc="업종 데이터 수집"
            ):
                record = results[stock_code]

                # 이미 수집한 종목은 건너뛰기
                if record["collection_status"] == "success":
                    continue

                candidates = corp_map.get(stock_code, set())

                # DART에 존재하지 않는 종목
                if not candidates:
                    record["collection_status"] = "not_mapped"
                    continue

                # 기업 고유번호가 중복 매핑되는 종목
                if len(candidates) > 1:
                    record["collection_status"] = "ambiguous_mapping"
                    continue

                corp_code = next(iter(candidates))
                record["corp_code"] = corp_code

                try:
                    response = session.get(
                        f"{base_url}/company.json",
                        params={
                            "crtfc_key": api_key,
                            "corp_code": corp_code
                        },
                        timeout=30
                    )

                    # HTTP 요청 제한
                    if response.status_code == 429:
                        print("\n요청 제한 발생. 수집 중단.")
                        break

                    response.raise_for_status()

                    data = response.json()
                    status = data.get("status")

                    # API 제한 및 인증 오류
                    if status in {
                        "010", "011", "012", "020",
                        "101", "800", "901"
                    }:
                        print(
                            f"\n수집 중단: {status} - "
                            f"{data.get('message')}"
                        )
                        break

                    # 정상 응답
                    if status == "000":
                        industry_code = (
                            data.get("induty_code") or ""
                        ).strip()

                        returned_code = (
                            data.get("stock_code") or ""
                        ).strip()

                        if returned_code != stock_code:
                            record["collection_status"] = "code_mismatch"

                        elif industry_code:
                            record["induty_code"] = industry_code
                            record["collection_status"] = "success"

                        else:
                            record["collection_status"] = "empty_industry"

                    else:
                        record["collection_status"] = f"dart_{status}"

                except (requests.RequestException, ValueError) as e:
                    record["collection_status"] = "request_error"
                    print(f"\n{stock_code}: {type(e).__name__}")
                    time.sleep(5)

                # 종목별 수집 결과 중간 저장
                pd.DataFrame(
                    results.values(),
                    columns=columns
                ).to_csv(
                    output_path,
                    index=False,
                    encoding="utf-8-sig"
                )

                # API 요청 간격
                time.sleep(delay)

        except KeyboardInterrupt:
            print("\n사용자에 의해 수집 중단.")

        finally:
            # 5. 최종 결과 저장
            industry_df = pd.DataFrame(
                results.values(),
                columns=columns
            )

            industry_df = (
                industry_df.sort_values("Stock_Code")
                .reset_index(drop=True)
            )

            industry_df.to_csv(
                output_path,
                index=False,
                encoding="utf-8-sig"
            )

    # 6. 수집 결과 출력
    success_count = (
        industry_df["collection_status"] == "success"
    ).sum()

    print("\n========== 수집 결과 ==========")
    print(f"전체 종목: {len(industry_df):,}개")
    print(f"수집 성공: {success_count:,}개")
    print(f"수집 실패/미완료: {len(industry_df) - success_count:,}개")
    print(f"수집 성공률: {success_count / len(industry_df):.2%}")
    print(f"저장 경로: {output_path}")

    print("\n수집 상태별 종목 수:")
    print(industry_df["collection_status"].value_counts())

    return industry_df


def save_features() -> None:
    """최종 정형 데이터셋을 02 단계의 출력 파일로 저장한다."""

    input_file = PROC / "final_structured_data_v2.csv"
    output_file = PROC / "features.parquet"

    if not input_file.is_file():
        raise FileNotFoundError(
            f"[02_features.py] 최종 정형 데이터가 존재하지 않습니다: {input_file}\n"
            "데이터 처리를 완료해주세요."
        )

    # 최종 정형 데이터 불러오기
    df = pd.read_csv(
        input_file,
        dtype={"Stock_Code": str}
    )

    # 03-06과 키 이름 통일 (month, code) 및 수급 변수명 통일 (retail_nb, foreign_nb)
    df = df.rename(columns={
        "Month": "month",
        "Stock_Code": "code",
        "retail_to_mcap": "retail_nb",
        "foreign_to_mcap": "foreign_nb",
    })

    # Parquet 형식으로 저장
    df.to_parquet(output_file, index=False)

    print(f"[02_features.py] 출력 데이터 저장 완료: {output_file}")
    print(f"[02_features.py] 데이터 크기: {df.shape}")


def check_output_exists() -> None:
    """02 단계의 출력 데이터 존재 여부를 확인한다."""
    output_file = PROC / "features.parquet"

    if not output_file.is_file():
        raise FileNotFoundError(
            f"[02_features.py] Output 데이터가 존재하지 않습니다: {output_file}\n"
            "데이터 처리를 완료해주세요."
        )

    print(f"[02_features.py] Output 데이터 확인 완료: {output_file}")
    print("[02_features.py] 데이터 처리 과정 생략")


# ============================================================
# 2. Standardize and join external data
# ============================================================


def join_investor_data(
    distributed_df: pd.DataFrame,
    investor_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join investor data by month and stock code without dropping either side's rows."""

    if not isinstance(distributed_df, pd.DataFrame):
        raise TypeError("distributed_df는 pandas DataFrame이어야 합니다.")
    if not isinstance(investor_df, pd.DataFrame):
        raise TypeError("investor_df는 pandas DataFrame이어야 합니다.")

    distributed = distributed_df.copy()
    investor = investor_df.copy()

    # Investor data collected by get_monthly_investor_data uses these column names.
    investor_rename = {}
    if "Month" not in investor.columns and "month" in investor.columns:
        investor_rename["month"] = "Month"
    if "Stock_Code" not in investor.columns and "ticker" in investor.columns:
        investor_rename["ticker"] = "Stock_Code"
    investor = investor.rename(columns=investor_rename)

    key_cols = ["Month", "Stock_Code"]
    for frame_name, frame in (
        ("distributed_df", distributed),
        ("investor_df", investor),
    ):
        missing_cols = [col for col in key_cols if col not in frame.columns]
        if missing_cols:
            raise ValueError(
                f"{frame_name}에 join key 컬럼이 없습니다: {missing_cols}"
            )

        frame["Month"] = (
            pd.to_datetime(frame["Month"], errors="raise")
            .dt.to_period("M")
            .dt.to_timestamp()
        )
        stock_codes = frame["Stock_Code"].astype("string").str.strip()
        stock_codes = stock_codes.str.replace(
            r"^A(?=\d+$)", "", regex=True
        )
        numeric_codes = stock_codes.str.fullmatch(r"\d+").fillna(False)
        stock_codes.loc[numeric_codes] = stock_codes.loc[numeric_codes].str.zfill(6)
        frame["Stock_Code"] = stock_codes

    return distributed.merge(
        investor,
        on=key_cols,
        how="left",
        sort=False,
        validate="one_to_one"
    )


def join_risk_free_rate(
    joined_investor_df: pd.DataFrame,  
    risk_free_df: pd.DataFrame
) -> pd.DataFrame:
    """Join risk-free rate data."""

    if not isinstance(joined_investor_df, pd.DataFrame):
        raise TypeError("joined_investor_df는 pandas DataFrame이어야 합니다.")
    if not isinstance(risk_free_df, pd.DataFrame):
        raise TypeError("risk_free_df는 pandas DataFrame이어야 합니다.")
    if "Month" not in joined_investor_df.columns:
        raise ValueError("joined_investor_df에 'Month' 컬럼이 없습니다.")
    if len(risk_free_df.columns) < 2:
        raise ValueError("risk_free_df에는 최소 2개의 컬럼이 필요합니다.")

    risk_free = risk_free_df.copy()
    risk_free = risk_free.rename(
        columns={
            risk_free.columns[0]: "Month",
            risk_free.columns[1]: "risk_free_rate",
        }
    )

    joined_investor = joined_investor_df.copy()

    def normalize_month(months: pd.Series) -> pd.Series:
        month_strings = months.astype("string").str.strip()
        compact_months = month_strings.str.fullmatch(r"\d{6}").fillna(False)
        normalized = pd.to_datetime(
            month_strings.mask(compact_months),
            format="mixed",
            errors="raise",
        )
        normalized.loc[compact_months] = pd.to_datetime(
            month_strings.loc[compact_months],
            format="%Y%m",
            errors="raise",
        )
        return normalized.dt.to_period("M").dt.to_timestamp()

    joined_investor["Month"] = normalize_month(joined_investor["Month"])
    risk_free["Month"] = normalize_month(risk_free["Month"])

    return joined_investor.merge(
        risk_free,
        on="Month",
        how="left",
        sort=False,
        validate="many_to_one",
    )


def join_pbr(input_df: pd.DataFrame) -> pd.DataFrame:
    """Join locally collected PBR/BPS data without dropping rows from either input."""

    if not isinstance(input_df, pd.DataFrame):
        raise TypeError("input_df는 pandas DataFrame이어야 합니다.")

    pbr_df = load_pbr_data_from_local()
    if not isinstance(pbr_df, pd.DataFrame):
        raise TypeError("pbr.csv 데이터는 pandas DataFrame이어야 합니다.")

    key_cols = ["Month", "Stock_Code"]
    for frame_name, frame in (("input_df", input_df), ("pbr_df", pbr_df)):
        missing_cols = [col for col in key_cols if col not in frame.columns]
        if missing_cols:
            raise ValueError(
                f"{frame_name}에 join key 컬럼이 없습니다: {missing_cols}"
            )

    input_data = input_df.copy()
    pbr_data = pbr_df.copy()

    def normalize_month(months: pd.Series) -> pd.Series:
        month_strings = months.astype("string").str.strip()
        compact_months = month_strings.str.fullmatch(r"\d{6}").fillna(False)
        normalized = pd.to_datetime(
            month_strings.mask(compact_months),
            format="mixed",
            errors="raise",
        )
        normalized.loc[compact_months] = pd.to_datetime(
            month_strings.loc[compact_months],
            format="%Y%m",
            errors="raise",
        )
        return normalized.dt.to_period("M").dt.to_timestamp()

    for frame in (input_data, pbr_data):
        frame["Month"] = normalize_month(frame["Month"])

        stock_codes = frame["Stock_Code"].astype("string").str.strip()
        stock_codes = stock_codes.str.replace(r"^A(?=\d+$)", "", regex=True)
        stock_codes = stock_codes.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
        numeric_codes = stock_codes.str.fullmatch(r"\d+").fillna(False)
        stock_codes.loc[numeric_codes] = stock_codes.loc[numeric_codes].str.zfill(6)
        frame["Stock_Code"] = stock_codes

    return input_data.merge(
        pbr_data,
        on=key_cols,
        how="outer",
        sort=False,
        suffixes=("", "_pbr"),
    )


# ============================================================
# 3. Generate derived features
# ============================================================

def add_investor_flow_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Add monthly investor net-buy amounts scaled by prior-month market cap."""

    required_cols = ["Month", "Stock_Code", "market_cap"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"필수 컬럼이 없습니다: {missing_cols}")

    retail_col = "retail" if "retail" in df.columns else "개인"
    foreign_col = "foreign" if "foreign" in df.columns else "외국인"
    missing_investor_cols = [
        col
        for col, available in (
            (retail_col, retail_col in df.columns),
            (foreign_col, foreign_col in df.columns),
        )
        if not available
    ]
    if missing_investor_cols:
        raise ValueError(f"투자자 순매수 컬럼이 없습니다: {missing_investor_cols}")

    result = df.copy()
    month_col = "__investor_flow_month"
    while month_col in result.columns:
        month_col = f"_{month_col}"

    result[month_col] = pd.to_datetime(result["Month"], errors="raise").dt.to_period("M")
    ordered = result.sort_values(
        ["Stock_Code", month_col],
        kind="stable",
    )
    grouped = ordered.groupby("Stock_Code")
    previous_month = grouped[month_col].shift(1)
    previous_market_cap = grouped["market_cap"].shift(1)

    # Do not use a prior observation when the preceding calendar month is absent.
    previous_market_cap = previous_market_cap.where(
        ordered[month_col].eq(previous_month + 1) & previous_market_cap.gt(0)
    )
    ordered["retail_to_mcap"] = ordered[retail_col] / previous_market_cap
    ordered["foreign_to_mcap"] = ordered[foreign_col] / previous_market_cap

    return ordered.sort_index().drop(columns=month_col)


def calculate_market_beta_24m(
    input_df: pd.DataFrame,
    output_file=None,
    window=24,
    min_periods=12,
    rf_lag=1
):
    """
    시가총액 가중 시장수익률을 계산하고
    종목별 24개월 롤링 시장 베타를 추가하는 함수.

    계산 기준:
        - 개별 종목 수익률: t월
        - 시장수익률: t월
        - 시가총액 가중치: t-1월
        - 무위험금리: t-rf_lag월 (기본 1 = 전월. 03b·04가 쓰는 v2는 0 = 같은 달)
        - Rolling window: 기본 24
        - 최소 유효 관측치: 기본 12

    adjusted_monthly_return:
        소수 형식 (예: 0.05 = 5%)

    risk_free_rate:
        연율 퍼센트 형식 (예: 3.5 = 3.5%)

    Parameters
    ----------
    input_df : pd.DataFrame
        Market Beta를 계산할 기존 정형 데이터셋

    output_file : str, optional
        결과 CSV 파일 저장 경로

    window : int
        베타 계산에 사용할 rolling window 크기

    min_periods : int
        베타 계산에 필요한 최소 유효 관측치 수

    rf_lag : int
        무위험금리를 몇 달 전 값으로 쓸지 (1 = 전월, 0 = 같은 달)

    Returns
    -------
    pandas.DataFrame
        시장 베타가 재계산된 전체 데이터
    """

    import pandas as pd
    import numpy as np

    # ================================================
    # 1. 입력 데이터 불러오기 및 검증
    # ================================================

    if not (2 <= min_periods <= window):
        raise ValueError(
            "min_periods는 2 이상 window 이하여야 합니다."
        )

    # 입력 데이터 타입 검증
    if not isinstance(input_df, pd.DataFrame):
        raise TypeError(
            "input_df는 pandas DataFrame이어야 합니다."
        )
    
    # 원본 데이터 보호를 위한 복사
    df = input_df.copy()

    # 기존 컬럼 순서 및 행 수 저장
    original_columns = df.columns.tolist()
    original_row_count = len(df)

    required_columns = [
        "Month",
        "Stock_Code",
        "adjusted_monthly_return",
        "market_cap",
        "risk_free_rate"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"필수 컬럼이 없습니다: {missing_columns}"
        )

    if df.empty:
        raise ValueError("입력 데이터가 비어 있습니다.")

    # 기존 Market Beta 관련 컬럼 삭제
    df = df.drop(
        columns=[
            "market_beta_24m",
            "beta_observations_24m"
        ],
        errors="ignore"
    )

    # 날짜 변환
    df["Month"] = pd.to_datetime(
        df["Month"],
        errors="coerce"
    )

    if df["Month"].isna().any():
        raise ValueError(
            "Month에 날짜로 변환할 수 없는 값이 있습니다."
        )

    # 월 단위 Period 생성
    df["_month_period"] = (
        df["Month"].dt.to_period("M")
    )

    # 숫자형 변환
    numeric_columns = [
        "adjusted_monthly_return",
        "market_cap",
        "risk_free_rate"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 종목-월 단위 중복 확인
    if df.duplicated(
        ["Stock_Code", "_month_period"]
    ).any():
        raise ValueError(
            "동일 종목의 동일 월에 중복 행이 있습니다."
        )

    # 소수 형식 수익률인지 확인
    valid_returns = df[
        "adjusted_monthly_return"
    ].dropna()

    if (valid_returns < -1).any():
        raise ValueError(
            "adjusted_monthly_return에 -1보다 작은 값이 "
            "발견되었습니다. 데이터를 확인하세요."
        )

    # 종목 및 날짜순 정렬
    df = df.sort_values(
        ["Stock_Code", "_month_period"]
    ).reset_index(drop=True)

    # ================================================
    # 2. 정확히 전월(t-1)의 시가총액 계산
    # ================================================

    grouped = df.groupby(
        "Stock_Code",
        sort=False
    )

    # 직전 행의 기준 월
    previous_month = (
        grouped["_month_period"].shift(1)
    )

    # 직전 행의 시가총액
    previous_market_cap = (
        grouped["market_cap"].shift(1)
    )

    # 직전 행이 정확히 전월인지 확인
    is_previous_month = (
        df["_month_period"] == previous_month + 1
    )

    # 정확히 전월의 유효한 시가총액만 사용
    df["_lagged_market_cap"] = (
        previous_market_cap.where(
            is_previous_month
            & previous_market_cap.gt(0)
        )
    )

    # ================================================
    # 3. 시가총액 가중 시장수익률 계산
    # ================================================

    # 당월 수익률과 전월 시가총액이
    # 모두 존재하는 종목만 사용
    valid = (
        df["adjusted_monthly_return"].notna()
        & df["_lagged_market_cap"].notna()
        & (df["_lagged_market_cap"] > 0)
    )

    weighted = df.loc[
        valid,
        [
            "_month_period",
            "adjusted_monthly_return",
            "_lagged_market_cap"
        ]
    ].copy()

    # 당월 수익률 × 전월 시가총액
    weighted["_weighted_return"] = (
        weighted["adjusted_monthly_return"]
        * weighted["_lagged_market_cap"]
    )

    # 월별 가중수익률 합계 및 시가총액 합계
    market = weighted.groupby("_month_period").agg(
        weighted_return_sum=(
            "_weighted_return", "sum"
        ),
        weight_sum=(
            "_lagged_market_cap", "sum"
        )
    )

    # 시가총액 가중 시장 포트폴리오 수익률
    market["market_return"] = (
        market["weighted_return_sum"]
        / market["weight_sum"]
    )

    # ================================================
    # 4. t-rf_lag월의 무위험금리 계산 (기본 전월)
    # ================================================

    # 동일한 월에 서로 다른 금리가 존재하는지 확인
    rf_unique_counts = (
        df.groupby("_month_period")["risk_free_rate"]
        .nunique()
    )

    if (rf_unique_counts > 1).any():
        raise ValueError(
            "동일한 월에 서로 다른 risk_free_rate 값이 "
            "존재합니다."
        )

    # 월별 연간 무위험금리 추출
    rf_by_month = (
        df.groupby("_month_period")["risk_free_rate"]
        .first()
        .sort_index()
    )

    # 누락된 월까지 포함한 연속적인 월별 인덱스
    all_months = pd.period_range(
        start=rf_by_month.index.min(),
        end=rf_by_month.index.max(),
        freq="M"
    )

    rf_by_month = rf_by_month.reindex(all_months)

    # t-rf_lag월의 무위험금리 사용 (기본 t-1월)
    rf_lagged = rf_by_month.shift(rf_lag)

    # 연율 퍼센트를 월간 소수 수익률로 변환
    # 예: 3.5% -> 약 0.00287
    rf_monthly = (
        (1 + rf_lagged / 100) ** (1 / 12) - 1
    )

    # ================================================
    # 5. 시장수익률 및 무위험수익률 연결
    # ================================================

    df["_market_return"] = (
        df["_month_period"].map(
            market["market_return"]
        )
    )

    df["_rf_monthly"] = (
        df["_month_period"].map(rf_monthly)
    )

    # ================================================
    # 6. 초과수익률 계산
    # ================================================

    # 종목 초과수익률: R_i,t - R_f,t-rf_lag
    df["_stock_excess"] = (
        df["adjusted_monthly_return"]
        - df["_rf_monthly"]
    )

    # 시장 초과수익률: R_m,t - R_f,t-rf_lag
    df["_market_excess"] = (
        df["_market_return"]
        - df["_rf_monthly"]
    )

    # ================================================
    # 7. 24개월 롤링 베타 계산
    # ================================================

    df["market_beta_24m"] = np.nan
    df["beta_observations_24m"] = 0

    # 종목별 베타 계산
    for _, group in df.groupby(
        "Stock_Code",
        sort=False
    ):

        idx = group.index

        # 종목과 시장 초과수익률이 모두 존재하는 관측치
        paired = (
            group["_stock_excess"].notna()
            & group["_market_excess"].notna()
        ).astype(int)

        # 최근 window개 행 내 유효 관측치 수
        n_obs = paired.rolling(
            window=window,
            min_periods=1
        ).sum()

        # 롤링 공분산
        rolling_cov = (
            group["_stock_excess"]
            .rolling(
                window=window,
                min_periods=min_periods
            )
            .cov(group["_market_excess"])
        )

        # 롤링 시장 초과수익률 분산
        rolling_var = (
            group["_market_excess"]
            .rolling(
                window=window,
                min_periods=min_periods
            )
            .var()
        )

        # 베타 = 공분산 / 시장 초과수익률 분산
        beta = (
            rolling_cov
            / rolling_var.where(rolling_var > 0)
        )

        df.loc[
            idx, "market_beta_24m"
        ] = beta.to_numpy()

        df.loc[
            idx, "beta_observations_24m"
        ] = n_obs.to_numpy()

    df["beta_observations_24m"] = (
        df["beta_observations_24m"].astype(int)
    )

    # ================================================
    # 8. 임시 컬럼 삭제
    # ================================================

    temporary_columns = [
        "_month_period",
        "_lagged_market_cap",
        "_market_return",
        "_rf_monthly",
        "_stock_excess",
        "_market_excess"
    ]

    df = df.drop(columns=temporary_columns)

    # ================================================
    # 9. 최종 데이터 정렬 및 검증
    # ================================================

    df = df.sort_values(
        ["Month", "Stock_Code"]
    ).reset_index(drop=True)

    # 기존 컬럼 순서 유지
    final_columns = original_columns + [
        col for col in df.columns
        if col not in original_columns
    ]

    df = df[final_columns]

    # 기존 행 수 유지 여부 확인
    if len(df) != original_row_count:
        raise RuntimeError(
            "재계산 과정에서 데이터 행 수가 변경되었습니다."
        )

    # ================================================
    # 10. CSV 저장
    # ================================================

    if output_file is not None:

        df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"파일 저장 완료: {output_file}")

    # ================================================
    # 11. 결과 요약
    # ================================================

    total_rows = len(df)

    valid_beta = (
        df["market_beta_24m"].notna().sum()
    )

    missing_beta = (
        df["market_beta_24m"].isna().sum()
    )

    print("\n===== Market Beta Calculation =====")

    print(f"Rolling window: {window}")
    print(f"최소 유효 관측치: {min_periods}")

    print(f"전체 행 수: {total_rows:,}")
    print(f"전체 컬럼 수: {len(df.columns)}")

    print(
        f"유효 베타 수: {valid_beta:,} "
        f"({valid_beta / total_rows * 100:.1f}%)"
    )

    print(
        f"결측 베타 수: {missing_beta:,} "
        f"({missing_beta / total_rows * 100:.1f}%)"
    )

    print("\n유효 관측치 수 분포:")
    print(
        df.loc[
            df["market_beta_24m"].notna(),
            "beta_observations_24m"
        ].value_counts().sort_index()
    )

    return df


def calculate_momentum(
    base_df: pd.DataFrame,
    min_months = 8,
    output_path = PROC / "joined_ivst_beta_pbr_mmt.csv"
):
    """
    기존 데이터셋에 12-2 모멘텀 변수를 추가하고 CSV 저장

    계산 기준:
    - 기준 월: t
    - 계산 기간: t-11월 ~ t-1월
    - 예측 대상: t+1월
    - 최소 관측 개월 수: min_months
    - 결측 월은 제외하고 관측된 수익률만 복리 누적

    추가 변수:
    - momentum_12_2
    - momentum_observation_count

    Returns:
        모멘텀 변수가 추가된 전체 DataFrame
    """

    if not isinstance(min_months, int) or not 1 <= min_months <= 11:
        raise ValueError("min_months는 1~11 사이의 정수여야 합니다.")

    # 1. 입력 데이터프레임 복사
    df = base_df.copy()

    # 원래 Month 값 보존
    original_month = df["Month"].copy()

    df["Month"] = pd.to_datetime(
        df["Month"]
    ).dt.to_period("M")

    # 2. 종목별 월별 수익률 테이블
    returns = df.pivot(
        index="Month",
        columns="Stock_Code",
        values="adjusted_monthly_return"
    )

    # 누락된 달력 월까지 포함
    all_months = pd.period_range(
        returns.index.min(),
        returns.index.max(),
        freq="M"
    )
    returns = returns.reindex(all_months)

    # 3. t월 수익률 제외
    past_returns = returns.shift(1)

    # 4. 과거 11개월 중 관측 개월 수
    observation_count = (
        past_returns
        .rolling(window=11, min_periods=1)
        .count()
    )

    # 5. 관측된 월별 수익률만 복리 누적
    # 결측 월은 곱셈에서 제외
    gross_returns = 1 + past_returns

    momentum = (
        gross_returns
        .fillna(1.0)
        .rolling(window=11, min_periods=1)
        .apply(np.prod, raw=True)
        - 1
    )

    # 최소 관측 개월 수 미달이면 NaN
    momentum = momentum.where(
        observation_count >= min_months
    )

    # 6. 모멘텀 관련 변수 테이블 생성
    # stack(dropna=False)는 pandas 3(requirements 고정 버전)에서 오류라 인자 없이 쓴다.
    # pandas 2에서는 NaN 칸이 빠지지만, 아래 왼쪽 합치기에서 다시 NaN이 되므로 결과는 같다.
    momentum_long = (
        momentum
        .stack()
        .rename("momentum_12_2")
        .reset_index()
    )

    count_long = (
        observation_count
        .stack()
        .rename("momentum_observation_count")
        .reset_index()
    )

    momentum_long.columns = [
        "Month", "Stock_Code", "momentum_12_2"
    ]

    count_long.columns = [
        "Month", "Stock_Code",
        "momentum_observation_count"
    ]

    # 7. 기존 데이터셋에 두 변수 추가
    df = df.merge(
        momentum_long,
        on=["Month", "Stock_Code"],
        how="left",
        validate="one_to_one",
        sort=False
    )

    df = df.merge(
        count_long,
        on=["Month", "Stock_Code"],
        how="left",
        validate="one_to_one",
        sort=False
    )

    # 기존 날짜 형식 복원
    df["Month"] = original_month.values

    df["momentum_observation_count"] = (
        df["momentum_observation_count"]
        .astype(int)
    )

    # 8. 새로운 CSV 파일 저장
    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"저장 완료: {output_path}")
    print(f"데이터 크기: {df.shape}")
    print(
        "모멘텀 결측률:",
        f"{df['momentum_12_2'].isna().mean():.2%}"
    )

    return df


def calculate_momentum_6m(
    base_df: pd.DataFrame,
    min_months=4,
    output_path=None
) -> pd.DataFrame:
    """
    기존 데이터셋에 6-2 모멘텀 변수를 추가하고 CSV 저장.

    계산 기준:
        - 기준 월: t
        - 계산 기간: t-5월 ~ t-1월
        - 예측 대상: t+1월
        - 최소 관측 개월 수: 기본 4개월
        - 결측 월은 제외하고 관측된 수익률만 복리 누적

    추가 변수:
        - momentum_6_2
        - momentum_6_2_observation_count

    Returns
    -------
    pd.DataFrame
        6-2 모멘텀 변수가 추가된 전체 데이터셋
    """

    # ================================================
    # 1. 입력 데이터 검증
    # ================================================

    if not isinstance(base_df, pd.DataFrame):
        raise TypeError("base_df는 DataFrame이어야 합니다.")

    if not isinstance(min_months, int) or not 1 <= min_months <= 5:
        raise ValueError("min_months는 1~5 사이의 정수여야 합니다.")

    required_columns = [
        "Month",
        "Stock_Code",
        "adjusted_monthly_return"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in base_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"필수 컬럼이 없습니다: {missing_columns}"
        )

    if base_df.empty:
        raise ValueError("입력 데이터가 비어 있습니다.")

    # 원본 데이터 보호
    result = base_df.copy()

    # 계산에 필요한 컬럼만 추출
    df = base_df[required_columns].copy()

    # 월 단위 Period 생성
    df["Month"] = pd.to_datetime(
        df["Month"],
        errors="raise"
    ).dt.to_period("M")

    if df[["Month", "Stock_Code"]].isna().any().any():
        raise ValueError("종목 또는 월 정보에 결측치가 있습니다.")

    # 종목-월 중복 확인
    if df.duplicated(["Month", "Stock_Code"]).any():
        raise ValueError("동일 종목-월에 중복 행이 있습니다.")

    # 수익률 숫자형 변환
    df["adjusted_monthly_return"] = (
        pd.to_numeric(
            df["adjusted_monthly_return"],
            errors="coerce"
        )
        .replace([np.inf, -np.inf], np.nan)
    )

    # ================================================
    # 2. 종목별 월별 수익률 테이블 생성
    # ================================================

    returns = df.pivot(
        index="Month",
        columns="Stock_Code",
        values="adjusted_monthly_return"
    )

    # 누락된 달력 월까지 포함
    all_months = pd.period_range(
        start=returns.index.min(),
        end=returns.index.max(),
        freq="M"
    )

    returns = returns.reindex(all_months)

    # ================================================
    # 3. 당월(t월) 수익률 제외
    # ================================================

    past_returns = returns.shift(1)

    # ================================================
    # 4. 과거 5개월 중 유효 관측 개월 수
    # ================================================

    observation_count = (
        past_returns
        .notna()
        .astype(int)
        .rolling(window=5, min_periods=1)
        .sum()
    )

    # ================================================
    # 5. 관측된 월별 수익률 복리 누적
    # ================================================

    gross_returns = 1 + past_returns

    # 결측 월은 곱셈에서 제외
    momentum = (
        gross_returns
        .fillna(1.0)
        .rolling(window=5, min_periods=1)
        .apply(np.prod, raw=True)
        - 1
    )

    # 최소 관측 개월 수 미달이면 NaN
    momentum = momentum.where(
        observation_count >= min_months
    )

    # ================================================
    # 6. 기존 데이터셋에 신규 변수 추가
    # ================================================

    row_positions = momentum.index.get_indexer(
        df["Month"]
    )

    col_positions = momentum.columns.get_indexer(
        df["Stock_Code"]
    )

    result["momentum_6_2"] = (
        momentum.to_numpy()[
            row_positions, col_positions
        ]
    )

    result["momentum_6_2_observation_count"] = (
        observation_count.to_numpy()[
            row_positions, col_positions
        ].astype(int)
    )

    # 기존 행 수 유지 확인
    if len(result) != len(base_df):
        raise RuntimeError("데이터 행 수가 변경되었습니다.")

    # ================================================
    # 7. CSV 저장
    # ================================================

    if output_path is not None:
        result.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"파일 저장 완료: {output_path}")

    # ================================================
    # 8. 결과 요약
    # ================================================

    total_rows = len(result)

    valid_momentum = (
        result["momentum_6_2"].notna().sum()
    )

    missing_momentum = total_rows - valid_momentum

    print("\n===== 6-2 Momentum Calculation =====")
    print(f"최소 유효 관측치: {min_months}개월")
    print(f"전체 행 수: {total_rows:,}")
    print(f"전체 컬럼 수: {len(result.columns)}")

    print(
        f"유효 모멘텀: {valid_momentum:,} "
        f"({valid_momentum / total_rows:.2%})"
    )

    print(
        f"결측 모멘텀: {missing_momentum:,} "
        f"({missing_momentum / total_rows:.2%})"
    )

    print("\n유효 관측치 수 분포:")
    print(
        result["momentum_6_2_observation_count"]
        .value_counts()
        .sort_index()
    )

    return result


def calculate_volatility_12m(
    base_df,
    min_obs = 9,
    save_path = PROC / "joined_ivst_beta_pbr_mmt_vol.csv"
):
    if not 2 <= min_obs <= 12:
        raise ValueError("min_obs는 2~12 사이여야 합니다.")

    result = base_df.copy()
    result["Month"] = pd.to_datetime(result["Month"])

    result = result.sort_values(
        ["Stock_Code", "Month"]
    ).copy()

    # 종목별 최근 12개월 수익률
    rolling = (
        result.groupby("Stock_Code")["adjusted_monthly_return"]
        .rolling(window=12, min_periods=1)
    )

    # 유효한 수익률 관측 개수
    result["volatility_observation_count"] = (
        rolling.count()
        .reset_index(level=0, drop=True)
        .astype(int)
    )

    # 최근 12개월 수익률의 표본 표준편차
    result["volatility_12m"] = (
        rolling.std(ddof=1)
        .reset_index(level=0, drop=True)
    )

    # 최소 관측 개수 미달 시 결측 처리
    result.loc[
        result["volatility_observation_count"] < min_obs,
        "volatility_12m"
    ] = float("nan")

    result = result.sort_values(
        ["Month", "Stock_Code"]
    ).copy()

    # 변동성이 추가된 전체 데이터셋 저장
    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"저장 완료: {save_path}")
    print(
        f"변동성 결측률: "
        f"{result['volatility_12m'].isna().mean():.2%}"
    )

    return result


def calculate_idiosyncratic_volatility_24m(
    input_df: pd.DataFrame,
    output_file=None,
    window=24,
    min_periods=18,
    excess_return=False,
    ddof=2
) -> pd.DataFrame:
    """
    종목별 24개월 롤링 시장모형을 이용한 고유 변동성 계산.

    기본값은 11/26 결정 때 IC를 잰 계산식(연습장/yw_run/feat_build_yw.py의 idvol)과 같다.
    결정된 숫자(12개 변수 IC 0.0964)를 재현하려면 기본값을 바꾸지 않는다.

    계산 기준:
        - 개별 종목 수익률: t월
        - 시장수익률: t월
        - 시가총액 가중치: t-1월
        - 수익률: 기본은 원수익률 (excess_return=True면 t-1월 무위험금리를 뺀 초과수익률)
        - Rolling window: 기본 24개월 (t-23 ~ t)
        - 최소 유효 관측치: 기본 18개월 (24개월의 3/4)
        - 고유 변동성: OLS 회귀 잔차의 표준편차, 자유도 n-2 (절편·기울기 2개를 추정했으므로)
        - 연율화하지 않음

    추가 변수:
        - idiosyncratic_volatility_24m
        - ivol_observations_24m

    Returns
    -------
    pd.DataFrame
        고유 변동성 변수가 추가된 전체 데이터셋
    """

    import pandas as pd
    import numpy as np
    from tqdm.auto import tqdm

    # ================================================
    # 1. 입력 데이터 검증
    # ================================================

    if not isinstance(input_df, pd.DataFrame):
        raise TypeError("input_df는 DataFrame이어야 합니다.")

    if not 3 <= min_periods <= window:
        raise ValueError(
            "min_periods는 3 이상 window 이하여야 합니다."
        )

    if ddof not in (1, 2):
        raise ValueError("ddof는 1 또는 2여야 합니다.")

    required_columns = [
        "Month",
        "Stock_Code",
        "adjusted_monthly_return",
        "market_cap"
    ] + (["risk_free_rate"] if excess_return else [])

    missing_columns = [
        col for col in required_columns
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"필수 컬럼이 없습니다: {missing_columns}"
        )

    if input_df.empty:
        raise ValueError("입력 데이터가 비어 있습니다.")

    # 원본 데이터 보호
    result = input_df.copy()

    # 계산에 필요한 컬럼만 추출
    df = input_df[required_columns].copy()
    df = df.reset_index(drop=True)

    # 월 단위 Period 생성
    df["_month"] = pd.to_datetime(
        df["Month"],
        errors="raise"
    ).dt.to_period("M")

    if df[["_month", "Stock_Code"]].isna().any().any():
        raise ValueError("종목 또는 월 정보에 결측치가 있습니다.")

    # 종목-월 중복 확인
    if df.duplicated(["Stock_Code", "_month"]).any():
        raise ValueError("동일 종목-월에 중복 행이 있습니다.")

    # 숫자형 변환 및 무한대 처리
    numeric_columns = [
        "adjusted_monthly_return",
        "market_cap"
    ] + (["risk_free_rate"] if excess_return else [])

    for col in numeric_columns:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

    df = df.sort_values(
        ["Stock_Code", "_month"]
    )

    # ================================================
    # 2. 정확히 전월(t-1)의 시가총액 계산
    # ================================================

    grouped = df.groupby("Stock_Code", sort=False)

    previous_month = grouped["_month"].shift(1)
    previous_market_cap = grouped["market_cap"].shift(1)

    df["_lagged_market_cap"] = previous_market_cap.where(
        (df["_month"] == previous_month + 1)
        & previous_market_cap.gt(0)
    )

    # ================================================
    # 3. 시가총액 가중 시장수익률 계산
    # ================================================

    valid = (
        df["adjusted_monthly_return"].notna()
        & df["_lagged_market_cap"].notna()
    )

    weighted = df.loc[
        valid,
        [
            "_month",
            "adjusted_monthly_return",
            "_lagged_market_cap"
        ]
    ].copy()

    weighted["_weighted_return"] = (
        weighted["adjusted_monthly_return"]
        * weighted["_lagged_market_cap"]
    )

    market = weighted.groupby("_month").agg(
        weighted_return_sum=("_weighted_return", "sum"),
        weight_sum=("_lagged_market_cap", "sum")
    )

    market["market_return"] = (
        market["weighted_return_sum"]
        / market["weight_sum"]
    )

    # ================================================
    # 4. 전월 무위험금리 계산 (excess_return=True일 때만)
    # ================================================

    if excess_return:
        rf_unique_counts = (
            df.groupby("_month")["risk_free_rate"].nunique()
        )

        if (rf_unique_counts > 1).any():
            raise ValueError(
                "동일 월에 서로 다른 무위험금리가 존재합니다."
            )

        rf_by_month = (
            df.groupby("_month")["risk_free_rate"]
            .first()
            .sort_index()
        )

        # 누락된 달력 월까지 포함
        all_months = pd.period_range(
            start=df["_month"].min(),
            end=df["_month"].max(),
            freq="M"
        )

        rf_by_month = rf_by_month.reindex(all_months)

        # 정확히 전월의 연율 무위험금리
        rf_lagged = rf_by_month.shift(1)

        # 연율 퍼센트 -> 월간 소수 수익률
        rf_monthly = (
            (1 + rf_lagged / 100) ** (1 / 12) - 1
        )

    # ================================================
    # 5. 종목 및 시장 수익률 (기본: 원수익률, excess_return=True: 초과수익률)
    # ================================================

    df["_market_return"] = df["_month"].map(
        market["market_return"]
    )

    # 원수익률이면 0을 빼므로 아래 _excess 열은 원수익률과 같다
    df["_rf_monthly"] = (
        df["_month"].map(rf_monthly) if excess_return else 0.0
    )

    # 종목 초과수익률
    df["_stock_excess"] = (
        df["adjusted_monthly_return"]
        - df["_rf_monthly"]
    )

    # 시장 초과수익률
    df["_market_excess"] = (
        df["_market_return"]
        - df["_rf_monthly"]
    )

    # ================================================
    # 6. 종목별 24개월 롤링 시장모형 추정
    # ================================================

    ivol_values = np.full(len(df), np.nan)
    observation_counts = np.zeros(len(df), dtype=int)

    stock_groups = df.groupby("Stock_Code", sort=False)

    for stock_code, group in tqdm(
        stock_groups,
        total=df["Stock_Code"].nunique(),
        desc="고유 변동성 계산",
        unit="종목"
    ):

        # 누락된 월까지 포함한 연속적인 월별 인덱스
        full_months = pd.period_range(
            start=group["_month"].min(),
            end=group["_month"].max(),
            freq="M"
        )

        monthly = (
            group.set_index("_month")[
                ["_stock_excess", "_market_excess"]
            ]
            .reindex(full_months)
        )

        stock_returns = monthly["_stock_excess"].to_numpy()
        market_returns = monthly["_market_excess"].to_numpy()

        stock_ivol = np.full(len(monthly), np.nan)
        stock_n_obs = np.zeros(len(monthly), dtype=int)

        # 각 기준 월 t에 대해 회귀분석 수행
        for i in range(len(monthly)):

            start = max(0, i - window + 1)

            # 최근 24개월 종목 및 시장 초과수익률
            y = stock_returns[start:i + 1]
            x = market_returns[start:i + 1]

            # 두 수익률이 모두 유효한 관측치만 사용
            valid_pair = np.isfinite(y) & np.isfinite(x)

            y = y[valid_pair]
            x = x[valid_pair]

            n_obs = len(y)
            stock_n_obs[i] = n_obs

            # 최소 관측치 미달
            if n_obs < min_periods:
                continue

            # 시장수익률의 변동이 없으면 회귀 불가
            if np.var(x) <= 0:
                continue

            # 절편을 포함한 설명변수 행렬
            X = np.column_stack([
                np.ones(n_obs),
                x
            ])

            # OLS 회귀계수 추정
            coefficients, _, rank, _ = np.linalg.lstsq(
                X,
                y,
                rcond=None
            )

            if rank < 2:
                continue

            # alpha: coefficients[0]
            # beta: coefficients[1]

            # 시장모형의 예측 수익률
            predicted = X @ coefficients

            # 회귀 잔차
            residuals = y - predicted

            # 고유 변동성 = 잔차의 표준편차 (기본 자유도 n-2)
            stock_ivol[i] = np.std(
                residuals,
                ddof=ddof
            )

        # ============================================
        # 7. 기존 종목-월 행에 계산 결과 연결
        # ============================================

        positions = full_months.get_indexer(
            group["_month"]
        )

        ivol_values[group.index.to_numpy()] = (
            stock_ivol[positions]
        )

        observation_counts[group.index.to_numpy()] = (
            stock_n_obs[positions]
        )

    # ================================================
    # 8. 기존 데이터셋에 변수 추가
    # ================================================

    result["idiosyncratic_volatility_24m"] = ivol_values

    result["ivol_observations_24m"] = observation_counts

    # 기존 행 수 유지 확인
    if len(result) != len(input_df):
        raise RuntimeError("데이터 행 수가 변경되었습니다.")

    # ================================================
    # 9. CSV 저장
    # ================================================

    if output_file is not None:
        result.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"\n파일 저장 완료: {output_file}")

    return result


def calculate_shares_outstanding_growth(df, max_fill_months=3):
    """
    종목별 12개월 발행주식수 로그 증가율 계산.

    결측치는 해당 시점 이전의 최근 유효값으로 대체하며,
    최대 max_fill_months개월까지만 허용한다.

    Input:
        df: 기존 정형 데이터셋 (DataFrame)
        max_fill_months: 과거값 대체 허용 기간 (기본 3개월)

    Output:
        발행주식수 증가율 및 대체 여부 컬럼이 추가된 DataFrame
    """

    df = df.copy()
    df["Month"] = pd.to_datetime(df["Month"])

    # 월 단위로 정규화
    df["_month"] = df["Month"].dt.to_period("M")

    if df.duplicated(["Stock_Code", "_month"]).any():
        raise ValueError("종목-월 조합에 중복 데이터가 있습니다.")

    # 유효한 발행주식수만 사용
    df["_shares"] = df["shares_outstanding"].where(
        df["shares_outstanding"] > 0
    )

    results = []

    for stock_code, group in df.groupby("Stock_Code"):
        group = group.sort_values("_month")

        # 누락된 월까지 포함한 연속적인 월별 인덱스
        full_months = pd.period_range(
            group["_month"].min(),
            group["_month"].max(),
            freq="M"
        )

        shares = (
            group.set_index("_month")["_shares"]
            .reindex(full_months)
        )

        # 현재 및 과거 시점의 결측치를 과거값으로 대체
        filled = shares.ffill(limit=max_fill_months)

        # 정확히 12개월 전 위치의 대체 완료된 값
        past = filled.shift(12)

        # 로그 증가율
        growth = np.log(filled / past)

        # 현재 또는 과거 기준값에 대체가 사용되었는지
        was_filled = (
            (shares.isna() & filled.notna())
            | (shares.shift(12).isna() & past.notna())
        )

        result = pd.DataFrame({
            "Stock_Code": stock_code,
            "_month": full_months,
            "shares_outstanding_growth_12m": growth.values,
            "shares_growth_imputed": was_filled.values
        })

        results.append(result)

    growth_df = pd.concat(results, ignore_index=True)

    # 원본 데이터에 새 변수 추가
    df = df.merge(
        growth_df,
        on=["Stock_Code", "_month"],
        how="left",
        validate="one_to_one",
        sort=False
    )

    # 임시 컬럼 제거
    df = df.drop(columns=["_month", "_shares"])

    # 새로운 변수가 추가된 데이터셋 CSV 저장
    df.to_csv(
        PROC / "final_structured_data_with_shares_growth.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return df


def calculate_target(
    df: pd.DataFrame,
    save_path=PROC / "final_structured_data_raw.csv"
) -> pd.DataFrame:
    """Create target = next-month adjusted return r[i,t+1], by code.

    The column name must be exactly `target`: 03_text_features drops only that name
    from the model inputs, so any other name would leak next-month returns into the features.
    """
    result = df.copy()
    result["_target_month_sort"] = pd.to_datetime(
        result["Month"],
        errors="raise"
    )

    result = result.sort_values(
        ["Stock_Code", "_target_month_sort"],
        kind="stable"
    ).copy()
    result["target"] = (
        result.groupby("Stock_Code", sort=False)["adjusted_monthly_return"]
        .shift(-1)
    )

    result = (
        result.sort_values(
            ["_target_month_sort", "Stock_Code"],
            kind="stable"
        )
        .drop(columns="_target_month_sort")
        .reset_index(drop=True)
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"저장 완료: {save_path}")
    print(f"target 결측률: {result['target'].isna().mean():.2%}")
    return result


# ============================================================
# 4. Inspect and clean the features
# ============================================================

def generate_quality_report(df: pd.DataFrame) -> dict:
    """
    정형 데이터셋의 품질을 진단하는 함수.

    Parameters
    ----------
    df : pd.DataFrame
        품질 진단 대상 데이터프레임

    Returns
    -------
    dict
        summary        : 컬럼별 결측치, 0 값, 최소/최대값, 오류 개수
        duplicates     : Month + Stock_Code 중복 행
        logical_errors : 논리적 오류 및 경고 요약
        error_rows     : 규칙별 문제가 발견된 실제 행
    """
    data = df.copy()
    n = len(data)

    # ---------------------------------------
    # 1. 결측치, 0 값 및 최소/최대값
    # ---------------------------------------
    summary = pd.DataFrame(index=data.columns)

    summary["dtype"] = data.dtypes.astype(str)

    # 결측치 개수 및 비율
    summary["missing_count"] = data.isna().sum()
    summary["missing_ratio(%)"] = (
        data.isna().mean() * 100
    ).round(2)

    # 0 값 개수 및 비율
    # 숫자형 컬럼만 검사 (bool, 문자열 제외)
    numeric_cols = data.select_dtypes(
        include="number"
    ).columns

    summary["zero_count"] = pd.Series(
        pd.NA, index=data.columns, dtype="Int64"
    )
    summary["zero_ratio(%)"] = np.nan

    if len(numeric_cols) > 0:
        zero_counts = data[numeric_cols].eq(0).sum()

        summary.loc[numeric_cols, "zero_count"] = (
            zero_counts.astype("Int64")
        )

        summary.loc[numeric_cols, "zero_ratio(%)"] = (
            (zero_counts / n * 100).round(2)
            if n > 0 else 0.0
        )

    # 숫자형 컬럼 최소/최대값
    summary["min"] = data.min(numeric_only=True)
    summary["max"] = data.max(numeric_only=True)

    # ---------------------------------------
    # 2. Month + Stock_Code 중복 검사
    # ---------------------------------------
    keys = ["Month", "Stock_Code"]

    if all(col in data.columns for col in keys):
        duplicate_mask = data.duplicated(
            subset=keys, keep=False
        )
        duplicates = data.loc[duplicate_mask].copy()
    else:
        duplicates = pd.DataFrame()

    # ---------------------------------------
    # 3. 논리적 오류 검사
    # ---------------------------------------
    logical_errors = []
    error_rows = {}

    def check(column, condition, rule, severity="ERROR"):
        """조건에 해당하는 행을 오류로 기록"""
        if column not in data.columns:
            return

        mask = condition.fillna(False).astype(bool)
        count = int(mask.sum())

        logical_errors.append({
            "column": column,
            "severity": severity,
            "rule": rule,
            "count": count,
            "ratio(%)": (
                round(count / n * 100, 2)
                if n > 0 else 0
            )
        })

        if count > 0:
            error_rows[f"{column}: {rule}"] = (
                data.loc[mask].copy()
            )

    # [A] 날짜 및 식별자
    if "Month" in data.columns:
        dates = pd.to_datetime(
            data["Month"], errors="coerce"
        )

        check(
            "Month",
            data["Month"].notna() & dates.isna(),
            "날짜 변환 불가능"
        )

        check(
            "Month",
            dates.notna() & (dates.dt.day != 1),
            "월별 데이터인데 1일이 아님"
        )

    if "Stock_Code" in data.columns:
        codes = data["Stock_Code"].astype("string")

        check(
            "Stock_Code",
            codes.notna()
            & ~codes.str.fullmatch(r"\d{6}").fillna(False),
            "6자리 숫자 코드 형식 위반",
            "WARNING"
        )

    # [B] 금액, 가격, 주식 수
    for col in [
        "market_cap",
        "end_price",
        "shares_outstanding"
    ]:
        if col in data.columns:
            check(
                col,
                data[col] <= 0,
                "0 이하 (양수여야 함)"
            )

    # [C] 단순수익률
    for col in [
        "adjusted_monthly_return",
        "target",
        "momentum_12_2"
    ]:
        if col in data.columns:
            check(
                col,
                data[col] < -1,
                "단순수익률 -100% 미만"
            )

    # [D] 변동성
    if "volatility_12m" in data.columns:
        check(
            "volatility_12m",
            data["volatility_12m"] < 0,
            "변동성이 음수"
        )

    # [E] 관측치 개수
    count_limits = {
        "beta_observations_24m": 24,
        "momentum_observation_count": 11,
        "volatility_observation_count": 12
    }

    for col, upper in count_limits.items():
        if col in data.columns:
            check(
                col,
                (data[col] < 0) | (data[col] > upper),
                f"관측치 개수가 0~{upper} 범위 밖"
            )

            check(
                col,
                data[col].notna()
                & (data[col] % 1 != 0),
                "관측치 개수가 정수가 아님"
            )

    # [F] 재무 지표
    for col in ["PBR", "BPS"]:
        if col in data.columns:
            check(
                col,
                data[col] == 0,
                "0 값 - 결측치 대체 여부 확인",
                "WARNING"
            )

    # [G] 무위험이자율
    if "risk_free_rate" in data.columns:
        check(
            "risk_free_rate",
            data["risk_free_rate"] < 0,
            "무위험이자율 음수 - 정의 확인 필요",
            "WARNING"
        )

    # [H] 발행주식 수 로그 증가율
    # log(Shares_t / Shares_t-12)이므로
    # -1 미만도 정상적인 값일 수 있음
    if "shares_outstanding_growth_12m" in data.columns:
        col = "shares_outstanding_growth_12m"

        check(
            col,
            data[col].notna() & ~np.isfinite(data[col]),
            "로그 증가율이 무한대 또는 비유한 값"
        )

    # [I] 결측 여부와 관측치 수의 일관성
    pairs = [
        ("market_beta_24m", "beta_observations_24m"),
        ("momentum_12_2", "momentum_observation_count"),
        ("volatility_12m", "volatility_observation_count")
    ]

    for value_col, count_col in pairs:
        if all(c in data.columns for c in [value_col, count_col]):
            check(
                value_col,
                data[value_col].notna()
                & (data[count_col] == 0),
                f"값은 존재하지만 {count_col}=0"
            )

    # [J] 순매수 비율 계산 일관성
    # retail_to_mcap = retail / 전월 market_cap
    # foreign_to_mcap = foreign / 전월 market_cap
    ratio_pairs = [
        ("retail_to_mcap", "retail"),
        ("foreign_to_mcap", "foreign")
    ]

    required = ["Month", "Stock_Code", "market_cap"]

    if all(c in data.columns for c in required):

        temp = data[
            ["Month", "Stock_Code", "market_cap"]
        ].copy()

        temp["_month"] = pd.to_datetime(
            temp["Month"], errors="coerce"
        ).dt.to_period("M")

        temp["_original_index"] = np.arange(len(temp))

        # 종목 및 월 순서로 정렬
        temp = temp.sort_values(
            ["Stock_Code", "_month"],
            kind="stable"
        )

        grouped = temp.groupby(
            "Stock_Code", sort=False
        )

        # 이전 관측치의 월과 시가총액
        prev_month = grouped["_month"].shift(1)
        prev_mcap = grouped["market_cap"].shift(1)

        # 정확히 전월인 경우만 유효
        consecutive = (
            temp["_month"] == prev_month + 1
        )

        temp["_prev_mcap"] = prev_mcap.where(
            consecutive & (prev_mcap > 0)
        )

        # 원래 데이터 행 순서 복원
        temp = temp.sort_values("_original_index")

        previous_market_cap = pd.Series(
            temp["_prev_mcap"].to_numpy(),
            index=data.index
        )

        for ratio_col, amount_col in ratio_pairs:
            if all(
                c in data.columns
                for c in [ratio_col, amount_col]
            ):
                expected = (
                    data[amount_col]
                    / previous_market_cap
                )

                # 유효한 비교값만 검사
                valid = (
                    data[ratio_col].notna()
                    & expected.notna()
                )

                mismatch = pd.Series(
                    False, index=data.index
                )

                mismatch.loc[valid] = ~np.isclose(
                    data.loc[valid, ratio_col],
                    expected.loc[valid],
                    rtol=1e-5,
                    atol=1e-8
                )

                check(
                    ratio_col,
                    mismatch,
                    f"{amount_col} / 전월 market_cap과 불일치"
                )

                # 전월 시가총액이 없는데 비율이 존재
                check(
                    ratio_col,
                    data[ratio_col].notna()
                    & previous_market_cap.isna(),
                    "전월 시가총액이 없는데 비율이 존재"
                )

    # ---------------------------------------
    # 4. 결과 정리
    # ---------------------------------------
    logical_errors = pd.DataFrame(logical_errors)

    error_counts = (
        logical_errors.groupby("column")["count"].sum()
        if not logical_errors.empty
        else pd.Series(dtype=int)
    )

    summary["logical_issue_count"] = (
        error_counts.reindex(
            summary.index, fill_value=0
        ).astype(int)
    )

    summary = summary.sort_values(
        "missing_ratio(%)", ascending=False
    )

    # ---------------------------------------
    # 5. 콘솔 출력
    # ---------------------------------------
    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)

    print(f"Rows: {n:,}")
    print(f"Columns: {len(data.columns)}")
    print(f"Duplicate key rows: {len(duplicates):,}")

    if all(c in duplicates.columns for c in keys):
        duplicate_groups = (
            duplicates[keys].drop_duplicates().shape[0]
        )
        print(f"Duplicate key groups: {duplicate_groups:,}")
    else:
        print("Duplicate key groups: N/A")

    print("\n[Column Summary]")
    print(summary.to_string())

    print("\n[Logical Errors / Warnings]")
    print(logical_errors.to_string(index=False))

    return {
        "summary": summary,
        "duplicates": duplicates,
        "logical_errors": logical_errors,
        "error_rows": error_rows
    }


def drop_missing_target_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    target 컬럼이 결측인 행만 제거한다.
    다른 컬럼의 결측치는 유지한다.
    """
    if "target" not in df.columns:
        raise ValueError("'target' 컬럼이 없습니다.")

    result = df.dropna(subset=["target"]).reset_index(drop=True)

    print(f"기존 행 수: {len(df):,}")
    print(f"제거된 행 수: {len(df) - len(result):,}")
    print(f"최종 행 수: {len(result):,}")

    # CSV 파일 저장
    result.to_csv(
        PROC / "final_structured_data_target_cleaned.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result


def fill_pbr_missing(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    # 1. Month 컬럼을 datetime으로 변환
    df["Month"] = pd.to_datetime(df["Month"])

    # 2. PBR이 0인 값을 NaN으로 간주하여 월별 중앙값 계산
    valid_pbr = df["PBR"].replace(0, float("nan"))

    monthly_median = valid_pbr.groupby(
        df["Month"].dt.to_period("M")
    ).transform("median")

    # 3. 대체 대상: 2000년 제외 + PBR이 NaN 또는 0인 행
    mask = (
        (df["Month"].dt.year != 2000)
        & (df["PBR"].isna() | (df["PBR"] == 0))
        & monthly_median.notna()
    )

    # 4. 결측치 대체 여부 플래그 생성
    df["pbr_imputed"] = False
    df.loc[mask, "pbr_imputed"] = True

    # 5. 월별 중앙값으로 대체
    df.loc[mask, "PBR"] = monthly_median.loc[mask]

    # 6. 처리된 데이터셋 저장
    df.to_csv(
        PROC / "final_structured_data_pbr_filled.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print(f"PBR 처리 완료: {mask.sum():,}개 행 대체")

    return df


def handle_pbr_collection_error(df: pd.DataFrame) -> pd.DataFrame:
    """
    해당 월의 모든 PBR 값이 0 또는 NaN인 경우
    수집 오류로 간주하여 처리한다.
    """

    df = df.copy()

    # 1. Month 컬럼을 datetime으로 변환
    df["Month"] = pd.to_datetime(df["Month"])

    # 2. 월별 PBR 수집 오류 여부 확인
    error_mask = (
        df.groupby(
            df["Month"].dt.to_period("M")
        )["PBR"]
        .transform(
            lambda x: (x.isna() | x.eq(0)).all()
        )
    )

    # 3. 수집 오류 플래그 생성
    df["pbr_collection_error"] = error_mask.astype(bool)

    # 4. 실제로 0에서 NaN으로 변경할 행 수 확인
    n_changed = (
        error_mask & df["PBR"].eq(0)
    ).sum()

    # 5. 수집 오류에 해당하는 PBR을 NaN으로 변경
    df.loc[error_mask, "PBR"] = float("nan")

    # 6. 처리 결과 출력
    error_months = (
        df.loc[error_mask, "Month"]
        .dt.to_period("M")
        .unique()
    )

    print(f"수집 오류 Month 수: {len(error_months)}")
    print(f"수집 오류 해당 행 수: {error_mask.sum():,}")
    print(f"NaN으로 변경한 PBR 수: {n_changed:,}")
    print(f"수집 오류 Month: {sorted(error_months)}")

    # 7. CSV 저장
    df.to_csv(
        PROC / "final_structured_data_pbr_error_handled.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return df


def fill_shares_growth_missing(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    col = "shares_outstanding_growth_12m"

    # 1. 원래 결측이었던 행에 플래그 추가
    df[f"{col}_missing"] = df[col].isna().astype(int)

    # 2. 2000년을 제외한 결측 행 선택
    fill_mask = (
        (pd.to_datetime(df["Month"]).dt.year != 2000)
        & df[col].isna()
    )

    # 3. 대체 대상 행 수 확인
    n_filled = fill_mask.sum()

    # 4. 결측값을 0으로 대체
    df.loc[fill_mask, col] = 0

    # 5. CSV 저장
    df.to_csv(PROC / "final_structured_data_shares_growth_filled.csv",
              index=False, encoding="utf-8-sig")

    print(f"0으로 대체된 행: {n_filled:,}개")

    return df


def fill_investor_flow_missing(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    cols = ["retail_to_mcap", "foreign_to_mcap"]

    # 1. Month 컬럼을 datetime으로 변환
    df["Month"] = pd.to_datetime(df["Month"])

    # 2. 변수별 결측 플래그 생성 및 중앙값 대체
    for col in cols:

        # 원래 결측 위치 저장
        missing_mask = df[col].isna()

        # 변수별 독립적인 결측 플래그 생성
        df[f"{col}_missing"] = missing_mask.astype(int)

        # 월별 중앙값 계산
        monthly_median = df.groupby(
            df["Month"].dt.to_period("M")
        )[col].transform("median")

        # 결측치를 해당 월의 중앙값으로 대체
        df[col] = df[col].fillna(monthly_median)

        # 대체 결과 확인
        n_filled = (
            missing_mask & df[col].notna()
        ).sum()

        n_remaining = df[col].isna().sum()

        print(f"\n[{col}]")
        print(f"원래 결측 행: {missing_mask.sum():,}개")
        print(f"대체된 행: {n_filled:,}개")
        print(f"남은 결측 행: {n_remaining:,}개")

    # 3. CSV 저장
    df.to_csv(
        PROC / "final_structured_data_investor_flow_filled.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature-specific outlier treatment while preserving valid observations.

    Use monthly cross-sectional cutoffs only (e.g. 1%/99% within each month);
    cutoffs pooled across months would leak test-period information.
    """
    pass


def filter_data_by_date(
    df,
    start_date,
    output_path=PROC / "final_structured_data_time_cut.csv"
):
    """
    지정한 날짜부터의 데이터만 남기고 CSV로 저장.

    Parameters
    ----------
    df : pd.DataFrame
        원본 데이터 프레임
    start_date : str
        시작 날짜 (예: "2001-01-01")
    output_path : str
        저장할 CSV 파일 경로

    Returns
    -------
    pd.DataFrame
        시작 날짜 이후의 데이터 프레임
        (시작 날짜 포함)
    """

    # 1. 시작 날짜 기준으로 필터링
    start_date = pd.to_datetime(start_date)

    filtered_df = df.loc[
        pd.to_datetime(df["Month"]) >= start_date
    ].copy()

    # 2. 인덱스 초기화
    filtered_df.reset_index(drop=True, inplace=True)

    # 3. CSV 저장
    filtered_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 4. 처리 결과 출력
    print(f"시작 날짜: {start_date:%Y-%m-%d}")
    print(f"제거된 행: {len(df) - len(filtered_df):,}개")
    print(f"남은 행: {len(filtered_df):,}개")
    print(f"저장 완료: {output_path}")

    return filtered_df


def convert_bool_to_int(
    df,
    output_path=PROC / "final_structured_data_type_converted.csv"
):
    df = df.copy()

    # 1. 변환할 컬럼
    cols = [
        "shares_growth_imputed",
        "pbr_imputed",
        "pbr_collection_error"
    ]

    # 2. 존재하는 컬럼과 존재하지 않는 컬럼 구분
    existing_cols = [col for col in cols if col in df.columns]
    missing_cols = [col for col in cols if col not in df.columns]

    # 3. 존재하는 컬럼만 Boolean -> int8 변환
    for col in existing_cols:
        df[col] = df[col].astype("int8")

    # 4. CSV 저장
    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 5. 처리 결과 출력
    print(f"변환 완료: {existing_cols}")

    if missing_cols:
        print(f"존재하지 않아 건너뛴 컬럼: {missing_cols}")

    print(f"저장 완료: {output_path}")

    return df


def rename_imputation_flags(
    df,
    output_path=PROC / "final_structured_data_renamed.csv"
):
    """
    데이터셋에 존재하는 결측 처리 플래그의 이름만 변경.
    존재하지 않는 변수는 건너뛰고 CSV로 저장.
    """

    rename_map = {
        "shares_growth_imputed":
        "shares_growth_proxy_used",
        
        "shares_outstanding_growth_12m_missing":
        "shares_growth_zero_imputed",
        
        "pbr_imputed":
        "pbr_median_imputed"
    }

    # 실제 존재하는 컬럼만 추출
    existing_map = {
        old: new
        for old, new in rename_map.items()
        if old in df.columns
    }

    # 존재하는 컬럼만 이름 변경
    renamed_df = df.rename(columns=existing_map)

    # 처리 결과 출력
    print(f"변경된 변수: {len(existing_map)}개")

    for old, new in existing_map.items():
        print(f"  {old} → {new}")

    # CSV 저장
    renamed_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"저장 완료: {output_path}")

    return renamed_df


def drop_columns(
    df,
    columns,
    output_path=PROC / "final_structured_data_columns_dropped.csv"
):
    """
    지정한 컬럼을 제거하고 CSV로 저장.

    Parameters
    ----------
    df : pd.DataFrame
        원본 데이터 프레임
    columns : str 또는 list
        제거할 컬럼명 (하나 또는 여러 개)
    output_path : str
        저장할 CSV 파일 경로

    Returns
    -------
    pd.DataFrame
        지정한 컬럼이 제거된 데이터 프레임
    """

    # 1. 컬럼 제거 (존재하지 않는 컬럼은 무시)
    processed_df = df.drop(
        columns=columns,
        errors="ignore"
    )

    # 2. 제거된 컬럼 확인
    columns_list = [columns] if isinstance(columns, str) else list(columns)
    removed = [col for col in columns_list if col in df.columns]

    print(f"제거된 컬럼: {len(removed)}개")
    print(f"제거된 컬럼명: {removed}")

    # 3. CSV 저장
    processed_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"저장 완료: {output_path}")

    return processed_df


def clean_structured_v2(df: pd.DataFrame) -> pd.DataFrame:
    """03b·04가 쓰는 final_structured_data_v2.csv 규칙으로 결측을 처리하고 정리한다.

    data_cleaning_pipeline(features.parquet 형태)과 다른 점:
      1. target이 없는 행을 먼저 지우고, 남은 행으로 같은 달 중앙값을 구해 채운다
      2. 주식수 증가율도 같은 달 중앙값으로 채운다 → shares_growth_median_imputed
      3. 개인·외국인 비율 중 하나라도 비었으면 표시 하나 → investor_flow_median_imputed
      4. retail·foreign(순매수 금액)은 남기고 BPS만 지운다
    04_model.py의 IMPUTED가 위 표시 열 이름을 쓴다.
    """
    df = drop_missing_target_rows(df)
    df = fill_pbr_missing(df)              # pbr_imputed: 같은 달 중앙값 (0도 결측으로 본다)
    df = handle_pbr_collection_error(df)   # pbr_collection_error: 그달 PBR이 모두 0·결측

    month = pd.to_datetime(df["Month"]).dt.to_period("M")

    col = "shares_outstanding_growth_12m"
    missing = df[col].isna()
    df[col] = df[col].fillna(df.groupby(month)[col].transform("median"))
    df["shares_growth_median_imputed"] = missing.astype(int)

    flow_cols = ["retail_to_mcap", "foreign_to_mcap"]
    missing = df[flow_cols].isna().any(axis=1)
    for c in flow_cols:
        df[c] = df[c].fillna(df.groupby(month)[c].transform("median"))
    df["investor_flow_median_imputed"] = missing.astype(int)

    df = convert_bool_to_int(df)       # shares_growth_imputed, pbr_imputed, pbr_collection_error → 0/1
    df = rename_imputation_flags(df)   # shares_growth_imputed → shares_growth_proxy_used, pbr_imputed → pbr_median_imputed
    df = drop_columns(df, columns=["BPS"])
    return filter_data_by_date(df, "2002-04-01", PROC / "final_structured_data_v2.csv")


# ============================================================
# 6. Pipelines
# ============================================================

def investor_collect_pipeline(base_df: pd.DataFrame) -> pd.DataFrame:

    investor_df, failed_investor_df = collect_monthly_investor_data(
        ticker_df=base_df,
        start_date="20000101",
        end_date="20211231",
        ticker_col="Stock_Code",
        sleep_sec=1.0,
        progress_every=50
    )
        
    PROC.mkdir(parents=True, exist_ok=True)
    investor_df.to_csv(PROC / "investor_revised.csv", index=False, encoding="utf-8-sig")
    failed_investor_df.to_csv(PROC / "investor_failed_revised.csv",
                              index=False, encoding="utf-8-sig")
    print(investor_df.head())

    return investor_df


def investor_join_pipeline(base_df: pd.DataFrame) -> pd.DataFrame:

    investor_df = load_investor_data_from_local()
    
    # 삭제할 investor 관련 컬럼
    investor_cols = [
        "개인",
        "외국인",
        "retail",
        "foreign",
        "retail_to_mcap",
        "foreign_to_mcap",
        "retail_to_mcap_missing",
        "foreign_to_mcap_missing"
    ]
    
    # 실제 삭제 대상 컬럼 확인
    drop_cols = [
        col for col in investor_cols
        if col in base_df.columns
    ]
    
    # 기존 investor 관련 컬럼 삭제
    base_df = base_df.drop(columns=drop_cols)
    
    print("삭제된 컬럼:", drop_cols)
    print("삭제 후 데이터 크기:", base_df.shape)

    joined_df = join_investor_data(base_df, investor_df)

    # 컬럼명 영문으로 통일
    joined_df = joined_df.rename(columns={
        "개인": "retail",
        "외국인": "foreign"
    })
    
    joined_df = add_investor_flow_ratios(joined_df)

    # Join 결과 검증
    assert len(joined_df) == len(base_df), "행 수 불일치"
    
    assert not joined_df.duplicated(
        ["Month", "Stock_Code"]
    ).any(), "종목-월 중복 발생"
    
    check_cols = [
        "retail",
        "foreign",
        "retail_to_mcap",
        "foreign_to_mcap"
    ]
    
    print("\n===== 투자자 데이터 결측률 =====")
    print(joined_df[check_cols].isna().mean() * 100)

    print(joined_df.head())
    joined_df.to_csv(PROC / "final_structured_data_investor_revised.csv",
                         index=False, encoding="utf-8-sig")

    return joined_df


def risk_free_rate_join_pipeline(base_df: pd.DataFrame) -> pd.DataFrame:

    riskfree_df = load_risk_free_rate_from_local()

    joined_df = join_risk_free_rate(base_df, riskfree_df)
    joined_df.to_csv(PROC / "joined_investor_riskfree.csv", index=False, encoding="utf-8-sig")

    return joined_df


def pbr_collect_pipeline(input_df: pd.DataFrame) -> pd.DataFrame:

    pbr_df = collect_pbr_bps(input_df, start_year=2000, end_year=2021)
    pbr_df.to_csv(PROC / "pbr.csv", index=False, encoding="utf-8-sig")

    print(pbr_df.head())

    return pbr_df


def pbr_join_pipeline(input_df: pd.DataFrame) -> pd.DataFrame:
    
    joined_df = join_pbr(input_df)
    joined_df.to_csv(PROC / "joined_investor_beta_pbr.csv", index=False, encoding="utf-8-sig")

    print(joined_df.head())

    return joined_df


def feature_calculation_pipeline():

    base_df = pd.read_csv(PROC / "joined_investor_beta_pbr.csv")
    calculate_momentum(
        base_df = base_df,
        min_months = 8,
        output_path = PROC / "joined_ivst_beta_pbr_mmt.csv"
    )
    
    base_df = pd.read_csv(PROC / "joined_ivst_beta_pbr_mmt.csv")
    calculate_volatility_12m(
        base_df = base_df,
        min_obs = 9,
        save_path = PROC / "joined_ivst_beta_pbr_mmt_vol.csv"
    )
    
    base_df = pd.read_csv(PROC / "joined_ivst_beta_pbr_mmt_vol.csv")
    calculate_target(base_df)
    
    base_df = pd.read_csv(PROC / "final_structured_data_raw.csv")
    calculate_shares_outstanding_growth(base_df, max_fill_months=3)

    base_df = pd.read_csv(
        PROC / "final_structured_data_with_shares_growth.csv",
        dtype={"Stock_Code": "string"}
    )
    
    calculate_market_beta_24m(
        input_df = base_df,
        output_file=PROC / "final_structured_data_beta_corrected.csv",
        window=24,
        min_periods=12
    )

    base_df = pd.read_csv(
            PROC / "final_structured_data_beta_corrected.csv",
            dtype={"Stock_Code": "string"}
        )
    
    calculate_idiosyncratic_volatility_24m(
        input_df=base_df,
        output_file=PROC / "final_structured_data_with_ivol.csv",
        window=24,
        min_periods=18  # 11/26 결정 계산식(feat_build_yw.py)과 같게. 원수익률, 자유도 n-2는 함수 기본값
    )

    base_df = pd.read_csv(
            PROC / "final_structured_data_with_ivol.csv",
            dtype={"Stock_Code": "string"}
        )
    
    calculate_momentum_6m(
        base_df=base_df,
        min_months=4,
        output_path=PROC / "final_structured_data_with_mom6.csv"
    )


def data_cleaning_pipeline(base_df: pd.DataFrame) -> pd.DataFrame:
    """features.parquet 형태로 정리한다 (0 대체, 개인·외국인 표시 따로, retail·foreign 삭제).

    주의: 저장 이름은 final_structured_data_v2.csv지만 03b·04가 쓰는 v2와 규칙이 다르다.
    03b·04용 v2는 structured_v2_pipeline(clean_structured_v2)으로 만든다.
    """

    # 1. PBR 수집 오류 처리
    base_df = handle_pbr_collection_error(base_df)
        
    # 2. PBR 결측치 대체
    base_df = fill_pbr_missing(base_df)
        
    # 3. 발행주식수 증가율 결측치 처리
    base_df = fill_shares_growth_missing(base_df)
        
    # 4. 투자자 순매수 비율 결측치 처리
    base_df = fill_investor_flow_missing(base_df)
        
    # 5. target 결측 행 제거
    base_df = drop_missing_target_rows(base_df)

    # 6. 플래그 변수 타입 획일화
    base_df = convert_bool_to_int(base_df)

    # 7. 플래그 변수 이름 수정
    base_df = rename_imputation_flags(base_df)

    # 8. 불필요한 컬럼 제거
    base_df = drop_columns(
        base_df,
        columns=["foreign", "retail", "BPS"]
    )

    # 9. 데이터 기간 설정
    base_df = filter_data_by_date(base_df, "2002-04-01",
                                  PROC / "final_structured_data_v2.csv")
        
    generate_quality_report(base_df)


def structured_v2_pipeline() -> pd.DataFrame:
    """panel.parquet + 미리 수집한 외부 자료 → final_structured_data_v2.csv (03b·04 입력)

    입력  data/processed/panel.parquet           01 출력
          data/processed/investor_revised.csv    개인·외국인 순매수 (investor_collect_pipeline, KRX 로그인 필요)
          data/processed/pbr.csv                 PBR·BPS (pbr_collect_pipeline, KRX 로그인 필요)
          data/processed/RiskFree_Rate_CD91.csv  한국은행 ECOS CD(91일) 월평균 금리, 수동 다운로드 (월, 연율 %)
    출력  data/processed/final_structured_data_v2.csv
    실행  Quant 폴더에서 python src/02_features.py --v2

    수집은 여기서 하지 않는다. v2 규칙대로 베타는 같은 달 금리(rf_lag=0)를 쓴다. 결측 처리는 clean_structured_v2.
    고유변동성·6-2 모멘텀(11/26 최종 12개 변수)도 여기서 계산해 붙인다. 행을 지우기 전 전체 기간(2000~)으로
    계산해야 2002-04 첫 행부터 24개월 이력이 잡힌다. 계산식은 함수 기본값 = 결정 때 쓴 feat_build_yw.py와 같다.
    두 변수의 빈칸은 채우지 않는다 (04가 0.5 + 변수명_missing으로 처리).
    """
    df = load_long_data_from_local()
    df = join_investor_data(df, load_investor_data_from_local())
    df = add_investor_flow_ratios(df.rename(columns={"개인": "retail", "외국인": "foreign"}))
    df = join_risk_free_rate(df, load_risk_free_rate_from_local())
    df = calculate_market_beta_24m(df, rf_lag=0)
    df = join_pbr(df)
    df = calculate_momentum(df, min_months=8)
    df = calculate_volatility_12m(df, min_obs=9)
    df = calculate_target(df)
    df = calculate_shares_outstanding_growth(df, max_fill_months=3)
    df = calculate_idiosyncratic_volatility_24m(df)   # 원수익률 시장모형, 24개월 중 최소 18개월, 자유도 n-2
    df = calculate_momentum_6m(df, min_months=4)      # t-5 ~ t-1 복리 누적, 5개월 중 최소 4개월
    return clean_structured_v2(df)


def industry_collect_pipeline():
    base_df = pd.read_csv(
            PROC / "final_structured_data_with_shares_growth.csv",
            dtype={"Stock_Code": "string"}
        )
    
    from getpass import getpass
    API_KEY = getpass("OpenDART API Key: ")
    
    collect_industry_data(
        api_key=API_KEY,
        input_df=base_df,
        output_path=PROC / "industry_data.csv",
        delay=1.0
    )

# v2를 만들 때 배포 데이터 밖에서 와야 하는 자료 (data/processed에 둔다) → 없을 때 알려 줄 받는 법
V2_INPUTS = {
    "investor_revised.csv": "개인·외국인 순매수 → python src/02_features.py --collect (KRX 로그인·pykrx, Docker 밖)",
    "pbr.csv": "PBR·BPS → python src/02_features.py --collect (KRX 로그인·pykrx, Docker 밖)",
    "RiskFree_Rate_CD91.csv": "CD(91일) 월평균 금리 → 한국은행 ECOS에서 직접 내려받는다 (월, 연율 %)",
}


def main():
    """기본: v2가 없으면 만든다 (run_all.py --all도 이 경로). 있으면 건너뛴다.

    --v2      : 있어도 v2를 다시 만든다
    --collect : v2 입력 중 KRX 자료(개인·외국인 순매수, PBR)를 받는다. .env에 KRX_ID·KRX_PW, pykrx 필요 → Docker 밖에서
    """
    if "--collect" in sys.argv:
        panel = load_long_data_from_local()
        investor_collect_pipeline(panel)
        pbr_collect_pipeline(panel)
        return

    v2 = PROC / "final_structured_data_v2.csv"
    if v2.is_file() and "--v2" not in sys.argv:
        print(f"[02] {v2} 있음 → 건너뜀 (다시 만들려면 --v2)")
        return

    missing = [f for f in V2_INPUTS if not (PROC / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"[02] v2를 만들 외부 자료가 {PROC}에 없다:\n"
            + "\n".join(f"  - {f}: {V2_INPUTS[f]}" for f in missing)
            + "\n  (또는 드라이브의 final_structured_data_v2.csv를 data/processed에 넣으면 이 단계를 건너뛴다)"
        )
    structured_v2_pipeline()


if __name__ == "__main__":
    main()
