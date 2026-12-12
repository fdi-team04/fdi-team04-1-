"""월별 마지막 거래일을 한 번 받아 tables/last_trading_days.csv로 저장한다.   담당: B-2

03의 월 배정(assign_month)이 이 파일을 읽는다. 평일로 근사하면 12/31 휴장일이나 연휴가 낀 월말에서
실제 마지막 거래일 기사가 당월에 남으므로(계획서 4절 3단계 위반) 실제 거래일을 쓴다.

한줄요약 : 거래일 기준 월별 마지막 날을 계산해서 CSV로 만들어주는 코드

인터넷이 필요해서 Docker 밖(로컬·Colab)에서 돌린다. Quant 폴더에서 한 번만, 둘 중 하나로:
    pip install pykrx     → python src/make_trading_days.py           KRX 코스피 지수 (KRX 로그인 필요)
    pip install yfinance  → python src/make_trading_days.py --yahoo   야후 코스피 지수 ^KS11 (계정 필요 없음)
KRX 로그인(pykrx 1.2.x): 저장소 맨 위 .env에 KRX_ID=…, KRX_PW=… 두 줄을 넣는다 (.env는 Git 제외).

--yahoo 검증 (2026-11-30, 2000-01 ~ 2025-12의 312개월):
  야후 삼성전자(005930.KS)의 마지막 거래일, 평일 + 한국 공휴일(holidays 패키지) + 12/31 휴장 규칙과 비교했다.
  13개월이 어느 하나와 달랐고, 모두 야후 코스피가 맞는 경우였다.
    - 12월 8번(2000·2005·2006·2011·2016·2017·2022·2023): 연말 휴장일이 12/31이 아니라 그 해 마지막 평일이라
      규칙보다 하루 이상 이르다. 코스피와 삼성전자가 같은 날이다.
    - 삼성전자만 다른 5번: 2018-04(액면분할로 4/30~5/3 거래정지), 2006-05(5/31 지방선거 휴장인데 야후에 행이 있음),
      2001-09·2002-01·2022-02(야후 삼성전자에 마지막 거래일 행이 빠짐). 코스피는 규칙과 같다.
  야후 코스피에서 거래량 0인 행(2024-09-12 하루, 월말 아님)은 뺀다.
"""
import os                       # 저장 폴더(tables/)가 없으면 만든다.
import sys
import time                     # 서버 요청 간격을 두기 위해 sleep()를 쓴다.
from pathlib import Path

import pandas as pd             # 날짜 처리와 CSV 저장에 사용한다.
import yaml                     # config.yaml 설정 파일을 읽어온다.


def _load_env() -> None:
    """저장소 맨 위 .env의 KEY=VALUE를 환경 변수로 읽는다 (이미 있는 값은 그대로, python-dotenv 없어도 된다)."""
    env = Path(__file__).resolve().parents[2] / ".env"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def krx_days(first: int, last: int) -> pd.Series:
    """KRX 코스피 지수(1001)가 있는 날 = 거래일"""
    _load_env()  # pykrx를 불러오기 전에 KRX_ID·KRX_PW를 넣어 둔다
    if not os.getenv("KRX_ID") or not os.getenv("KRX_PW"):
        raise SystemExit("KRX_ID·KRX_PW가 없다: 저장소 맨 위 .env에 두 줄을 넣거나, 계정 없이 --yahoo로 돌린다")
    from pykrx import stock     # 코스피/주식/지수 데이터 조회용 라이브러리

    days = []
    for year in range(first, last + 1):
        days += list(stock.get_index_ohlcv(f"{year}0101", f"{year}1231", "1001").index)
        time.sleep(1)  # KRX 서버에 연달아 요청하지 않는다.
    return pd.Series(pd.to_datetime(days))


def yahoo_days(first: int, last: int) -> pd.Series:
    """야후 코스피 지수(^KS11)가 있는 날 = 거래일. 거래량 0인 행(휴장일에 끼어든 행)은 뺀다."""
    import yfinance as yf

    d = yf.download("^KS11", start=f"{first}-01-01", end=f"{last + 1}-01-01", auto_adjust=False,
                    progress=False, multi_level_index=False)
    d.index = pd.to_datetime(d.index).tz_localize(None)
    return pd.Series(d.index[d["Volume"] > 0])


# config.yaml에서 기간 시작/끝 연도와 테이블 저장 경로를 읽어온다.
QUANT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = QUANT_DIR / "config.yaml"
with CONFIG_PATH.open(encoding="utf-8") as config_file:
    cfg = yaml.safe_load(config_file)
first = int(cfg["periods"]["warmup"][0][:4])                    # 시작 연도: 예) "2000-01-01" -> 2000
last = int(cfg["periods"]["test"][1][:4])                       # 끝 연도: 예) "2025-12-31" -> 2025

# 코스피 지수가 있는 날 = 거래일. 각 월별 마지막 거래일만 남긴다.
days = yahoo_days(first, last) if "--yahoo" in sys.argv else krx_days(first, last)
month_end = days.groupby(days.dt.to_period("M")).max()  # 월별 마지막 거래일

# 총 월 수가 기간에 맞는지 검증한다. 데이터 누락/오류가 있으면 바로 실패하게 만든다.
assert len(month_end) == (last - first + 1) * 12, f"달 수가 맞지 않는다: {len(month_end)}"

# CSV 경로 만들고, 날짜만 YYYY-MM-DD 형식으로 저장한다.
output_dir = QUANT_DIR / cfg["tables_dir"]
path = output_dir / "last_trading_days.csv"
os.makedirs(output_dir, exist_ok=True)  # 저장소에 tables/가 없을 때 저장 단계에서 실패하지 않게
month_end.dt.strftime("%Y-%m-%d").to_frame("date").to_csv(path, index=False)

# 결과 확인용 출력: 저장된 개월 수와 첫/마지막 거래일을 보여준다.
src = "야후 ^KS11" if "--yahoo" in sys.argv else "KRX"
print(f"{path} 저장 ({src}): {len(month_end)}개월, {month_end.iloc[0].date()} ~ {month_end.iloc[-1].date()}")
