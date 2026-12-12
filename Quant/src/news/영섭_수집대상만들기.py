"""연도별 뉴스 수집 대상(전년 12월 말 시가총액 상위 200) 만들기 — 2001–2021과 같은 기준
입력: 배포 데이터의 월말 시가총액 파일 (wide 형식: 첫 열 = 날짜, 나머지 열 = 종목코드) 하나 이상
      + 선택: 회사명 파일(같은 wide 형식)
실행: python 영섭_수집대상만들기.py --cap test_..._raw_month_end_market_cap.csv [--name test_..._company_name.csv] --years 2023 2024 2025 2026
결과: 수집대상_YYYY_상위200.csv (적용연도, rank, code, company_name, market_cap)
"""
import argparse, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--cap", nargs="+", required=True); ap.add_argument("--name", nargs="*", default=[]); ap.add_argument("--years", nargs="+", type=int, required=True)
a = ap.parse_args()
def long(files, val):
    out = []
    for f in files:
        w = pd.read_csv(f); w = w.rename(columns={w.columns[0]: "date"})
        l = w.melt(id_vars="date", var_name="code", value_name=val); l["month"] = pd.to_datetime(l.date).dt.to_period("M").astype(str)
        l["code"] = l.code.astype(str).str.extract(r"(\d{6})")[0]; out.append(l.dropna(subset=["code"]))
    return pd.concat(out)
cap = long(a.cap, "market_cap"); cap["market_cap"] = pd.to_numeric(cap.market_cap, errors="coerce")
nm = long(a.name, "company_name") if a.name else None
for Y in a.years:
    m = f"{Y-1}-12"; d = cap[(cap.month == m) & cap.market_cap.notna()].copy()
    if d.empty: print(f"{Y}: {m} 시가총액 없음 → 건너뜀"); continue
    d["rank"] = d.market_cap.rank(ascending=False, method="first"); t = d[d["rank"] <= 200].sort_values("rank")
    if nm is not None: t = t.merge(nm[nm.month == m][["code", "company_name"]], on="code", how="left")
    t.insert(0, "적용연도", Y); t["rank"] = t["rank"].astype(int)
    cols = ["적용연도", "rank", "code"] + (["company_name"] if nm is not None else []) + ["market_cap"]
    t[cols].to_csv(f"수집대상_{Y}_상위200.csv", index=False, encoding="utf-8-sig"); print(Y, len(t), "종목 저장")
