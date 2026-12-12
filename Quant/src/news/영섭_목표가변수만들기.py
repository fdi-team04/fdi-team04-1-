"""목표가 상향 변수(tp_up) 최종 파일 만들기 — 2단계 중 2단계
1단계 (기사 원문이 있는 PC): python 영섭_테마스크리닝.py articles_clean.csv  → theme_monthly.csv
   - 제목 키워드 규칙: theme_rules.py 의 '목표가_상향' (목표가↑, 목표가 상향, 목표주가 상향, 목표주가↑, 투자의견 상향, 매수로 상향)
   - 월 배정: 그달 마지막 평일 전 기사 = 그달, 그날·이후 기사 = 다음 달
2단계 (이 파일): python 영섭_목표가변수만들기.py theme_monthly.csv final_structured_data_raw.csv
   - 수집 대상: 전년 12월 말 시가총액 상위 200 종목 (그해 1~12월 모든 달에 행 생성, 기사 0건이어도 행 있음)
   - tp_up = 그달 목표가 상향 기사 1건 이상이면 1, 아니면 0 / news_missing = 0 (대상 밖 종목은 파일에 없음 → 합칠 때 1)
결과: 목표가상향_변수_합치기용.csv (month, code, news_missing, tp_up, n_tp_up, n_news, n_tp_down, n_earn_up_v1)
"""
import sys, pandas as pd
tm = pd.read_csv(sys.argv[1], dtype={"code": str}); tm["code"] = tm.code.str.zfill(6)
y = pd.read_csv(sys.argv[2], dtype={"Stock_Code": str}); y["month"] = y.Month.str[:7]; y["code"] = y.Stock_Code.str.zfill(6)
dec = y[y.month.str[5:] == "12"].copy(); dec["rk"] = dec.groupby("month").market_cap.rank(ascending=False, method="first")
top = dec[dec.rk <= 200].assign(year=lambda d: (d.month.str[:4].astype(int) + 1).astype(str))[["code", "year"]]
months = pd.DataFrame({"month": pd.period_range("2001-01", "2021-12", freq="M").astype(str)}); months["year"] = months.month.str[:4]
base = top.merge(months, on="year")[["month", "code"]]
ok = y[y.adjusted_monthly_return.notna() | y.target.notna()][["month", "code"]].drop_duplicates()
base = base.merge(ok, on=["month", "code"])   # 그달 수익률이나 다음 달 수익률이 있는 종목만
out = base.merge(tm, on=["month", "code"], how="left").fillna(0)
r = pd.DataFrame({"month": out.month, "code": out.code, "news_missing": 0, "tp_up": (out["목표가_상향"] > 0).astype(int),
                  "n_tp_up": out["목표가_상향"].astype(int), "n_news": out.n_all.astype(int), "n_tp_down": out["목표가_하향"].astype(int),
                  "n_earn_up_v1": out["실적_호재"].astype(int)}).sort_values(["month", "code"])
r.to_csv("목표가상향_변수_합치기용.csv", index=False, encoding="utf-8-sig"); print(r.shape, "tp_up=1:", int(r.tp_up.sum()))
