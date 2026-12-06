"""목표가 상향 변수(tp_up) — test(2022–2025)·2026용. 규칙은 영섭_목표가변수만들기.py(train)와 같다.
다른 점은 수집 대상만: train은 정형 데이터의 전년 12월 시총으로 상위 200을 고르지만,
2022 이후는 정형 파일이 연도별로 나뉘어 있어 이미 만든 목록(out/수집대상_YYYY_상위200.csv)을 그대로 쓴다.

실행: python 영섭_목표가변수_2022이후.py theme_monthly_2022이후.csv ../out 2022-01 2026-06
  1번: 영섭_테마스크리닝.py --start=2022-01 --end=2026-06 결과
  2번: 수집대상_YYYY_상위200.csv 가 있는 폴더
  3·4번: 시작·끝 월
결과: 목표가상향_변수_2022이후.csv (train 파일과 같은 열)
  - 수집 대상 200종목 × 그해 모든 달에 행 (기사 0건이어도 행 있음, tp_up = 0)
  - 대상 밖 종목은 파일에 없음 → 모델 데이터에 합칠 때 tp_up = 0, news_missing = 1 (train과 같음)
"""
import sys, os, glob, pandas as pd
tm = pd.read_csv(sys.argv[1], dtype={"code": str}); tm["code"] = tm.code.str.zfill(6)
d, start, end = sys.argv[2], sys.argv[3], sys.argv[4]
top = pd.concat([pd.read_csv(f, dtype={"code": str}) for f in sorted(glob.glob(os.path.join(d, "수집대상_*_상위200.csv")))])
top = top.assign(code=top.code.str.zfill(6), year=top["적용연도"].astype(str))[["code", "year"]]
months = pd.DataFrame({"month": pd.period_range(start, end, freq="M").astype(str)}); months["year"] = months.month.str[:4]
base = top.merge(months, on="year")[["month", "code"]]
miss = sorted(set(months.year) - set(top.year))
if miss: sys.exit(f"수집 대상 목록이 없는 연도: {miss}")
out = base.merge(tm, on=["month", "code"], how="left").fillna(0)
r = pd.DataFrame({"month": out.month, "code": out.code, "news_missing": 0, "tp_up": (out["목표가_상향"] > 0).astype(int),
                  "n_tp_up": out["목표가_상향"].astype(int), "n_news": out.n_all.astype(int), "n_tp_down": out["목표가_하향"].astype(int),
                  "n_earn_up_v1": out["실적_호재"].astype(int)}).sort_values(["month", "code"])
r.to_csv("목표가상향_변수_2022이후.csv", index=False, encoding="utf-8-sig")
print(r.shape, "tp_up=1:", int(r.tp_up.sum()), "| 월평균 tp_up=1:", round(r.groupby("month").tp_up.sum().mean(), 1))
