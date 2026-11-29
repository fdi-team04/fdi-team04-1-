"""외부 데이터 피처 판정 A·B (기록/외부피처판정기준_1129.md). 기준 모델 = 최종 12개"""
import numpy as np, pandas as pd
from xgboost import XGBRegressor
O = "/home/user/fdi-team04-1-/연습장/out_yw"; E = "/home/user/data/ext"
df = pd.read_parquet(f"{O}/feat_panel.parquet")
ALL = ["beta", "size", "bm", "rev", "mom", "ivol", "issue", "retail_nb", "foreign_nb"]
B12 = [c + "_r" for c in ALL] + [c + "_m" for c in ("beta", "bm", "mom", "ivol", "issue")] + ["tp_up", "news_missing", "idvol_r", "mom6_r"]
# 업종
ind = pd.read_csv(f"{E}/dart_industry.csv", dtype=str); ind["code"] = ind.Stock_Code.str.zfill(6); ind["ind2"] = ind.induty_code.str[:2]
df = df.merge(ind[["code", "ind2"]], on="code", how="left")
g = df[df.ind2.notna()].groupby(["month", "ind2"])
df["ind_mom"] = df.groupby(["month", "ind2"]).mom.transform("mean")
df["resid_mom"] = df.mom - df.ind_mom
df["ind_vol"] = df.ivol - df.groupby(["month", "ind2"]).ivol.transform("mean")
df["ind_bm"] = df.bm - df.groupby(["month", "ind2"]).bm.transform("median")
# DART (y년 값 → y+1-04 ~ y+2-03)
d = pd.read_csv(f"{E}/dart_finstate.csv", dtype={"code": str}); d["code"] = d.code.str.zfill(6); d = d.sort_values(["code", "year"])
d["gpa"] = d["매출총이익"] / d["자산총계"]; d["roe"] = d["당기순이익"] / d["자본총계"].where(d["자본총계"] > 0)
d["accrual"] = (d["당기순이익"] - d["영업활동현금흐름"]) / d["자산총계"]; d["agrowth"] = d.groupby("code")["자산총계"].pct_change(fill_method=None)
rows = []
for _, r in d.iterrows():
    for k in range(12):
        m = pd.Period(f"{int(r.year)+1}-04", "M") + k
        rows.append((str(m), r.code, r.gpa, r.roe, r.accrual, r.agrowth))
dm = pd.DataFrame(rows, columns=["month", "code", "gpa", "roe", "accrual", "agrowth"])
df = df.merge(dm, on=["month", "code"], how="left")
FE = {"ind_mom": "+", "resid_mom": "+", "ind_vol": "-", "ind_bm": "+", "gpa": "+", "roe": "+", "accrual": "-", "agrowth": "-"}
for c in FE: df[c + "_r"] = df.groupby("month")[c].rank(pct=True).fillna(0.5)
df.to_parquet(f"{O}/ext_panel.parquet")
print("업종 매칭 비율", df.ind2.notna().mean().round(3), "| DART 값 있는 비율(2017–21)", df[(df.month >= "2017-01")].gpa.notna().mean().round(3))
def tt(x): x = pd.Series(x).dropna(); return x.mean() / (x.std() / np.sqrt(len(x)))
dd = df[df.target.notna() & (df.month <= "2021-12")]; ctrl = [c + "_r" for c in ALL]
def fm(c, lo, hi):
    S = {}
    for m, gg in dd[(dd.month >= lo) & (dd.month <= hi)].groupby("month"):
        gg = gg[gg[c].notna()]
        if len(gg) < 50: continue
        X = np.column_stack([np.ones(len(gg))] + [gg[k] for k in ctrl] + [gg[c + "_r"]]); S[m] = np.linalg.lstsq(X, gg.target * 100, rcond=None)[0][-1]
    return pd.Series(S)
XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42, tree_method="hist", n_jobs=-1)
def xic(F, y0=2011):
    out = []
    for Y in range(y0, 2022):
        tr = df[(df.month <= f"{Y-1}-11") & df.y.notna()]; te = df[(df.month >= f"{Y}-01") & (df.month <= f"{Y}-12") & df.target.notna()]
        out.append(te[["month", "target"]].assign(s=XGBRegressor(**XGB).fit(tr[F], tr.y).predict(te[F])))
    p = pd.concat(out); return p.groupby("month").apply(lambda x: x.s.rank().corr(x.target.rank()), include_groups=False)
base = xic(B12); base.to_csv(f"{O}/ext_base_ic.csv"); yb = base.groupby(base.index.str[:4]).mean(); print("12개 기준 IC", round(base.mean(), 4), flush=True)
res = []
for c, sgn in FE.items():
    dart = c in ("gpa", "roe", "accrual", "agrowth")
    lo, hi, lo2 = ("2016-05", "2021-12", "2019-01") if dart else ("2001-01", "2021-12", "2016-01")
    s = fm(c, lo, hi); s2 = s[s.index >= lo2]
    a1 = abs(tt(s)) >= 2 and ((sgn == "+") == (s.mean() > 0)); a2 = np.sign(s2.mean()) == np.sign(s.mean())
    i = xic(B12 + [c + "_r"]); dif = i - base; yi = i.groupby(i.index.str[:4]).mean()
    if dart:
        k = dif.index >= "2017-01"; dmean = dif[k].mean(); dt = tt(dif[k]); win = int((yi.loc["2017":] > yb.loc["2017":]).sum()); b_ = dmean > 0 and win >= 3; wtxt = f"{win}/5"
        h1 = h2 = None
    else:
        dmean = dif.mean(); dt = tt(dif); win = int((yi > yb).sum()); b_ = dmean > 0 and win >= 6; wtxt = f"{win}/11"
        h1 = dif[dif.index < "2017-01"].mean(); h2 = dif[dif.index >= "2017-01"].mean()
    res.append({"피처": c, "예상": sgn, "FM 계수": s.mean(), "FM t": tt(s), "최근 계수": s2.mean(), "A1": a1, "A2": a2,
                "IC 차이": dmean, "차이 t": dt, "오른 해": wtxt, "B": b_, "2011–16": h1, "2017–21": h2})
    print(res[-1], flush=True)
R = pd.DataFrame(res); R.to_csv(f"{O}/ext_screen.csv", index=False, encoding="utf-8-sig"); pd.set_option("display.width", 250); print(R.round(4).to_string(index=False))
