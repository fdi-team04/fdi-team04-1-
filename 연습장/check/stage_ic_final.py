"""[단계별] 최종 데이터로 변수 묶음을 차례로 더한 XGBoost train IC (보고서 표 7·9 갱신용). 원래: 예원 새 정형 파일로 train IC가 같은지 확인 (동결 전 점검). test 정보는 쓰지 않는다.
쓰는 법: python train_ic_check.py <새 파일.csv|parquet> [라벨]
 - 2021-11 이후 행은 읽자마자 버림 (2021-12 행의 정답 = 2022-01 수익률 = test)
 - 변수 12개는 기존 판정 코드(step1_build_features_yw.py, feat_build_yw.py)와 같은 계산
 - 확장 학습 2011–2021 (검증 월 2011-01 ~ 2021-11), XGBoost 동결 설정, seed 42
"""
import sys, numpy as np, pandas as pd
from xgboost import XGBRegressor
SRC = sys.argv[1]; LAB = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "new"
y = pd.read_parquet(SRC) if SRC.endswith(".parquet") else pd.read_csv(SRC, dtype={"Stock_Code": str})
y = y.rename(columns={"month": "Month", "code": "Stock_Code", "retail_nb": "retail_to_mcap", "foreign_nb": "foreign_to_mcap"})
if "Stock_Code" in y and y.Stock_Code.dtype != object: y["Stock_Code"] = y.Stock_Code.astype(int).astype(str)
y["month"] = y.Month.astype(str).str[:7]; y["code"] = y.Stock_Code.astype(str).str.zfill(6)
y = y[y.month <= "2021-11"].sort_values(["code", "month"]).reset_index(drop=True)
print(LAB, "| 행", len(y), "종목", y.code.nunique(), "기간", y.month.min(), "~", y.month.max())
print("열:", [c for c in y.columns if c not in ("Month", "Stock_Code")])
f = pd.DataFrame({"month": y.month, "code": y.code, "ret": y.adjusted_monthly_return, "target": y.target,
    "beta": y.market_beta_24m, "size": np.log(y.market_cap.where(y.market_cap > 0)), "bm": 1 / y.PBR.where(y.PBR > 0),
    "rev": y.adjusted_monthly_return, "mom": y.momentum_12_2, "ivol": y.volatility_12m,
    "issue": np.log(y.shares_outstanding / y.groupby("code").shares_outstanding.shift(12)),
    "retail_nb": y.retail_to_mcap, "foreign_nb": y.foreign_to_mcap})
lr = np.log1p(y.adjusted_monthly_return.clip(lower=-0.99))
f["mom6"] = lr.groupby(y.code).transform(lambda x: x.shift(1).rolling(5, min_periods=4).sum())
y["w"] = y.groupby("code").market_cap.shift(1)
mkt = y.dropna(subset=["adjusted_monthly_return", "w"]).groupby("month").apply(lambda d: np.average(d.adjusted_monthly_return, weights=d.w), include_groups=False)
y["mkt"] = y.month.map(mkt)
def idv(d):
    out = np.full(len(d), np.nan); a = d.adjusted_monthly_return.values; m = d.mkt.values
    for i in range(len(d)):
        lo = max(0, i - 23); aa, mm = a[lo:i + 1], m[lo:i + 1]; ok = ~np.isnan(aa) & ~np.isnan(mm)
        if ok.sum() >= 18:
            b = np.polyfit(mm[ok], aa[ok], 1); out[i] = np.std(aa[ok] - np.polyval(b, mm[ok]), ddof=2)
    return pd.Series(out, index=d.index)
f["idvol"] = y.groupby("code", group_keys=False).apply(idv, include_groups=False)
if "--yewon" in sys.argv:   # 예원 파일에 이미 있는 열을 그대로 사용 (동결 문서: 최종 기준은 예원 02_features)
    f["mom6"] = y.momentum_6_2; f["idvol"] = y.idiosyncratic_volatility_24m
    if "shares_outstanding_growth_12m" in y: f["issue"] = np.log1p(y.shares_outstanding_growth_12m) if (y.shares_outstanding_growth_12m.dropna() > -1).all() else y.shares_outstanding_growth_12m
    LAB += "_예원열"
f = f[(f.ret.notna() | f.target.notna()) & (f.month >= "2001-01")]
nw = pd.read_csv("/home/user/fdi-team04-1-/연습장/out/목표가상향_변수_합치기용.csv", dtype={"code": str})
if "--filenews" in sys.argv:   # 파일 안의 뉴스 변수를 그대로 사용
    f = f.merge(y[["month", "code", "news_missing", "tp_up"]], on=["month", "code"], how="left"); LAB += "_파일뉴스"
else:
    f = f.merge(nw[["month", "code", "news_missing", "tp_up"]], on=["month", "code"], how="left")
f["news_missing"] = f.news_missing.fillna(1); f["tp_up"] = f.tp_up.fillna(0)
ALL = ["beta", "size", "bm", "rev", "mom", "ivol", "issue", "retail_nb", "foreign_nb", "idvol", "mom6"]
for c in ALL: f[c + "_r"] = f.groupby("month")[c].rank(pct=True).fillna(0.5)
for c in ("beta", "bm", "mom", "ivol", "issue"): f[c + "_m"] = f[c].isna().astype(float)
f["y"] = f.groupby("month").target.rank(pct=True)
XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42, tree_method="hist", n_jobs=-1)
STAGES = [("0 기준선", ["beta", "size", "bm"]), ("1 통제", ["rev", "mom"]), ("2 보강", ["ivol", "issue"]),
          ("3 수급", ["retail_nb", "foreign_nb"]), ("4 목표가", ["tp_up", "news_missing"]), ("5 최종12", ["idvol", "mom6"])]
def cols(vs):
    c = []
    for v in vs:
        if v in ("tp_up", "news_missing"): c.append(v)
        else:
            c.append(v + "_r")
            if v in ("beta", "bm", "mom", "ivol", "issue"): c.append(v + "_m")
    return c
acc, prev, rows = [], None, []
for name, vs in STAGES:
    acc = acc + vs; X = cols(acc); out = []
    for Y in range(2011, 2022):
        tr = f[(f.month <= f"{Y-1}-11") & f.y.notna()]; te = f[(f.month >= f"{Y}-01") & (f.month <= f"{Y}-12") & f.target.notna()]
        out.append(te[["month", "target"]].assign(s=XGBRegressor(**XGB).fit(tr[X], tr.y).predict(te[X])))
    p = pd.concat(out); ic = p.groupby("month").apply(lambda x: x.s.rank().corr(x.target.rank()), include_groups=False)
    r = dict(stage=name, n_x=len(X), ic=ic.mean(), t=ic.mean() / ic.std() * np.sqrt(len(ic)), months=len(ic))
    if prev is not None:
        d = ic - prev; yd = d.groupby(d.index.str[:4]).mean()
        r.update(diff=d.mean(), diff_t=d.mean() / d.std() * np.sqrt(len(d)), up_years=int((yd > 0).sum()))
    rows.append(r); prev = ic; print(r, flush=True)
pd.DataFrame(rows).to_csv(f"stage_ic_{LAB}.csv", index=False)
