"""새 정형 데이터(예원 12/4, 누수 처리본)로 보고서 FM 숫자가 바뀌는지 확인. 2021-11 이후 행은 버림."""
import sys, numpy as np, pandas as pd
ALL = ["beta", "size", "bm", "rev", "mom", "ivol", "issue", "retail_nb", "foreign_nb"]
def load(p):
    y = pd.read_csv(p, dtype={"Stock_Code": str, "code": str})
    y = y.rename(columns={"month": "Month", "code": "Stock_Code", "retail_nb": "retail_to_mcap", "foreign_nb": "foreign_to_mcap"})
    y["month"] = y.Month.astype(str).str[:7]; y["code"] = y.Stock_Code.astype(str).str.zfill(6)
    y = y[y.month <= "2021-11"].sort_values(["code", "month"])
    return pd.DataFrame({"month": y.month, "code": y.code, "target": y.target, "beta": y.market_beta_24m,
        "size": np.log(y.market_cap.where(y.market_cap > 0)), "bm": 1 / y.PBR.where(y.PBR > 0), "rev": y.adjusted_monthly_return,
        "mom": y.momentum_12_2, "ivol": y.volatility_12m, "issue": np.log(y.shares_outstanding / y.groupby("code").shares_outstanding.shift(12)),
        "retail_nb": y.retail_to_mcap, "foreign_nb": y.foreign_to_mcap})
def tt(x): return x.mean() / (x.std() / np.sqrt(len(x)))
def fm(d, cols, a, b, extra=None):
    d = d[(d.month >= a) & (d.month <= b) & d.target.notna()].copy()
    for c in ALL: d[c + "_r"] = d.groupby("month")[c].rank(pct=True).fillna(0.5)
    X_ = [c + "_r" for c in cols] + ([extra] if extra else []); B = []
    for m, g in d.groupby("month"):
        if len(g) < 30: continue
        X = np.column_stack([np.ones(len(g))] + [g[c] for c in X_]); B.append(np.linalg.lstsq(X, g.target * 100, rcond=None)[0][1:])
    return pd.DataFrame(B, columns=X_)
nw = pd.read_csv("/home/user/fdi-team04-1-/연습장/out/목표가상향_변수_합치기용.csv", dtype={"code": str})
for lab, p in [("기존", "/home/user/data/yewon/x/final_structured_data_raw.csv"), ("새", sys.argv[1])]:
    d = load(p); print(f"\n[{lab}]")
    for a, b in [("2011-01", "2021-11"), ("2002-04", "2021-11")]:
        B = fm(d, ALL, a, b); print(f" FM 9개 {a[:4]}–{b[:4]}: " + " | ".join(f"{c} {B[c+'_r'].mean():+.2f}(t {tt(B[c+'_r']):+.1f})" for c in ALL))
    u = d.merge(nw[nw.news_missing == 0][["month", "code", "tp_up"]], on=["month", "code"])
    for a, b in [("2002-04", "2021-11"), ("2016-01", "2021-11")]:
        B = fm(u, ALL, a, b, "tp_up"); print(f" tp_up FM(상위200, 9개 통제) {a[:4]}–{b[:4]}: {B.tp_up.mean():+.3f} (t {tt(B.tp_up):.2f})")
