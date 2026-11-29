"""판정 C: ind_bm을 LightGBM·랜덤포레스트·신경망에서 (기준 = 최종 12개)"""
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
O = "/home/user/fdi-team04-1-/연습장/out_yw"; df = pd.read_parquet(f"{O}/ext_panel.parquet")
ALL = ["beta", "size", "bm", "rev", "mom", "ivol", "issue", "retail_nb", "foreign_nb"]
B12 = [c + "_r" for c in ALL] + [c + "_m" for c in ("beta", "bm", "mom", "ivol", "issue")] + ["tp_up", "news_missing", "idvol_r", "mom6_r"]
M = {"LightGBM": lambda: LGBMRegressor(n_estimators=300, num_leaves=15, learning_rate=0.05, subsample=0.8, subsample_freq=1, random_state=42, n_jobs=-1, verbose=-1),
     "랜덤포레스트": lambda: RandomForestRegressor(n_estimators=100, max_depth=8, min_samples_leaf=200, max_features=0.5, random_state=42, n_jobs=-1),
     "신경망": lambda: MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, max_iter=100, early_stopping=True, random_state=42)}
def ic(mk, F):
    out = []
    for Y in range(2011, 2022):
        tr = df[(df.month <= f"{Y-1}-11") & df.y.notna()]; te = df[(df.month >= f"{Y}-01") & (df.month <= f"{Y}-12") & df.target.notna()]
        out.append(te[["month", "target"]].assign(s=mk().fit(tr[F], tr.y).predict(te[F])))
    p = pd.concat(out); return p.groupby("month").apply(lambda x: x.s.rank().corr(x.target.rank()), include_groups=False)
def tt(x): return x.mean() / (x.std() / np.sqrt(len(x)))
rows = []
for k, mk in M.items():
    b = ic(mk, B12); i = ic(mk, B12 + ["ind_bm_r"]); yb, yi = b.groupby(b.index.str[:4]).mean(), i.groupby(i.index.str[:4]).mean()
    rows.append({"모델": k, "12개 IC": b.mean(), "+ind_bm IC": i.mean(), "차이": (i - b).mean(), "차이 t": tt(i - b), "오른 해": int((yi > yb).sum())}); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{O}/ext_robust.csv", index=False, encoding="utf-8-sig"); print("DONE")
