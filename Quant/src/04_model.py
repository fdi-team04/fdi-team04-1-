"""[04] 모델 입력 준비 → 검증 IC용 확장 윈도우 예측 / 동결 학습(--freeze) / test 예측(--final)

입력  data/processed/model_input.parquet     (config의 model_input: 03 출력 = 정형 + tp_up + news_missing)
출력  data/processed/predictions.parquet     검증 행 예측 (month, code, target, score, stage, news_missing)
                                              --final이면 test 행(동결 모델 점수, stage = 마지막 단계)도 붙인다 → 05가 test IC 계산
      models/xgb_freeze.json, freeze_info.json  (--freeze: 동결 모델과 학습 데이터·모델 해시)
      data/processed/predictions_self_test.csv  (--final: month = 예측 대상 월(2022-01 ~ 2025-12), code, score)

준비(prepare): 02 열 → 모델 변수 11개(월별 순위 0~1, 결측 0.5) + 결측 표시 5개(베타·B/M·모멘텀·변동성·주식 발행)
               + tp_up·news_missing(0/1 그대로). 영섭 train_ic_check.py --yewon(IC 0.0971)과 같은 규칙. 06도 같은 함수를 쓴다.
STAGES: 단계마다 변수를 누적해 더한다. 기본은 xgb만 돌고, `--ridge`를 붙이면 선형 기준선(ridge)도 같이 돈다.
        3단계 = 정형 9개, 4단계 = +목표가 상향, 5단계 = 최종 12개 (11/26 결정: +고유변동성·6개월 모멘텀).
        입력 파일에 없는 열이 있으면 건너뛰지 않고 멈춘다.
기간: 검증은 2011-01 ~ 2021-11 행. 매년 1월 재학습: Y년 행은 학습 시작 ~ (Y−1)년 11월 행으로 학습한 모델로 예측한다.
      (Y−1)년 11월 행의 target = 12월 수익률이라 Y년 1월 초에 이미 알 수 있다(미래 정보 아님).
동결(12/2 문서): --freeze = 2002-04 ~ 2021-11 행으로 한 번만 학습해 저장 → 커밋·태그 model-freeze
                 --final  = 저장한 모델 그대로 test 행 예측 (재학습 없음, config test_refit: none). 동결 뒤 한 번만.
"""
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
PROC = f"{cfg['data_dir']}/processed"
P = cfg["periods"]
TEST_ROW = str(pd.Period(P["test"][0], "M") - 1)  # "2021-12": 이 행부터 target(다음 달 수익률)이 test 기간이다
MODEL_DIR = Path(cfg.get("model_dir", "models"))
MODEL_FILE, INFO_FILE = MODEL_DIR / "xgb_freeze.json", MODEL_DIR / "freeze_info.json"

# 모델 변수 ← 02 열(features.parquet). 월별 순위만 쓰므로 log 같은 단조 변환은 하지 않는다(bm만 1/PBR로 방향을 맞춘다).
# vol은 수익률 전체의 표준편차(12개월) = 총변동성이다. 고유변동성은 따로 ivol(24개월 시장모형 잔차의 표준편차)로 넣는다.
FEATS = {"beta": "market_beta_24m", "size": "market_cap", "bm": "PBR",
         "rev": "adjusted_monthly_return", "mom": "momentum_12_2", "vol": "volatility_12m",
         "issue": "shares_outstanding_growth_12m", "retail_nb": "retail_nb", "foreign_nb": "foreign_nb",
         "ivol": "idiosyncratic_volatility_24m", "mom6": "momentum_6_2"}
# 결측 표시 열은 동결 문서대로 5개만. 02가 중앙값·0으로 채운 칸은 그대로 둔다(되돌리지 않음).
MISSING_FLAGS = ["beta", "bm", "mom", "vol", "issue"]
NEWS = ["tp_up", "news_missing"]

STAGES = [
    ["beta", "size", "bm"],         # 0 기준선
    ["rev", "mom"],                 # 1 통제
    ["vol", "issue"],               # 2 보강
    ["retail_nb", "foreign_nb"],    # 3 수급 (H1·H2)
    ["tp_up", "news_missing"],      # 4 뉴스 (H3): 목표가 상향 + 수집 대상 밖 표시 (0/1 그대로)
    ["ivol", "mom6"],               # 5 최종 12개: 고유변동성 + 6개월 모멘텀 (11/26 결정)
]


def load_input(path: str) -> pd.DataFrame:
    """03 출력 (parquet, 예전 csv도 받는다). 종목코드는 앞자리 0을 지키려고 문자열로 읽는다."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"code": str})


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """03 출력 → month, code, target, me(시총, 원값), 모델 변수(월별 순위), 변수명_missing(5개), tp_up, news_missing

    규칙(계획서 2.3절): 순위 = 그달 값이 있는 종목 안의 백분위(rank(pct=True)), 결측 = 0.5 (+ 5개 변수는 표시 열).
    그달 단면만 쓰므로 기간을 넘는 통계가 없다(test 누수 없음).
    필요한 열이 하나라도 없으면 멈춘다 (예전처럼 그 단계를 건너뛰면 변수 일부만 학습한 결과가 조용히 나온다).
    """
    need = list(FEATS.values()) + NEWS + ["month", "code", "target"]
    lack = [c for c in need if c not in raw]
    if lack:
        raise KeyError(f"[04] model_input에 없는 열: {lack} (02 features.parquet·03 합치기 결과를 확인)")
    d = pd.DataFrame({"month": raw["month"].astype(str).str[:7], "code": raw["code"].astype(str).str.zfill(6),
                      "target": raw["target"], "me": raw["market_cap"]})
    x = pd.DataFrame({k: raw[v] for k, v in FEATS.items()})
    x["bm"] = 1 / x["bm"].where(x["bm"] > 0)
    miss = x[MISSING_FLAGS].isna().astype(int).add_suffix("_missing")
    x = x.groupby(d["month"]).rank(pct=True).fillna(0.5)
    for c in NEWS:
        d[c] = raw[c].astype(int)
    return pd.concat([d, x, miss], axis=1)


def make_model(name: str):
    """'xgb' → XGBRegressor(**cfg['xgb'], random_state=cfg['seed']), 'ridge' → Ridge"""
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(**cfg["xgb"], random_state=cfg["seed"])
    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge()  # 변수가 이미 0~1 순위값이라 스케일링하지 않는다
    # 모델링 추가(동결이후)
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=cfg["seed"])
    if name == "LGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=cfg["seed"])
    if name == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(random_state=cfg["seed"], verbose=0)
    raise ValueError(f"모르는 모델: {name}")
    


def rank_target(df: pd.DataFrame) -> pd.Series:
    """학습용 y = 매달 종목 간 다음 달 수익률 순위 (0~1)

    IC가 순위만 보므로 순위를 학습한다 → 시장 전체 등락과 극단 수익률의 영향이 줄어든다.
    예측 파일의 target은 원래 수익률 그대로 둔다(05는 순위상관이라 결과가 같다).
    """
    return df.groupby("month")["target"].rank(pct=True)


def feats(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """모델 입력 = cols + cols 중 결측 표시 대상(MISSING_FLAGS)의 변수명_missing"""
    return cols + [f"{c}_missing" for c in cols if c in MISSING_FLAGS]


def expanding_predict(df: pd.DataFrame, cols: list[str], name: str, months: list[str]) -> pd.DataFrame:
    """months 행을 해마다 한 모델로 예측한다. 출력: month, code, target, score, news_missing

    Y년 모델 = 학습 시작 ~ (Y−1)년 11월 행으로 학습 (y = rank_target, 입력 = feats). target이 없는 행은 학습에서 뺀다.
    """
    X = feats(df, cols)
    train = df.assign(y=rank_target(df)).dropna(subset=["y"])
    te = df[df["month"].isin(months)]
    out = []
    for year, g in te.groupby(te["month"].str[:4]):
        tr = train[train["month"] <= f"{int(year) - 1}-11"]
        out.append(g[["month", "code", "target", "news_missing"]]
                   .assign(score=make_model(name).fit(tr[X], tr["y"]).predict(g[X])))
    return pd.concat(out, ignore_index=True)


def freeze_rows(df: pd.DataFrame) -> pd.DataFrame:
    """동결 학습 행: 학습 시작 ~ 2021-11 (TEST_ROW 전), target 있는 행. y = 월별 정답 순위"""
    return df[df["month"] < TEST_ROW].assign(y=rank_target(df)).dropna(subset=["y"])


def data_hash(tr: pd.DataFrame, X: list[str]) -> str:
    """학습 행(키 + 입력 + y)의 내용 해시. 같은 데이터면 파일 형식·열 순서와 상관없이 같다."""
    d = tr[["month", "code"] + X + ["y"]].sort_values(["month", "code"]).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(df: pd.DataFrame, X: list[str]) -> None:
    """--freeze: 2002-04 ~ 2021-11 행으로 한 번 학습 → models/xgb_freeze.json + freeze_info.json"""
    tr = freeze_rows(df)
    model = make_model("xgb").fit(tr[X], tr["y"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_FILE)
    info = {"model_file": str(MODEL_FILE), "model_sha256": file_hash(MODEL_FILE),
            "train_rows": len(tr), "train_months": [tr["month"].min(), tr["month"].max()],
            "train_data_sha256": data_hash(tr, X), "features": X,
            "xgb": cfg["xgb"], "seed": cfg["seed"], "test_refit": cfg.get("test_refit"),
            "created": datetime.now().isoformat(timespec="seconds")}
    INFO_FILE.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[04] 동결 모델 저장: {MODEL_FILE} ({len(tr):,}행, {info['train_months'][0]} ~ {info['train_months'][1]})")
    print(f"     model_sha256 {info['model_sha256'][:16]}…  train_data_sha256 {info['train_data_sha256'][:16]}…")
    print("     다음: IC 확인 → 커밋 + 태그 model-freeze → 그 뒤에만 --final")


def final(df: pd.DataFrame, X: list[str]) -> pd.DataFrame:
    """--final: 저장한 모델로 test 행 예측 (재학습 없음) → predictions_self_test.csv. test 예측 행을 돌려준다."""
    from xgboost import XGBRegressor

    if cfg.get("test_refit") != "none":
        raise ValueError("[04] config test_refit이 none이 아니다 (동결 규칙: 재학습 없음)")
    if not MODEL_FILE.is_file() or not INFO_FILE.is_file():
        raise FileNotFoundError(f"[04] {MODEL_FILE}가 없다: 먼저 --freeze로 학습·저장하고 model-freeze 태그를 단다")
    info = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    if info["features"] != X:
        raise ValueError(f"[04] 동결 모델의 입력 열이 지금 코드와 다르다:\n  동결 {info['features']}\n  지금 {X}")
    if file_hash(MODEL_FILE) != info["model_sha256"]:
        raise ValueError(f"[04] {MODEL_FILE} 해시가 freeze_info.json과 다르다 (동결 뒤 모델 파일이 바뀜)")
    if data_hash(freeze_rows(df), X) != info["train_data_sha256"]:
        print("[04] 경고: 지금 model_input의 학습 행이 동결 때와 다르다 (정형·뉴스 파일이 바뀌었는지 확인)")

    te = df[df["month"] >= TEST_ROW]
    if te.empty:
        raise ValueError(f"[04] {TEST_ROW} 이후 행이 없다: test_panel → test_features → 03을 먼저 만든다")
    model = XGBRegressor()
    model.load_model(MODEL_FILE)
    pred = te[["month", "code", "target", "news_missing"]].assign(score=model.predict(te[X]))

    sub = pred.assign(month=(pd.PeriodIndex(pred["month"], freq="M") + 1).astype(str))  # 예측 대상 월
    sub = sub[sub["month"] <= P["test"][1]].sort_values(["month", "code"])
    sub[["month", "code", "score"]].to_csv(f"{PROC}/predictions_self_test.csv", index=False)
    print(f"[04] predictions_self_test.csv 저장: 예측 대상 월 {sub['month'].min()} ~ {sub['month'].max()}, "
          f"{len(sub):,}행 (동결 모델, 재학습 없음)")
    return pred


if __name__ == "__main__":
    do_freeze, do_final = "--freeze" in sys.argv, "--final" in sys.argv
    if do_freeze and do_final:
        raise SystemExit("[04] --freeze와 --final은 따로 돌린다: 동결 → 커밋·태그 model-freeze → --final")
    names = ["xgb", "ridge"] if "--ridge" in sys.argv else ["xgb"]
    df = prepare(load_input(f"{cfg['data_dir']}/{cfg['model_input']}"))
    df = df[df["month"] >= P["train"][0]]  # warmup 제외
    months = [m for m in sorted(df["month"].unique()) if P["valid"][0] <= m < TEST_ROW]

    cols, parts = [], []
    for i, add in enumerate(STAGES):
        lack = [c for c in add if c not in df]
        if lack:
            raise KeyError(f"[04] {i}단계 변수 {lack}가 입력에 없다 (건너뛰지 않고 멈춤)")
        cols = cols + add
        for name in names:
            parts.append(expanding_predict(df, cols, name, months).assign(stage=f"{name}/{i}"))
            print(f"[04] {name}/{i} 완료: 변수 {cols}")
    X, last = feats(df, cols), f"xgb/{len(STAGES) - 1}"

    if do_freeze:
        freeze(df, X)
    if do_final:
        parts.append(final(df, X).assign(stage=last))
    pred = pd.concat(parts, ignore_index=True)
    os.makedirs(PROC, exist_ok=True)
    pred.to_parquet(f"{PROC}/predictions.parquet", index=False)
    print(f"[04] predictions.parquet 저장: {len(pred):,}행, 단계 {pred['stage'].nunique()}개")
