"""[비교 모델] LightGBM·랜덤포레스트를 동결 XGBoost와 같은 입력·규칙으로 한 번 돌려 IC를 비교한다 (동결 문서 7절)

실행  Quant 폴더에서 한 번: python src/compare_models.py
      Docker: docker compose run --rm pipeline python src/compare_models.py
      파일 이름이 0으로 시작하지 않으므로 run_all.py는 이 파일을 돌리지 않는다.
입력  data/processed/model_input.parquet (--final 때와 같은 03 출력), models/xgb_freeze.json (읽기만)
출력  data/processed/compare_predictions.parquet, compare_ic_summary.csv, compare_ic_by_year.csv

동결 파일(04·05·config.yaml·models/)은 고치지 않고 함수만 불러 쓴다. predictions_self_test.csv도 건드리지 않는다.
규칙은 XGBoost와 같다: 입력 = 최종 단계 18열, y = 월별 정답 순위
  valid: 04 expanding_predict와 같음 (매년 1월 재학습, 2011-01 ~ 2021-11 행)
  test : 2002-04 ~ 2021-11 행으로 한 번 학습 → test 행 예측 (재학습 없음). xgb는 동결 모델을 그대로 쓴다.
xgb/5 줄이 ic_summary.csv와 같아야(valid 0.0971, test 0.1309) 같은 조건의 비교다.
"""
import importlib.util
import json
import os

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


def load(name: str):
    """src/의 숫자로 시작하는 파일을 모듈로 읽는다 (06과 같은 방법)"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m04, m05 = load("04_model"), load("05_evaluate")
SEED, KEEP = m04.cfg["seed"], ["month", "code", "target", "news_missing"]

# 동결 문서 7절의 설정을 그대로 옮긴다. test 결과를 본 뒤에는 바꾸지 않는다.
MODELS = {
    "xgb": lambda: m04.make_model("xgb"),  # 동결 설정 그대로 (valid 재학습용)
    "lgbm": lambda: LGBMRegressor(n_estimators=300, max_depth=4, num_leaves=15, learning_rate=0.05,
                                  subsample=0.8, subsample_freq=1,  # subsample은 freq가 0이면 꺼져 있다
                                  random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1),
    "rf": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=100, max_features=1 / 3,
                                        n_jobs=-1, random_state=SEED),
}


def valid_predict(df: pd.DataFrame, X: list[str], make, months: list[str]) -> pd.DataFrame:
    """04 expanding_predict와 같은 규칙: Y년 행 ← 학습 시작 ~ (Y−1)년 11월 행으로 학습한 모델. 모델만 make()로 만든다."""
    train = df.assign(y=m04.rank_target(df)).dropna(subset=["y"])
    te = df[df["month"].isin(months)]
    out = []
    for year, g in te.groupby(te["month"].str[:4]):
        tr = train[train["month"] <= f"{int(year) - 1}-11"]
        out.append(g[KEEP].assign(score=make().fit(tr[X], tr["y"]).predict(g[X])))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    df = m04.prepare(m04.load_input(f"{m04.cfg['data_dir']}/{m04.cfg['model_input']}"))
    df = df[df["month"] >= m04.P["train"][0]]  # warmup 제외 (04와 같음)
    X, stage = m04.feats(df, sum(m04.STAGES, [])), f"/{len(m04.STAGES) - 1}"  # 최종 단계 18열
    info = json.loads(m04.INFO_FILE.read_text(encoding="utf-8"))
    if X != info["features"] or m04.file_hash(m04.MODEL_FILE) != info["model_sha256"]:
        raise ValueError("[비교] 입력 열 또는 동결 모델 파일이 freeze_info.json과 다르다")
    months = [m for m in sorted(df["month"].unique()) if m04.P["valid"][0] <= m < m04.TEST_ROW]
    tr, te = m04.freeze_rows(df), df[df["month"] >= m04.TEST_ROW]
    if m04.data_hash(tr, X) != info["train_data_sha256"]:
        print("[비교] 경고: 학습 행이 동결 때와 다르다 (드라이브 features.parquet를 쓰는지 확인)")

    frozen = XGBRegressor()
    frozen.load_model(m04.MODEL_FILE)
    parts = []
    for name, make in MODELS.items():
        model = frozen if name == "xgb" else make().fit(tr[X], tr["y"])
        parts += [valid_predict(df, X, make, months).assign(stage=name + stage),
                  te[KEEP].assign(score=model.predict(te[X]), stage=name + stage)]
        print(f"[비교] {name} 완료")

    path = f"{m04.PROC}/compare_predictions.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(path, index=False)
    ic = m05.monthly_ic(m05.load_predictions(path))  # 05와 같은 IC 계산 (전체·상위 200, valid·test)
    summary = m05.ic_summary(ic)
    summary.to_csv(f"{m04.PROC}/compare_ic_summary.csv", index=False, encoding="utf-8")
    m05.ic_by_year(ic).to_csv(f"{m04.PROC}/compare_ic_by_year.csv", index=False, encoding="utf-8")
    print(summary.round(4).to_string(index=False))