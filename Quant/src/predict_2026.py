"""2026 예측: build_dataset_2026.py 출력 → 동결 모델 → predictions.csv (재학습 없음)

Quant 폴더에서 python src/predict_2026.py
(Docker: 저장소 맨 위에서 docker compose run --rm pipeline python src/predict_2026.py)

입력  data/processed/model_input_raw_2026.parquet  (build_dataset_2026.py 출력, 변수 월 2025-12 ~ 2026-05)
      models/xgb_freeze.json, freeze_info.json      (04 --freeze 동결 모델)
출력  data/processed/predictions.csv               (month = 예측 대상 월 2026-01 ~ 06, code, score)

입력 준비는 04의 prepare()·feats()를 그대로 쓴다 (그달 순위, 결측 0.5, 결측 표시 5개) → --final과 같은 규칙.
이름이 0으로 시작하지 않아 run_all.py에는 들어가지 않는다.
"""
import importlib
import json

import pandas as pd
from xgboost import XGBRegressor

m = importlib.import_module("04_model")  # 04가 config.yaml을 읽으므로 Quant 폴더에서 실행한다
INPUT, OUTPUT = f"{m.PROC}/model_input_raw_2026.parquet", f"{m.PROC}/predictions.csv"


def main():
    if m.cfg.get("test_refit") != "none":
        raise ValueError("[2026] config test_refit이 none이 아니다 (동결 규칙: 재학습 없음)")
    raw = m.load_input(INPUT)
    df = m.prepare(raw)
    X = m.feats(df, sum(m.STAGES, []))

    # 04 --final과 같은 확인: 입력 열, 모델 파일 해시
    info = json.loads(m.INFO_FILE.read_text(encoding="utf-8"))
    if X != info["features"]:
        raise ValueError(f"[2026] 동결 모델의 입력 열이 지금 코드와 다르다:\n  동결 {info['features']}\n  지금 {X}")
    if m.file_hash(m.MODEL_FILE) != info["model_sha256"]:
        raise ValueError(f"[2026] {m.MODEL_FILE} 해시가 freeze_info.json과 다르다 (동결 뒤 모델 파일이 바뀜)")

    model = XGBRegressor()
    model.load_model(m.MODEL_FILE)
    sub = df.assign(month=(pd.PeriodIndex(df["month"], freq="M") + 1).astype(str),  # 예측 대상 월
                    score=model.predict(df[X]))
    if sub.duplicated(["month", "code"]).any():
        raise ValueError("[2026] 예측 대상 월·종목 중복")
    sub.sort_values(["month", "code"])[["month", "code", "score"]].to_csv(OUTPUT, index=False)
    print(f"[2026] {OUTPUT} 저장: 예측 대상 월 {sub['month'].min()} ~ {sub['month'].max()}, "
          f"{len(sub):,}행 (동결 모델, 재학습 없음)")

    # 보고서용 점검: 월별 종목 수, tp_up = 1 종목 수, 모델 변수 11개의 결측률(0.5로 채운 칸 비율)
    g = sub.groupby("month")
    print(pd.DataFrame({"종목 수": g.size(), "tp_up=1": g["tp_up"].sum(),
                        "결측률": raw[list(m.FEATS.values())].isna().mean(axis=1).groupby(sub["month"]).mean().round(4)}))


if __name__ == "__main__":
    main()
s