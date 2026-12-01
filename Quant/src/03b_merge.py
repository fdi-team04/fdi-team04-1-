"""[03b] 정형(v2) + 목표가 표 합치기 → 04·06 입력   임시 파일: 예원님 합치기 코드가 올라오면 지운다

입력  data/processed/final_structured_data_v2.csv        정형 v2 (config의 structured, 02 --v2 출력)
      data/raw/Structured/tp_monthly.csv                 03 출력 (config의 tp_table: month, code, news_missing, tp_up)
출력  data/processed/model_input.csv                     (config의 model_input)
규칙(11/22 결측 규칙): month·code로 왼쪽 결합, 달은 옮기지 않는다. 표에 없는 칸(수집 안 함)은 news_missing = 1, tp_up = 0.
"""
import os

import pandas as pd
import yaml

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
DATA = cfg["data_dir"]
TP = f"{DATA}/{cfg['tp_table']}"

if __name__ == "__main__":
    s = pd.read_csv(f"{DATA}/{cfg['structured']}", dtype={"Stock_Code": str})
    s["month"], s["code"] = s["Month"].str[:7], s["Stock_Code"].str.zfill(6)  # 04는 이 두 열을 먼저 쓴다
    if os.path.exists(TP):
        tp = pd.read_csv(TP, usecols=["month", "code", "news_missing", "tp_up"], dtype={"month": str, "code": str})
        s = s.merge(tp, how="left", on=["month", "code"], validate="one_to_one")
        s = s.fillna({"news_missing": 1, "tp_up": 0}).astype({"news_missing": int, "tp_up": int})
        print(f"[03b] 목표가 표를 붙였다: 수집 대상 칸 {(s['news_missing'] == 0).mean():.1%}, tp_up = 1 {s['tp_up'].mean():.1%}")
    else:
        print(f"[03b] {TP} 없음 → 정형만 저장 (04는 정형 단계만 돈다)")
    s.to_csv(f"{DATA}/{cfg['model_input']}", index=False)
    print(f"[03b] {DATA}/{cfg['model_input']} 저장 ({len(s):,}행)")
