"""src/의 단계를 번호 순서대로 실행한다. Quant 폴더에서 `python run_all.py`.

기본    : 03b → 06 (v2 + 목표가 표 → 모델 입력 → 결과. 채점용 재현)
--all   : 01 → 06 전부 (배포 데이터부터. 이미 만든 파일이 있는 단계는 건너뛴다)
--final : test 행까지 예측하고 prediction.csv를 만든다 (test는 한 번만). --all과 같이 써도 된다

순서: 01 배포 데이터 → panel / 02 정형 v2 / 03 목표가 표 / 03b 합치기 → model_input / 04 학습·예측 / 05 IC / 06 해석
"""
import glob
import runpy
import sys

steps = sorted(glob.glob("src/0*.py"))  # 파일 이름 순서 = 실행 순서 (03_text → 03b_merge → 04 …)
if "--all" not in sys.argv:
    steps = [p for p in steps if p >= "src/03b"]  # 합치기부터: v2·목표가 표가 바뀌어도 model_input이 따라온다
for path in steps:
    print("▶", path)
    runpy.run_path(path, run_name="__main__")
