"""src/의 단계를 번호 순서대로 실행한다. Quant 폴더에서 `python run_all.py`.

기본     : 03 → 06 (정형 + 뉴스 → model_input → 검증 IC → 해석)
--all    : 01 → 06 전부 (배포 데이터부터. 결과 파일이 이미 있는 단계는 건너뛴다)
--freeze : 04가 검증 IC에 더해 2002-04 ~ 2021-11 행으로 한 번 학습하고 모델·해시를 models/에 저장한다
--final  : 04가 저장된 모델로 test 행을 예측해 predictions_self_test.csv를 만든다 (재학습 없음, 동결 뒤 한 번)
옵션은 같이 쓸 수 있고, 각 단계 파일에 그대로 전달된다 (01 --rebuild, 02 --build 등)

순서: 01 배포 데이터 → panel / 02 정형 → features / 03 뉴스 합치기 → model_input / 04 학습·예측 / 05 IC / 06 해석
"""
import glob
import runpy
import sys

steps = sorted(glob.glob("src/0*.py"))  # 파일 이름 순서 = 실행 순서
if "--all" not in sys.argv:
    steps = [p for p in steps if p >= "src/03"]  # 합치기부터: 정형·뉴스 표가 바뀌어도 model_input이 따라온다
for path in steps:
    print("▶", path)
    runpy.run_path(path, run_name="__main__")
