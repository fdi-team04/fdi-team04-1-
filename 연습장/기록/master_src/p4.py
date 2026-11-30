from common import *
P = []
P.append(H2("4부. 팀원별 과업: 한 것 · 남은 것 · 어떻게", pb=True))
def person(name, role, done, todo, how):
    return f'''<h3>{name} — {role}</h3><table><tr><th style="width:50%">한 것</th><th>남은 것 (마감)</th></tr><tr><td><ul>{"".join(f"<li>{d}</li>" for d in done)}</ul></td><td><ul>{"".join(f"<li>{t}</li>" for t in todo)}</ul></td></tr></table><div class="ex"><b>어떻게 하면 되나</b><br>{how}</div>'''
P.append(person("영섭", "PM · 판정·이론·문서 총괄",
 ["정형 9개 단계별 실험, H1·H2 판정, SHAP·롤링 비교", "뉴스 감성 129만 건·ESG 규칙(v1.2)·분석", "논란형·테마 12개 판정 → 목표가 상향 발견", "전체 모델 실험, 새 H4, 규모별, 키워드 vs 임베딩", "이론 근거 논문 11편, 재현성 계획", "모델 5개 비교, 정형 피처 14개·외부 8개 판정, 순지표", "tp_up 생성 코드 정리, 수집 대상 목록(2022), 판정 기준 커밋", "브리핑·해설서·계획서 전부"],
 ["2023–2026 수집 대상 목록 (예원 시총 파일 받으면, ~12/1)", "모형 확정 내용 정리, 동결 커밋 확인 (~12/2)", "보고서 총괄: 이론·가설·변경 이력·결과·한계 (~12/9)", "발표 덱, 발표자 배정, 예상 질문집 (~12/12)", "개인 기여 확인서 (12/13)"],
 "수집 대상: 연습장/news/영섭_수집대상만들기.py --cap (test 시총 파일) --years 2023 2024 2025 2026.<br>보고서: 변경 이력표(3부 순서 그대로) + 변수별 이론 표(2부·3부) + 판정 기준 표 + 결과 표(부록 숫자표). 발표: 질문 → 시도한 가설 → 판정 기준 → 목표가 상향 → 최종 모델·테스트 IC → 재현·누수 차단 → 한계."))
P.append(person("이안", "코드 통합 · 모델 · 예측",
 ["Docker 환경, run_all.py, 팀 코드 01~06 구조", "03 뉴스 변수 코드 정리", "키워드 vs 임베딩 원인 분석 문서", "01~06 통합·파일 이름 통일 PR 진행", "2022년 이후 뉴스 수집 진행"],
 ["01~06 통합 머지 (~12/1)", "고정 모형 학습 + 동결 커밋(태그 model-freeze) (~12/2)", "2022–2026 tp_up 생성 (~12/2)", "predictions_self_test.csv 한 번 생성, 평균 IC (~12/4)", "2026 데이터로 predictions.csv (~12/6)", "실행 진입점·환경 파일, 보고서 모델·코드 섹션"],
 "고정 모형: config.yaml의 test_refit을 '고정'으로, 학습 2001–2021, seed 42, XGB(300, 깊이 4, 0.05, 0.8), 변수 12개. 학습한 모델 파일을 저장하고 커밋 → 그 뒤에만 테스트 예측. 2022+ tp_up: 같은 키워드·같은 월 배정·수집 대상 목록(영섭)으로 영섭_테마스크리닝.py → 영섭_목표가변수만들기.py."))
P.append(person("예원", "정형 데이터 · 이론 근거표",
 ["정형 데이터셋 구축(배포 + pykrx), 누수 점검 후 v2", "합친 최종 데이터(정형+뉴스+결측), revised 버전(새 변수 2개)", "정형 데이터 브리핑 자료", "KRX 로그인 pykrx로 업종 2001–2020 + 시총, OpenDART 업종", "재현율 300건 판정", "01·02 통합 PR"],
 ["test 배포 데이터 시총 파일 공유 (~12/1)", "2026년 1~5월 정형 데이터 수집: 가격·주식 수·시총·PBR·개인/외국인 순매수 (~12/5)", "변수별 이론 근거표 (변동성 = 저변동성 효과, 고유변동성·6개월 모멘텀 추가)", "데이터 사전, 보고서 정형 데이터 섹션"],
 "2026 정형: 같은 노트북 방식(pykrx + KRX 로그인)으로 월말 날짜마다 한 번씩 호출, 요청 사이 2~3초 쉬기. 2025년 12월까지와 같은 계산식으로 변수를 만들고, 수집일·출처를 data_manifest에."))
P.append(person("아영", "뉴스 데이터 · 기록 · README",
 ["빅카인즈 162만 건 수집, 정리 코드(run_clean3, 기간표)", "결측 처리 기준 문서", "뉴스 정리 이력표(1128)", "목표가·실적 50건 판정", "DART 재무제표 수집", "재현율 측정 설계·판정(59~76%)", "README 초안 PR, 숫자 점검", "기말 예측 파일 구조 정리"],
 ["README 확정: 명령 한 줄 실행, 2025·2026 확장 방법, 한계 (~12/7)", "data_manifest.csv (이력표 기반) (~12/7)", "2022년 이후 기간표(신규 상장·사명 변경), 2022+ 기사 정리 (~12/2)", "빅카인즈 재수집 절차 문서", "최종 숫자 대조 (보고서 ↔ 코드) (~12/12)"],
 "data_manifest.csv 칸: 파일명, 출처, 수집일, 기간, 이용 가능 시점, 처리 단계, 담당. 재수집 절차: 빅카인즈 검색 조건(회사명 목록, 기간, 매체), 받은 날짜·건수, 정리 코드 이름과 실행 순서."))
P.append(ONE("영섭 = 판정·이론·문서, 이안 = 코드·모델·예측, 예원 = 정형 데이터·근거표, 아영 = 뉴스 데이터·기록·README."))

P.append(H2("5부. 파일 지도: 이 파일은 뭐야?", pb=True))
P.append(H3("5-1. GitHub 저장소 (fdi-team04/fdi-team04-1-)"))
P.append('''<table><tr><th style="width:34%">위치</th><th>뭐야</th></tr>
<tr><td>main 브랜치</td><td>팀 공용 최종 코드</td></tr>
<tr><td>Quant/config.yaml</td><td>공통 설정: 기간(train·valid·test), seed 42, XGBoost 설정, test_refit(→ 고정으로)</td></tr>
<tr><td>Quant/run_all.py</td><td>실행 진입점: src/01~06을 순서대로</td></tr>
<tr><td>Quant/src/01_load_clean.py</td><td>배포 데이터 불러오기·정리 (wide → long)</td></tr>
<tr><td>Quant/src/02_features.py</td><td>정형 변수 계산, pykrx 수집 함수(PBR·투자자·업종)</td></tr>
<tr><td>Quant/src/03_text_features.py, run_clean3.py</td><td>뉴스 정리와 뉴스 변수</td></tr>
<tr><td>Quant/src/04_model.py</td><td>XGBoost·FM</td></tr>
<tr><td>Quant/src/05_evaluate.py</td><td>IC 평가</td></tr>
<tr><td>Quant/src/06_explain.py</td><td>SHAP 해석</td></tr>
<tr><td>Dockerfile, requirements.txt, docker-compose.yml</td><td>환경 고정 (재현성)</td></tr>
<tr><td>01-02-merge-test 브랜치</td><td>예원 01·02 통합 PR</td></tr>
<tr><td>claude/gracious-fermat-5vr5w2 브랜치 / 연습장/</td><td>영섭 분석 작업 전부 (아래)</td></tr></table>''')
P.append(H3("5-2. 연습장/ (영섭 작업 폴더)"))
P.append('''<table><tr><th style="width:30%">폴더</th><th>뭐가 있나</th></tr>
<tr><td>news/</td><td>뉴스 규칙·스크립트: theme_rules.py(키워드), 영섭_테마스크리닝.py, 영섭_목표가변수만들기.py, 영섭_수집대상만들기.py, esg_rules.py, 50건 추출 스크립트</td></tr>
<tr><td>yw_run/</td><td>분석 코드: step*(정형), tp_*(목표가), model_compare_yw(모델 5개), feat_*(정형 피처), ext_*(외부 피처), tp_net(순지표), tp_fm_final(기준값)</td></tr>
<tr><td>out/</td><td>입력·변수 파일: 목표가상향_변수_합치기용.csv(최종 tp_up), 설명.md, 수집대상_2022_상위200.csv</td></tr>
<tr><td>out_yw/</td><td>결과 표: stage_ic, tp_fullmodel, model_compare, feat_screen·robust·bundle·half, ext_screen·robust, tp_net</td></tr>
<tr><td>기록/</td><td>판정 기준(.md, 커밋 시각이 증거), 피드백 정리, 브리핑·해설서, 계획서, 이 총정리서</td></tr>
<tr><td>data_fetch/</td><td>dart_fetch.py, KRX 수동 다운로드 안내</td></tr>
<tr><td>해설서/</td><td>11/18 발표 해설, 데이터 파일 지도</td></tr></table>''')
P.append(H3("5-3. 구글 드라이브"))
P.append('''<table><tr><th style="width:30%">폴더·파일</th><th>뭐야</th></tr>
<tr><td>배포 데이터/</td><td>교수님 데이터(warmup 2000, train 2001–2021, test 2022–2025) 설명</td></tr>
<tr><td>최종 데이터/</td><td>final_data_with_news_v1·v2·revised(최신: 새 변수 2개, 누수 처리), 최종 데이터 설명.txt</td></tr>
<tr><td>외부데이터/DART/</td><td>dart_finstate.csv(재무), dart_업종.csv</td></tr>
<tr><td>외부데이터/KRX/</td><td>krx_업종_2001~2020.csv(업종+시총), collect_industry.ipynb</td></tr>
<tr><td>외부데이터/재현율/</td><td>재현율 판정 표본 300건</td></tr>
<tr><td>뉴스_정리_이력표_1128.xlsx</td><td>수집·처리 단계별 날짜·숫자·담당</td></tr></table>''')
P.append('<p class="note">빅카인즈 기사 원문·제목은 깃·톡방·드라이브 공개 폴더에 올리지 않는다(재배포 제한). API 키·로그인 정보도 마찬가지.</p>')
