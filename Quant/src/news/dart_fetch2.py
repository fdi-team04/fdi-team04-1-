"""OpenDART 재무제표 받기 (이어받기·대기시간 제한 버전)
영섭님 dart_fetch.py를 바탕으로, 멈춤 방지(20초 제한, 재시도)와 이어받기를 추가함.
실행 (PowerShell):  $env:DART_KEY="발급받은키";  python dart_fetch2.py codes.csv
- 중간에 멈춰도 같은 명령을 다시 실행하면 dart_finstate.csv에 있는 종목은 건너뛰고 이어서 받음
- 인증키를 코드·깃·톡방에 쓰지 말 것
주의: DART 재무 API는 2015년 사업연도부터만 있음 → 2015–2021.
미래 정보 방지: 12월 결산 사업보고서는 다음 해 3월 말까지 공시 → 4월부터 사용(available_month).
"""
import os, sys, io, time, socket, contextlib
import pandas as pd, OpenDartReader

socket.setdefaulttimeout(20)          # 20초 넘게 답이 없으면 포기
OUT = "dart_finstate.csv"
dart = OpenDartReader(os.environ["DART_KEY"])
codes = pd.read_csv(sys.argv[1], dtype=str).iloc[:, 0].str.zfill(6).unique()

NEED = {"매출액": ["ifrs-full_Revenue", "ifrs_Revenue"], "매출원가": ["ifrs-full_CostOfSales", "ifrs_CostOfSales"],
        "매출총이익": ["ifrs-full_GrossProfit", "ifrs_GrossProfit"], "자산총계": ["ifrs-full_Assets", "ifrs_Assets"],
        "자본총계": ["ifrs-full_Equity", "ifrs_Equity"], "당기순이익": ["ifrs-full_ProfitLoss", "ifrs_ProfitLoss"],
        "영업활동현금흐름": ["ifrs-full_CashFlowsFromUsedInOperatingActivities", "ifrs_CashFlowsFromUsedInOperatingActivities"]}

def call(c, y, div):
    """한 번 요청. 실패하면 최대 3번 시도. 라이브러리의 '조회된 데이타가 없습니다' 출력은 숨김."""
    for _ in range(3):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return dart.finstate_all(c, y, reprt_code="11011", fs_div=div)
        except Exception:
            time.sleep(1)
    return None

# 이어받기: 이미 받은 종목은 건너뜀
if os.path.exists(OUT):
    old = pd.read_csv(OUT, dtype={"code": str})
    rows = old.to_dict("records")
    done = set(old["code"])
    print(f"이어받기: 이미 {len(done)}개 종목 있음")
else:
    rows, done = [], set()

t0 = time.time()
todo = [c for c in codes if c not in done]
for i, c in enumerate(todo, 1):
    for y in range(2015, 2022):
        fs = call(c, y, "CFS")
        if fs is None or len(fs) == 0:
            fs = call(c, y, "OFS")
        r = {"code": c, "year": y, "available_month": f"{y+1}-04"}
        if fs is not None and len(fs):
            for k, ids in NEED.items():
                v = fs[fs.account_id.isin(ids)].thstrm_amount
                nums = pd.to_numeric(v.astype(str).str.replace(",", ""), errors="coerce").dropna()
                r[k] = nums.iloc[0] if len(nums) else None   # 숫자가 없으면 빈칸
        rows.append(r)
        time.sleep(0.15)
    if i % 10 == 0:
        pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"{len(done)+i}/{len(codes)} 종목 완료 ({(time.time()-t0)/60:.1f}분 경과)", flush=True)

pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
print("저장 완료:", OUT)
