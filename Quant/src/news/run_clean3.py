"""
cf. articles_clean_100.csv 은 이미 이 코드로 처리가 된 코드임. 

기사 정리(메모리 절약판): 엑셀을 한 파일씩 읽으면서 바로 걸러서, 기사가 1,000만 건이 넘어도 메모리가 모자라지 않게 한다.
사용법:  python run_clean3.py 기사폴더 [출력폴더]   (run_clean2 의 개선판: 파일 하나가 깨져도 멈추지 않고, 250개마다 중간 저장해서 끊겨도 이어서 가능)
  파일마다 ① 분석제외·날짜 없음 제거 ② 제목에 회사 이름(옛 이름 포함)이 있는 기사만 남김 ③ 중복(제목+언론사+일자) 제거
  를 하고, 남은 기사를 출력폴더의 deduped_names.pkl 에 저장한다.
  회사 목록의 기간(first_month, last_month)만 고친 뒤 다시 돌리면 이 파일을 읽어서 빨리 끝난다(엑셀을 안 읽는다).
  회사 목록에 새 이름을 넣었다면 deduped_names.pkl 을 지우고 다시 돌린다.
  정리 함수는 같은 폴더의 news_clean.py, 매칭 보정은 아영_정리보정.py(+ match_rules.py)로 train(2001~2021)과 같은 방식이다.
  회사 목록은 Quant/tables/company_list.csv(12/4 최종본)를 쓴다. 2022 이후 기사는 COMPANY_LIST=tables/company_list_최종.csv
  다른 회사 목록을 쓰려면 환경변수 COMPANY_LIST=경로
주의: 결과 파일에는 기사 제목·본문이 들어 있으니 깃에 올리지 말고 드라이브에만 둔다.
월말 기준일은 '마지막 평일'로 계산한다 (동결 규칙, 영섭_테마스크리닝.py와 같음)."""
import sys, os, re, gc, glob, warnings
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import news_clean as m  # noqa: E402  정리 함수 (예전 03_text_features.py)
import 아영_정리보정 as fix  # noqa: E402  train과 같은 매칭: 이름 사용 기간 + match_rules v2 후처리

raw_dir = os.path.abspath(sys.argv[1])
out = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out")
os.makedirs(out, exist_ok=True)
company_list = os.environ.get("COMPANY_LIST", os.path.join(here, "..", "..", "tables", "company_list.csv"))
nd = fix.to_name_dict(company_list)  # 이름마다 name_first~name_last (비면 상장 기간). load_name_dict는 상장 기간만 봐서 지주사 분할 이름이 모호 기사로 빠짐

COLS = {"일자": "date", "언론사": "outlet", "제목": "title", "본문": "body", "분석제외 여부": "excluded_flag"}


BODY_MAX = int(os.environ.get("BODY_MAX", "300"))   # 본문은 앞 300자만 보관(메모리 절약). 전체 본문은 드라이브 원본 엑셀에 있음
CHUNK = int(os.environ.get("CHUNK","250"))                                          # 250개 파일마다 중간 저장(꺼져도 이어서 가능)


_G = {}


def _work(f):
    try:
        return f, read_one(f, _G["pat"], _G["engine"]), None
    except Exception as e:
        return f, (None, 0), repr(e)[:150]


def read_one(f, pat, engine):
    d = pd.read_excel(f, usecols=lambda c: c in COLS, engine=engine).rename(columns=COLS)
    if "title" not in d.columns or "date" not in d.columns:
        return None, 0
    for c in COLS.values():
        if c not in d.columns:
            d[c] = pd.NA
    n = len(d)
    d["date"] = pd.to_datetime(d["date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    flag = d["excluded_flag"].fillna("").astype(str)
    d = d[(~flag.str.contains("중복|예외")) & d["date"].notna()]
    t = d["title"].fillna("").astype(str).str.replace("車", "차")
    has = t.str.contains(pat)
    d = d[has].copy(); d["title"] = t[has]
    d["body"] = d["body"].fillna("").astype(str).str.slice(0, BODY_MAX).str.replace("車", "차")
    return d[["date", "outlet", "title", "body"]], n


def stream_load(raw_dir, nd):
    names = sorted({n.strip().replace("車", "차") for v in nd.values() for (n, _, _) in v
                    if isinstance(n, str) and len(n.strip()) >= 2}, key=len, reverse=True)
    pat = re.compile("|".join(re.escape(n) for n in names))
    try:
        import python_calamine  # noqa: F401
        engine = "calamine"
    except ImportError:
        engine = None
        print("[주의] python-calamine 이 없어서 느린 방식으로 읽어요. !pip install python-calamine 을 먼저 하세요", flush=True)
    files = sorted(glob.glob(os.path.join(raw_dir, "*.xlsx")))
    import multiprocessing as mp
    _G["pat"], _G["engine"] = pat, engine
    pool = mp.get_context("fork").Pool(max(1, min(os.cpu_count() or 1, int(os.environ.get("WORKERS", "2")))))
    pdir = f"{out}/parts"; os.makedirs(pdir, exist_ok=True)
    n_read = 0; failed = []; skipped = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ci in range(0, len(files), CHUNK):
            pf = f"{pdir}/part_{ci // CHUNK:04d}_of_{len(files)}.pkl"
            if os.path.exists(pf):
                print(f"[stream] 파일 {ci + 1}~{min(ci + CHUNK, len(files))}: 저장된 중간 결과 사용", flush=True)
                continue
            parts = []
            batch = files[ci:ci + CHUNK]
            for k, (f, res, err) in enumerate(pool.imap(_work, batch, chunksize=2), ci + 1):
                d, n = res
                if err:
                    failed.append((os.path.basename(f), err)); print("  (읽기 실패, 건너뜀):", os.path.basename(f), err[:100], flush=True); continue
                if d is None:
                    skipped.append(os.path.basename(f)); print("  (기사 열이 없어 건너뜀):", os.path.basename(f), flush=True); continue
                n_read += n; parts.append(d)
                if k % 25 == 0 or k == len(files):
                    print(f"[stream] {k}/{len(files)} 파일 / 이 실행에서 읽음 {n_read:,}", flush=True)
            pd.concat(parts, ignore_index=True).to_pickle(pf) if parts else pd.DataFrame(columns=["date", "outlet", "title", "body"]).to_pickle(pf)
            del parts; gc.collect()
    pool.close(); pool.join()
    if failed or skipped:
        with open(f"{out}/skipped_files.txt", "w", encoding="utf-8") as fh:
            fh.write("기사 열 없음:\n" + "\n".join(skipped) + "\n\n읽기 실패:\n" + "\n".join(f"{a}\t{b}" for a, b in failed))
        print(f"[stream] 건너뛴 파일 {len(skipped)}개 / 읽기 실패 {len(failed)}개 → {out}/skipped_files.txt", flush=True)
    df = pd.concat([pd.read_pickle(p) for p in sorted(glob.glob(f"{pdir}/part_*_of_{len(files)}.pkl"))], ignore_index=True)
    before = len(df)
    df = df.drop_duplicates(["title", "outlet", "date"]).reset_index(drop=True)
    print(f"[stream] 합친 기사 {before:,} → 중복 제거 후 {len(df):,}", flush=True)
    return df


pk = f"{out}/deduped_names.pkl"
if os.path.exists(pk):
    print("[run_clean2] 저장된 deduped_names.pkl 을 읽어요(엑셀 읽기 건너뜀)", flush=True)
    dd = pd.read_pickle(pk)
else:
    dd = stream_load(raw_dir, nd)
    dd.to_pickle(pk)
    print("[run_clean2] deduped_names.pkl 저장", flush=True)
cl = m.clean_news(dd, nd, already_deduped=True); del dd; gc.collect()
cl = fix.postfilter(cl, company_list)  # match_rules v2가 그 회사 기사로 인정한 것만 (SK텔→SK, '-SK증권' 꼬리표 등 제거)
print("정리 후 기사:", len(cl))
d = pd.to_datetime(cl["date"])
td = pd.bdate_range(d.min() - pd.offsets.MonthBegin(1), d.max() + pd.offsets.MonthEnd(1))
am = m.assign_month(cl, td)
am.to_csv(f"{out}/articles_clean.csv", index=False, encoding="utf-8-sig")
cnt = am.groupby(["code", "month"]).size().rename("n_articles").reset_index()
cnt.to_csv(f"{out}/article_counts_code_month.csv", index=False, encoding="utf-8-sig")
tot = cnt.groupby("code").n_articles.sum().sort_values(ascending=False)
print("기사가 붙은 종목 수:", cnt.code.nunique()); print(tot.head(10).to_string())
print("저장:", f"{out}/articles_clean.csv", f"{out}/article_counts_code_month.csv")
