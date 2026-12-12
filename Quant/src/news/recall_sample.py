"""재현율 측정: 키워드(tp_up 규칙)가 놓친 '목표가 상향' 기사 비율을 어림한다.
사용 (PowerShell, 이 파일과 articles_clean.csv가 있는 폴더에서):
  1) 표본 뽑기   python recall_sample.py sample articles_clean.csv
       → 판정용_표본.csv (사람이 읽고 O/X/? 적는 파일), 표본_정보.json (비밀 열쇠: 판정이 끝날 때까지 안 봄)
  2) 두 사람이 따로 '판정_아영', '판정_예원' 열에 O(목표가 상향 기사) / X(아님) / ?(애매)를 적는다
  3) 계산하기   python recall_sample.py estimate 판정용_표본.csv 표본_정보.json
     (두 사람이 파일을 따로 채웠다면: python recall_sample.py estimate 아영파일.csv 표본_정보.json 예원파일.csv
      → 아영파일의 '판정_아영' 열과 예원파일의 '판정_예원' 열을 id로 맞춰서 합쳐 계산)
주의: 이 파일들에는 기사 제목이 들어 있다. 드라이브에만 두고 깃·톡방에 올리지 않는다.
방법: 키워드에 걸리지 않은 기사를 두 층으로 나눠 뽑는다.
  - 단서층: 목표·투자의견·상향 같은 단서 낱말이 제목에 있는 기사 (놓쳤을 가능성이 큰 곳)
  - 무단서층: 단서 낱말이 전혀 없는 기사 (놓침이 거의 없는지 확인)
  층별로 '진짜 목표가 상향 기사' 비율을 재서 전체 놓친 기사 수를 어림하고, 재현율 = 잡은 것 ÷ (잡은 것 + 놓친 것)."""
import sys, json, math, re
import pandas as pd

KEYWORDS = ["목표가↑", "목표가 상향", "목표주가 상향", "목표주가↑", "투자의견 상향", "매수로 상향"]   # tp_up 규칙 (영섭 코드)
CUES = ["목표", "투자의견", "상향", "올려", "높여", "상승여력", "적정주가", "눈높이", "↑"]
N_CUE, N_NOCUE, SEED = 200, 100, 42


def title_col(df):
    for c in ("title", "제목"):
        if c in df.columns:
            return c
    raise SystemExit("제목 열(title)을 찾지 못했어요. 열 이름: " + ", ".join(df.columns))


def sample(path):
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    tc = title_col(df)
    t = df[tc].fillna("")
    hit = t.apply(lambda x: any(k in x for k in KEYWORDS))
    cue = t.apply(lambda x: any(k in x for k in CUES))
    pools = {"hit": df[hit], "cue": df[~hit & cue], "nocue": df[~hit & ~cue]}
    take = {"cue": pools["cue"].sample(min(N_CUE, len(pools["cue"])), random_state=SEED),
            "nocue": pools["nocue"].sample(min(N_NOCUE, len(pools["nocue"])), random_state=SEED)}
    rows = []
    for k, d in take.items():
        for idx, r in d.iterrows():
            rows.append({"층": k, "행": idx, tc: r[tc]})
    s = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)   # 섞어서 층이 안 보이게
    s.insert(0, "id", range(1, len(s) + 1))
    key = {"N_hit": int(len(pools["hit"])), "N_cue": int(len(pools["cue"])), "N_nocue": int(len(pools["nocue"])),
           "strata": dict(zip(s["id"].astype(str), s["층"])), "title_col": tc, "seed": SEED}
    s[["id", tc]].assign(판정_아영="", 판정_예원="").to_csv("판정용_표본.csv", index=False, encoding="utf-8-sig")
    json.dump(key, open("표본_정보.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"키워드에 걸린 기사 {key['N_hit']:,} / 안 걸린 기사 중 단서층 {key['N_cue']:,}, 무단서층 {key['N_nocue']:,}")
    print(f"표본 {len(s)}건 → 판정용_표본.csv (두 사람이 O/X/? 적기)")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def estimate(path, keypath, path2=None):
    s = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    if path2:
        o = pd.read_csv(path2, dtype=str, encoding="utf-8-sig").fillna("")[["id", "판정_예원"]]
        s = s.drop(columns=["판정_예원"]).merge(o, on="id", how="left").fillna("")
    key = json.load(open(keypath, encoding="utf-8"))
    s["층"] = s["id"].map(key["strata"])
    a, b = s["판정_아영"].str.strip().str.upper(), s["판정_예원"].str.strip().str.upper()
    ok = a.isin(list("OX?")) & b.isin(list("OX?"))
    if not ok.all():
        print(f"[주의] 판정이 비어 있거나 O/X/?가 아닌 줄 {int((~ok).sum())}개 → 빼고 계산해요"); s, a, b = s[ok], a[ok], b[ok]
    agree = (a == b).mean()
    print(f"두 사람 일치율 {agree:.0%} ({int((a == b).sum())}/{len(s)})")
    # 두 사람이 다르거나 ?가 있으면: 낙관(?와 불일치를 X) / 비관(?와 불일치를 O) 두 가지로 계산
    low = ((a == "O") & (b == "O"))
    high = ((a == "O") | (b == "O") | (a == "?") | (b == "?"))
    N = {"cue": key["N_cue"], "nocue": key["N_nocue"]}
    res = {}
    for name, flag in (("두 사람 모두 O (최소)", low), ("한 명이라도 O 또는 ? (최대)", high)):
        miss = 0.0; lines = []
        for st in ("cue", "nocue"):
            m = s["층"] == st; n = int(m.sum()); k = int(flag[m].sum())
            miss += N[st] * k / n if n else 0
            lo, hi = wilson(k, n); lines.append(f"  {st}: 표본 {n}건 중 {k}건 ({k / max(n, 1):.1%}, 95% 범위 {lo:.1%}~{hi:.1%})")
        res[name] = (miss, lines)
    for prec in (1.0, 0.94):
        hits_true = key["N_hit"] * prec
        print(f"\n[키워드 정밀도 {prec:.0%} 가정] 키워드가 잡은 진짜 상향 기사 약 {hits_true:,.0f}건")
        for name, (miss, lines) in res.items():
            print(f" {name}: 놓친 기사 약 {miss:,.0f}건 → 재현율 약 {hits_true / (hits_true + miss):.1%}")
    print("\n층별 결과(참고):")
    for name, (miss, lines) in res.items():
        print(" " + name); print("\n".join(lines))
    print("\n보고서에는 '최소~최대 범위'로 적고, 표본 크기(단서층 200·무단서층 100)와 기사 단위 값이라는 점을 함께 쓴다.")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "sample":
        sample(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "estimate":
        estimate(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        print(__doc__)
