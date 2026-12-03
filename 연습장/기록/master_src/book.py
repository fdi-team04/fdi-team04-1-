import re, os, html as H, sys
sys.path.insert(0, os.path.dirname(__file__))
import p1, p3, p4, p6, p7, p8, chat
B = "/home/user/fdi-team04-1-/연습장"
def md2html(t):
    out, lines, i = [], t.split("\n"), 0
    inl = lambda s: re.sub(r"`([^`]+)`", r"<code>\1</code>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", H.escape(s, quote=False)))
    while i < len(lines):
        l = lines[i]
        if l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells if c): rows.append(cells)
                i += 1
            out.append("<table>" + "".join("<tr>" + "".join((f"<th>{inl(c)}</th>" if k == 0 else f"<td>{inl(c)}</td>") for c in r) + "</tr>" for k, r in enumerate(rows)) + "</table>"); continue
        m = re.match(r"^(#{1,4})\s+(.*)", l)
        if m: out.append(f"<h{len(m.group(1))+1}>{inl(m.group(2))}</h{len(m.group(1))+1}>")
        elif re.match(r"^\s*[-*]\s+", l):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]): items.append(inl(re.sub(r"^\s*[-*]\s+", "", lines[i]))); i += 1
            out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"); continue
        elif re.match(r"^\s*\d+\.\s+", l):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]): items.append(inl(re.sub(r"^\s*\d+\.\s+", "", lines[i]))); i += 1
            out.append("<ol>" + "".join(f"<li>{x}</li>" for x in items) + "</ol>"); continue
        elif l.startswith(">"): out.append(f'<div class="ex">{inl(l.lstrip("> "))}</div>')
        elif l.strip(): out.append(f"<p>{inl(l)}</p>")
        i += 1
    return "\n".join(out)
def scope_css(css, sid):
    css = re.sub(r"@font-face\s*{[^}]*}", "", css); css = re.sub(r"@page\s*{[^}]*}", "", css)
    def fix(m):
        sels = []
        for s in m.group(1).split(","):
            s = s.strip()
            if not s: continue
            if s in ("body", "html"): sels.append(f"#{sid}")
            else: sels.append(f"#{sid} {s}")
        return ",".join(sels) + "{" + m.group(2) + "}"
    css = re.sub(r"([^{}@]+)\{([^{}]*)\}", fix, css)
    return css
def embed(path, sid):
    src = os.path.join(B, path); d = os.path.dirname(src)
    if path.endswith(".md"):
        body = md2html(open(src, encoding="utf-8").read()); css = ""
        body = re.sub(r"<h2>.*?</h2>", "", body, count=1)   # 첫 제목은 장 제목으로 대체
    else:
        s = open(src, encoding="utf-8").read()
        css = "\n".join(re.findall(r"<style[^>]*>(.*?)</style>", s, re.S))
        body = s.split("<body", 1)[1].split(">", 1)[1].rsplit("</body>", 1)[0] if "<body" in s else s
        body = re.sub(r'<div class="top">.*?</div>', "", body, count=1, flags=re.S)
        body = re.sub(r"<h1[^>]*>.*?</h1>", "", body, count=1, flags=re.S)
        body = re.sub(r"<script.*?</script>", "", body, flags=re.S)
    for a, b in [("h4", "h5"), ("h3", "h4"), ("h2", "h3")]:
        body = re.sub(rf"<(/?){a}([ >])", rf"<\1{b}\2", body)
    body = re.sub(r'class="pb"', 'class=""', body)
    def img(m):
        p = m.group(1)
        if p.startswith(("http", "data:", "file:", "/")): return m.group(0)
        full = os.path.normpath(os.path.join(d, p))
        return f'src="file://{full}"'
    body = re.sub(r'src="([^"]+)"', img, body)
    return f'<style>{scope_css(css, sid)}</style><div id="{sid}" class="doc">{body}</div>'


FIX = [("6개월 모멘텀","6–2 모멘텀"),("<b>고유변동성, 6–2 모멘텀</b> 채택","<b>고유변동성 채택, 6–2 모멘텀은 예측 보조</b>(방향 판정 A1 FM −1.54 미달, 예측 기준 B·C 통과)"),
 ("12–2개월 / 6–1개월","12–2개월 / 6–2개월(t−5~t−1)"),("2001–2021로 <b>한 번만</b> 학습한","2002.04–2021.11 행으로 <b>한 번만</b> 학습한"),
 ("2001–2021로 한 번 학습해","2002.04–2021.11 행으로 한 번 학습해"),("학습 2001–2021","학습 2002.04–2021.11 행"),("④ 학습 기간 2001–2021","④ 학습 행 2002.04–2021.11"),
 ("2026. 11. 30","2026. 12. 3"),
 ("목표가 효과가 나오는 모델, seed 고정 재현, 빠름.","차이가 우연 수준(RF t 1.19)이라 처음부터 팀 기본 모델이던 XGBoost 유지. seed 고정 시 결과 같고 빠름. LightGBM·RF test IC도 결과와 상관없이 보고(동결 문서 7절)."),
 ("6부. 남은 일","남은 일"),("7부. 교수님","교수님")]
for mod in (p1, p3, p4, p6):
    out=[]
    for x in mod.P:
        for a,b in FIX: x=x.replace(a,b)
        out.append(x)
    mod.P[:]=out
p1.P[0]=re.sub(r'<div class="lead"><span class="em">이 책 읽는 법</span>.*?</div>', '', p1.P[0], count=1, flags=re.S)
for i,x in enumerate(p1.P):
    if "t값이 뭐야?" in x: p1.P.insert(i+2, p7.TCOIN); break

CH = []  # (부, 장 제목, html)
def add(part, title, html): CH.append((part, title, html))
add("0부. 지금 당장 (12/3 기준)", "현황판: 누가 무엇을, 어디까지", p8.STATUS)
add("0부. 지금 당장 (12/3 기준)", "마감까지 8단계 체크리스트 (12/13 제출 · 12/16 발표)", p8.CHECK)
add("1부. 시작하기", "이 책 읽는 법: 필요한 길만 골라 읽기", p7.READ)
add("1부. 시작하기", "프로젝트 흐름 한 장", p7.FLOW)
add("1부. 시작하기", "한 장 요약과 목표", "".join(p1.P[:1]) + "".join(p1.P[1:p1.P.index(next(x for x in p1.P if "2부. 기초 개념" in x))]))
i2 = p1.P.index(next(x for x in p1.P if "2부. 기초 개념" in x))
add("1부. 시작하기", "기초 개념 (처음 읽는 사람을 위해)", "".join(p1.P[i2+1:]))
add("1부. 시작하기", "문장 해독기: 우리 문서에 자주 나오는 문장 26개", p7.DECODE)
add("2부. 전체 이야기", "처음부터 지금까지 한눈에: 무엇을, 왜, 어떻게", "".join(p3.P[1:]))
add("2부. 전체 이야기", "중간평가 → 기말: 무엇이, 언제, 왜 바뀌었나", p7.MIDFIN)
add("2부. 전체 이야기", "우리가 먼저 인정할 약점 10개", p7.HONEST)
docs = [
 ("3부. 정형 데이터와 기본 모델 (~11/16)", [("정형 변수 판정 해설서 (기준선 → H1·H2)", "해설서/해설서.html"), ("결과 보고: 기준선부터 H1·H2까지 (11/10)", "결과보고_기준선부터_H1H2.md"), ("11/11 발표 대본", "해설서/발표대본.html"), ("11/11 피드백 정리", "해설서/피드백1111.html"), ("11/15 작업 기록: 설명 단계·학습 기간·뉴스 파일럿", "해설서/작업기록1115.html")]),
 ("4부. 뉴스 데이터 만들기 (~11/18)", [("뉴스 데이터 가공·검증 로드맵", "해설서/뉴스로드맵.html"), ("뉴스 정리 방식 비교 (11/17)", "해설서/정리비교1117.html"), ("뉴스 분석 전체 과정 (11/18)", "해설서/뉴스과정1118.html"), ("데이터·파일 지도 (11/18)", "해설서/파일지도1118.html")]),
 ("5부. 감성·ESG와 11/18 발표", [("11/18 발표 해설서", "해설서/발표해설서1118.html"), ("ESG 점검 해설서", "해설서/ESG점검해설서1118.html"), ("장별 흐름 해설", "해설서/장별흐름해설1118.html"), ("그래프 읽는 법", "해설서/그래프읽는법1118.html"), ("11/18 피드백 정리", "해설서/피드백1118.html")]),
 ("6부. 테마 판정과 목표가 상향 (11/20–21)", [("주간 계획 (11/20)", "기록/주간계획_1120.md"), ("H5 논란형 확인 보고", "기록/H5_논란형_보고서용.html"), ("테마 스크리닝 계획", "기록/테마_스크리닝_계획.md"), ("테마 판정 보고서", "기록/테마판정_보고서용.html"), ("테마 기사 논조 결과", "기록/테마논조_결과_1121.md"), ("사람 50건 판정 결과", "기록/50건판정_결과_1121.md"), ("주말 과업 (11/21)", "기록/주말과업_최종_1121.md"), ("진행 정리와 할 일 (11/21)", "기록/진행정리_할일_1121.html")]),
 ("7부. 전체 모델과 검증 (11/23)", [("월요일 안건 (11/23)", "기록/월요일안건_1123.md"), ("11/23 브리핑", "기록/월요일브리핑_1123.html"), ("목표가 상향 전체 모델 결과", "기록/목표가_전체모델_결과_1123.md"), ("새 H4: 목표가 상향 × 개인 매수", "기록/H4_목표가_개인매수_1123.md"), ("키워드 vs 임베딩 비교", "기록/키워드_임베딩_비교_1123.html"), ("목표가 슬라이드 해설", "기록/슬라이드해설_목표가_1123.html"), ("11/23 피드백 정리", "기록/피드백_1123.html")]),
 ("8부. 이론과 재현성 (11/24–25)", [("이론 근거 논문 11편", "기록/이론근거_논문_1124.html"), ("재현성 계획", "기록/재현성계획_초안_1124.html"), ("11/25 브리핑 해설", "기록/브리핑해설_1125.html"), ("11/25 피드백 정리", "기록/피드백_1125.html")]),
 ("9부. 모델 비교와 변수 확정 (11/25–29)", [("정형 피처 판정 기준 (결과 전 작성)", "기록/피처판정기준_1125.md"), ("정형 피처 추가 검토", "기록/피처추가검토_1125.html"), ("최종 변수와 모델 결정", "기록/최종변수_모델결정_1126.html"), ("팀 진행 총정리 (11/26)", "기록/팀총정리_1126.html"), ("외부 데이터 수집 업무 안내", "기록/외부데이터_수집안내_1126.html"), ("외부 피처 판정 기준 (결과 전 작성)", "기록/외부피처판정기준_1129.md"), ("현황 점검과 월요일 준비 (11/29)", "기록/현황점검_1129.html")]),
 ("10부. 기말 준비 (11/29~)", [("기말 가이드: 실행 계획 + 완벽 해설", "기록/기말가이드_단권_1129.html"), ("11/30 브리핑 완벽 해설", "기록/브리핑해설_1130.html")]),
 ("11부. 기말 마무리 (12/1~12/3)", [("12/2 브리핑", "기록/브리핑_1202.html"), ("12/2 피드백 37개 정리", "기록/피드백정리_1202.html"), ("모델 동결 범위 (test 전 작성, 7절 포함)", "기록/모델동결범위_1202.md"), ("기말 보고서 초안 v1 (12/2, test 칸 비움)", "보고서/FDI_Final_Team04_Report_초안.html")]),
]
n = 0
for part, lst in docs:
    if part.startswith("11부"): add(part, "12/1–12/3에 한 일 한눈에", p7.WEEK)
    for title, path in lst:
        n += 1; add(part, title, embed(path, f"d{n}"))
add("12부. 이 채팅에서 오간 질문과 결정", "날짜별 질문과 답 (11/23–12/3)", "".join(chat.P) + "".join(chat.item(d,q,a) for d,q,a in p7.CHAT + p8.CHAT))
i4 = p4.P.index(next(x for x in p4.P if "5부. 파일 지도" in x))
add("13부. 팀·파일·남은 일", "팀원별 과업: 한 것 · 남은 것 · 어떻게", "".join(p4.P[1:i4]))
add("13부. 팀·파일·남은 일", "파일 지도: 이 파일은 뭐야?", "".join(p4.P[i4+1:]))
i7 = p6.P.index(next(x for x in p6.P if "교수님 예상 질문 총정리" in x)); iA = p6.P.index(next(x for x in p6.P if "부록 A" in x))
add("13부. 팀·파일·남은 일", "남은 일: 무엇을, 어떤 순서로, 어떻게", p7.TIMELINE + "".join(p6.P[2:i7]))
add("13부. 팀·파일·남은 일", "교수님 예상 질문 총정리", "".join(p6.P[i7+1:iA]) + p7.NEWQ)
iC = p6.P.index(next(x for x in p6.P if "부록 C" in x))
add("부록", "시도한 가설 전체 · 숫자표", "".join(p6.P[iA:iC]))
add("부록", "용어 사전 (주제별 119개)", p7.GLOSS)

css = open(os.path.join(B, "기록/기말완벽해설_1129.html"), encoding="utf-8").read().split("<style>", 1)[1].split("</style>", 1)[0]
css += """
.doc{font-family:'Gowun Dodum',sans-serif !important;}
.doc *{font-family:inherit;}
.doc h3,.doc h4,.doc h5,.doc th{font-family:'Jua',sans-serif !important;font-weight:400 !important;}
h2.part{font-size:24pt;text-align:left;margin:30mm 0 4mm;color:#2E4A62;border-bottom:2px solid #2E4A62;padding-bottom:2mm;page-break-before:always;}
h2.ch{page-break-before:always;font-size:16pt;}
.doc h3{font-size:13pt;color:#2E4A62;background:none !important;padding:0 !important;margin:6mm 0 2mm;}
.doc h4{font-size:11pt;color:#555;margin:4mm 0 1mm;}
.doc h5{font-size:10.5pt;color:#666;margin:3mm 0 1mm;}
.doc img{max-width:100%;max-height:120mm;display:block;margin:2mm auto;}
.doc table{border-collapse:collapse;width:100%;}
.toc td{padding:0.8mm 2mm;border-bottom:1px dotted #DDD;font-size:9.6pt;}
.toc .tp{font-family:'Jua',sans-serif;color:#2E4A62;padding-top:3mm;}
.q{font-family:'Jua',sans-serif;color:#9A5B22;font-size:11pt;margin:4mm 0 0.8mm;}
.ex{background:#F4F6F8;border-radius:3mm;padding:2mm 4mm;margin:1.5mm 0;}
.one{border-left:3px solid #2E4A62;padding:1mm 3mm;margin:2mm 0;font-family:'Jua',sans-serif;color:#2E4A62;}
table.flow th{width:16%;background:#F4F6F8;}
table.ck td{font-size:9.4pt;} table.ck td:first-child{font-size:12pt;color:#8A9BAA;text-align:center;}
table.ck tr.me td{background:#FFF6D6;} .hl{background:#FFF6D6;padding:0 1mm;}
table.dday th,table.dday td{text-align:center;font-size:8.6pt;border:1px solid #DADADA;padding:1.2mm;}
.intro{background:#EEF3F7;border-radius:4mm;padding:4mm 6mm;margin:4mm 0 8mm;font-size:11pt;line-height:1.8;}
.intro .ih{font-family:'Jua',sans-serif;font-size:15pt;color:#2E4A62;margin-bottom:1mm;}
.big{font-size:11.2pt;line-height:1.85;background:#FBF7EF;border-radius:3mm;padding:3mm 5mm;margin:2mm 0 4mm;}
.small{font-size:8.8pt;color:#777;}
.flowmap{display:flex;align-items:stretch;gap:1.5mm;margin:3mm 0;page-break-inside:avoid;}
.flowmap .st{flex:1;border-radius:3mm;padding:2mm 2.5mm;font-size:8.8pt;line-height:1.45;}
.flowmap .ar{align-self:center;color:#8A9BAA;font-size:14pt;}
.flowmap .d{font-size:8pt;color:#666;} .flowmap .t{font-family:'Jua',sans-serif;font-size:10.5pt;color:#2B2B2B;margin:0.5mm 0;}
.s1{background:#E8EDF2;} .s2{background:#F6EEDF;} .s3{background:#E2F0E6;} .s4{background:#F4E4E1;} .s5{background:#E6E4F3;}
table.legend td{border:none;font-size:8.6pt;color:#666;padding:0.5mm 1mm;} .sw{display:inline-block;width:3.5mm;height:3.5mm;border-radius:1mm;vertical-align:middle;margin-right:1mm;}
table.dec td,table.gl td{font-size:9.4pt;} table.gl td:first-child{width:26%;color:#2E4A62;}
table.dec tr:nth-child(even) td,table.gl tr:nth-child(even) td{background:#FAFBFC;}
h3 .cnt{font-size:9pt;color:#999;font-family:'Gowun Dodum';}
table.path td:first-child{font-family:'Jua',sans-serif;color:#9A5B22;}
.warn{background:#FBF3E8;border-radius:3mm;padding:2.5mm 4mm;margin:2mm 0;}
"""
toc, body, last, k = [], [], None, 0
for part, title, h in CH:
    if part != last:
        it = p7.INTRO.get(part); body.append(f'<h2 class="part">{part}</h2>' + (f'<div class="intro"><div class="ih">{it[0]}</div>{it[1]}</div>' if it else '')); toc.append(f'<tr><td class="tp" colspan="2">{part}</td></tr>'); last = part
    k += 1
    body.append(f'<h2 class="ch" id="c{k}">{k}. {title}</h2>{h}'); toc.append(f'<tr><td style="width:8%">{k}</td><td>{title}</td></tr>')
cover = f'''<div style="height:60mm"></div><h1 style="font-size:30pt">주식 수익률 순위 예측 프로젝트<br>4팀의 모든 기록</h1><div style="font-family:Jua;color:#9A5B22;font-size:13pt;margin-top:2mm">개정판 · 12월 3일까지 · 맨 앞 0부 = 지금 할 일</div>
<div class="meta" style="font-size:11pt">금융데이터인텔리전스 4팀 · 2026년 11–12월 · 정리: 위영섭</div>
<div class="lead" style="margin-top:20mm">"다음 달 코스피 종목 수익률 순위 예측" 프로젝트에서 4팀이 한 모든 일을 담았다. <b>1부</b>에 읽는 길 안내·흐름 한 장·기초 개념·문장 해독기, <b>2부</b>에 전체 이야기·중간→기말 변화·먼저 인정할 약점을 두었다. 3–11부는 그때그때 만든 원본 문서를 날짜순으로, 12부는 채팅 질문과 답, 13부는 팀·파일·남은 일·예상 질문, 부록은 숫자표와 용어 사전 119개다. 원본 문서는 만든 날 내용 그대로라, 뒤에 바뀐 결론은 1·2부와 부록이 기준이다.<br><span style="color:#888;font-size:9pt">개정판 2026. 12. 3 · 12/1–12/3 내용 추가, 표현 수정</span></div>
<h2 style="page-break-before:always">목차</h2><table class="toc">{"".join(toc)}</table>'''
head = f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>4팀 프로젝트 책</title><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Gowun+Dodum&family=Jua&display=swap"><style>{css}</style></head><body>'
open(os.path.join(B, "기록/4팀_프로젝트_책.html"), "w", encoding="utf-8").write(head + cover + "".join(body) + "</body></html>")
print("chapters", k)
