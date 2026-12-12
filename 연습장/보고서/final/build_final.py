"""기말 보고서 docx: 교수 양식(FDI_Final_TeamNN_Report.docx)의 표지·스타일 위에 report_content.md를 채운다.
사용: python3 build_final.py <양식.docx> report_content.md <출력.docx>
표기: **굵게**, 【final 뒤 채움】 노랑 형광, 〔확인 필요〕 하늘 형광. 표 번호는 등장 순서대로 자동으로 다시 매긴다.
"""
import re, sys, copy
import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Pt, Mm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

tpl, src, out = sys.argv[1:4]
d = docx.Document(tpl)
body = d.element.body

# ── 표지 채우기
P = d.paragraphs
def set_after_tab(p, text, hl=False):
    runs = p.runs
    idx = next(i for i, r in enumerate(runs) if '\t' in r.text)
    for r in runs[idx + 1:]:
        r._element.getparent().remove(r._element)
    r = p.add_run(text)
    if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p
set_after_tab(P[4], '04')
set_after_tab(P[5], '손은 눈보다 빠르고, 퀀트는 손보다 빠르다: 목표가 상향 기사와 투자자 수급으로 본 코스피 종목의 다음 달 수익률 순위 예측')
set_after_tab(P[6], '2026. 12. 13.')
p7 = P[7]; set_after_tab(p7, '0.1309'); p7.add_run('   (2022–2025년 자체 테스트, 최종 모형)')
team = [('위영섭', '60211068', '경영대학 국제통상학과'), ('은예원', '60221336', '융합소프트웨어학부 응용소프트웨어전공'),
        ('정아영', '60225088', '융합소프트웨어학부 응용소프트웨어전공'), ('하이안', '60235247', '융합소프트웨어학부 데이터사이언스전공')]
t0 = d.tables[0]
for i, row in enumerate(team, 1):
    for j, v in enumerate(row):
        c = t0.rows[i].cells[j]; para = c.paragraphs[0]
        style_run = para.runs[0] if para.runs else None
        for r in list(para.runs): r._element.getparent().remove(r._element)
        nr = para.add_run(v)
        if style_run is not None and style_run.font.size: nr.font.size = style_run.font.size

# ── 표지 뒤(작성안내 문단부터) 전부 지우기, sectPr은 남김
children = list(body)
start = children.index(P[9]._element)
for el in children[start:]:
    if el.tag != qn('w:sectPr'):
        body.remove(el)
sectPr = body.find(qn('w:sectPr'))

def add_par(style=None):
    p = d.add_paragraph(style=style) if style else d.add_paragraph()
    return p

TOK = re.compile(r'(\*\*.+?\*\*|【[^】]*】|〔[^〕]*〕)')
def fill(p, text, size=None, bold=False):
    for t in TOK.split(text):
        if not t: continue
        b, hl = bold, None
        if t.startswith('**'): t, b = t[2:-2], True
        elif t.startswith('【'): hl = WD_COLOR_INDEX.YELLOW; t = t[1:-1] or 'final 뒤 채움'
        elif t.startswith('〔'): hl = WD_COLOR_INDEX.TURQUOISE; t = t[1:-1]
        r = p.add_run(t)
        if b: r.bold = True
        if hl: r.font.highlight_color = hl
        if size: r.font.size = Pt(size)
    return p

def set_cell_shade(cell, color):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement('w:shd'); shd.set(qn('w:val'), 'clear'); shd.set(qn('w:color'), 'auto'); shd.set(qn('w:fill'), color)
    tcPr.append(shd)

def add_table(rows, widths):
    ncol = len(rows[0])
    t = d.add_table(rows=len(rows), cols=ncol)
    t.style = d.styles['Table Grid']
    t.autofit = False
    total = 170.0
    ws = [total * w / sum(widths) for w in widths] if widths else [total / ncol] * ncol
    for i, row in enumerate(rows):
        tr = t.rows[i]
        if i == 0:
            trPr = tr._tr.get_or_add_trPr(); h = OxmlElement('w:tblHeader'); h.set(qn('w:val'), 'true'); trPr.append(h)
        trPr = tr._tr.get_or_add_trPr(); cs = OxmlElement('w:cantSplit'); cs.set(qn('w:val'), 'true'); trPr.append(cs)
        for j in range(ncol):
            c = tr.cells[j]; c.width = Mm(ws[j])
            txt = row[j] if j < len(row) else ''
            para = c.paragraphs[0]
            try: para.style = d.styles['표본문']
            except KeyError: pass
            fill(para, txt, size=8.5, bold=(i == 0))
            if i == 0: set_cell_shade(c, 'E7EBEF')
    tw = [int(w / 25.4 * 1440) for w in ws]
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn('w:gridCol')), tw): gc.set(qn('w:w'), str(w))
    tblPr = t._tbl.tblPr
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
    tblW = tblPr.find(qn('w:tblW'))
    if tblW is None: tblW = OxmlElement('w:tblW'); tblPr.append(tblW)
    tblW.set(qn('w:w'), str(sum(tw))); tblW.set(qn('w:type'), 'dxa')
    for tr in t.rows:
        for c, w in zip(tr.cells, tw):
            tcW = c._element.get_or_add_tcPr().find(qn('w:tcW'))
            tcW.set(qn('w:w'), str(w)); tcW.set(qn('w:type'), 'dxa')
    d.add_paragraph()
    return t

lines = open(src, encoding='utf-8').read().split('\n')
# 표 번호 다시 매기기
caps = [int(m.group(1)) for l in lines for m in [re.match(r'CAP 표 (\d+)\.', l)] if m]
mp = {o: n for n, o in enumerate(caps, 1)}
def renum(s):
    return re.sub(r'표 (\d+)(?!\d)', lambda m: f'표 {mp.get(int(m.group(1)), int(m.group(1)))}', s)
lines = [renum(l) for l in lines]

i = 0; buf = []
def flush():
    global buf
    if buf:
        fill(add_par(), ' '.join(buf)); buf = []
while i < len(lines):
    l = lines[i]
    if not l.strip():
        flush(); i += 1; continue
    if l.startswith('# '):
        flush(); h = d.add_paragraph(style='Heading 1'); fill(h, l[2:])
        if l[2:].startswith(('참고문헌', '부록', '1. ')) : h.paragraph_format.page_break_before = True
    elif l.startswith('## '):
        flush(); fill(d.add_paragraph(style='Heading 2'), l[3:])
    elif l.startswith('CAP '):
        flush(); c = d.add_paragraph(style='Caption'); fill(c, l[4:]); c.paragraph_format.keep_with_next = True
    elif l.startswith('|'):
        flush(); widths = None; rows = []
        while i < len(lines) and lines[i].startswith('|'):
            if lines[i].startswith('|%'):
                widths = [float(x) for x in lines[i][2:].split()]
            else:
                cells = [x.strip() for x in lines[i].strip().strip('|').split(' | ')]
                rows.append(cells)
            i += 1
        add_table(rows, widths); continue
    elif l.startswith('IMG '):   # IMG 파일경로 폭mm
        flush(); _, path, wmm = l.split()
        p = add_par(); p.alignment = 1; p.paragraph_format.first_line_indent = Mm(0)
        p.add_run().add_picture(path, width=Mm(float(wmm)))
    elif l.startswith('- '):
        flush(); p = add_par(); p.paragraph_format.left_indent = Mm(4); p.paragraph_format.first_line_indent = Mm(-4)
        fill(p, '· ' + l[2:])
    elif l.startswith('REF '):
        flush(); p = add_par(); p.paragraph_format.left_indent = Mm(7); p.paragraph_format.first_line_indent = Mm(-7)
        fill(p, l[4:])
    else:
        buf.append(l.strip())
    i += 1
flush()
# sectPr를 맨 끝으로
body.remove(sectPr); body.append(sectPr)
d.save(out)
print('saved', out, 'tables', len(d.tables), 'captions', len(caps))
