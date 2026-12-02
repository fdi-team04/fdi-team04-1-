"""중간 보고서 docx 서식을 그대로 복제해 기말 보고서 본문을 만드는 도구"""
import re, pickle
from xml.sax.saxutils import escape
MG='<w:rFonts w:ascii="Malgun Gothic" w:cs="Malgun Gothic" w:eastAsia="Malgun Gothic" w:hAnsi="Malgun Gothic"/>'
HL={'【':'yellow','〔':'cyan'}
END={'【':'】','〔':'〕'}
def runs(text, size=20, bold=False, base_bold=False):
    """**굵게**, 【test 후 채움】(노랑), 〔확인 필요〕(하늘) 표시를 run으로 나눔"""
    out=[]; tokens=re.split(r'(\*\*.*?\*\*|【.*?】|〔.*?〕)', text)
    for t in tokens:
        if not t: continue
        b=base_bold or bold; hl=None
        if t.startswith('**'): t=t[2:-2]; b=True
        elif t[0] in HL: hl=HL[t[0]]; t=t[1:-1]
        rpr=MG+('<w:b w:val="1"/><w:bCs w:val="1"/>' if b else '')+(f'<w:highlight w:val="{hl}"/>' if hl else '')+f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/><w:rtl w:val="0"/>'
        out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(t)}</w:t></w:r>')
    return ''.join(out)
def para(ppr, text, size, bold=False):
    return f'<w:p><w:pPr>{ppr}<w:rPr>{MG}<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:pPr>{runs(text,size,base_bold=bold)}</w:p>'
def H1(t): return para('<w:keepNext w:val="1"/><w:widowControl w:val="0"/><w:spacing w:after="80" w:before="160" w:line="240" w:lineRule="auto"/>',t,24,True)
def H2(t): return para('<w:keepNext w:val="1"/><w:widowControl w:val="0"/><w:spacing w:after="40" w:before="100" w:line="240" w:lineRule="auto"/>',t,21,True)
def P(t): return para('<w:widowControl w:val="0"/><w:spacing w:after="60" w:lineRule="auto"/><w:jc w:val="both"/>',t,20)
def CAP(t): return para('<w:keepNext w:val="1"/><w:widowControl w:val="0"/><w:spacing w:after="40" w:before="80" w:line="240" w:lineRule="auto"/>',t,18,True)
def NOTE(t): return para('<w:widowControl w:val="0"/><w:spacing w:after="60" w:line="240" w:lineRule="auto"/>',t,17)
NOB='<w:pBdr><w:top w:space="0" w:sz="0" w:val="nil"/><w:left w:space="0" w:sz="0" w:val="nil"/><w:bottom w:space="0" w:sz="0" w:val="nil"/><w:right w:space="0" w:sz="0" w:val="nil"/><w:between w:space="0" w:sz="0" w:val="nil"/></w:pBdr>'
def PAGEHEAD(t): return para('<w:keepNext w:val="1"/><w:pageBreakBefore w:val="1"/>'+NOB,t,22,True)
def REF(t): return para('<w:spacing w:after="40" w:line="240" w:lineRule="auto"/><w:ind w:left="400" w:hanging="400"/>',t,20)
def APPSUB(t): return para('<w:keepNext w:val="1"/>'+NOB+'<w:spacing w:before="160" w:after="60"/>',t,20,True)
BRD='<w:tcBorders>'+''.join(f'<w:{s} w:color="8a949e" w:space="0" w:sz="4" w:val="single"/>' for s in ('top','left','bottom','right'))+'</w:tcBorders>'
MAR='<w:tcMar><w:top w:w="20" w:type="dxa"/><w:left w:w="70" w:type="dxa"/><w:bottom w:w="20" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tcMar>'
def cell(text,w,head=False):
    shd='<w:shd w:fill="e7ebef" w:val="clear"/>' if head else ''
    jc='<w:jc w:val="center"/>' if head else ''
    ps=''.join(f'<w:p><w:pPr><w:widowControl w:val="0"/><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>{jc}<w:rPr>{MG}<w:sz w:val="17"/><w:szCs w:val="17"/></w:rPr></w:pPr>{runs(line,17,base_bold=head)}</w:p>' for line in text.split('\n'))
    return f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{BRD}{shd}{MAR}</w:tcPr>{ps}</w:tc>'
def TABLE(head, rows, ratio):
    tot=9638; ws=[int(tot*r/sum(ratio)) for r in ratio]; ws[-1]=tot-sum(ws[:-1])
    tb=''.join(f'<w:{s} w:color="000000" w:space="0" w:sz="4" w:val="single"/>' for s in ('top','left','bottom','right','insideH','insideV'))
    x=f'<w:tbl><w:tblPr><w:tblW w:w="{tot}" w:type="dxa"/><w:jc w:val="left"/><w:tblBorders>{tb}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblLook w:val="0400"/></w:tblPr><w:tblGrid>'+''.join(f'<w:gridCol w:w="{w}"/>' for w in ws)+'</w:tblGrid>'
    x+='<w:tr><w:trPr><w:cantSplit w:val="1"/><w:tblHeader w:val="1"/></w:trPr>'+''.join(cell(h,w,True) for h,w in zip(head,ws))+'</w:tr>'
    for r in rows:
        x+='<w:tr><w:trPr><w:cantSplit w:val="1"/></w:trPr>'+''.join(cell(c,w) for c,w in zip(r,ws))+'</w:tr>'
    return x+'</w:tbl>'+P('')
