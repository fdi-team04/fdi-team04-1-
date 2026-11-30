def Q(q, a): return f'<div class="q">Q. {q}</div><div class="a">{a}</div>'
def EX(t): return f'<div class="ex">{t}</div>'
def ONE(t): return f'<div class="one">한 줄로: {t}</div>'
def H2(t, pb=False): return f'<h2{" class=\"pb\"" if pb else ""}>{t}</h2>'
def H3(t): return f'<h3>{t}</h3>'
def WHY(what, why, result, nxt):
    return f'''<table class="flow"><tr><th style="width:16%">한 일</th><td>{what}</td></tr><tr><th>왜</th><td>{why}</td></tr><tr><th>결과</th><td>{result}</td></tr><tr><th>그래서</th><td>{nxt}</td></tr></table>'''
