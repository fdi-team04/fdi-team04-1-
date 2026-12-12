"""사전등록(da505ea) test FM: 팀 06 fama_macbeth·04 prepare를 그대로 쓰고 기간만 test 행(2021-12~2025-11)으로.
# 실행: final-run의 Quant 폴더에서 python test_fm_사전등록판정.py (model_input.csv 경로는 아래에서 바꿈). 입력 sha256은 결과 csv 옆 기록 참고
입력: final 03 출력 model_input.csv (이안, 드라이브 final_processed 상위 폴더 12/12)."""
import sys, importlib.util, pandas as pd
sys.argv=['x']
def load(name):
    s=importlib.util.spec_from_file_location(name, f"src/{name}.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m04=load('04_model'); m06=load('06_explain')
df=m04.prepare(m04.load_input(sys.argv_path if False else '/tmp/claude-0/s/552131013333/scratchpad/dl/model_input.csv'))
base=sum(m04.STAGES[:4],[])
print('9 controls:',base)
tr=df[(df.month>=m06.cfg['periods']['train'][0])&(df.month<m04.TEST_ROW)]
te=df[df.month>=m04.TEST_ROW]
print('train months',tr.month.min(),tr.month.max(),'| test months',te.month.min(),te.month.max(),te.month.nunique(),'rows',len(te),'with target',te.target.notna().sum())
out=[]
out.append(m06.fama_macbeth(tr,base).assign(analysis='train 전체 종목: 정형 9개 (06 재현 확인)'))
out.append(m06.fama_macbeth(te,base).assign(analysis='test 전체 종목: 정형 9개 (사전등록 H1′·H2′)'))
top=te[te.news_missing==0]
out.append(m06.fama_macbeth(top,base+['tp_up']).assign(analysis='test H3 상위200: 정형 9개 + tp_up'))
trtop=tr[tr.news_missing==0]
out.append(m06.fama_macbeth(trtop,base+['tp_up']).assign(analysis='train H3 상위200 (06 재현 확인)'))
r=pd.concat(out)[['analysis','var','coef_pct','t','n_months']]
pd.set_option('display.width',200); print(r.round(3).to_string(index=False))
r.to_csv('/tmp/claude-0/s/552131013333/scratchpad/test_fm.csv',index=False,encoding='utf-8')
