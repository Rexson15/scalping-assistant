import sys,inspect,zipfile
from datetime import datetime
from pathlib import Path
out=Path('data')/datetime.now().strftime('reentry6_%Y%m%d_%H%M%S')
out.mkdir()
sys.argv[1:]=[str(out),'library']
import kingmaker_phase7_4_h8 as r
from kingmaker_phase7_4_h8 import pd,np,days,b,k
r.setup()
src=inspect.getsource(r.sim)
assert src.count("if f or w['reason']")==1
src=src.replace("only=False","only=False,cap=None").replace("number=2 if f else 1","number=f['number']+1 if f else 1").replace("if f or w['reason']","if row['number']==cap or w['reason']")
env=vars(r).copy();exec(src,env)
ref=pd.read_csv('data/h8_74_20261230_010026/complete_trade_ledger.csv')
stats=[];ledger=[];daily=pd.DataFrame(index=days);daily.index.name='day'
for n in ['T10','H8','X20']:
 for cap in [1,2,3,4,5,None]:
  name=n+'_'+(str(cap-1) if cap else 'unlimited')
  t,bad,miss=env['sim'](n,cap=cap);g=pd.DataFrame(t)
  assert (g.entry>g.exit.shift()).iloc[1:].all() and (g.free>=0).all()
  assert (g.number==g.groupby('day').cumcount()+1).all()
  for w in t:
   assert abs(w['limit']-(k.limit(w['day'])+w['day_net']-w['net']))<.01
  if cap in [1,2]:
   orig=ref[ref.rule==('Single' if cap==1 else n)]
   for col in ['key','net','entry','exit','reason','symbol']:assert g[col].astype(str).tolist()==orig[col].astype(str).tolist(),col
  z,y,c=b.metrics(t,t,bad);daily[name]=y
  stress=env['sim'](n,50,1,1,cap=cap)[0]
  stats.append(dict(book=name,trades=len(t),net=round(sum(y),2),dd=round(z['dd'],2),wins=sum(y>0),losses=sum(y<0),worst=min(y),max_trades=max(c),days3plus=sum(c>=3),cash_rejections=bad,stress=round(sum(w['net'] for w in stress),2)))
  ledger.extend(dict(w,book=name) for w in t)
print(out);print(pd.DataFrame(stats).to_string(index=False))
monthly=daily.groupby(daily.index.str[:7]).sum()
print(monthly.filter(regex='unlimited').round(2))
for n in ['T10','H8','X20']:
 delta=daily[n+'_unlimited']-daily[n+'_1']
 print(n,sum(delta>.001),sum(delta<-.001),delta.nlargest(3).to_dict())
for name,df in [('daily',daily),('monthly',monthly),('summary',pd.DataFrame(stats)),('trades',pd.DataFrame(ledger))]:
 df.to_csv(out/(name+'.csv'),index=name in ['daily','monthly'],float_format='%.2f')
with zipfile.ZipFile(out/'replay.zip','w',zipfile.ZIP_DEFLATED) as f:
 for path in [*out.glob('*.csv'),Path(__file__)]:f.write(path,path.name)
