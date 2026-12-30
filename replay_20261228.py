import inspect
from types import SimpleNamespace
import kingmaker_phase6_10_probability_research as y
from kingmaker_phase6_10_probability_research import x,v,pd,np,Path,csv
day='2026-12-28'
prior='2026-12-24'
out=Path('data/four_replay_20261228')
out.mkdir(exist_ok=True)
file=Path('data/candles/market_day_1minute_20261228.csv')
y.load()
raw,extra=y.raw_data()
with file.open() as f:
 for r in csv.DictReader(f):
  if r['option_type']=='INDEX':raw[r['index'],day].append(r)
y.records={}
pivot=[]
for idx in ['NIFTY','SENSEX']:
 rows=raw[idx,day]
 assert len(rows)==375 and all(r['timestamp']==str(pd.Timestamp(day+' 09:15')+pd.Timedelta(minutes=i)) for i,r in enumerate(rows))
 P,R,S=v.k.traditional_pivots(raw[idx,prior])
 pivot.append(dict(index=idx,cohort='C',day=day,R1=R,S1=S))
 print(idx,'R1 S1',R,S,'high low close',max(float(z['high']) for z in rows),min(float(z['low']) for z in rows),rows[-1]['close'])
 df=pd.DataFrame(y.bars(raw,extra,'C',idx,5))
 df['atr']=v.p._atr(df.to_dict('records'),14)
 col=y.colour(df.open.values,df.close.values)
 ok=(df.day==df.day.shift(-1)).values
 ev=y.events(df,1)
 up,n,*_=y.history(ev['up'],col,1,250,ok)
 dn=y.history(ev['down'],col,1,250,ok)[0]
 for i,r in df.iterrows():y.records['C',idx,r.day,5,r.m]=SimpleNamespace(up_n=n[i],up_s=up[i],down_s=dn[i])
strategies=[('C11','P0','C11'),('C11','S3','C11 S3'),('T10','P0','T10 V2'),('P6-R','P0','P6-R')]
ref=pd.read_csv('data/four_strategy_comparison_20261228/daily.csv').set_index('day')
for name,u,label in strategies:
 trades,_=y.replay('C',name,u)
 assert list(ref.index)==x.days['C']
 assert all(abs(trades.get(d,{}).get('net',0)-ref.at[d,label])<.01 for d in ref.index),label
 print(label,'verified',len(ref))
x.out=out
cov=x.ref('session_coverage').query("cohort=='C' and day>='2026-12-21'").copy()
new=cov[cov.day==prior].copy()
new['day']=day
new['prior']=prior
new['prior_bars']+=75
new['source']=file.name
new['expected']=prior
for field in ['first','last']:new[field]=new[field].str.replace(prior,day)
cov=pd.concat([cov,new],ignore_index=True)
cov.loc[cov.day!=day,'eligible']=False
# Reuse the original session feature and contract selection code with the new calendar.
src=inspect.getsource(x.prepare)
src=src[:src.index(' raw=')]+""" paths={day:file}
"""+src[src.index(" save('coverage'"):]
env=dict(vars(x),raw=raw,cov=cov,piv=pd.DataFrame(pivot),day=day,file=file)
exec(src,env)
env['prepare']()
x.load()
arr=[a for a in x.sig['C',day] if not a.early]
print('confirmed',len(arr),[(a.key,a.side) for a in arr[:6]])
assert all(not a.why for a in arr)
results=[]
for name,u,label in strategies:
 trades,log=y.replay('C',name,u,D=[day])
 z=trades.get(day,{'net':0})
 print(label,z.get('reason'),z.get('exit'),z['net'],log)
 results.append({'strategy':label,'day':day,**z})
pd.DataFrame(results).to_csv(out/'results.csv',index=False)


daily=ref.copy()
daily.loc[day]={r['strategy']:r['net'] for r in results}
daily.to_csv(out/'daily.csv',float_format='%.2f')
summary=pd.DataFrame({'previous_net':ref.sum(),'today':daily.loc[day],'total_net':daily.sum(),'wins':(daily>0).sum(),'losses':(daily<0).sum(),'inactive':(daily==0).sum()})
summary.to_csv(out/'summary.csv',float_format='%.2f')
print(summary)
