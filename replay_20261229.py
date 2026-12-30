import inspect
from types import SimpleNamespace
import kingmaker_phase6_10_probability_research as y
from kingmaker_phase6_10_probability_research import x,v,pd,np,Path,csv
day='2026-12-29'
prior='2026-12-28'
out=Path('data/four_replay_20261229')
out.mkdir(exist_ok=True)
file=Path('data/candles/market_day_1minute_20261229.csv')
y.load()
raw,extra=y.raw_data()
import kingmaker_phase6_13_p3_validation as audit
import itertools
with Path('data/candles/market_day_1minute_20261228.csv').open() as fp:
 for row in csv.DictReader(fp):
  if row['option_type']=='INDEX':raw[row['index'],prior].append(row)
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
x.out=out
cov=x.ref('session_coverage').query("cohort=='C' and day>='2026-12-21'").copy()
prev=cov[cov.day=='2026-12-24'].copy()
prev['day']=prior
prev['prior']='2026-12-24'
prev['source']='market_day_1minute_20261228.csv'
prev['expected']='2026-12-24'
prev['prior_bars']+=75
for field in ['first','last']:prev[field]=prev[field].str.replace('2026-12-24',prior)
cov=pd.concat([cov,prev],ignore_index=True)
new=prev.copy()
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
audit.r.frames={}
for idx in ['NIFTY','SENSEX']:
 df=pd.DataFrame(y.bars(raw,extra,'C',idx,5))
 f=audit.r.indicators(df[df.day>='2026-12-21'].reset_index(drop=True).copy())
 assert np.allclose(f.ST,f.production,equal_nan=True)
 audit.r.frames[idx,day,5]=f.set_index('timestamp')
audit.days=[day]
audit.log=[]
audit.m.groups={day:[(m,list(gr)) for m,gr in itertools.groupby([a for a in arr if not (a.idx=='SENSEX' and a.expiry[:10]==day)],key=lambda a:a.start)]}
output=[]
history=pd.read_csv('data/validation_613_20261229_022058_621577/daily_pnl_comparison.csv').set_index('day')
summary=[]
for n,label in [('C2','V11'),('C5','P3'),('T10','T10 V2 + ATR'),('P6-R','P6-R + ATR')]:
 b,rejected,bad=audit.replay(n,record=n=='C5')
 z=b.get(day,{'net':0,'day':day,'reason':'no trade'})
 if b:
  a=x.lookup['C',z['key']]
  assert not a.gaps and z['quantity']==a.q
  df=pd.read_csv(file,low_memory=False)
  chain=df[df.symbol==a.sym].set_index('timestamp')
  i=a.times.index(z['entry']);j=a.times.index(z['exit'])
  assert np.allclose(chain.loc[[str(t) for t in a.times[i:j+1]]].open,a.open[i:j+1])
  z.update(signal=a.t,pivot=a.pivot,spot=a.spot,revalidation=audit.observation(a,0,0)[0] if n=='C5' else None,raw_buy=a.open[i],raw_sell=a.open[j],peak_bar=a.times[i+int(np.argmax(a.high[i:j]))])
 print(label,z,rejected)
 output.append(dict(strategy=label,rejections=str(rejected),**z))
 summary.append(dict(strategy=label,previous=history[n].sum(),today=z['net'],total=history[n].sum()+z['net']))
pd.DataFrame(output).to_csv(out/'trades.csv',index=False)
pd.DataFrame(summary).to_csv(out/'summary.csv',index=False,float_format='%.2f')
print(pd.DataFrame(summary))


