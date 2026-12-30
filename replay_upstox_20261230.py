import sys,json
from pathlib import Path
from types import SimpleNamespace as NS
out=Path('data/upstox_20261230');out.mkdir(exist_ok=True)
sys.argv[1:]=[str(out),'today']
import kingmaker_phase7_4_h8 as r
from kingmaker_phase7_4_h8 import h,b,p,x,u,k,pd,np,M
d='2026-12-30';prev='2026-12-29'
def intra(sym):return u.get(f'v3/historical-candle/intraday/{sym}/minutes/1')['candles']
def bars(rows,date):
 z=sorted(v for v in rows if v[0][:10]==date and '09:15'<=v[0][11:16]<'15:30')
 assert len(z)==375 and all(pd.Timestamp(v[0]).tz_localize(None)==pd.Timestamp(date+' 09:15')+i*M for i,v in enumerate(z)),(date,len(z))
 return z
today={};history={};folders={};k.expiry=set()
for idx,key in dict(u.INDICES,VIX='NSE_INDEX|India VIX').items():
 sym=u.quote(key,safe='')
 today[idx]=bars(u.cache(out/(idx+'.json.gz'),lambda:intra(sym)),d)
 hist=u.cache(out/(idx+'_prev.json.gz'),lambda:u.get(f'v3/historical-candle/{sym}/minutes/1/{prev}/2026-12-28')['candles'])
 history[idx]=bars(hist,'2026-12-28')+bars(hist,prev)
 print(idx,len(today[idx]),today[idx][0][1],today[idx][-1][4])
 if idx=='VIX':continue
 arr=u.cache(out/idx/'chain.gz',lambda:u.get('v2/option/contract',instrument_key=key))
 expiry=min(v['expiry'] for v in arr if v['expiry']>=d)
 if idx=='SENSEX':k.expiry.add(expiry)
 folder=out/idx/(d+'_'+d+'_'+expiry);folders[idx,d]=folder
 u.cache(folder/'contracts.json.gz',lambda:[v for v in arr if v['expiry']==expiry])
 print(idx,expiry)


h.days=[prev,d];h.out=out;h.setup=lambda:None;p.pivots=lambda:None;p.signals=[];h.folders=folders;h.prior={}
h.save=r.save;h.write=r.write
vi=pd.DataFrame(history['VIX']+today['VIX']);vi.index=pd.to_datetime(vi[0]).dt.tz_localize(None)
b.vol=lambda t:dict(vix=vi.at[t-M,4],vix5=vi.at[t-M,4]-vi.at[t-6*M,4] if t.time()>pd.Timestamp('09:20').time() else np.nan)
for idx in u.INDICES:
 raw={}
 for file in sorted((u.base/idx).glob('spot*gz')):
  for z in sorted(u.cache(file,None)):
   if '09:15'<=z[0][11:16]<'15:30':raw.setdefault(z[0][:10],[]).append(z)
 for z in history[idx]+today[idx]:raw.setdefault(z[0][:10],[]).append(z)
 ds=sorted(day for day,g in raw.items() if len(g)==375)
 data={(idx,day):[dict(timestamp=z[0][:19].replace('T',' '),open=z[1],high=z[2],low=z[3],close=z[4]) for z in raw[day]] for day in ds}
 f=h.r.indicators(pd.DataFrame(u.y.bars(data,set(),'C',idx,5))).set_index('timestamp')
 for day in h.days:
  prevrows=raw[ds[ds.index(day)-1]]
  h.prior[idx,day]=pd.Series(dict(h=max(z[2] for z in prevrows),l=min(z[3] for z in prevrows),c=prevrows[-1][4]))
  x.spot['C',day,idx]=tuple(np.array([z[j] for z in raw[day]]) for j in range(1,5))+(None,)
  frame=h.r.frames[idx,day,5]=f[f.day==day];assert len(frame)==75
  for t,z in frame.iloc[:65].iterrows():
   if (z.production_dir==1 and z.close>z.production and z.rsi>55 and z.close>z.upper) or (z.production_dir==-1 and z.close<z.production and z.rsi<45 and z.close<z.lower):
    p.signals.append(NS(key=idx+' '+t))
h.build()
r.by={i:NS(**v) for i,v in r.read('bars').set_index('key',drop=False).to_dict('index').items()}
r.events={d:[]}
@r.lru_cache(None)
def series(path):
 rows=u.cache(path,lambda:intra(path.name.split('.')[0]))
 return {z[0][:16].replace('T',' '):z[1:6] for z in rows if z[0][:10]==d and '09:15'<=z[0][11:16]<'15:30'}
u.series=series
for key,(idx,day,m,sg,rr) in json.loads((out/'candidates.json').read_text()).items():
 if day!=d or not set(rr).intersection(['D0','D6']):continue
 s=h.sig(idx,d,m,sg);s.vix=r.by[key].vix;u.hydrate(s)
 print(key,s.side,'D0' if 'D0' in rr else 'D6',s.sym,s.gaps)
 assert not s.gaps
 x.lookup['C',key]=s;r.events[d].append((m,'D0' not in rr,idx,key,s,rr))
r.events[d].sort(key=lambda w:w[:4])
ledger=[];summary=[]
for n in ['T10','H8','X20']:
 trades,rej,miss=r.sim(n);ledger+=trades
 print(n,[(str(w['entry']),str(w['exit']),w['symbol'],w['reason'],w['net']) for w in trades])
 summary.append(dict(rule=n,net=sum(w['net'] for w in trades),trades=len(trades),dd=b.draw(trades),cash_rejections=rej))
r.save('summary',summary);r.save('trades',ledger);r.save('selection',u.audit)
print(summary)

