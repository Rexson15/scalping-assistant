import download_upstox_p6 as u
from download_upstox_p6 import *
import threading,sys,collections
from datetime import datetime
base=ROOT/'data/upstox_p6'
load_dotenv(ROOT/'.env')
local=threading.local()
mutex=threading.Lock()
nexttime=0
def get(path,**params):
 global nexttime
 if not hasattr(local,'s'):
  local.s=requests.Session()
  local.s.headers.update(Authorization='Bearer '+os.environ['UPSTOX_ACCESS_TOKEN'].strip())
 for wait in [1,3,10,30,60]:
  with mutex:
   time.sleep(max(0,nexttime-time.monotonic()))
   nexttime=time.monotonic()+.16
  try:
   r=local.s.get('https://api.upstox.com/'+path,params=params,timeout=35,allow_redirects=False)
   if r.status_code==200:return r.json()['data']
   if r.status_code not in (429,500,502,503,504):raise RuntimeError((r.status_code,path))
  except requests.RequestException:pass
  time.sleep(wait)
 raise RuntimeError(path)
def cache(p,fn):
 if p.exists():
  with gzip.open(p,'rt') as f:return json.load(f)
 data=fn();p.parent.mkdir(exist_ok=True,parents=True)
 tmp=p.with_suffix('.six')
 with gzip.open(tmp,'wt',compresslevel=2) as f:json.dump(data,f)
 tmp.replace(p);return data
def meta():
 for name,key in INDICES.items():
  folder=base/name
  ex=sorted(cache(folder/'expiry.json.gz',lambda:get('v2/expired-instruments/expiries',instrument_key=key)))
  print(name,ex[-3:],flush=True)
  first=START-14*DAY
  while first<=END:
   last=min(first+26*DAY,END)
   cache(folder/f'spot_{first}_{last}.json.gz',lambda:get(f'v3/historical-candle/{quote(key,safe="")}/minutes/1/{last}/{first}')['candles'])
   first=last+DAY
  first=START
  for e in ex:
   if e<str(first):continue
   last=min(date.fromisoformat(e),END)
   cache(folder/f'{first}_{last}_{e}/contracts.json.gz',lambda:get('v2/expired-instruments/option/contract',instrument_key=key,expiry_date=e))
   first=last+DAY
   if first>END:break
  if first<=END:
   arr=get('v2/option/contract',instrument_key=key)
   e=min(z['expiry'] for z in arr if z['expiry']>=str(first))
   cache(folder/f'{first}_{END}_{e}/contracts.json.gz',lambda:[z for z in arr if z['expiry']==e])
if __name__=='__main__' and 'meta' in sys.argv:meta();sys.exit()

import kingmaker_phase6_13_p3_validation as a
from kingmaker_phase6_13_p3_validation import v,x,y,r,k,m,M,np,pd
from types import SimpleNamespace as NS
from itertools import groupby
out=base/'six_results';out.mkdir(exist_ok=True)
def setup():
 raw=collections.defaultdict(list);dirs={};pool=collections.defaultdict(list);x.spot={};x.lookup={};y.records={};r.frames={}
 k.expiry=set(cache(base/'SENSEX'/'expiry.json.gz',None))
 for idx in INDICES:
  for f in sorted((base/idx).glob('spot*gz')):
   for stamp,o,h,l,c,*_ in sorted(cache(f,None)):
    d=stamp[:10]
    if '09:15'<=stamp[11:16]<'15:30':
     raw[idx,d].append(dict(timestamp=stamp[:19].replace('T',' '),open=o,high=h,low=l,close=c))
  for p in sorted((base/idx).glob('*/contracts.json.gz')):
   first,last,exp=p.parent.name.split('_')
   for i,d in raw:
    if i==idx and first<=d<=last:dirs[idx,d]=p.parent
 dates=sorted(set(d for idx,d in raw))
 ds=[d for d in dates if all(len(raw[i,d])==375 for i in INDICES)]
 a.days=[d for d in ds if d>=str(START) and dates[dates.index(d)-1] in ds]
 pd.DataFrame([dict(day=d,previous=dates[j-1] if j else '',eligible=d in a.days,**{i:len(raw[i,d]) for i in INDICES}) for j,d in enumerate(dates)]).to_csv(out/'coverage.csv',index=False)
 for key in list(raw):
  if key[1] not in ds:del raw[key]
 for idx in INDICES:
  df=pd.DataFrame(y.bars(raw,set(),'C',idx,5))
  ind=v.k.calculate_indicators(df.to_dict('records'))
  ff=r.indicators(df.copy()).set_index('timestamp')
  df['atr']=v.p._atr(df.to_dict('records'),14)
  col=y.colour(df.open.values,df.close.values);ok=(df.day==df.day.shift(-1)).values
  ev=y.events(df,1);up,n,*_=y.history(ev['up'],col,1,250,ok);dn=y.history(ev['down'],col,1,250,ok)[0]
  for j,row in df.iterrows():y.records['C',idx,row.day,5,row.m]=NS(up_n=n[j],up_s=up[j],down_s=dn[j])
  for d in a.days:
   start=datetime.fromisoformat(d+' 09:15');q=raw[idx,d]
   assert all(z['timestamp']==str(start+u*M) for u,z in enumerate(q))
   x.spot['C',d,idx]=tuple(np.array([z[field] for z in q]) for field in ('open','high','low','close'))+(None,)
   r.frames[idx,d,5]=ff.loc[d+' 09':d+' 16']
   _,R,S=v.k.traditional_pivots(raw[idx,ds[ds.index(d)-1]])
   f=dirs[idx,d]
   if idx=='SENSEX' and f.name.endswith(d):continue
   b=75*ds.index(d)
   for j in range(b,b+65):
    z=ind[j];side=v.p.kingmaker_entry_side(z,resistance_1=R,support_1=S,config=v.parent)
    if not side:continue
    t=z.timestamp;u=5*(j-b+1);assert t==start+u*M
    flip=next((v1.timestamp for v1 in ind[j+1:b+75] if v.k.exit_reason(side,v1)),start+365*M)
    sig=NS(idx=idx,day=d,t=t,e=t,start=u,side=side,sign=1 if side=='CE' else -1,pivot=R if side=='CE' else S,spot=z.close,key=idx+' '+str(t),folder=f,flip=min(flip,start+365*M))
    pool[d].append(sig);x.lookup['C',sig.key]=sig
 y.prob.cache_clear()
 return pool
def tasks(pool):
 sides=collections.defaultdict(list)
 for arr in pool.values():
  for s in arr:sides[s.folder,s.side].append(s.spot)
 todo=[]
 for (folder,side),spots in sides.items():
  for opt in cache(folder/'contracts.json.gz',None):
   if opt['instrument_type']!=side:continue
   sym=quote(opt['instrument_key'],safe='')
   path=folder/(sym+'.json.gz')
   dist=min(abs(opt['strike_price']/p-1) for p in spots)
   if not path.exists():todo.append((dist,path,sym))
 return sorted(todo)
def grab(q):
 _,p,sym=q
 first,last,e=p.parent.name.split('_')
 if not p.exists():
  uri=f'v2/expired-instruments/historical-candle/{sym}/1minute/{last}/{first}' if e<=str(END) else f'v3/historical-candle/{sym}/minutes/1/{last}/{first}'
  cache(p,lambda:get(uri)['candles'])
if __name__=='__main__':
 pool=setup();todo=tasks(pool)
 print('days',len(a.days),'signals',sum(map(len,pool.values())),'missing',len(todo),'within 2%',sum(q[0]<.02 for q in todo),flush=True)

from functools import lru_cache
@lru_cache(500)
def series(p):
 if not p.exists():
  global calls
  if 'live' not in sys.argv or calls>=400:raise RuntimeError(('cache miss',calls,p))
  calls+=1
  grab((0,p,p.name.split('.')[0]))
 rows=cache(p,None)
 return {z[0][:16].replace('T',' '):z[1:6] for z in rows if '09:15'<=z[0][11:16]<'15:30'}
def hydrate(s):
 if hasattr(s,'sym'):return
 opts=sorted([o for o in cache(s.folder/'contracts.json.gz',None) if o['instrument_type']==s.side],key=lambda o:o['strike_price'])
 when=str(s.t-M)[:16];target=s.spot*.01
 path=lambda o:s.folder/(quote(o['instrument_key'],safe='')+'.json.gz')
 checks={}
 def visit(j):
  if j in checks or not 0<=j<len(opts):return
  o=opts[j];px=series(path(o)).get(when,[0]*5)[3]
  checks[j]=px or 0
 j=min(range(len(opts)),key=lambda j:abs(opts[j]['strike_price']-s.spot*(1-.009*s.sign)))
 visit(j)
 for hop in range(1,21):
  visit(j-hop);visit(j+hop)
  valid=[i for i,px in checks.items() if px>0]
  if not valid:continue
  best=min(valid,key=lambda i:(abs(checks[i]-target),abs(opts[i]['strike_price']-s.spot)))
  if all(checks.get(best+t,0)>0 for t in (-1,1)) and s.sign*(checks[best-1]-target)>0>s.sign*(checks[best+1]-target):break
 else:raise RuntimeError(('no bracket',s.key,checks))
 for h in range(best-2,best+3):visit(h)
 valid=[i for i,px in checks.items() if px>0]
 candidates=[dict(symbol=opts[i]['trading_symbol'],expiry=opts[i]['expiry'],strike=opts[i]['strike_price'],close=checks[i],i=i) for i in valid]
 ch,_=v.p.select_option_contract(index=s.idx,side=s.side,signal_time=s.t,spot_close=s.spot,options_by_time={(s.idx,s.side,str(s.t-M)):candidates},selection_mode='kingmaker')
 i=ch['i'];o=opts[i];prices=series(path(o))
 s.sym=ch['symbol'];s.expiry=ch['expiry'];s.q=2*o['lot_size'];s.tick=o['tick_size']/100;s.strike=ch['strike']
 s.times=[s.t+M*u for u in range(366-s.start)]
 arr=np.array([prices.get(str(t)[:16],[np.nan]*5) for t in [s.t-M]+s.times],float)
 s.open,s.high,s.low,s.close,s.volume=arr[1:].T
 s.volprev=arr[:-1,4];s.b=int((s.flip-s.t)/M);s.st=s.b if s.b+s.start<365 else None
 s.bars={5:(np.arange(5,len(s.times),5),)}
 s.gaps=int(np.sum(~np.isfinite(arr[:,:4])|(arr[:,:4]<=0)))
 audit.append(dict(key=s.key,symbol=s.sym,signal_close=s.spot,expiry=s.expiry,quantity=s.q,target=target,chosen=checks[i],lower_strike_price=checks[i-1],upper_strike_price=checks[i+1],checked=len(checks),gaps=s.gaps))
 if len(audit)%20==0:print('selected',len(audit),'requests',calls,flush=True)
original=x.fill_ok
def fill(s,i,cash,rate):
 hydrate(s)
 reason=original(s,i,cash,rate)
 if not reason and s.gaps:raise RuntimeError(('gaps',s.key,s.sym,s.gaps))
 return reason
def test(pool):
 global audit,calls
 audit=[];calls=0;x.fill_ok=fill;a.log=[]
 m.groups={d:[(t,list(gr)) for t,gr in groupby(sorted(pool[d],key=lambda s:(s.t,s.idx)),lambda s:s.start)] for d in a.days}
 rows=[];summ=[];monthly=[];daily=pd.DataFrame(index=a.days);daily.index.name='day'
 for n,code in [('V11','C2'),('P3','C5'),('T10','T10'),('P6-R','P6-R')]:
  b,rejs,bad=a.replay(code,record=code=='C5')
  daily[n]=[m.val(b,d) for d in a.days]
  cash=100000
  for d,z in b.items():
   s=x.lookup['C',z['key']];i=int((z['entry']-s.t)/M);j=int((z['exit']-s.t)/M)
   assert 0<=i<j and z['debit']<=cash and z['quantity']==s.q and z['exit'].strftime('%H:%M')<='15:20'
   assert abs((z['sell']-z['buy'])*s.q-z['fees']-z['net'])<.011
   cash+=z['net']
   rows.append(dict(strategy=n,index=s.idx,side=s.side,expiry=s.expiry,signal=s.t,pivot=s.pivot,observation=a.observation(s,0,0)[0] if code=='C5' else None,volume_warning=min(s.volume[i],s.volume[j])<s.q,**z))
  summary=dict(strategy=n,**m.metric(b,a.days,b),cash_rejections=bad,pivot_rejections=len(rejs),ending=cash,fees=sum(z['fees'] for z in b.values()),idle=len(a.days)-len(b))
  stress,_,rejections=a.replay(code,50,50,1,1,1,1)
  summary.update(stress=sum(z['net'] for z in stress.values()),stress_trades=len(stress),stress_cash_rejections=rejections)
  summ.append(summary);print(n,len(b),round(summary['net'],2),calls,flush=True)
  for month in sorted(set(d[:7] for d in a.days)):
   days=[d for d in a.days if d.startswith(month)]
   monthly.append(dict(strategy=n,month=month,sessions=len(days),**m.metric(b,days,b)))
  pd.DataFrame(audit).to_csv(out/'selection.csv',index=False)
 daily.to_csv(out/'daily.csv');pd.DataFrame(rows).to_csv(out/'trades.csv',index=False)
 pd.DataFrame(summ).to_csv(out/'summary.csv',index=False);pd.DataFrame(monthly).to_csv(out/'monthly.csv',index=False)
 pd.DataFrame(a.log).to_csv(out/'pivot_checks.csv',index=False)
if __name__=='__main__':test(pool)
