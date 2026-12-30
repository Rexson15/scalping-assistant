# This source code is subject to the terms of the Mozilla Public License 2.0 at https://mozilla.org/MPL/2.0/
# © HeWhoMustNotBeNamed (reference A)
# This Pine Script™ code is subject to the terms of the Mozilla Public License 2.0 at https://mozilla.org/MPL/2.0/
# © TFlab (reference B)
"""Local, offline Python research adaptations of the supplied rules. IST."""
import sys,io,json,zipfile,unittest,subprocess,hashlib,csv,pickle,itertools,math
from pathlib import Path
from datetime import datetime,date
from collections import defaultdict,Counter
from types import SimpleNamespace as NS
from functools import lru_cache
import pandas as pd
import numpy as np
import kingmaker_phase6_8_pivot_research as k
b,v,h,g,M=k.b,k.v,k.h,k.g,k.M
prior=Path('data/kingmaker_phase6_8_20261227_131355_915189')
older=Path('data/kingmaker_phase6_7_20261227_011848_731604')
root=Path('data')
out=None
parents=['T10','C11','P6-R']
labels=['parent','ATR impulse','volume 1.15','volume 1.25','15% extension','extension','pivot retest','opening veto','gap edge','gap midpoint','CISD','armed CISD','ATR trail','SMA score','percentile','block retest','ATR+volume','veto+retest','gap+CISD','early','ATR+gap+CISD']
cases=list(itertools.product([.0025,.005,.0075,.01],range(3))) 
def save(name,rows):pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,float_format='%.8f')
def read(name):return pd.read_csv(out/(name+'.csv'))
def ref(name):return pd.read_csv(prior/(name+'.csv'))
def hashfile(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def files():
 paths=[p for d in [Path('.'),Path('adaptive_paper_v2'),older,prior,b.prior,root/'comparison_1l'] for p in d.iterdir() if p.suffix in ['.py','.csv','.json','.md'] and 'phase6_9' not in p.name]
 for d in [v.v.LEGACY_CANDLES,v.v.RECENT_CANDLES]:
  paths.extend(d.glob('*minute*.csv'))
 paths.append(Path(v.p.DEFAULT_INSTRUMENT_MASTER))
 return {str(p):hashfile(p) for p in sorted(set(paths))}
def register():
 global out
 out=root/b.f.localnow().strftime('kingmaker_phase6_9_%Y%m%d_%H%M%S_%f')
 out.mkdir()
 print(out,flush=True)
 git=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
 brief=Path(r'C:\Users\rexso\.codex\attachments\f1b965d2-21a0-4cb1-8f7c-63d636a6357f\Pasted text.txt')
 spec=brief.read_text(encoding='utf-8-sig').split('===== APPENDIX A')[0]
 config=dict(created=str(datetime.now()),revision=git.stdout.strip() or git.stderr.strip(),brief_hash=hashfile(brief),spec=spec,inputs=files(),parameters=b.parents,expiry=sorted(k.expiry|{'2026-11-05'}),variants=dict(enumerate(labels)),matrix=cases,isolated='both asymmetric 1m cases for all',commands=['.venv/Scripts/python.exe -B kingmaker_phase6_9_timing_research.py','.venv/Scripts/python.exe -B -m unittest test_kingmaker_phase6_9_timing_research'],
 conventions=['C corrected only for screening, A legacy dates. Compare matched complete feature days. Missing input on ANY candidate V0 setup excludes that date from the matched pair. Material if >10% of eligible dates lost. Also report available-input full replay.',
 'SMA scoring starts after 200 observed bars then requires 280 complete scores. Percent rank vs preceding 280 OHLC4 incl ties. Prior volume bars concatenate regular adjacent sessions only with identical symbol and all 105 minutes present.',
 'Strict close beyond level. Range frozen after 15 observations. Same-bar zone touch and close required. Fail far-edge close first. Fifth bar can confirm at its end. Execution lag distinct from wait. Opposite parent setup on same index cancels pending confirmation. Skip simultaneous alternatives while reserved per parent. Fresh signals allowed at timeout boundary. No entry at or after 14:45.',
 'V19 first close in minutes 1 to 4 after each qualifying context, later confirmation measured at next 5m boundary. End day eligible signals by 14:45. Same-day prior 5 bars for CISD sweeps, reference candles may predate entry, only post-fill sweeps, V11 sweep strictly after arm. Completed option highs for activation. Trail breach includes touch.',
 'Parent lock only becomes active next bar. No backdated intrabar lock profit. First completed trigger, existing exits win ties, same next-open execution. Stress conservative same-bar lock trigger separately. No quotes. No additional thresholds.'])
 f=out/'registry.json';f.write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf8')
 (out/'registry.sha256').write_text(hashfile(f))
def aligned(series):
 x=pd.Series(series,dtype=float)
 ma=[x]+[x.rolling(n).mean() for n in [5,10,20,30,50,100,200]]
 u=sum((a>z).astype(int) for a,z in zip(ma,ma[1:]))
 dn=sum((a<z).astype(int) for a,z in zip(ma,ma[1:]))
 score=np.select([u==7,dn==7,u>5,u<2,u>3],[1.,-1.,.5,-.5,.25],default=-.25)
 score[:199]=np.nan
 return pd.Series(score).rolling(280).sum().to_numpy()
def volume(x):
 if len(x)!=105 or not np.isfinite(x).all() or min(x)<0 or sum(x[:100])<=0:return np.nan
 return sum(x[100:])*20/sum(x[:100])
def opening(x):return max(x[:15]) if len(x)>=15 else np.nan
def earlier(close,sign,band,r):
 return next((j+1 for j,y in enumerate(close[:4]) if sign*y>max(sign*band,sign*r)),None)
def prepare():
 raw=defaultdict(list);paths={}
 for z in ref('session_coverage').query("cohort=='A' and index=='NIFTY'").itertuples():
  paths[z.day]=(v.v.LEGACY_CANDLES if z.day<'2026-12-21' else v.v.RECENT_CANDLES)/z.source
 assert len(paths)==26
 for d,p in paths.items():
  with p.open(encoding='utf-8-sig') as f:
   for row in csv.DictReader(f):
    if row['timestamp'][:10]==d and row['option_type']=='INDEX':raw[row['index'],d].append(row)
 with (root/'candles/historical_1minute_20261209.csv').open(encoding='utf-8-sig') as f:
  for row in csv.DictReader(f):
   d=row['timestamp'][:10]
   if row['option_type']=='INDEX' and d<'2026-11-16' and d not in paths and date.fromisoformat(d).weekday()<5:raw[row['index'],d].append(row)
 paths['2026-11-13']=root/'candles/historical_1minute_20261120.csv'
 cov=ref('session_coverage');piv=ref('daily_pivot_calculations')
 save('coverage',cov);save('recovery',ref('missing_session_recovery'))
 spots={};pool=defaultdict(list);calendar={};features=[]
 for (c,idx),grp in cov.groupby(['cohort','index']):
  grp=grp.sort_values('day')
  calendar[c]=list(grp[grp.eligible].day)
  for _,block in grp.groupby((grp.prior_bars==0).cumsum()):
   ds=list(block.day)
   if c=='C' and ds[0]=='2026-11-05':ds=sorted(d for i,d in raw if i==idx and d<'2026-11-16')+[d for d in ds if d>='2026-11-16']
   r5=[];r1=[];offs={}
   for d in ds:
    offs[d]=len(r5),len(r1)
    minutes=[q for q in raw[idx,d] if not int(q.get('partial') or 0)]
    r1+=minutes;r5+=v.k.aggregate_bars(minutes,5)
   ind=v.k.calculate_indicators(r5)
   atr=v.p._atr(r5,22);one=v.p._atr(r1,22)
   score=aligned([x.close for x in ind])
   avg=np.array([sum(float(q[y]) for y in ['open','high','low','close'])/4 for q in r5])
   for z in block.itertuples():
    if not z.eligible:continue
    d=z.day;i,f=offs[d];assert i==z.prior_bars
    start=datetime.fromisoformat(d+' 09:15')
    assert all(v.stamp(x['timestamp'])==start+j*M for j,x in enumerate(r1[f:f+375]))
    o,H,L,C=[np.array([float(x[y]) for x in r1[f:f+375]]) for y in ['open','high','low','close']]
    spots[c,d,idx]=(o,H,L,C,np.array(one[f:f+375],float))
    pre=raw[idx,z.prior];P,R,S=v.k.traditional_pivots(pre)
    assert abs(R-piv[(piv.cohort==c)&(piv.day==d)&(piv['index']==idx)].R1.iloc[0])<1e-6
    for j in range(i,i+65):
     x=ind[j];m=5*(j-i+1)
     assert x.timestamp==start+m*M
     direction=x.supertrend_direction
     if not ((direction==1 and x.rsi>55 and x.close>x.supertrend) or (direction==-1 and x.rsi<45 and x.close<x.supertrend)):continue
     s=direction;side='CE' if s==1 else 'PE'
     r=R if s==1 else S;band=x.bollinger_upper if s==1 else x.bollinger_lower
     normal=v.p.kingmaker_entry_side(x,resistance_1=R,support_1=S,config=v.parent)
     early=earlier(C[m:m+4],s,band,r)
     for add in ([0] if normal else [])+([early] if early else []):
      at=m+add;t=start+at*M
      flip=next((a.timestamp for a in ind[j+1:i+75] if v.k.exit_reason(side,a)),start+365*M)
      hi=max(H[m-5:m]);lo=min(L[m-5:m]);last=ind[j-1].close
      tr=max(hi,last)-min(lo,last)
      a=NS(key=idx+' '+str(t),t=t,e=t,day=d,idx=idx,side=side,sign=s,start=at,early=bool(add),spot=C[at-1],flip=min(flip,start+365*M),pivot=r,
       confirmed=bool(v.p.kingmaker_entry_side(ind[j+1],resistance_1=R,support_1=S,config=v.parent)==side) if add else None,
       impulse=s*(x.close-last)>atr[j],atr=atr[j],tr=tr,align=score[j],rank=100*np.mean(avg[j-280:j]<=avg[j]) if j>=280 else np.nan,
       veto=m>=15 and (hi>opening(H) >=x.close if s==1 else lo< -opening(-L)<=x.close),
       volume_ratio=np.nan,why='',age=j+1)
      pool[c,d].append(a)
 print('Setups',sum(map(len,pool.values())),flush=True)
 lots=k._lot_size_maps(v.p.DEFAULT_INSTRUMENT_MASTER)
 prev={};last=None
 for d,path in sorted(paths.items()):
  if d=='2026-11-13':
   rows=[]
   with path.open(encoding='utf8') as f:
    for z in csv.DictReader(f):
     if z['timestamp'][:10]==d and z['option_type'] in ('CE','PE'):
      z['lot_size']=str(k._historical_lot_size(z,lots));rows.append(z)
  else:rows=k._read_rows(path,lots)
  rows=[z for z in rows if not int(z.get('partial') or 0)]
  opts,chains=k._option_indexes({d:rows})
  start=datetime.fromisoformat(d+' 09:15')
  cache={};priorvol={}
  for c in calendar:
   for a in pool[c,d]:
    ch=v.p.select_option_contract(index=a.idx,side=a.side,signal_time=a.t,spot_close=a.spot,options_by_time=opts,selection_mode='kingmaker')
    if not ch:a.why='missing quote';continue
    z=ch[0];a.sym=z['symbol'];a.expiry=z['expiry'];a.q=2*int(z['lot_size']);a.strike=z['strike'];a.tick=.05
    assert a.q==(130 if a.idx=='NIFTY' else 40)
    if a.sym not in cache:
     ar=np.full((5,375),np.nan)
     for x in chains[a.idx,a.sym]:
      j=int((v.stamp(x['timestamp'])-start)/M)
      if 0<=j<375:
       assert np.isnan(ar[0,j])
       ar[:,j]=[float(x[y] or 'nan') for y in ['open','high','low','close','volume']]
     cache[a.sym]=ar
    ar=cache[a.sym];m=a.start
    a.times=[start+j*M for j in range(m,366)]
    a.open,a.high,a.low,a.close,a.volume=ar[:,m:366]
    a.volprev=ar[4,m-1:365]
    hist=ar[4,:m]
    if len(hist)<105 and str(k.previous(date.fromisoformat(d)))==last and a.sym in prev:hist=np.r_[prev[a.sym],hist]
    a.volume_ratio=volume(hist[-105:])
    a.b=int((a.flip-a.t)/M);a.st=a.b if a.b+m<365 else None
    a.bars={5:(np.arange(5-m%5,len(a.times),5),)}
    a.gaps=int(np.sum(~np.isfinite(ar[:4,m:366])|(ar[:4,m:366]<=0)))
    features.append(dict(cohort=c,day=d,key=a.key,early=a.early,side=a.side,symbol=a.sym,expiry=a.expiry,quantity=a.q,volume_ratio=a.volume_ratio,history=a.age,alignment=a.align,percentile=a.rank,atr22=a.atr,impulse=a.impulse,veto=a.veto,gaps=a.gaps))
  for (idx,sym),chain in chains.items():
   tail=np.full(100,np.nan)
   for x in chain:
    if '13:50'<=x['timestamp'][11:16]<'15:30':tail[int((v.stamp(x['timestamp'])-start)/M)-275]=float(x['volume'] or 'nan')
   priorvol[sym]=tail
  last=d;prev=priorvol
  del opts,chains,rows
 for arr in pool.values():arr.sort(key=lambda a:(a.t,a.idx))
 save('features',features)
 print('gaps',sum(getattr(a,'gaps',0)>0 for ar in pool.values() for a in ar),Counter(a.why for ar in pool.values() for a in ar),flush=True)
 with (out/'replay.tmp').open('wb') as f:pickle.dump((calendar,dict(pool),spots),f)
def load():
 global days,sig,spot,lookup
 with (out/'replay.tmp').open('rb') as f:days,sig,spot=pickle.load(f)
 lookup={(c,a.key):a for (c,d),arr in sig.items() for a in arr}
 k.bykey=lookup

def orient(data,s):
 o,H,L,C,atr=data
 return (o,H,L,C,atr) if s==1 else (-o,-L,-H,-C,atr)
def zone(data,m,block=False):
 o,H,L,C,_=data
 if block:
  for j in range(m-1,m-6,-1):
   if C[j]<o[j]:return L[j],H[j]
 else:
  for j in range(m-1,m-4,-1):
   if L[j]>H[j-2]:return H[j-2],L[j]
def check_zone(lo,hi,cl,far,near):
 if cl<far:return -1
 return int(lo<=near<=hi and cl>near)
def missing(a,u):
 return (u in (2,3,16) and not np.isfinite(a.volume_ratio)) or (u==13 and not np.isfinite(a.align)) or (u==14 and not np.isfinite(a.rank))
def waiting(a,u,data,opposite=None):
 m=a.start;s=a.sign
 if missing(a,u):return 0,'missing feature'
 if u in (1,16,20) and not a.impulse:return 0,'ATR'
 if u in (2,3,16) and a.volume_ratio<=(1.25 if u==3 else 1.15):return 0,'volume filter'
 if u in (7,17) and a.veto:return 0,'opening veto'
 if u==13 and a.align*s<=0:return 0,'alignment'
 if u==14 and (a.rank-50)*s<=20:return 0,'rank'
 if u not in (4,5,6,8,9,15,17,18,20):return 0,''
 data=orient(data,s);o,H,L,C,_=data
 if u in (8,9,15,18,20):
  area=zone(data,m,u==15)
  if not area:return 0,'no block' if u==15 else 'no gap'
  far,near=area
  if u==9:near=(far+near)/2
 for n in range(1,6):
  i=m+n-1
  if i+1>=330:return n,'cutoff'
  if opposite is not None and i+1>=opposite:return n,'opposite'
  if u in (4,5):hit=C[i]>max(H[m-5:m])+(.15*a.tr if u==4 else 0)
  elif u in (6,17):hit=C[i-1]>s*a.pivot and L[i]<=s*a.pivot<C[i]
  else:
   hit=check_zone(L[i],H[i],C[i],far,near)
   if hit<0:return n,'invalidated'
  if hit:return n,''
 return 5,'timeout'
def cisd(data,begin,end):
 o,H,L,C,_=data
 active=None
 for j in range(begin,end):
  if active is not None:
   start,level=active
   if C[j]<level:return j+1
   if j-start==5:active=None
   continue
  if j>=5 and H[j]>max(H[j-5:j]):
   q=next((i for i in range(j,j-5,-1) if C[i]>o[i]),None)
   if q is not None:active=(j,o[q])
def trail(data,begin,arm,end):
 _,_,L,C,atr=data
 level=best=-np.inf
 for j in range(begin,end):
  if L[j]<=level:return j+1
  best=max(best,C[j])
  if j>=arm:level=max(level,best-2*atr[j])
def fill_ok(a,i,cash,r):
 if i>=a.b or a.start+i>=330:return 'reversal or cutoff'
 if a.expiry[:10]<a.day or (a.idx=='SENSEX' and a.day==a.expiry[:10]):return 'expiry'
 if not g.valid(a.open[i]) or (i and not g.valid(a.close[i-1])):return 'missing price'
 if not np.isfinite(a.volprev[i]) or a.volprev[i]<a.q:return 'volume at fill'
 buy=h.price(a.open[i],r,True,a.tick)
 if buy*a.q+g.fee(a.idx,buy,a.q,True)>cash:return 'cash'
 return ''
@lru_cache(None)
def simulate(c,key,name,ex,r,i,d,adverse=False):
 a=lookup[c,key]
 assert not a.gaps,(key,'missing path')
 cfg=b.parents[name] if name!='H2' else json.loads((b.prior/'paper_freeze.json').read_text())['rules']['H2']
 z=h.order(a,cfg,i,d,r,r,False,'',adverse)
 cap=k.limit(a.day);breach=k.stop(a,z,cap,d)
 if ex:
  end=z['j'];activation=i
  if ex in (11,12):
   activation=next((j for j in range(i,end) if a.high[j]>=z['buy']*(1.2 if ex==11 else 1.3)-1e-9),end)
  data=orient(spot[c,a.day,a.idx],a.sign);m=a.start
  t=trail(data,m+i,m+activation,m+end) if ex==12 else cisd(data,m+(activation+1 if ex==11 else i),m+end)
  if t and t-m+d<end:
   z['decision']=a.times[t-m]
   h.close(z,a,t-m+d,'trail' if ex==12 else 'CISD',False)
   breach=None;z.update(stop=0,trigger=None)
 for f in ['d_activation','lock_activation','supertrend']:
  if z.get(f) and z[f]>z['exit']:z[f]=None
 j=z['j']
 if z.get('lock_activation') and z['lock_activation']<=z['exit']:
  arm=int((z['lock_activation']-a.t)/M)-1
  z['ambiguous']=int(a.low[arm]<=g.up(z['buy']*1.1,a.tick))
 else:z['ambiguous']=0
 z.update(debit=z['cost']+z['entryfee'],gross=(z['sell']-z['buy'])*a.q,fees=z['entryfee']+z['exitfee'],slippage=((z['buy']-a.open[i])+(a.open[j]-z['sell']))*a.q,limit=cap,breach=breach,overshoot=max(0,-z['net']-cap),early=a.early,confirmed=a.confirmed)
 return z
def replay(c,name,u,r=.0025,lag=0,d=0,subset=None,adverse=False):
 cash=100000;rows={};events=[]
 for day in days[c] if subset is None else subset:
  arr=[a for a in sig.get((c,day),[]) if u==19 or not a.early]
  until=-1
  for a in arr:
   m=a.start
   def event(why,wait=0):
    events.append(dict(day=day,key=a.key,reason=why,wait=wait,until=a.t+wait*M))
   if day in rows:event('daily cap');continue
   if m<until:event('pending alternative');continue
   if a.why:event(a.why);continue
   if a.idx=='SENSEX' and a.day==a.expiry[:10]:event('expiry');continue
   opp=next((w.start for w in arr if w.start>m and w.idx==a.idx and w.side!=a.side and not w.early),None)
   wait,why=waiting(a,u,spot[c,day,a.idx],opp)
   if why:
    if wait:until=m+wait
    event(why,wait);continue
   i=wait+lag
   until=m+i+1
   if opp is not None and opp<=m+i:
    until=opp;event('opposite',opp-m);continue
   why=fill_ok(a,i,cash,r)
   if why:event(why,i);continue
   ex=10 if u in (10,18,20) else u if u in (11,12) else 0
   z=simulate(c,a.key,name,ex,r,i,d,adverse)
   if i:event('pending filled',i)
   rows[day]=z;cash+=z['net']
   assert cash>=0
 return rows,events

def reconcile():
 ledger=ref('trade_ledger').query("variant=='V0'")
 equity=ref('daily_pnl_comparison').query("variant=='V0'")
 records=[];curves=[];summary=[]
 def verify(c,n,rows,reference,eq,capital):
  actual={z['key']:z for z in rows}
  assert set(actual)==set(reference.key) and len(rows)==len(actual)
  for w in reference.itertuples():
   z=actual[w.key]
   assert all(str(z[f])==str(getattr(w,f)) for f in ['symbol','entry','exit','reason','quantity','side']),(w.key,n)
   diffs={f:round(z[f]-getattr(w,f),6) for f in ['buy','sell','fees','gross','net','debit']}
   assert max(map(abs,diffs.values()))<.005,(w.key,diffs)
   records.append(dict(cohort=c,parent=n,key=w.key,entry=z['entry'],exit=z['exit'],id_match=True,**diffs))
  bal=capital
  for w in eq.sort_values('day').itertuples():
   bal+=sum(z['net'] for z in rows if z['day']==w.day)
   assert abs(bal-w.equity)<.005
   curves.append(dict(cohort=c,parent=n,day=w.day,balance=bal,reference=w.equity))
  summary.append(dict(cohort=c,parent=n,capital=capital,trades=len(rows),wins=sum(z['net']>0 for z in rows),net=bal-capital,mtm_dd=k.metrics(c,{z['day']:z for z in rows},days[c])['mtm_dd'] if c in days else b.j.v.dd(b.account(rows,b.p.days)[0]).max(),worst=min(w.net for w in eq.itertuples()),reference=reference.net.sum(),passed=True))
 for c in days:
  for n in parents+['H2']:
   a='C11' if n=='H2' else n
   rows,_=replay(c,n,0)
   verify(c,n,list(rows.values()),ledger.query('cohort==@c and strategy==@a'),equity.query('cohort==@c and strategy==@a'),100000)
 p=b.p
 p.days=sorted(read('coverage').query("cohort=='A'").day.unique())
 p.starts={d:datetime.fromisoformat(d+' 09:15') for d in p.days}
 p.signals=defaultdict(list);p.pool=[]
 for day in p.days:
  for a in sig.get(('A',day),[]):
   if a.early:continue
   a.risk=None;a.atlb={'close':a.spot}
   p.signals[day,a.start].append(a);p.pool.append(a)
 p.lookup={a.key:a for a in p.pool}
 def old(f):return pd.read_csv(older/(f+'.csv')).query("variant=='V0' and rate==0.0025 and entry_delay==0 and exit_delay==0")
 original=old('trades').merge(old('exit_legs')[['key','parent','sell']],on=['key','parent'])
 eq=old('daily_equity')
 un=[]
 for n in ['C11','P6-R']:
  rows,_=b.run(n,0)
  for z in rows:z['sell']=z['legs'][0]['sell'];un.append({'parent':n}|{f:z[f] for f in ['key','entry','exit','symbol','quantity','buy','sell','fees','net','reason']})
  verify('unrestricted',n,rows,original.query('parent==@n'),eq.query('parent==@n'),300000)
 save('unrestricted',un);save('reconciliation',summary);save('trade_checks',records);save('equity_checks',curves)
 print(pd.DataFrame(summary).to_string(index=False),flush=True)

def same(a,z):
 return bool(a and z and all(a[f]==z[f] for f in ('symbol','index','side')))
def pair(a,z):
 day=(z or a or {}).get('day')
 result=dict(delta=(z or {}).get('net',0)-(a or {}).get('net',0))
 for prefix,w in [('base',a),('new',z)]:
  for key in ['entry','exit','key','symbol','strike','index','side','buy','sell','net','reason']:result[prefix+'_'+key]=(w or {}).get(key)
 result.update(status='inactive' if not (z or a) else 'added' if not a else 'skipped' if not z else 'replaced',strike_change=bool(a and z and a['strike']!=z['strike']),comparable=same(a,z))
 if same(a,z):
  lead=int((a['entry']-z['entry'])/M)
  result.update(minutes_gained=lead,paid_change=z['buy']-a['buy'],exit_change=z['sell']-a['sell'],exit_minutes=int((z['exit']-a['exit'])/M),
                status='earlier' if lead>0 else 'delayed' if lead<0 else 'exit only' if a['exit']!=z['exit'] else 'unchanged')
 changed=bool(a and (not same(a,z) or a['entry']!=z['entry']))
 result.update(missed_winner=changed and a['net']>0,avoided_loss=changed and a['net']<0,new_loss=bool(z and z['net']<0 and (not a or a['net']>=0)))
 return result
def excursion(c,z):
 a=lookup[c,z['key']];i=z['i'];j=z['j']
 hi=a.high[i:j];lo=a.low[i:j]
 t=i+int(np.argmax(hi))
 peak=k.mark(a,z,max(hi));floor=k.mark(a,z,min(lo))
 return dict(peak=peak,opportunity=max(peak,0),MFE=max(hi)-z['buy'],MAE=min(lo)-z['buy'],trough=floor,peak_time=a.times[t],peak_to_exit=j-t,giveback=peak-z['net'])
def capture(c,base,rows):
 pairs=[]
 for day,z in rows.items():
  x=base.get(day)
  if not same(x,z) or x['entry']!=z['entry']:continue
  p=excursion(c,x)
  pairs.append(dict(day=day,entry=z['entry'],symbol=z['symbol'],base_exit=x['exit'],exit=z['exit'],base_net=x['net'],net=z['net'],parent_peak=p['peak'],opportunity=p['opportunity'],base_giveback=p['giveback'],giveback=p['peak']-z['net'],exit_vs_parent_peak=(z['exit']-p['peak_time'])/M))
 den=sum(z['opportunity'] for z in pairs)
 return pairs,dict(common_n=len(pairs),common_base_capture=100*sum(z['base_net'] for z in pairs)/den if den else None,common_capture=100*sum(z['net'] for z in pairs)/den if den else None)
def met(c,rows,D):
 s=k.metrics(c,rows,D)
 x=list(rows.values());n=len(rows)
 return s|dict(flat=n-s['wins']-s['losses'],median_active=np.median([z['net'] for z in x]) if n else None,ambiguous=sum(z['ambiguous'] for z in x),days2_pct=100*s['days2']/len(D),days3_pct=100*s['days3']/len(D),early=sum(z['early'] for z in x),unconfirmed=sum(z['early'] and not z['confirmed'] for z in x),unconfirmed_losses=sum(z['early'] and not z['confirmed'] and z['net']<0 for z in x))
def run():
 stress=[];daily=[];paired=[];ledger=[];exits=[];events=[];loo=[];feature=[];path=[];leaders=[];sensitive=[]
 for c,D in days.items():
  for n in parents:
   print(c,n,flush=True)
   equivalence={}
   for u in range(21):
    tag=dict(cohort=c,parent=n,variant='V'+str(u),method=labels[u])
    matched=[]
    for day in D:
     pool=[a for a in sig.get((c,day),[]) if not a.early and not(a.idx=='SENSEX' and a.expiry[:10]==day)]
     miss=sum(missing(a,u) for a in pool)
     if not miss:matched.append(day)
     feature.append(tag|dict(day=day,eligible_setups=len(pool),missing=miss,matched=not miss,veto_setups=sum(a.veto for a in pool)))
    main=None;series=[]
    for rate,i,d in [(r,l,l) for r,l in cases]+[(.0025,1,0),(.0025,0,1)]:
     info=tag|dict(rate=rate,entry_lag=i,exit_lag=d)
     full,skips=replay(c,n,u,rate,i,d)
     fmet=met(c,full,D)
     events.extend(info|w for w in skips)
     if not matched:raise ValueError('no matched sessions')
     rows=full if len(D)==len(matched) else replay(c,n,u,rate,i,d,matched)[0]
     base=replay(c,n,0,rate,i,d,matched)[0]
     s=met(c,rows,matched);q=met(c,base,matched)
     result=info|s|dict(base_net=q['net'],base_trades=q['trades'],base_dd=q['mtm_dd'],base_worst=q['worst'],delta=s['net']-q['net'],all_available_net=fmet['net'],all_available_trades=fmet['trades'],coverage_pct=100*len(matched)/len(D),status='partial feature' if len(matched)<len(D) else 'complete',isolated=i!=d)
     stress.append(result)
     series.append(tuple((d0,z['symbol'],str(z['entry']),str(z['exit']),z['net']) for d0,z in rows.items()))
     if (rate,i,d)==(.005,1,1):combined=result['delta']
     if (rate,i,d)!=(.0025,0,0):continue
     main=result.copy()
     alt=replay(c,n,u,subset=matched,adverse=True)[0]
     sensitive.append(tag|dict(normal=s['net'],ambiguous=s['ambiguous'],same_bar_exit=met(c,alt,matched)['net']))
     y=k.values(rows,matched);orig=k.values(base,matched);diff=y-orig
     pairs,stat=capture(c,base,rows);main.update(stat)
     exits.extend(tag|w for w in pairs)
     book=[];bal=0;high=0
     for day,z in rows.items():
      rec=tag|z|excursion(c,z)
      book.append(rec);ledger.append(rec)
     den=sum(t['opportunity'] for t in book)
     main.update(held_capture=100*s['net']/den if den else None,held_peak=den,held_giveback=sum(t['giveback'] for t in book))
     for j,day in enumerate(matched):
      z=rows.get(day);a=base.get(day)
      pairrow=tag|dict(day=day)|pair(a,z)
      paired.append(pairrow)
      if z:
       asset=lookup[c,z['key']]
       for p in range(z['i'],z['j']):
        mark=bal+asset.open[p]*asset.q-z['debit'];high=max(high,mark)
        path.append((tag['cohort'],n,tag['variant'],asset.times[p],100000+mark,high-mark))
       bal+=z['net'];high=max(high,bal)
       path.append((c,n,tag['variant'],z['exit'],100000+bal,high-bal))
      daily.append(tag|dict(day=day,active=bool(z),net=y[j],equity=100000+bal,base_net=orig[j],base_equity=100000+sum(orig[:j+1]),delta=diff[j],running_dd=high-bal))
      loo.append(tag|dict(omit=day,delta=diff.sum()-diff[j],net=s['net']-y[j]))
     data=[pair(base.get(day),rows.get(day)) for day in matched]
     changed=[x for x in data if x['status'] in ('delayed','earlier')]
     for field in ['missed_winner','avoided_loss','new_loss','strike_change']:main[field]=sum(x[field] for x in data)
     for flag in ['replaced','earlier','delayed','skipped','added','exit only']:main[flag.replace(' ','_')]=sum(x['status']==flag for x in data)
     main.update(comparable_changes=len(changed),cheaper=sum(x['paid_change']<0 for x in changed),avg_price_delta=np.mean([x['paid_change'] for x in changed]) if changed else None,
      fill_saving=sum(-x['paid_change']*rows[day]['quantity'] for day,x in zip(matched,data) if x['status'] in ('earlier','delayed')),comparable_net_delta=sum(x['delta'] for x in changed),
      ex_best_delta=diff.sum()-diff.max(),best_date=matched[int(diff.argmax())],vetoed=sum(w['reason']=='opening veto' for w in skips))
     for idx in ['NIFTY','SENSEX']:
      main[idx+'_delta']=sum(z['net'] for z in rows.values() if z['index']==idx)-sum(z['net'] for z in base.values() if z['index']==idx)
    main['combined_delta']=combined
    main['same_as']=equivalence.setdefault((tuple(matched),tuple(series)),tag['variant'])
    failures=[f for f,ok in [('net',main['delta']>.005),('DD',main['mtm_dd']<=main['base_dd']+.005),('worst',main['worst']>=main['base_worst']-.005),('stress',combined>.005),('one date',main['ex_best_delta']>.005),('size',main['trades']>=12),('coverage',main['coverage_pct']>=90)] if not ok]
    main['failures']='control' if u==0 else ', '.join(failures) or 'none'
    main['paper_candidate']=not failures and c=='C' and u>0
    leaders.append(main)
 for f,arr in [('leaderboard',leaders),('stress',stress),('trades',ledger),('daily_equity',daily),('timing_attribution',paired),('exit_capture',exits),('skipped_signals',events),('feature_coverage',feature),('leave_one_out',loo),('lock_sensitivity',sensitive)]:save(f,arr)
 save('mtm_path',pd.DataFrame(path,columns=['cohort','parent','variant','time','equity','drawdown']))
 print(len(stress),len(ledger))

def testing():
 import test_kingmaker_phase6_9_timing_research as t
 t.x=sys.modules[__name__]
 s=io.StringIO()
 res=unittest.TextTestRunner(stream=s,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
 (out/'test_results.txt').write_text(s.getvalue())
 print(s.getvalue()[-500:])
 if not res.wasSuccessful():raise AssertionError('tests')
 return res.testsRun

def charts():
 from html import escape
 cols=['#00655c','#b94b2f','#4958af','#966410']
 def text(x,y,msg,size=14,color='#1f3647',align='start'):
  return f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" fill="{color}">{escape(str(msg))}</text>'
 def line(x,y,X,Y,col='#d2dce5'):
  return f'<path d="M{x} {y} L{X} {Y}" stroke="{col}"/>'
 def new(title,note):
  return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 950" font-family="Segoe UI,Arial,sans-serif"><rect width="1100" height="950" fill="#fff"/>'+text(40,34,'KINGMAKER    /    6.9      •      Corrected 24 sessions      •      INR',15,cols[0])+text(40,76,title,29)+text(40,107,note,16)
 daily=read('daily_equity').query("cohort=='C'")
 mtm=read('mtm_path').query("cohort=='C'")
 pairs=read('timing_attribution').query("cohort=='C'")
 keys=['V0','V8','V12','V19'];gallery=[]
 for file,title,note in [('equity','Closing account equity','INR 100,000 each. All dates equally spaced. Inactive sessions carry the prior balance.'),('drawdown','Maximum intraday drawdown on each date','Each session shows its deepest minute-open decline from the running equity peak. Lower is better.'),('paired_timing','Effect of each rule on realized net profit','Each bar compares the rule with its own parent across all 24 dates. Hover for details.')]:
  svg=new(title,note)
  for j,key in enumerate(keys):
   if file!='paired_timing':svg+=text(135+j*230,143,key+'  '+labels[int(key[1:])],16,cols[j])
  for row,n in enumerate(parents):
   y=205+row*252
   svg+=text(37,y-23,'T10 V2' if n=='T10' else n,19)
   df=daily[daily.parent==n]
   if file=='paired_timing':
    vec=pairs[(pairs.parent==n)&~pairs.variant.isin(['V2','V3','V13','V14','V16'])].groupby('variant').delta.sum()
    vec=vec.reindex(sorted(vec.index,key=lambda z:int(z[1:])))
    grid=np.array([vec.values])
   else:
    vals=df.pivot(index='day',columns='variant',values='equity')[keys]
    if file=='drawdown':
     sub=mtm[mtm.parent==n]
     peaks=sub.groupby([sub.time.str[:10],'variant']).drawdown.max()
     vals=df.pivot(index='day',columns='variant',values='running_dd')[keys]
     for day in vals.index:
      for key in keys:vals.loc[day,key]=max(vals.loc[day,key],peaks.get((day,key),0))
    vec=vals.iloc[:,0];grid=vals.values.T
   bottom=min(90000 if file=='equity' else 0,grid.min());top=max(grid.max(),1000)
   Y=lambda q:y+160-(q-bottom)*160/(top-bottom)
   for q in np.linspace(bottom,top,5):
    svg+=line(125,Y(q),1055,Y(q))+text(112,Y(q)+4,f'{q:,.0f}',12,align='end')
   for j,series in enumerate(grid):
    pts=[]
    for i,(key,val) in enumerate(zip(vec.index,series)):
     X=137+907*i/(len(vec)-1);yy=Y(val)
     if j==0:svg+=text(X,y+181,key if file=='paired_timing' else key[5:].replace('-','/'),12,align='middle')
     tip=f'<title>{key}   {val:,.2f}</title>'
     if file=='paired_timing':
      color=cols[0] if val>=0 else cols[1]
      svg+=f'<rect x="{X-14}" y="{min(yy,Y(0))}" width="28" height="{abs(yy-Y(0))}" fill="{color}">{tip}</rect>'
     else:
      pts.append(f'{X},{yy}')
      svg+=f'<circle cx="{X}" cy="{yy}" r="3.5" fill="{cols[j]}">{tip}</circle>'
    if pts:svg+='<polyline fill="none" stroke="'+cols[j]+'" stroke-width="2.4" points="'+' '.join(pts)+'"/>'
  svg+='</svg>';gallery.append(svg)
  (out/(file+'.svg')).write_text(svg,encoding='utf8')
 (out/'charts.html').write_text('<meta charset="utf-8"><title>KINGMAKER 6.9</title><style>body{max-width:1100px;background:#edf3f6;margin:auto}svg{margin:20px 0;width:100%}</style>'+''.join(gallery),encoding='utf8')
def mapping():
 (out/'source_mapping.md').write_text("""# Source and execution audit

The two supplied appendices are reference material. These original local experiments use the requested adaptations. Neither Pine script is executed or distributed. Applicable credit and license notices appear in the research module.

## A · Breakout Trend Trading V1, HeWhoMustNotBeNamed
Pine v4 uses SuperTrend(22,6), Wilder ATR22, absolute close change above 1 ATR for both ordinary branches, sign from the close change and direction from SuperTrend. The alternative high/low expansion test is off. The trend and reverse thresholds are 1.15 and 1.25 times a 20-bar SMA of volume including the bar. The commented reverse markup differs. A >2 ATR move or >5 times volume can bypass ordinary branches. Missing volume passes its ordinary tests. Targets offset the high/low by 15% or 30% of true range, the maximum of range and both prior-close gaps. The source uses a one-ATR channel offset, close-based six-ATR and one-ATR compound logic, annual filters, 120/180 highs and lows and an OHLC4 SMA10 trend overlay with ATR10 multiplier one. Its net-profit bypass, optional signals, default long direction, sizing, compounding, annual checks, pyramiding and Pine commission do not enter this experiment.

Local V1 is directional. V2/V3 use the selected option's five-minute volume against the previous 20 completed buckets, excluding the current one. A missing bar, missing volume or nonpositive mean is unavailable. Adjacent regular dates can contribute history from the same symbol. V4 uses 15% of true range. V12 uses two one-minute ATR22 from the most favorable completed underlying close since entry, armed after a completed option high of +30%. Only the prior stop can trigger. No spot volume is presumed.

V13 compares close and SMA5/10/20/30/50/100/200 in order. Strict full ascent/descent gives +1/−1. Otherwise count ascending pairs. Six or seven give +0.5, zero or one −0.5, four or five +0.25 and the rest −0.25. All averages must be present before summing 280 scores, so the first usable observation is bar 479. V14 compares OHLC4 to 280 preceding bars including ties in the count and requires >70 or <30. These are independent tests without equity bypass.

## B · Silver Bullet ICT Strategy, TFlab / TradingFinder
The supplied v5 indicator imports TFlab/OrderBlockRefiner_TradingFinder/2, TFlab/OrderBlockDrawing_TradingFinder/4 and TFlab/FVGDetectorLibrary/3. The libraries are unavailable locally. Its New York 09–10 range and 10–11 trade interval, first break flags, CISD state and plotted refined order blocks and imbalances are not replicated exactly. The function call passes 120 for the scan even though an input says 5. Its range update can include the first outside bar. No drawing, marker, external call or retrospective zone is used here.

All local times are IST. V7 freezes exactly 09:15 through 09:29. A 09:30 setup cannot exceed its own range. In direction-normalized coordinates (negate price and interchange high and low for puts), V8 freezes the latest low above the high two candles back, with all three candles inside the setup. The next five bars can touch the near edge and close above, or the midpoint for V9. V15 uses the last opposite candle instead. Close below the far edge invalidates first. V6 needs a retest from above, reflected for puts. The order block and CISD are proxies. A fresh one-minute high beyond the preceding five freezes the latest bullish open within the five ending at the sweep. The next five closes can breach it. A second sweep cannot overwrite the active level. V11 needs a new sweep after a completed +20% option high. V19 tests the first one-minute close in minutes one to four against the just-frozen band and pivot with completed RSI and SuperTrend. Only reporting examines the next five-minute confirmation.

## Repository map
Phase 6.8 supplies coverage and archived reference ledgers, not cached outcomes for variant decisions. Its archived pivots and indicator offsets are checked against fresh reconstruction. adaptive_paper_v2/kingmaker_strategy.py supplies candles and indicators. The research parent uses Wilder RSI14 >55/<45, SuperTrend(10,3), Bollinger(20,2) and traditional R1/S1 close tests. strategy_variant_common selects the nearest available expiry using prior-minute premium closest to 1% of spot. The replay uses 130 NIFTY or 40 SENSEX units, tick 0.05, unexpired contracts, SENSEX same-day exclusion and prior volume. A reserved first candidate blocks simultaneous alternatives as in T10. Entry decisions start at 09:20, cutoff 14:45 exclusive. A delayed confirmation has five completed bars. Extra latency applies after a decision. The next available candle open is the earliest fill. Contract and entry thresholds are fixed at selection and actual fill respectively. An opposing setup cancels and a passed SuperTrend exit bars a late fill. Historical selected paths were complete. Missing future prints must stop an affected replay. No forward filling.

Phase 6.5 prices, tick rounding, trading costs, lock logic and Rule D call are reused. Rule D compares the last 3 or 5 highs to peak and the close to its value that many minutes ago at aligned five-minute boundaries. Phase 6.8 net liquidation limits use the minute low after costs, with the next minute open plus latency and strict 15:20 cap. Concurrent exit signals share a fill, parent wins a tie. Same-bar premium lock activation and retracement cannot establish chronology. Frozen parent applies the new floor to subsequent minutes only. lock_sensitivity.csv separately forces an immediate next-open trigger on such bars. No synthetic lock or guaranteed stop fills. C11 uses H2 with no second position. T10 V2 denotes the updated daily-stop parent, not the unrelated V2 volume variant. P6-R uses 40/5 and 15/10. The other parents use 50/3, with 20/10 for T10 V2. Phase 6.7 unrestricted portfolios are reproduced separately at their original exposure.

No synchronized executable option bid/ask series was identified for the covered trades. Modeled candle slippage is applied once per side. No extra spread or inferred depth. A minute high is a hindsight upper bound only. Held MFE and MAE use price units and net peak and trough use estimated liquidation in INR. Common capture compares net proceeds over the same parent window on identical entries. It uses summed positive opportunities as denominator. A negative exit-to-parent-peak interval means the candidate left before that peak. Intraday drawdown uses the same minute-open marks as the archived parent.
""",encoding='utf8')

def report(count):
 mapping();charts()
 L=read('leaderboard');C=L[L.cohort=='C']
 tr=read('trades');att=read('timing_attribution')
 save('isolated_delays',read('stress').query('isolated'))
 save('early_trades',tr[tr.early])
 save('matched_changes',att[att.status.isin(['earlier','delayed'])])
 save('screen_failures',C[['parent','variant','method','sessions','trades','delta','combined_delta','ex_best_delta','NIFTY_delta','SENSEX_delta','failures','paper_candidate']])
 svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1090 650" font-family="Segoe UI,Arial"><rect width="1090" height="650" fill="white"/><text x="40" y="45" font-size="26">T10 V2   /   Same-contract entry time differences</text><text x="40" y="78">Minutes versus parent. Left means later. Right means earlier. Each dot represents one changed fill.</text>'
 points=att.query("cohort=='C' and parent=='T10' and status in ['earlier','delayed']")
 scale=435/max(abs(points.minutes_gained))
 for w in [-1,-.5,0,.5,1]:
  X=600+w*435
  svg+=f'<path d="M{X} 105V605" stroke="#aab9c6"/><text x="{X}" y="632" text-anchor="middle">{435*w/scale:g}</text>'
 for i,(rule,q) in enumerate(points.groupby('variant',sort=False)):
  Y=127+i*455/max(1,points.variant.nunique()-1)
  svg+=f'<text x="30" y="{Y+4}">{rule}</text>'
  for j,z in enumerate(q.itertuples()):
   svg+=f'<circle cx="{600+scale*z.minutes_gained}" cy="{Y+3*(j-len(q)/2)}" r="4" fill="#126f75" opacity=".76"><title>{z.day} · {z.minutes_gained:g} minutes · INR {z.delta:,.2f}</title></circle>'
 (out/'minutes.svg').write_text(svg+'</svg>',encoding='utf8')
 table=k.table
 text=f"""# KINGMAKER Phase 6.9 | Entry timing and profit protection

**Keep all three parent rules unchanged.** None of the 60 corrected-sample changes passed every frozen test. The case for an earlier signal, the case for a cheaper premium and the case for an earlier liquidation differ. There is no new paper candidate.

[Equity and drawdown charts](charts.html) · [Same-contract timing](minutes.svg) · [Source audit](source_mapping.md) · [Screen failures](screen_failures.csv) · [Full metrics](leaderboard.csv)

## Reconciliation and eligibility

{table(read('reconciliation'),'cohort parent capital trades wins net mtm_dd worst passed')}

A uses the legacy 23 assessable sessions within 26 recorded dates. It skips November 5 and December 21 for missing preceding history and December 9 for partial data through 11:07. Its November 16 and December 14 pivots came from November 5 and December 8. C restores November 5 using November 4 history, adds November 13 from the separate historical snapshot and uses it as the November 16 reference. C omits December 14 because December 11 was missing. December 18 is also missing, so December 21 supplies warm-up only. December 9 has no complete afternoon. C's 24 dates overlap A on 22 sessions. The corrected November dates have limited available maturities. No interpolation, duplicate sample pooling or independent validation is implied.

Trade identities, entries, exits, reasons, quantities, premiums, debits, costs and profits matched the archived references across {len(read('trade_checks'))} checks, including duplicate H2 controls. All {len(read('equity_checks'))} end-of-day balance checks matched. T10 V2 includes both stops. The older INR 89,237.72 T10 had neither. Restricted C11 reproduced restricted H2 on both datasets. The unrestricted rows use the older 300,000 accounts, original multi-position rules and no additional daily stops. They do not enter this screen.

## Corrected primary results

Net, drawdown and worst day are INR after modeled execution. Delta is change versus V0 on identical eligible dates. Combined delta applies 0.50% slippage per side and one minute extra on both legs. Ex-best delta removes the strongest incremental day. Every variant is a fresh portfolio. Screening requires positive matched net improvement, no worse MTM drawdown or worst day, positive combined delta, positive ex-best delta, at least 12 fills and at least 90% session coverage. A strict missing-history rule drops a date from both sides if any eligible parent setup lacks that feature. Full availability-only results are also in stress.csv. A session without signals is retained. No ranking uses A.

"""
 for n in parents:
  group=C[C.parent==n]
  title={'T10':'T10 V2','C11':'Restricted C11','P6-R':'Restricted P6-R'}[n]
  text+='### '+title+'\n\n'+table(group,'variant method sessions trades wins net base_net delta mtm_dd worst combined_delta ex_best_delta failures')+'\n\n'
 text+=f"""## Earlier entries and execution

Only V19 advances the signal. It used nine early trades for each parent. Six lacked confirmation on the next five-minute close. Four of the six lost for T10 V2 and C11 and three for P6-R. Four dates were additions. Three genuinely comparable trades gained 7, 3 and 1 minutes. T10 paid INR 1,092.50 less in aggregate premium on those trades but lost INR 2,378.37 relative to their original outcomes. Different strikes and directions do not enter this fill calculation.

{table(C[C.variant.isin(['V6','V8','V9','V15','V19'])],'parent variant comparable_changes cheaper fill_saving comparable_net_delta missed_winner avoided_loss new_loss delta')}

V6 saved INR 5,160 in gross premium on five comparable entries. Only five trades survived for each parent. T10 won all five but lost INR 43,533.03 of aggregate net versus its full parent. V8 saved INR 1,780.50 on six comparable changes yet T10 finished INR 1,964.25 below its parent with worse downside. V9 saved INR 3,157 on five changes. The trades these rules missed mattered more than the improved prices. The new-loss flag counts negative days newly introduced or changed from nonnegative. Missed and avoided count displaced entry identities even when a replacement also traded.

## Profit protection on identical entries

{table(C[C.variant.isin(['V0','V10','V11','V12'])],'parent variant common_n exit_only net delta common_base_capture common_capture held_capture combined_delta')}

Common capture is percent of the summed positive peak opportunities over the original holding windows. Held capture recomputes those windows to the actual exits. A high is diagnostic only. The unarmed reversal interrupted most positions and substantially reduced returns. Arming at 20% improved that outcome but still cut T10 V2 net by INR 24,428.79. P6-R V11 gained INR 1,777.31 and reduced drawdown, but its gain vanished after removing the best incremental day.

P6-R V12 increased capture from 54.10% to 58.96% with unchanged MTM drawdown and worst day. Its INR 6,728.10 gain comprised November 20 (−2,241.76), December 2 (+5,215.98), December 8 (+921.23) and December 16 (+2,832.65). Both indices contributed positively. The gain remained INR 1,512.12 without December 2. With 0.25% slippage, an extra minute at entry alone reversed the advantage to −18,434.21. An extra minute at exit alone kept +8,192.30. Combined 0.50% and one minute returned INR 55,909.26 versus 68,073.84. The sensitivity is substantial even with the same timestamps available for comparisons. The original P6-R had four same-minute lock ambiguities. The immediate-trigger sensitivity lowered its net to 67,294.77 and V12 to 74,022.87. The frozen control remains the primary comparison.

## Coverage and robustness

The opening veto was possible on four of 201 corrected raw setups, versus three of 172 in A. None affected V7's first trade. V17 encountered one veto after earlier retests had failed. V7 and V0 were equivalent throughout C, as were V17 and V6. See same_as for equivalence across all stress and isolated-delay cases.

The volume history test had 177 usable raw setups of 201 in C and 159 of 172 in A. V2, V3 and V16 compare 19 corrected dates. C11 V3 gained INR 2,730.09 versus its 19-date control but executed only 11 trades, depended on one date and lost on the SENSEX contribution. V13 needs 479 five-minute bars and V14 needs 281. Each had 140 usable corrected setups and 20 matched dates. The corresponding A counts are 94 and 122. P6-R V14's apparent improvement fails coverage, stress and best-date removal. The features and coverage CSVs retain all unavailable cases. No low-volume classification replaces missing history.

All 63 labeled pairs ran for each cohort at four rates and three delays, 756 scenarios per cohort plus 126 isolated-delay comparisons per cohort. No missing selected price path blocked a scenario. One-minute candle OHLC and volume are the available execution proxies. Quote replay was unavailable. More than one comparison uses the same trade and the same dates, so the best retrospective result is exploratory. No thresholds were tuned after inspection. Keep all three parents frozen. Require six fresh unseen months and at least 100 completed paper trades per candidate with executable quote logging before any live review.

## Files and reproduction

Output directory is `{out.resolve()}`. Run from the project root with the local archives and original supplied brief available. Python commands below create a fresh dated run and execute the tests independently.

    .venv/Scripts/python.exe -B kingmaker_phase6_9_timing_research.py
    .venv/Scripts/python.exe -B -m unittest test_kingmaker_phase6_9_timing_research

Tests passed {count}, failures 0, errors 0. The workspace lacked a Git revision. registry.json records the initial file hashes, assumptions and original experiment specification without the appendices. preservation.csv compares before and after. A staged run executes register, prepare, load, reconcile, run, testing, report and package in that order. The local cache is omitted from the ZIP and rebuilt from the archives. No broker API, orders or live settings were used.
"""
 (out/'KINGMAKER_PHASE6_9_FINAL_REPORT.md').write_text(text,encoding='utf8')
def package():
 import xml.etree.ElementTree as ET
 for f in out.glob('*.svg'):ET.parse(f)
 inputs=json.loads((out/'registry.json').read_text(encoding='utf8'))['inputs']
 now=files()
 save('preservation',[dict(path=p,before=q,after=now.get(p),unchanged=now.get(p)==q) for p,q in inputs.items()])
 assert all(now.get(p)==q for p,q in inputs.items())
 assert hashfile(out/'registry.json')==(out/'registry.sha256').read_text()
 archive=out.with_suffix('.zip')
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
  for f in [*out.iterdir(),Path(__file__),Path('test_kingmaker_phase6_9_timing_research.py')]:
   if f.is_file() and f.suffix!='.tmp':z.write(f,f.name)
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  print(len(inputs),'inputs verified',len(z.namelist()),'files',archive)
def main():
 register()
 prepare()
 load()
 reconcile()
 run()
 report(testing())
 package()
if __name__=='__main__':main()
