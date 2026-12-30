"""Offline KINGMAKER Phase 6.8. Run from project root with the existing .venv."""
from pathlib import Path
from datetime import datetime,date,timedelta
import json,hashlib,sys,io,unittest,zipfile,itertools,math
from collections import defaultdict,Counter
from types import SimpleNamespace as NS
from functools import lru_cache
import numpy as np
import pandas as pd
import kingmaker_phase6_7_atlb_research as b
from backtest_kingmaker import _session_pivots
from strategy_variant_common import _read_rows,_lot_size_maps,_option_indexes
v,h,g,M=b.j.v,b.h,b.g,b.M
root=Path('data')
out=None
rules=dict(zip(['V'+str(i) for i in range(13)]+['F'+str(i) for i in range(1,6)],
 ['R1/S1','none','P','prior H/L','OR15','OR30','rolling20','V0 or OR15','V0 or swing2','0.25 prior ATR proximity','V0 or OR30','V0 or rolling20','V0 or prior H/L','V0 or OR15 from 10:00','V0 or OR15 from 10:30','V0 or OR15 from 11:00','V0 or OR15 from 12:00','V0 or none from 10:30']))
rates=[.0025,.001,.005,.0075,.01]
expiry={'2026-11-19','2026-11-26','2026-12-03','2026-12-10','2026-12-17','2026-12-24'}
blocked=['2026-'+s for s in ['11-26','12-01','12-04','12-07','12-15','12-23']]
def save(n,x):
 pd.DataFrame(x).to_csv(out/(n+'.csv'),index=False,float_format='%.8f')
def read(n):return pd.read_csv(out/(n+'.csv'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inventory():
 return {str(p):digest(p) for d in [Path('.'),Path('adaptive_paper_v2'),root/'comparison_1l'] for p in d.glob('*') if p.suffix in ['.py','.csv'] and 'phase6_8' not in p.name}
def register():
 global out
 out=root/b.f.localnow().strftime('kingmaker_phase6_8_%Y%m%d_%H%M%S_%f')
 out.mkdir()
 config=dict(rules=rules,parents=b.parents,capital=100000,lots=2,cap=1,expiry=sorted(expiry),supplemental_expiry=["2026-11-05"],limits=[7000,10000],rates=rates,delay=[0,1,2],primary=.0025,bootstrap=[10000,1,3,5],seed=680,selection='all 18 for all three, bootstrap all T10, best by net, combined rank .005+1, also worst combined',episodes='consecutive 5-minute same-index same-side',fallback='newly closed bar at or after start',prior='archived 23 plus matched actual preceding regular date subset',indicators=v.parent,hashes=inventory())
 f=out/'research_configuration.json'
 f.write_text(json.dumps(config,indent=2,default=str))
 (out/'frozen.sha256').write_text(digest(f))
 print(out,flush=True)
def scan():
 records=[]
 for p in root.rglob('*.csv'):
  with p.open('rb') as f:header=f.readline(2048).decode('utf8','ignore').strip().split(',')
  if not set('timestamp high low close open index symbol option_type'.split())<=set(header):continue
  if 'phase6_8' in str(p):continue
  df=pd.read_csv(p,usecols=['timestamp','index','symbol','option_type']+(['partial'] if 'partial' in header else []),low_memory=False)
  if 'partial' in df:df=df[df.partial.fillna(0).astype(str).isin(['0','0.0','False'])]
  df=df[df.option_type.isin(['INDEX','CE','PE'])]
  for (d,idx,kind),z in df.groupby([df.timestamp.str[:10],'index','option_type']):
   records.append(dict(file=str(p),day=d,index=idx,type=kind,rows=len(z),minutes=z.timestamp.nunique(),first=z.timestamp.min(),last=z.timestamp.max(),duplicates=z.duplicated(['symbol','timestamp']).sum()))
 save('archive_inventory',records)
 print(len(records),flush=True)

import csv,pickle
from backtest_rexjesusstratergy import _historical_lot_size
def previous(d):
 d-=timedelta(days=1)
 while d.weekday()>=5 or str(d) in ['2026-11-10','2026-11-24','2026-12-25']:d-=timedelta(days=1)
 return d
def swing(x,j):
 for k in range(j-2,1,-1):
  if x[k]>max(x[k-2:k]+x[k+1:k+3]):return x[k]
 return np.nan
def rolling(x,j):
 return max(x[j-20:j]) if j>=20 else np.nan
def opening(x,m,n):
 return max(x[:n//5]) if m>=n and len(x)>=n//5 else np.nan
def flags(m,price,levels,atr):
 r,p,hl,o,q,l,s=levels
 a,c,d,e,f,u,w=[price>x for x in levels]
 return dict(zip(rules,[a,True,c,d,e,f,u,a or e,a or w,price>r-.25*atr,a or f,a or u,a or d]+[a or (m>=start and e) for start in [45,75,105,165]]+[a or m>=75]))
def prepare():
 src=root/'candles'
 files={}
 for directory,first,last in [(v.v.LEGACY_CANDLES,'2026-11-01','2026-12-17'),(v.v.RECENT_CANDLES,'2026-12-21','2026-12-24')]:
  from strategy_variant_common import discover_session_files
  for day,path,complete in discover_session_files(directory):
   if first<=str(day)<=last:files[day]=(path,complete)
 assert len(files)==26
 lots=_lot_size_maps(v.p.DEFAULT_INSTRUMENT_MASTER)
 idxbars=defaultdict(list)
 for d,(path,complete) in files.items():
  with path.open(encoding='utf-8-sig') as f:
   for z in csv.DictReader(f):
    if z['option_type']=='INDEX' and z['timestamp'][:10]==str(d):idxbars[z['index'],d].append(z)
 extra=set()
 hist=src/'historical_1minute_20261209.csv'
 with hist.open(encoding='utf-8-sig') as f:
  for z in csv.DictReader(f):
   if z['option_type']!='INDEX' or z['timestamp'][:10]>='2026-11-16':continue
   d=date.fromisoformat(z['timestamp'][:10])
   if d not in files and d.weekday()<5:
    idxbars[z['index'],d].append(z);extra.add(d)
 for d in extra:
  assert all(len(idxbars[i,d])==375 for i in ['NIFTY','SENSEX']),(d,'history')
 nov13=date(2026,11,13)
 groups={'A':[sorted(d for d in files if d.day<21 or d.month==11),sorted(d for d in files if d.month==12 and d.day>=21)],
 'C':[sorted(d for d in set(files)|extra if d<=date(2026,12,8)),sorted(d for d in files if '2026-12-14'<=str(d)<='2026-12-17'),sorted(d for d in files if str(d)>='2026-12-21')]}
 piv=[];cov=[];signals=defaultdict(list);checks=[]
 for group,blocks in groups.items():
  for dates in blocks:
   sessions=[(d,*files.get(d,(hist,True))) for d in dates]
   pv,_=_session_pivots(idxbars,sessions)
   for idx in ['NIFTY','SENSEX']:
    market=v.p.build_market_data(NS(sessions=sessions,index_bars=idxbars),idx)
    ordered=market.ordered_bars
    atr=v.p._atr(ordered,14)
    highs=[float(z['high']) for z in ordered];neg=[-float(z['low']) for z in ordered]
    for d,path,complete in sessions:
     if d not in files and d!=nov13:continue
     day=str(d);raw=idxbars[idx,d];times=[v.stamp(x['timestamp']) for x in raw]
     start=datetime.combine(d,v.k.SESSION_OPEN)
     full=complete and times==[start+i*M for i in range(375)]
     level=pv.get((idx,d))
     prior=level[2] if level else None
     bars,ind,_=v.p._session_rows(market,d)
     offset=market.offsets_by_date[d]
     valid=full and prior is not None and (group=='A' or prior==previous(d))
     cov.append(dict(cohort=group,day=day,index=idx,source=path.name,minutes=len(times),duplicates=len(times)-len(set(times)),missing=375-len(set(times)),first=min(times),last=max(times),prior_bars=offset,prior=prior,expected=previous(d),actual_prior=prior==previous(d),eligible=valid,full=full))
     H,L,C,P,R,S=[np.nan]*6
     if prior:
      pre=idxbars[idx,prior]
      H=max(float(z['high']) for z in pre);L=min(float(z['low']) for z in pre);C=float(pre[-1]['close'])
      P,R,S=v.k.traditional_pivots(pre)
      assert (R,S)==level[:2]
     O=float(raw[0]['open']);hi=max(float(z['high']) for z in raw);lo=min(float(z['low']) for z in raw)
     A=atr[offset-1] if offset else np.nan
     p=dict(cohort=group,day=day,index=idx,prior=prior,H=H,L=L,C=C,previous_range=H-L,P=P,R1=R,S1=S,R2=P+H-L,S2=P-H+L,opening=O,high=hi,low=lo,gap=O-C,to_R1=R-O,to_S1=O-S,prior_ATR=A,R_ATR=(R-O)/A,S_ATR=(O-S)/A,touched_R=hi>=R if prior else None,touched_S=lo<=S if prior else None,aligned=0,pivot_signals=0)
     piv.append(p)
     for i,x in enumerate(ind):
      t=x.timestamp
      if not v.p.ENTRY_START<=t.time()<v.p.ENTRY_CUTOFF:continue
      side=v.p.kingmaker_entry_side(x,resistance_1=-np.inf,support_1=np.inf,config=v.parent)
      if not side:continue
      p['aligned']+=1
      if prior is None:continue
      sign=1 if side=='CE' else -1
      j=i+offset;m=int((t-start)/M);xs=highs if sign==1 else neg
      r=R if sign==1 else -S;pr=atr[j-1];px=sign*x.close
      levels=[r,sign*P,H if sign==1 else -L,opening(xs[offset:j+1],m,15),opening(xs[offset:j+1],m,30),rolling(xs,j),swing(xs,j)]
      hit=flags(m,px,levels,pr)
      assert hit['V0']==bool(v.p.kingmaker_entry_side(x,resistance_1=R,support_1=S,config=v.parent))
      p['pivot_signals']+=int(hit['V0'])
      if not valid:continue
      flip=next((y.timestamp for y in ind[i+1:] if v.k.exit_reason(side,y)),start+365*M)
      key=idx+' '+str(t)
      future=ind[i+1:]
      a=NS(key=key,idx=idx,t=t,day=day,side=side,sign=sign,start=m,hit=hit,levels=levels,px=px,why='',flip=min(flip,start+365*M),
       reached=any(sign*y.close>r for y in future),reversed=any(y.supertrend_direction==-sign for y in future),
       nextclose=sign*future[0].close,inside=future[0].bollinger_lower<=future[0].close<=future[0].bollinger_upper,
       invalid=sign*future[0].close<(float(bars[i]['low']) if sign==1 else -float(bars[i]['high'])),
       info=dict(day=day,time=t,index=idx,side=side,spot=x.close,rsi=x.rsi,trend=x.supertrend_direction,upper=x.bollinger_upper,lower=x.bollinger_lower,R1=R,S1=S,distance=r-px,distance_pct=(r-px)*100/x.close,distance_ATR=(r-px)/pr,ATR=atr[j],prior_ATR=pr,gap=O-C))
      signals[group,day].append(a)
 save('daily_pivot_calculations',piv);save('session_coverage',cov)
 print('pivot rows',len(piv),flush=True)
 for d in sorted(set(files)|{nov13}):
  day=str(d)
  cand=[a for c in groups for a in signals[c,day]]
  if not cand:continue
  if d==nov13:
   rows=[]
   with (src/'historical_1minute_20261120.csv').open(encoding='utf8') as fh:
    for z in csv.DictReader(fh):
     if z['timestamp'][:10]==day and z['option_type'] in ['CE','PE']:
      z['lot_size']=str(_historical_lot_size(z,lots));rows.append(z)
  else:rows=_read_rows(files[d][0],lots)
  options,chains=_option_indexes({d:rows})
  for a in cand:
   t=a.t
   choice=v.p.select_option_contract(index=a.idx,side=a.side,signal_time=t,spot_close=a.info['spot'],options_by_time=options,selection_mode='kingmaker')
   if not choice:a.why='selection';continue
   z=choice[0];sym=z['symbol']
   assert v.stamp(z['timestamp'])==t-M
   chain=[x for x in chains[a.idx,sym] if not int(x.get('partial') or 0)]
   by={v.stamp(x['timestamp']):x for x in chain}
   times=[t+i*M for i in range(366-a.start)]
   missing=[w for w in times if w not in by or not all(float(by[w][k] or 0)>0 for k in ['open','low','high','close'])]
   checks.append(dict(key=a.key,symbol=sym,expiry=z['expiry'],lot=z['lot_size'],missing=len(missing),duplicates=len(chain)-len(by),first_gap=missing[0] if missing else None))
   if missing or len(chain)!=len(by):a.why='chain gap or duplicate';continue
   a.sym=sym;a.expiry=z['expiry'];a.q=int(z['lot_size'])*2;a.strike=z['strike'];a.tick=.05;a.times=times;a.e=t
   a.b=int((a.flip-t)/M);a.st=a.b if a.b<len(times)-1 else None
   a.bars={5:(np.arange(5,len(times),5),)}
   for field in ['open','high','low','close','volume']:setattr(a,field,np.array([float(by[w][field] or 0) for w in times]))
   a.volprev=[float(z['volume'] or 0),*a.volume[:2]]
   a.info.update(symbol=sym,strike=a.strike,expiry=a.expiry,premium=float(z['close']),volume=a.volprev[0],entry_estimate=h.price(a.open[0],.0025,True,a.tick))
  del rows,options,chains
 save('contract_audit',checks)
 for key in signals:signals[key].sort(key=lambda a:(a.t,a.idx))
 original=set(pd.read_csv(root/'comparison_1l/inputs/signal_coverage.csv').key)
 assert {a.key for (c,d),arr in signals.items() if c=='A' for a in arr if a.hit['V0']}==original
 with (out/'prepared.tmp').open('wb') as f:pickle.dump(dict(signals),f)
 print('ready',Counter(a.why for arr in signals.values() for a in arr))

def load():
 global sig,days,bykey
 with (out/'prepared.tmp').open('rb') as f:sig=pickle.load(f)
 cov=read('session_coverage')
 days={c:sorted(df.day.unique()) for c,df in cov[cov.eligible].groupby('cohort')}
 bykey={(c,a.key):a for (c,d),arr in sig.items() for a in arr}
 assert all(not a.why for a in bykey.values()),'Incomplete option path requires explicit gap audit'
 trade.cache_clear()
def limit(day,policy='mixed'):
 if policy=='off':return np.inf
 return 7000 if policy=='mixed' and day in expiry|{'2026-11-05'} else 10000
def mark(a,z,x):
 px=h.price(x,z['rate'],False,a.tick)
 return round((px-z['buy'])*a.q-z['entryfee']-g.fee(a.idx,px,a.q,False),2)
def stop(a,z,cap,delay):
 for j in range(z['i'],z['j']):
  if mark(a,z,a.low[j])<=-cap:
   u=min(j+1+delay,len(a.times)-1)
   if u<z['j']:
    z['decision']=a.times[j+1]
    h.close(z,a,u,'daily',False)
   return a.times[j]
@lru_cache(None)
def trade(c,key,name,r,delay,policy):
 a=bykey[c,key]
 if a.why:return None,a.why
 if a.idx=='SENSEX' and a.day==a.expiry[:10]:return None,'same-day SENSEX'
 if a.volprev[delay]<a.q:return None,'volume'
 z=h.order(a,b.parents[name],delay,delay,r,r,False,'',False)
 cap=limit(a.day,policy)
 breach=stop(a,z,cap,delay)
 j=z['j'];raw=a.open[delay];cost=z['cost']+z['entryfee']
 if z['d_activation'] and z['d_activation']>z['exit']:z['d_activation']=None
 z.update(debit=cost,gross=(z['sell']-z['buy'])*a.q,fees=z['entryfee']+z['exitfee'],slippage=((z['buy']-raw)+(z['raw']-z['sell']))*a.q,limit=cap,breach=breach,overshoot=max(0,-z['net']-cap))
 assert j>delay and a.times[j]<=a.t.replace(hour=15,minute=20)
 return z,''
def replay(c,name,k,r=.0025,delay=0,policy='mixed',subset=None):
 cash=100000;rows={};skips=[]
 for day in (days[c] if subset is None else subset):
  pending=None
  for a in sig[c,day]:
   if not a.hit[k] or (pending and a.t<=pending):continue
   if a.idx=='SENSEX' and a.day==a.expiry[:10]:
    skips.append((a.key,'expiry'));continue
   pending=a.t+delay*M
   z,why=trade(c,a.key,name,r,delay,policy)
   if z and z['debit']>cash:why='cash'
   if why:skips.append((a.key,why));continue
   rows[day]=z;cash+=z['net'];break
 return rows,skips
def draw(x):
 path=np.r_[0,x]
 return float((np.maximum.accumulate(path)-path).max())
def values(rows,D):
 return np.array([rows.get(d,{}).get('net',0.) for d in D])
def metrics(c,rows,D):
 y=values(rows,D);tr=[rows[d] for d in D if d in rows]
 equity=[];balance=need=0;fund=[]
 for z in tr:
  a=bykey[c,z['key']];debit=z['debit'];fund.append(debit);need=max(need,debit-balance)
  equity.extend(balance+a.open[z['i']:z['j']]*a.q-debit)
  balance+=z['net'];equity.append(balance)
 n=len(tr);w=y[y>0];l=y[y<0];net=sum(y)
 total=lambda key:sum(z[key] for z in tr)
 top=sorted(w,reverse=True)
 streak=max([len(list(seq)) for neg,seq in itertools.groupby(tr,lambda z:z['net']<0) if neg]+[0])
 dd=draw(equity)
 return dict(archive=26 if c=='A' else 27,sessions=len(D),active=n,no_trade=len(D)-n,frequency=100*n/len(D),trades=n,wins=len(w),losses=len(l),win_pct=100*len(w)/n if n else 0,
  gross=total('gross'),net=net,charges=total('fees'),slippage=total('slippage'),avg_active=net/n if n else 0,avg_session=y.mean(),median=np.median(y),avg_win=w.mean() if len(w) else None,avg_loss=l.mean() if len(l) else None,
  pf=-sum(w)/sum(l) if len(l) else None,expectancy=net/n if n else None,mtm_dd=dd,realized_dd=draw(y.cumsum()),worst=min(y),streak=streak,recovery=net/dd if dd else None,avg_cap=np.mean(fund) if n else 0,max_cap=max(fund,default=0),required=need,
  ex1=net-sum(top[:1]),ex2=net-sum(top[:2]),ex3=net-sum(top[:3]),top3_pct=100*sum(top[:3])/net if net else None,
  nov=sum(q for q,d in zip(y,D) if d[5:7]=='11'),dec=sum(q for q,d in zip(y,D) if d[5:7]=='12'),overshoot=max([z['overshoot'] for z in tr]+[0]),stop_hits=sum(z['breach'] is not None for z in tr),days2=int(sum(y>=2000)),days3=int(sum(y>=3000)))
def reconcile():
 checks=[]
 archive=pd.read_csv(root/'comparison_1l/sensex_expiry_7000.csv')
 check=read('daily_pivot_calculations')
 for d,counts in zip(blocked,[(10,7),(6,5),(4,5),(4,4),(5,5),(7,12)]):
  assert tuple(check.query("cohort=='A' and day==@d").sort_values('index').aligned)==counts
 assert len(days['A'])==23
 for name in b.parents:
  for policy,col in [('off','original'),('flat','sl10'),('mixed','mixed')]:
   rows,_=replay('A',name,'V0',policy=policy)
   ref=archive[archive.strategy==name].set_index('date')
   assert set(rows)==set(ref.index)
   for day,z in rows.items():
    assert ref.loc[day,'symbol']==z['symbol'] and abs(z['net']-ref.loc[day,col])<.005,(day,name,policy,z['net'],ref.loc[day,col])
   s=metrics('A',rows,days['A'])
   checks.append(dict(strategy=name,policy=policy,reference=ref[col].sum(),difference=s['net']-ref[col].sum(),**s))
   if name=='T10' and policy=='mixed':
    assert s['wins']==12 and abs(s['avg_cap']-32822)<1 and abs(s['max_cap']-35777)<1 and round(s['worst'])==-7731
 save('baseline_reconciliation',checks)
 print(pd.DataFrame(checks)[['strategy','policy','net','mtm_dd','avg_cap']])

def diagnose(a,z,k):
 j=z['j'];y=a.high[:j];w=a.low[:j]
 high=y.argmax();mx=mark(a,z,y.max());mn=mark(a,z,w.min())
 obs={f'pnl_{i}m':mark(a,z,a.open[i]) if i<len(a.open) else None for i in [1,3,5,10,15,30,60]}
 levels=a.levels
 ids={'V0':[0],'V1':[],'V2':[1],'V3':[2],'V4':[3],'V5':[4],'V6':[5],'V7':[0,3],'V8':[0,6],'V10':[0,4],'V11':[0,5],'V12':[0,2]}
 if k=='V9':gates=[levels[0]-.25*a.info['prior_ATR']]
 elif k=='F5' and a.start>=75:gates=[]
 else:gates=[levels[i] for i in ids.get(k,[0,3] if a.start>={'F1':45,'F2':75,'F3':105,'F4':165}.get(k,999) else [0]) if a.px>levels[i]]
 return dict(**obs,peak_minute=int(high),peak_time=a.times[high],MFE=y.max()-z['buy'],MAE=w.min()-z['buy'],max_profit=mx,max_loss=mn,giveback=mx-z['net'],
  best5_pct=100*(max(a.high[:5])/z['buy']-1),adverse5=mark(a,z,min(a.low[:5])),inside_band=a.inside,signal_invalid=a.invalid,
  level_invalid=all(a.nextclose<=l for l in gates) if gates else None,negative5=obs['pnl_5m']<0,immediate_failure=max(a.high[:5])<1.05*z['buy'] and z['net']<0)
def forensic():
 allbars=[];episodes=[];first=[];diag=[]
 for day in blocked:
  arr=sig['A',day];last={};no=0
  for a in arr:
   assert not a.hit['V0']
   idx=a.idx,a.side
   if idx not in last or last[idx].last+5*M!=a.t:
    no+=1
    e=NS(day=day,episode=day+'-'+str(no),index=a.idx,side=a.side,first=a.t,count=0,entry=None,net=None,later_pivot=a.reached,reversal=a.reversed)
    last[idx]=e;episodes.append(e)
   e=last[idx];e.last=a.t;e.count+=1
   z,reason=trade('A',a.key,'T10',.0025,0,'mixed')
   rec=dict(a.info,episode=e.episode,skip=reason,eligible=bool(z))
   allbars.append(rec)
   if z and not e.entry:e.entry=a.t;e.net=z['net']
   diag.append(rec|z|diagnose(a,z,'V1') if z else rec)
  z=replay('A','T10','V1',subset=[day])[0].get(day,{})
  first.append(dict(day=day,candles=len(arr),episodes=no,executable=sum(t['eligible'] for t in allbars if t['day']==day))|z)
 assert len(allbars)==74
 save('all_74_blocked_candles',allbars);save('deduplicated_signal_episodes',[vars(e) for e in episodes]);save('blocked_trade_counterfactuals',diag)
 save('no_trade_day_forensics',first)
 print('episodes',len(episodes),sum(bool(e.entry) for e in episodes))
def compare(base,rows,d):
 a=base.get(d,{});z=rows.get(d,{})
 status=('inactive' if not z else 'added') if not a else ('removed' if not z else 'same' if a['key']==z['key'] else 'replaced')
 x=dict(day=d,status=status,delta=z.get('net',0)-a.get('net',0),earlier=bool(a and z and z['entry']<a['entry']))
 for key in ['key','symbol','entry','strike','buy','net','side','index','exit']:
  x['old_'+key]=a.get(key);x['new_'+key]=z.get(key)
 return x
def attributes(pairs):
 added=[p for p in pairs if p['status']=='added']
 changed=[p for p in pairs if p['status'] in ('replaced','removed')]
 result=dict(added=len(added),added_wins=sum(p['delta']>0 for p in added),added_losses=sum(p['delta']<0 for p in added),inactive_profit=sum(p['delta'] for p in added),
  displaced_wins=sum(p['old_net']>0 for p in changed),displaced_losses=sum(p['old_net']<0 for p in changed),
  winners_to_losses=sum(p['old_net']>0 and (p['new_net'] or 0)<0 for p in changed),changed_delta=sum(p['delta'] for p in changed),
  earlier=sum(p['earlier'] for p in changed),early_downside=sum(min(0,p['delta']) for p in changed if p['earlier']),early_upside=sum(max(0,p['delta']) for p in changed if p['earlier']))
 return result
def boot(y,base,rng):
 n=len(y)
 for size in (1,3,5):
  start=rng.integers(n,size=(10000,math.ceil(n/size)))
  ix=((start[:,:,None]+np.arange(size))%n).reshape(10000,-1)[:,:n]
  eq=np.c_[np.zeros(10000),y[ix].cumsum(1)]
  dd=(np.maximum.accumulate(eq,axis=1)-eq).max(1)
  total=eq[:,-1];delta=total-base[ix].sum(1)
  yield dict(block=size,n=10000,median=np.median(total),p05=np.percentile(total,5),p95_dd=np.percentile(dd,95),delta05=np.percentile(delta,5),delta50=np.median(delta),delta95=np.percentile(delta,95),under_pct=100*np.mean(delta<-.005),tie_pct=100*np.mean(abs(delta)<.005))
def analyze():
 forensic()
 stress=[];summary=[];ledger=[];daily=[];pairs=[];hybrid=[];split=[];bootstrap=[];income=[];loo=[];sub=[];skip=[]
 for c,D in days.items():
  for name in ['T10','C11','P6-R']:
   for rate,delay in itertools.product(rates,range(3)):
    main=(rate,delay)==(.0025,0)
    for k in rules:
     rows,skips=replay(c,name,k,rate,delay)
     if k=='V0':base=rows
     tag=dict(cohort=c,strategy=name,variant=k)
     s=metrics(c,rows,D)
     comp=[compare(base,rows,d) for d in D]
     attrs=attributes(comp)
     rec=tag|s|attrs
     stress.append(rec|dict(rate=rate,delay=delay,volume_skips=sum(why=='volume' for _,why in skips),capital_skips=sum(why=='cash' for _,why in skips)))
     if not main:continue
     y=values(rows,D);orig=values(base,D)
     assert abs(s['net']-orig.sum()-attrs['inactive_profit']-attrs['changed_delta'])<.01
     summary.append(rec)
     pairs.extend(tag|p for p in comp)
     skip.extend(tag|dict(key=t,skip=why) for t,why in skips)
     for ix,d in enumerate(D):
      z=rows.get(d)
      daily.append(tag|dict(day=d,net=y[ix],equity=100000+sum(y[:ix+1]),active=bool(z)))
      loo.append(tag|dict(omitted=d,net=sum(y)-y[ix],delta=sum(y-orig)-y[ix]+orig[ix]))
      if not z:continue
      a=bykey[c,z['key']]
      row=tag|z|dict(status=comp[ix]['status'],distance_ATR=a.info['distance_ATR'])|diagnose(a,z,k)
      ledger.append(row)
      if k=='V7':
       branch='C both' if a.hit['V0'] and a.hit['V4'] else 'A pivot' if a.hit['V0'] else 'B opening'
       hybrid.append(tag|comp[ix]|dict(branch=branch,D_earlier_or=comp[ix]['earlier'] and a.hit['V4'],E_new_or=comp[ix]['status']=='added' and a.hit['V4']))
     for f in ['index','side','month']:
      for val in dict(index=['NIFTY','SENSEX'],side=['CE','PE'],month=['11','12'])[f]:
       dates=[d for d in D if (d[5:7]==val if f=='month' else rows.get(d,{}).get(f)==val)]
       trades=[rows[d] for d in dates if d in rows]
       split.append(tag|dict(field=f,value=val,trades=len(trades),wins=sum(z['net']>0 for z in trades),net=sum(z['net'] for z in trades),gross=sum(z['gross'] for z in trades),fees=sum(z['fees'] for z in trades),delta=sum(values(rows,dates)-values(base,dates)) if f=='month' else None))
     for level in [1000,2000,3000,5000,10000,-2000,-5000,-7000,-10000]:
      count=int(sum(y>=level if level>0 else y<level))
      income.append(tag|dict(threshold=level,count=count,active_pct=count*100/len(rows),all_pct=count*100/len(D)))
     if name=='T10':
      bootstrap.extend(tag|t for t in boot(y,orig,np.random.default_rng(680)))
     for label,dates in [('matched22',sorted(set(days['A'])&set(days['C']))),('strict21',[d for d in days['A'] if d not in ['2026-11-16','2026-12-14']]),('B_recovered',['2026-11-05']),('supplement',['2026-11-13']),('calendar_original_files',[d for d in days['C'] if d!='2026-11-13'])]:
      if set(dates)<=set(D):
       local=replay(c,name,k,subset=dates)[0]
       sub.append(tag|dict(sample=label)|metrics(c,local,dates))
 for n,x in [('daily_pnl_comparison',daily),('original_vs_replacement_trades',pairs),('v7_hybrid_analysis',hybrid),('monthly_comparison',split),('daily_income_targets',income),('bootstrap_results',bootstrap),('leave_one_out',loo),('subset_comparison',sub),('skipped',skip),('trade_ledger',ledger)]:save(n,x)
 df=pd.DataFrame(stress)
 keys=['cohort','strategy','variant']
 for col in ['net','win_pct','mtm_dd','trades','worst']:
  primary=df.groupby(keys)[col].transform('first')
  df['change_'+col]=df[col]-primary
  if col=='net':df['retention_pct']=100*df.net/primary
 save('execution_stress_matrix',df)
 L=pd.DataFrame(summary).set_index(keys)
 for label,r,i in [('slip',.005,0),('late',.0025,1),('combined',.005,1)]:
  tmp=df[(df.rate==r)&(df.delay==i)].set_index(keys)
  L[label+'_net']=tmp.net;L[label+'_retention']=tmp.retention_pct
 L['worst_combined']=df[(df.rate>=.005)&(df.delay>=1)].groupby(keys).net.min()
 L=L.reset_index()
 for _,block in L.groupby(['cohort','strategy']):
  orig=block.iloc[0]
  score=[block.active>=19,block.win_pct>=70,block.net>orig.net,block.mtm_dd<=orig.mtm_dd,block.worst>-10000,(block.nov>0)&(block.dec>0),block.inactive_profit>0,block.slip_retention>=90,block.late_retention>=85,block.days2>orig.days2,block.days3>orig.days3]
  L.loc[block.index,'targets_met']=sum(x.astype(int) for x in score)
  L.loc[block.index,'all_targets']=np.logical_and.reduce(score)
 L=L.sort_values(['cohort','strategy','net'],ascending=[True,False,False])
 save('complete_leaderboard',L);save('three_strategy_comparison',L)
 for file,cols in [('capital_requirements','avg_cap max_cap required'),('winner_concentration','net top3_pct ex1 ex2 ex3'),('incremental_profit_attribution','net added added_wins added_losses inactive_profit displaced_wins displaced_losses winners_to_losses changed_delta earlier early_downside early_upside')]:save(file,L[keys+cols.split()])
 t=L[L.strategy=='T10']
 for file,names in [('pivot_removal_results',['V0','V1']),('alternative_breakout_results',list(rules)[:13]),('opening_range_results',['V0','V4','V5','V7','V10']),('fallback_strategy_results',['V0']+list(rules)[13:])]:save(file,t[t.variant.isin(names)])
 tr=pd.DataFrame(ledger)
 save('false_breakout_analysis',tr[keys+['day','key','status','pnl_1m','pnl_3m','pnl_5m','best5_pct','adverse5','inside_band','level_invalid','signal_invalid','negative5','immediate_failure','net']])
 save('false_breakout_summary',tr.groupby(keys+['status']).agg(trades=('net','size'),failures=('immediate_failure','sum'),negative5=('negative5','sum'),inside=('inside_band','sum'),invalid=('signal_invalid','sum'),net=('net','sum')).reset_index())
 print('completed',len(df),len(tr))

def testing():
 import test_kingmaker_phase6_8_pivot_research as t
 t.k=sys.modules[__name__]
 stream=io.StringIO()
 result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
 (out/'automated_test_results.txt').write_text(stream.getvalue())
 print('Tests',result.testsRun,'failures',len(result.failures),'errors',len(result.errors))
 if not result.wasSuccessful():raise AssertionError(stream.getvalue()[-1300:])

from html import escape
def charts():
 T=read('complete_leaderboard').query("cohort=='A' and strategy=='T10'").set_index('variant').loc[list(rules)]
 tr=read('trade_ledger').query("cohort=='A' and strategy=='T10'")
 d=read('daily_pnl_comparison').query("cohort=='A' and strategy=='T10'").pivot(index='day',columns='variant',values='net')
 st=read('execution_stress_matrix').query("cohort=='A' and strategy=='T10'")
 cols=['#116764','#ce542d','#4f60b2','#916227']
 gallery=[]
 def label(x,y,s,size=14,col='#20394d',align='start'):
  return f'<text x="{x}" y="{y}" fill="{col}" text-anchor="{align}" font-size="{size}">{escape(str(s))}</text>'
 def line(x,y,u,v,col='#d8e2e8'):
  return f'<path d="M{x} {y}L{u} {v}" stroke="{col}"/>'
 def rect(x,y,w,h,c,title=''):
  return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="2"><title>{escape(title)}</title></rect>'
 def emit(file,title,note,body):
  svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 520" font-family="Segoe UI,Arial,sans-serif">'+rect(0,0,1080,520,'#ffffff')+label(35,32,'KINGMAKER    /    6.8      •      T10     /     23 archived sessions',14,cols[0])+label(35,70,title,28)+label(35,99,note,16)+body+'</svg>'
  (out/(file+'.svg')).write_text(svg,encoding='utf8')
  gallery.append(svg)
 def plot(file,title,note,frame,curve=False):
  names=frame.columns
  N=len(frame);step=935/N
  a=frame.to_numpy();low=min(0,a.min());high=max(0,a.max())
  Y=lambda z:445-(z-low)*280/(high-low or 1)
  s=''.join(label(96,Y(t)+5,f'{t:,.0f}',13,align='end')+line(102,Y(t),1048,Y(t)) for t in np.linspace(low,high,5))
  s+=line(102,Y(0),1048,Y(0),'#718896')
  for j,n in enumerate(names):
   col=cols[j];s+=rect(115+j*222,123,16,13,col)+label(138+j*222,135,n)
   points=''
   for i,(idx,val) in enumerate(frame[n].items()):
    x=110+(i+.5)*step;y=Y(val)
    if j==0:s+=label(x,471,str(idx)[5:].replace('-','/') if N==23 else idx,12,align='middle')
    tip=f'{idx}  {n}  {val:,.2f}'
    if curve:
     points+=f'{x},{y} ';s+=f'<circle cx="{x}" cy="{y}" r="3.5" fill="{col}"><title>{tip}</title></circle>'
    else:
     w=step*.82/len(names);s+=rect(x-step*.41+j*w,min(y,Y(0)),w-1,abs(y-Y(0)),col,tip)
   if curve:s+=f'<polyline fill="none" stroke="{col}" stroke-width="2.8" points="{points}"/>'
  emit(file,title,note,s)
 keys=['V0','V1','V7','F4']
 plot('equity','Equity after each session','INR 100,000 at inception. Gaps between archived dates are compressed.',100000+d[keys].cumsum(),True)
 plot('daily','Daily net profit and loss','INR after fees and modeled slippage. Inactive sessions contribute zero.',d[keys])
 plot('drawdown','Maximum drawdown','INR from peak to trough. Open positions marked at minute opens.',T[['mtm_dd','realized_dd']].rename(columns={'mtm_dd':'Intraday','realized_dd':'Daily closes'}))
 plot('frequency','Trading frequency','Counts across all 23 sessions. Thresholds use net P&L.',T[['active','days2','days3']].rename(columns={'active':'Active','days2':'INR 2,000+','days3':'INR 3,000+'}))
 plot('opening_range','Opening range comparison','Net INR. V4 and V5 use the opening range alone. V7 and V10 retain the pivot branch.',T.loc[['V0','V4','V5','V7','V10'],['net','combined_net']].rename(columns={'net':'Primary','combined_net':'0.50% + 1 minute'}))
 plot('added','Previously inactive dates','Counts of new winning days above zero and new losing days below zero.',pd.DataFrame({'Added wins':T.added_wins,'Added losses':-T.added_losses}))
 plot('displaced','Original profitable trades displaced','Count of changed or omitted winners and the subset that flipped to losses.',T[['displaced_wins','winners_to_losses']].rename(columns={'displaced_wins':'Displaced','winners_to_losses':'Replaced with loss'}))
 times=tr[tr.status.isin(['added','replaced'])].copy()
 times['hour']=times.entry.str[11:13]
 times['type']=times.variant.map(lambda s:'Fallbacks' if s[0]=='F' else 'V1' if s=='V1' else 'V2 to V12')
 plot('entry_time','New entry times by hour, IST','Trade counts pooled over variants. The same market event can occur more than once.',pd.crosstab(times.hour,times.type).reindex(['09','10','11','12','13','14'],fill_value=0))
 plot('false_breakouts','Failures within five minutes','Failure means a losing exit and less than 5% initial upside. Negative marks use estimated liquidation costs.',tr.groupby('variant')[['immediate_failure','negative5']].mean().loc[list(rules)].rename(columns={'immediate_failure':'Failure %','negative5':'Negative at 5 min %'})*100)
 def scatter(file,title,note,frame,x,y):
  s=''
  def scale(q):return (q-q.min())/(q.max()-q.min())
  for t in np.arange(0,1.01,.25):
   s+=line(120,420-t*260,990,420-t*260)+label(105,425-t*260,f'{frame[y].min()+t*frame[y].max()-t*frame[y].min():,.0f}',align='end')+label(120+t*870,452,f'{frame[x].min()+t*(frame[x].max()-frame[x].min()):,.2f}',align='middle')
  coords=defaultdict(list)
  for idx,X,Y in zip(frame.index,scale(frame[x]),scale(frame[y])):coords[120+870*X,420-260*Y].append(str(idx))
  shifts={'V9':16,'V10':-12,'F2':18,'V1/V2':-14,'V8':20,'V6/V11':18,'F4':-11,'V12':-14}
  for (X,Y),ids in coords.items():
   id='/'.join(ids);c=cols[0 if frame.loc[ids[0],y]>=0 else 1]
   tip=f'{id}  {frame.loc[ids[0],x]:.3f} / {frame.loc[ids[0],y]:,.2f}'
   s+=f'<circle cx="{X}" cy="{Y}" r="5" opacity=".8" fill="{c}"><title>{tip}</title></circle>'
   if file=='risk_return':s+=label(X+7,Y+shifts.get(id,-7),id,13)
  emit(file,title,note,s)
 scatter('risk_return','Risk and return','Horizontal axis shows maximum MTM drawdown in INR. Vertical axis shows net profit in INR.',T,'mtm_dd','net')
 cf=read('blocked_trade_counterfactuals').dropna(subset=['net']).copy()
 cf.index=cf.key
 scatter('pivot_distance','Distance to pivot and subsequent P&L','Horizontal axis in prior ATR units. Vertical axis in INR. Overlapping candle trades are diagnostic only.',cf,'distance_ATR','net')
 s=''
 for j,k in enumerate(keys):
  m=st[st.variant==k].pivot(index='rate',columns='delay',values='net')
  x=28+262*j;s+=label(x+115,143,k,18,align='middle')
  for i in range(3):s+=label(x+77+i*69,171,str(i)+'m',align='middle')
  for i,(r,row) in enumerate(m.iterrows()):
   s+=label(x,209+i*52,f'{r*100:g}%',12)
   for q,z in enumerate(row):
    s+=rect(x+45+69*q,184+i*52,67,43,('#b7402e' if z<0 else '#b6d7d6' if z<30000 else '#39847e' if z<70000 else '#125655'))+label(x+78+69*q,211+i*52,f'{z:,.0f}',13,'#183745' if 0<=z<30000 else 'white','middle')
 emit('stress_heatmap','Execution stress','Net INR by adverse slippage per side and added delay on both legs. Darker green indicates higher profit.',s)
 (out/'charts.html').write_text('<meta charset="utf-8"><title>KINGMAKER 6.8</title><style>body{background:#eaf0f4;margin:3% auto;max-width:1160px}svg{display:block;margin:22px auto;width:99%}@media print{svg{break-inside:avoid}}</style>'+''.join(gallery),encoding='utf8')

def table(x,cols):
 cols=cols.split()
 def fmt(v):
  if pd.isna(v):return '–'
  if isinstance(v,(float,np.floating)):return f'{v:,.2f}'
  return str(v)
 return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols)]+['| '+' | '.join(map(fmt,row))+' |' for row in x[cols].itertuples(index=False,name=None)])
def supplement():
 rec=[]
 for d,msg,action in [
 ('2026-11-05','Pivot history missing in original block','Use Nov 4 and preceding full historical index days for C and B'),
 ('2026-11-13','Additional day with historical monthly contracts','Limited chain supplement in C, report separately'),
 ('2026-11-16','Legacy pivot sourced from Nov 5','Use Nov 13 in C'),
 ('2026-12-09','Original index file stops 11:07. Other partial file extends to 12:34','Diagnostics only'),
 ('2026-12-14','Legacy pivot sourced from Dec 8','Exclude from C because Dec 11 is missing'),
 ('2026-12-21','No Dec 18 prior session','Warm up only for Dec 22')]:
  rec.append(dict(day=d,finding=msg,action=action))
 save('missing_session_recovery',rec)
 calendar=[]
 inv=read('archive_inventory')
 for d in pd.date_range('2026-11-04','2026-12-24'):
  day=str(d.date())
  raw=inv[(inv.day==day)&(inv.type=='INDEX')]
  calendar.append(dict(day=day,weekday=d.day_name(),previous_regular=previous(d.date()),holiday=day in ['2026-11-10','2026-11-24'],weekend=d.weekday()>=5,max_index_minutes=raw.minutes.max() if len(raw) else 0,archived=day in days['A'],corrected=day in days['C'],expiry_limit=limit(day)))
 save('calendar_audit',calendar)
 tr=read('trade_ledger')
 pairs=read('original_vs_replacement_trades')
 daily=read('daily_pnl_comparison')
 secondary=[]
 for c in days:
  frame=daily[daily.cohort==c].pivot(index='day',columns=['strategy','variant'],values='net')
  for name in ['C11','P6-R']:
   for k in rules:
    secondary.extend(dict(cohort=c,strategy=name,variant=k,**q) for q in boot(frame[name,k].values,frame['T10','V0'].values,np.random.default_rng(680)))
 save('secondary_bootstrap',secondary)
 f=read('v7_hybrid_analysis')
 save('v7_branches',f.groupby(['cohort','strategy','branch']).agg(n=('new_net','size'),net=('new_net','sum'),delta=('delta','sum'),earlier=('D_earlier_or','sum'),new_days=('E_new_or','sum')).reset_index())
 save('first_eligible_per_day',tr[(tr.strategy=='T10')&(tr.variant=='V1')])
 save('recovered_daily',tr[(tr.cohort=='C')&tr.day.isin(['2026-11-05','2026-11-13'])])
 save('risk_curve',pd.concat([dx.assign(realized_drawdown=dx.equity.cummax().clip(lower=100000)-dx.equity) for _,dx in daily.groupby(['cohort','strategy','variant'])]))
 controls=read('baseline_reconciliation')
 save('baseline_trades',tr[tr.variant=='V0'])
 save('inactive_day_detail',pairs[pairs.status=='added'])
 summary=read('complete_leaderboard')
 chosen=summary[(summary.cohort=='A')&(((summary.strategy=='T10')&summary.variant.isin(['V0','V1','V2','V3','V4','V5','V7','V12','F4']))|((summary.strategy!='T10')&summary.variant.isin(['V0','V9'])))]
 save('final_comparison',chosen)
 save('incomplete_diagnostics',read('daily_pivot_calculations').query("day=='2026-12-09'"))
 meta=json.loads((out/'research_configuration.json').read_text())
 save('preservation',[dict(path=p,sha256=x,unchanged=digest(Path(p))==x) for p,x in meta['hashes'].items()])
 (out/'data_quality_report.md').write_text("""# Market data and calendar audit

The [NSE derivatives holiday circular](https://nsearchives.nseindia.com/content/circulars/FAOP71777.pdf) lists November 10 and 24 as holidays. November 25 follows November 23. The [BSE expiry notice](https://d14kmd90dujuk0.cloudfront.net/communication_emailers/20250623-59.pdf) specifies Thursday weekly expiry. The original expiry set comes from the archived instruments and decision records. November 5 is treated as a Thursday expiry in the recovered sample only. Its date was outside the primary registration's expiry list. No data from that day enter A.

## Coverage

A reproduces the archive. Its 23 eligible dates are a historical reporting convention. Two of them use stale references. The older code takes the last complete session in the same replay block even across missing dates. November 16 used November 5, and December 14 used December 8. A new block resets pivots and indicator history on December 21. The original 26 sessions are not consecutive market days.

B recovers November 5 by carrying October and early November index history from historical_1minute_20261209.csv. Both November 4 series have 375 regular bars. The intraday option file for November 5 contains a limited selection of available maturities. B alone is one observation.

C uses real preceding regular sessions throughout. It includes November 5 and the separate November 13 historical contract snapshot, corrects November 16, excludes December 14, and keeps December 9 and 21 out. Its 24 dates form a calendar-corrected sensitivity sample with limited contract coverage. The November 13 underlying comes from the multi-date historical file and options from historical_1minute_20261120.csv. This is a restricted monthly universe, not evidence of full exchange coverage. The 23-date calendar_original_files variant excludes this extra snapshot. The matched22 subset compares identical dates across A and C. Strict21 excludes both stale dates and both supplemental dates. Other isolated historical observations contain only index, partial contracts, proxies or short sessions and were not added. The November 8 special session is excluded from regular-hours warm-up. A fixed 09:15–15:29 grid is required. Missing sessions are not zero-return days.

D covers incomplete data only. The original December 9 file has 113 minutes per index through 11:07. A separate partial recording extends to 12:34 but leaves the afternoon unavailable. December 10 is partial. No complete December 11 or 18 was found. The December 14 and 21 underlying bars start warm-up blocks in C. Using December 17 in place of December 18 would be stale. Daily OHLC in incomplete diagnostics reflects the observed portion only.

## Checks and limits

archive_inventory.csv lists workspace candle CSV snapshots under data by date, instrument class and index. Timestamps duplicated across different symbols are normal. Duplicates within each selected symbol are checked separately. session_coverage.csv records the expected and effective previous dates, history lengths, gaps, duplicates and first and last timestamps. contract_audit.csv covers the selected paths. All selected paths used complete positive OHLC from the chosen entry boundary to 15:20. The run aborts on an incomplete selected path to avoid a future-dependent selection filter. Volume flags at exit are diagnostic. Historical candle opens do not establish executable depth or simultaneous bid/ask quotes.

Indicators use closed five-minute bars with Wilder RSI(14), SuperTrend(10,3), Bollinger(20,2), and strict RSI >55 or <45. The first full day of a block supplies 75 bars before the next day's entries. ATR uses the initial 14-bar true range mean then Wilder smoothing. Rolling ranges exclude the current bar and carry across sessions within a block. Confirmed swings require two strictly lower highs or higher lows on each side. No current daily extrema enter a decision. Session quality defines retrospective matched research coverage. It is not an intraday decision input.
""",encoding='utf8')
def report():
 supplement()
 L=read('complete_leaderboard');A=L[L.cohort=='A'];t=A[A.strategy=='T10']
 cb=read('no_trade_day_forensics');cb['entry']=cb.entry.str[11:16]
 ss=read('subset_comparison').query("strategy=='T10' and variant in ['V0','V1']")
 bs=read('bootstrap_results').query("cohort=='A' and variant in ['V0','V1','V7','F4','V12']")
 fx=read('false_breakout_summary').query("cohort=='A' and strategy=='T10' and variant in ['V0','V1','V7','F4']")
 h7=read('v7_branches').query("cohort=='A' and strategy=='T10'")
 output=f"""# KINGMAKER Phase 6.8 | Does the pivot filter earn its place?

**Keep R1/S1 for T10 paper research.** Removing it cut net profit by INR 76,855.28 and increased maximum intraday drawdown by INR 22,876.41. All 17 T10 changes earned less. None passed all eleven exploratory objectives. These are reused development dates. No production strategy, broker integration, or automated order was changed.

[Charts](charts.html) · [Coverage caveats](data_quality_report.md) · [Trades](trade_ledger.csv) · [All results](complete_leaderboard.csv) · [Stress grid](execution_stress_matrix.csv)

## Decision table

All amounts are INR. The archive comparison uses 23 matched reporting dates from 26 available sessions and independent INR 100,000 accounts. Each strategy can buy two lots once per day. Average session includes inactive zeros. Required is the greatest historical premium and fee funding deficit after prior P&L. It is not a safe account minimum.

{table(read('final_comparison'),'strategy variant trades wins losses win_pct net mtm_dd avg_active avg_session avg_cap max_cap required')}

## What changed on inactive days?

74 raw candles comprised 36 NIFTY and 38 SENSEX observations. Merging uninterrupted five-minute runs of the same side and index produced 44 episodes. Of those, 39 had an individually executable entry. No claim of statistical independence follows. The one-trade cap permits only six portfolio trades on these dates. The earliest eligible V1 entry produced two wins and four losses totaling **−27,078.81**.

{table(cb,'day candles episodes symbol entry reason net')}

December 3 adds another −7,014.76. The original SENSEX PE at 12:10 was blocked by its expiry. V1 had already entered NIFTY at 09:20. Total added results were two wins and five losses worth −34,093.57. Of the original 16 positions, four were identical and 12 changed. Nine displaced positions were winners, three losers. One winner became a loss. Nine replacements came earlier. Changes on active dates lost another 42,761.71. V1 had three more winning trades overall, even though it earned much less. See original_vs_replacement_trades.csv for times, prices and strikes.

## Main T10 comparison

{table(t,'variant active wins win_pct net nov dec mtm_dd worst days2 days3 added_wins added_losses displaced_wins inactive_profit combined_net')}

Central pivot V2 produced the same primary portfolio as V1. Prior high/low V3, OR15 V4 and OR30 V5 all lagged V0. V12 led non-fallback alternatives. F4, the noon opening-range fallback, improved replacement P&L by 3,547.80 but added two losses totaling 12,111.31. No fallback improved net. T10 V1, V2 and V8 reached 2,000 most frequently at 13 of 23. V0, V9, V12 and F4 reached 3,000 on 11 dates. No T10 variant improved both counts. Only V0 reached 75% and it had the lowest T10 MTM drawdown.

### V7 attribution

{table(h7,'branch n net delta earlier new_days')}

V7 preserved the pivot as a possible trigger. The one-entry limit still displaced five winners and one loser. Four earlier entries had downside of 18,903.35 and upside of 18,622.89 relative to the original. The total effect on active dates was −1,716.38 including simultaneous signal changes. Five additional dates all lost, costing 46,871.04. Drawdown rose to 28,520.62 and win rate fell to 57.14%. A/B/C are mutually exclusive. D and E in v7_hybrid_analysis.csv annotate earlier OR replacements and new OR dates, so do not add them again.

## Early failure diagnostics

{table(fx,'variant status trades failures negative5 inside invalid net')}

A failure here means a losing trade whose premium high never reached +5% in the first five minutes. Three of the seven new V1 dates and three of the five new V7 dates met that definition. No early exit was added. A return inside the band and a close through the opposite end of the signal candle are measured at the next completed five-minute close. A hybrid is invalid when that close fails all its originally qualifying levels. V1 has no such level. The future net marks in blocked_trade_counterfactuals.csv are hypothetical liquidations even after an earlier strategy exit. Excursions use the holding period up to but excluding the exit minute, with minute highs and lows, no asserted ordering. Episode reversal means a subsequent opposite SuperTrend, pivot reach uses subsequent closes. Do not sum overlapping diagnostics.

## Execution, concentration and stability

{table(t,'variant slip_retention late_retention combined_net worst_combined top3_pct ex1 ex2 ex3 targets_met')}

V0 ranked first among T10 variants in all 15 scenarios. Retention is percent of own normal net at 0.50% per side or one extra minute at 0.25%. Combined is 0.50% plus one minute. Worst combined takes the minimum across 0.50–1.00% with one or two minutes. V0 retained 97.29% at 0.50% but only 81.36% after one minute, missing the 85% goal. It remained positive without its three best days. No alternative overtook it after omitting any single session. Leave-one-out removes paired daily results without retraining. All historical cash tests passed without capital rejections.

{table(bs,'variant block median p05 p95_dd delta05 delta50 delta95 under_pct')}

Each row resamples 10,000 circular moving blocks truncated to the original session count with seed 680. Drawdown here uses daily closes. The same indices are paired with T10 V0. Delta is alternative minus baseline. Underperformance is the percentage below baseline by more than half a paisa. The small reused sample, gaps between dates, selection across 54 portfolios and related triggers make these descriptive sensitivities. They provide neither independent validation nor income forecasts.

## Calendar sensitivity

{table(ss,'cohort sample variant sessions trades net mtm_dd')}

{table(L.query("cohort=='C' and strategy=='T10'").head(5),'variant sessions trades wins net mtm_dd')}

The original archive has two stale prior-session references. The matched strict 21-date check removes them. The 24-date supplemental comparison restores November 5, adds November 13, repairs November 16 and removes December 14. Both still favor V0. The [audit](data_quality_report.md) explains limited contract coverage, warm-up and excluded dates.

## Equal-exposure secondary studies

V0 net ranking was T10, C11, P6-R. With no pivot it became C11 (80,586.31), P6-R (23,002.54), T10 (18,052.53). Across all strategies C11 V9 had the highest primary and combined net and the best worst combined outcome, 78,648.67. Its MTM drawdown exceeded T10 V0 by 8,578.56 and its win rate was 68.75%. No higher-net portfolio matched T10 risk. Restricted P6-R V0 and V9 tied at 87.5% wins. P6-R V9 minimized MTM drawdown at 12,151.87. P6-R F5 led the 2,000 count at 16, while P6-R F4 and V12 led 3,000 at 14. These counts span 23 dates. Keep the primary and secondary decisions separate.

## Replication

{table(read('baseline_reconciliation'),'strategy policy trades wins net difference mtm_dd worst avg_cap max_cap')}

Traditional pivots are fixed separately from each previous completed index session. P = (H+L+C)/3, R1 = 2P−L, S1 = 2P−H, R2/S2 = P ± (H−L). The completed close must be strictly beyond the relevant level. No fresh crossing is required. The other three filters must all agree. Prior ATR is lagged one signal bar. OR15 and OR30 freeze the first 15 and 30 minutes, with the first possible strict breakout at 09:35 and 09:50. Fallbacks use a newly completed signal at or after activation and never depend on the rest of the day.

{table(pd.DataFrame(list(rules.items()),columns=['id','trigger']),'id trigger')}

Signals run 09:20 through 14:40 IST. The inherited selector uses the previous minute's available nearest-expiry premium closest to 1% of spot, with NIFTY first and same-day SENSEX contracts excluded. A pending first candidate reserves the slot until fill checks as in T10. Prior volume must cover 130 NIFTY or 40 SENSEX units. The archived family tick is 0.05. Entry and exit use observed option opens with adverse tick rounding, per-leg modeled fees and 0.25% primary slippage. Cash rolls forward within each independent account.

A minute low triggering a net loss of 7,000 on a SENSEX expiry date or 10,000 otherwise queues liquidation at the next opening print, subject to latency and prior competing exits. Overshoots are retained. The stop is not a guaranteed fill. T10 arms a 10% floor after a 20% gain. P6-R arms it after 15%. C11 has no such lock. Rule D checks a 50% gain and the last three one-minute highs below peak plus a lower close than three minutes earlier at five-minute boundaries. P6-R uses 40% and five minutes. SuperTrend reversal and 15:20 liquidation remain. The lock becomes active only after the high bar. Daily stops count that bar's low independently. Delay applies to both fills, capped by square-off. Primary MTM uses minute-open premium value less entry debit until the actual net exit, matching historical accounting. Intraminute extrema may imply worse drawdowns.

Run the module from the project root using the existing Python environment. Each run creates a new directory. See automated_test_results.txt, preservation.csv and frozen.sha256. All 27 tests passed. The next credible check is forward paper observation on unseen sessions with synchronized quotes and real volume. No live deployment is supported.
"""
 (out/'KINGMAKER_PHASE6_8_FINAL_REPORT.md').write_text(output,encoding='utf8')

def validate():
 import xml.etree.ElementTree as ET
 for file in out.glob('*.svg'):ET.parse(file)
 assert len(list(out.glob('*.svg')))==12
 L=read('complete_leaderboard');ledger=read('trade_ledger')
 for _,z in L.iterrows():
  x=ledger[(ledger.cohort==z.cohort)&(ledger.strategy==z.strategy)&(ledger.variant==z.variant)]
  assert len(x)==z.trades and abs(x.net.sum()-z.net)<.005
  assert (x.net>0).sum()==z.wins and (x.net<0).sum()==z.losses
  assert abs((x.gross-x.fees).sum()-z.net)<.01
  assert int((x.net>=2000).sum())==z.days2 and int((x.net>=3000).sum())==z.days3
 assert read('preservation').unchanged.all()
 # Descriptive conclusions in this dated study only apply to the frozen observations.
 assert np.allclose(L.query("cohort=='A' and strategy=='T10'").set_index('variant').loc[['V0','V1','V7','F4']].net,[94907.81,18052.53,46320.39,86344.30],rtol=0,atol=.005)
 assert not L.all_targets.any()
 assert not read('execution_stress_matrix').capital_skips.any()
 print('Validated',len(L),'portfolios',len(ledger),'trades')
def package():
 validate()
 archive=out.with_suffix('.zip')
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
  for file in [*sorted(out.glob('*')),Path(__file__),Path('test_kingmaker_phase6_8_pivot_research.py')]:
   if file.is_file() and file.suffix!='.tmp':z.write(file,file.name)
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  print(archive,len(z.namelist()),'files',flush=True)
def main():
 register()
 scan()
 prepare()
 load()
 reconcile()
 analyze()
 testing()
 charts()
 report()
 package()
if __name__=='__main__':main()
