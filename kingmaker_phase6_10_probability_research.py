"""KINGMAKER 6.10. Independent offline concept study inspired by Breakout
Probability (Expo), Zeiierman. Reference concept CC BY-NC-SA 4.0.
No Pine source copied. https://creativecommons.org/licenses/by-nc-sa/4.0/
"""
import csv,json,sys,math,unittest,io,zipfile,pickle,hashlib
from datetime import datetime,date
from collections import defaultdict,Counter
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import kingmaker_phase6_9_timing_research as x
k,v,h,g,M=x.k,x.v,x.h,x.g,x.M
prior=Path('data/kingmaker_phase6_9_20261227_162355_166529')
out=None
rules=['P'+str(i) for i in range(11)]+[s+str(i+1) for s,n in [('T',5),('E',12),('S',5)] for i in range(n)]
cases=[(r,d,d,d) for r in [.0025,.001,.005,.0075,.01] for d in range(3)]+[(.0025,1,0,0),(.0025,0,1,1),(.0025,0,0,1)]
def save(n,rows):pd.DataFrame(rows).to_csv(out/(n+'.csv'),index=False,float_format='%.8f')
def read(n):return pd.read_csv(out/(n+'.csv'))
def inputs():
 return {p:q for p,q in x.files().items() if 'phase6_10' not in p}|{str(p):x.hashfile(p) for p in prior.iterdir() if p.suffix in ('.tmp','.csv','.json')}|{str(p):x.hashfile(p) for p in Path('.').glob('*phase6_9*.py')}
def register():
 global out
 out=Path('data')/k.b.f.localnow().strftime('kingmaker_phase6_10_%Y%m%d_%H%M%S_%f')
 out.mkdir();print(out,flush=True)
 cfg=dict(brief=Path(r'C:/Users/rexso/.codex/attachments/45b278b6-aff4-4601-8ffa-349105054633/Pasted text.txt').read_text(encoding='utf-8-sig'),inputs=inputs(),rules=rules,stress=cases,seed=610,parameters=k.b.parents,
 assumptions=['C primary and A legacy each keep separate chronological histories without resets. Drop incomplete groups. Rolling W counts preceding W forecast origins including most recently matured, never crossing missing intraday minutes. Doji separate. Wilson 95%.',
 'Threshold 30 primary, 50 and 100 sensitivities. Missing history falls back to parent. Same-session context only. P10 favourable above mean of three prior estimates. T1 subsequent one-minute positive edge, T2 agreement at setup, T3 current or next three, T4 improving vs last minute plus close beyond prior extreme, T5 V19 frozen setup plus positive one-minute edge on first early trigger. Delays cancel on lost pivot or SuperTrend flip. No quote means no order.',
 'E1 arm on positive net completed premium close. E2-4 and E9-10 arm with completed premium highs, check state at five-minute boundaries. E5 drawdown of edge from peak with weak close. E6 two adverse observations. E7-8 nonnegative to negative cross. E8 net close <=80% of best positive liquidation high. E9-10 adverse state. E11 edge below prior and parent stagnation. E12 one-minute adverse cross during just completed weak five-minute candle.',
 'S simultaneous parent-eligible setup candidates only with sufficient forecast support and prior volume. S4 uses 0.25 ATR. Ties retain priority. First executable next open. Parent exit wins fill ties.',
 'All variants stressed and bootstrapped. Screen C only, exact baseline DD limits subject to rounded targets, positive ex-three, stress delta >0, no worsening stressed retention for C11/P6-R, P6-R preserves win rate. Highest net distinct changed primary ledger with >=12 trades per parent is descriptive comparison even if failed. No live change.'])
 (out/'research_configuration.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
 (out/'frozen.sha256').write_text(x.hashfile(out/'research_configuration.json'))
def load():
 x.out=prior;x.load()
def reconcile():
 ref=x.read('trades').query("variant=='V0'")
 checks=[]
 for c,D in x.days.items():
  for n in x.parents:
   rows,_=x.replay(c,n,0)
   q=ref[(ref.cohort==c)&(ref.parent==n)]
   assert set(rows)==set(q.day)
   for t in q.itertuples():
    z=rows[t.day]
    for f in ['key','symbol','entry','exit','quantity','reason']:assert str(z[f])==str(getattr(t,f))
    for f in ['net','buy','sell','fees','debit']:assert abs(z[f]-getattr(t,f))<.005
   m=x.met(c,rows,D)
   old=x.read('reconciliation').query('cohort==@c and parent==@n').iloc[0]
   assert abs(old.mtm_dd-m['mtm_dd'])<.005
   checks.append(dict(sample=c,parent=n,reference=q.net.sum(),passed=True)|m)
 save('baseline_reconciliation',checks)
 print(pd.DataFrame(checks)[['sample','parent','trades','wins','net','mtm_dd']],flush=True)
def wilson(s,n):
 z=1.95996398454
 p=s/np.maximum(1,n)
 mid=(s+z*z/2)/(n+z*z);w=z*np.sqrt(n*p*(1-p)+z*z/4)/(n+z*z)
 return mid-w,mid+w
def colour(o,c):return np.sign(c-o).astype(int)
def history(y,col,H,W,valid):
 # row t-H first becomes observable at t
 m=len(y);right=np.maximum(0,np.arange(m)+1-H);left=np.maximum(0,right-W) if W else right*0
 def roll(a):
  z=np.r_[0,np.cumsum(a)]
  return z[right]-z[left]
 den=roll(valid);num=roll(y*valid)
 n=np.zeros(m,int);s=n.copy()
 for j in (-1,0,1):
  a=col==j
  n[a]=roll(valid&a)[a];s[a]=roll(y*valid*a)[a]
 return s,n,num,den
def raw_data():
 cov=x.read('coverage')
 raw=defaultdict(list)
 for z in cov.query("cohort=='A' and index=='NIFTY'").itertuples():
  p=(v.v.LEGACY_CANDLES if z.day<'2026-12-21' else v.v.RECENT_CANDLES)/z.source
  with p.open(encoding='utf-8-sig') as f:
   for a in csv.DictReader(f):
    if a['option_type']=='INDEX' and a['timestamp'][:10]==z.day and not int(a.get('partial') or 0):raw[a['index'],z.day].append(a)
 extra=set()
 with Path('data/candles/historical_1minute_20261209.csv').open(encoding='utf-8-sig') as f:
  for a in csv.DictReader(f):
   d=a['timestamp'][:10]
   if a['option_type']=='INDEX' and d<'2026-11-16' and d!='2026-11-05' and date.fromisoformat(d).weekday()<5 and not int(a.get('partial') or 0):
    raw[a['index'],d].append(a);extra.add(d)
 return raw,extra
def bars(raw,extra,c,idx,F):
 outbars=[]
 pv=x.ref('daily_pivot_calculations')
 levels={w.day:(w.R1,w.S1) for w in pv[(pv.cohort==c)&(pv['index']==idx)].itertuples()}
 for d in sorted(d for i,d in raw if i==idx and (c=='C' or d not in extra)):
  start=datetime.fromisoformat(d+' 09:15')
  by={int((v.stamp(z['timestamp'])-start)/M):z for z in raw[idx,d]}
  assert len(by)==len(raw[idx,d])
  for t in range(F,376,F):
   if not all(j in by for j in range(t-F,t)):continue
   a=[by[j] for j in range(t-F,t)];R,S=levels.get(d,(np.nan,np.nan))
   outbars.append(dict(timestamp=str(start+t*M),day=d,m=t,open=float(a[0]['open']),high=max(float(z['high']) for z in a),low=min(float(z['low']) for z in a),close=float(a[-1]['close']),R1=R,S1=S))
 return outbars
def events(df,H):
 o,hi,lo,cl,atr=[df[z].values for z in ['open','high','low','close','atr']]
 color=colour(o,cl)
 highs=np.array([np.roll(hi,-j) for j in range(1,H+1)])
 lows=np.array([np.roll(lo,-j) for j in range(1,H+1)])
 top=highs.max(0);bot=lows.min(0);up=top>=hi;dn=bot<=lo
 end=np.roll(cl,-H);nextcol=np.roll(color,-H)
 y=dict(up=up,down=dn,up_only=up&~dn,down_only=dn&~up,both=up&dn,neither=~up&~dn,close_up=end>hi,close_down=end<lo,same=(nextcol==color)&(color!=0),reverse=nextcol*color<0)
 for j in [.10,.25,.50,1.0]:
  y[f'atr_up{j}']=top>=hi+j*atr;y[f'atr_down{j}']=bot<=lo-j*atr
 for j in [.02,.05,.10,.15,.20,1,2,3,4]:
  y[f'pct_up{j}']=top>=hi+j*cl/100;y[f'pct_down{j}']=bot<=lo-j*cl/100
 A=highs>=hi+.25*atr;B=lows<=lo-.25*atr
 a=np.where(A.any(0),A.argmax(0),H);b=np.where(B.any(0),B.argmax(0),H)
 y.update(atr_up_first=a<b,atr_down_first=b<a,atr_ambiguous=(a==b)&(a<H),atr_up_clean=(a<H)&(b==H),atr_down_clean=(b<H)&(a==H))
 return y

def engine():
 raw,extra=raw_data();frames=[];cal=[];buckets=[];freq=[];counts=set();base=[];signal=[]
 fpath=out/'forecast_counts.csv'
 with fpath.open('w',newline='') as stream:
  writer=csv.writer(stream)
  for c,idx,F in itertools.product('CA',['NIFTY','SENSEX'],[5,1,15]):
   print(c,idx,F,flush=True)
   arr=bars(raw,extra,c,idx,F);inds=v.k.calculate_indicators(arr)
   df=pd.DataFrame(arr);df['atr']=v.p._atr(arr,14)
   for col in ('supertrend_direction','rsi','bollinger_upper','bollinger_lower'):df[col]=[getattr(y,col) for y in inds]
   df['sample']=c;df['index']=idx;df['frame']=F
   df['body']=abs(df.close-df.open);df['body_pct']=100*df.body/df.open
   df['range']=df.high-df.low;df['upper_wick']=df.high-np.maximum(df.close,df.open);df['lower_wick']=np.minimum(df.close,df.open)-df.low
   for name in ['R1','S1','bollinger_upper','bollinger_lower']:df['distance_'+name]=df.close-df[name]
   col=colour(df.open.values,df.close.values);df['colour']=col;df['previous_colour']=df.colour.shift()
   D=df.day.values;m=df.m.values;keep=df.day.isin(x.days[c]).values
   df['assessed']=keep;df['id']=np.arange(len(df))+sum(map(len,frames))
   ids=df.id.values
   for H in [1,2,3,5,10]:
    valid=(D==np.roll(D,-H))&(np.roll(m,-H)==m+H*F)
    outcomes=events(df,H)
    if ids[0]==0 and H==1:writer.writerow(['id','horizon','window','n','atr_n',*outcomes])
    if H==1:
     for lab in ['up','down','both','neither','atr_up0.25','atr_down0.25']:
      df['actual_'+lab]=np.where(valid,outcomes[lab].astype(int),np.nan)
    for lab,y in outcomes.items():
     ok=valid&keep
     if lab.startswith('atr'):ok=ok&df.atr.notna().values
     for dr in [-1,0,1]:
      mask=ok&(col==dr)
      freq.append((c,idx,F,H,lab,dr,mask.sum(),y[mask].sum()))
    for W in [250,0,50,100,500]:
     mat=[];pred={}
     for lab,y in outcomes.items():
      atr=lab.startswith('atr')
      ok=valid&df.atr.notna().values if atr else valid
      s,n,num,den=history(y,col,H,W,ok)
      if lab=='up':normal=n
      if lab=='atr_up0.1':an=n
      mat.append(s)
      p=(s+1)/(n+2);u=(num+1)/(den+2)
      if lab in ['up','down','atr_up0.25','atr_down0.25']:pred[lab]=p
      if H==1 and W==250 and lab in pred:
       df[lab]=p;df[lab+'_s']=s;df[lab+'_n']=n
       df[lab+'_uncond']=u
      mask=ok&keep;total=int(mask.sum())
      for minimum in ([30,50,100] if lab in ('up','down') else [30]):
       a=mask&(n>=minimum)
       if not a.any():continue
       P=p[a];Y=y[a].astype(float);U=u[a]
       bins=np.searchsorted([.4,.5,.6,.7,.8],P,side='right')
       N=np.bincount(bins,minlength=6);sp=np.bincount(bins,P,minlength=6);sy=np.bincount(bins,Y,minlength=6)
       tag=(c,idx,F,H,W,lab,minimum)
       # illustrative current-label leakage and stale successful updates
       leak=(s[a]+Y+1)/(n[a]+3)
       cal.append(tag+(total,len(Y),P.sum(),Y.sum(),sum_sq(P-Y),sum_sq(U-Y),sum_sq(leak-Y),abs(sp-sy).sum(),((P>=.5)==Y).sum()))
       for b0 in np.flatnonzero(N):buckets.append(tag+(b0,N[b0],sp[b0],sy[b0]))
     data=np.column_stack([ids,np.full(len(ids),H),np.full(len(ids),W),normal,an,*mat])
     writer.writerows(data.tolist())
     
     for j in range(len(mat)):
      ns=an if list(outcomes)[j].startswith('atr') else normal
      counts.update(np.unique(ns*100000+mat[j]).tolist())
     if H==1 and W==250:
      direction=np.sign(pred['up']-pred['down'])
      y=outcomes['up'].astype(int)-outcomes['down'].astype(int)
      df['direction_correct']=np.where(valid&(y!=0)&(direction!=0)&(normal>=30),direction==y,np.nan)
   frames.append(df)
 allbars=pd.concat(frames,ignore_index=True)
 save('historical_probability_predictions',allbars)
 save('breakout_frequency_analysis',pd.DataFrame(freq,columns='sample index frame horizon event colour observations successes'.split()))
 tag='sample index frame horizon window event minimum'.split()
 ca=pd.DataFrame(cal,columns=tag+' eligible forecasts predicted hits sq uncond_sq leaked_sq absolute_error correct'.split())
 ca['brier']=ca.sq/ca.forecasts;ca['unconditional_brier']=ca.uncond_sq/ca.forecasts;ca['incremental']=ca.unconditional_brier-ca.brier
 ca['accuracy']=ca.correct/ca.forecasts;ca['coverage']=ca.forecasts/ca.eligible;ca['ECE']=ca.absolute_error/ca.forecasts
 save('probability_calibration',ca)
 bt=pd.DataFrame(buckets,columns=tag+' bucket count predicted hits'.split())
 bt['mean']=bt.predicted/bt['count'];bt['actual']=bt.hits/bt['count']
 save('probability_bucket_performance',bt)
 ns=np.array(sorted(x for x in counts if isinstance(x,int)))
 n=ns//100000;s=ns%100000
 lo,hi=wilson(s,n)
 save('probability_observation_counts',dict(n=n,success=s,failure=n-s,raw=s/np.maximum(n,1)+np.where(n,0,np.nan),smoothed=(s+1)/(n+2),lower=lo,upper=hi))
def sum_sq(x):return float(x@x)

import itertools

def init():
 global records
 df=read('historical_probability_predictions')
 records={(a.sample,a.idx,a.day,a.frame,a.m):a for a in df.rename(columns={'index':'idx','atr_up0.25':'au','atr_down0.25':'ad','atr_up0.25_s':'aus','atr_down0.25_s':'ads','atr_up0.25_n':'an'}).itertuples(index=False)}
 prob.cache_clear();exit_at.cache_clear()
def get(c,a,m,F):return records.get((c,a.idx,a.day,F,m//F*F))
@lru_cache(None)
def prob(c,key,m,F=5,N=30,atr=False):
 a=x.lookup[c,key];z=get(c,a,m,F)
 if z is None:return None
 n=z.an if atr else z.up_n
 if n<N:return None
 up,dn=(z.aus,z.ads) if atr else (z.up_s,z.down_s)
 if a.sign<0:up,dn=dn,up
 return (up+1)/(n+2),(dn+1)/(n+2),(up-dn)/(n+2)
def entry(c,a,u,N):
 m=a.start
 def p(j=m,F=5,atr=False):return prob(c,a.key,j,F,N,atr)
 z=p()
 if u in ('P0','S1') or u[0] in 'ES':return 0,''
 if u=='T5':
  if not a.early:return 0,''
  q=p(m,1)
  return (0,'') if q and q[2]>0 else (0,'early veto')
 if z is None:return 0,'fallback'
 f,d,e=z
 if u[0]=='P':
  j=int(u[1:])
  if j<=7:ok=[f>=.55,f>=.6,f>=.65,f>=.7,e>=.1,e>=.2,e>0][j-1]
  elif j==10:
   last=[p(m-h) for h in [5,10,15]]
   if not all(last):return 0,'fallback'
   ok=f>sum(w[0] for w in last)/3+1e-12
  else:
   q=p(m,15) if j==8 else p(m,5,True)
   if q is None:return 0,'fallback'
   ok=q[2]>0 and (j==9 or e>0)
  return 0,'' if ok else 'reject'
 q=p(m,1)
 if q is None:return 0,'fallback'
 if u=='T2':return 0,'' if min(q[2],e)>0 else 'reject'
 if (u=='T1' and f>=.7) or (u=='T3' and q[2]>.15):return 0,''
 for j in [1,2,3]:
  now=m+j
  if now>=330 or j>=a.b:return j,'cancel'
  bar=get(c,a,now,1)
  if (bar.close-a.pivot)*a.sign<=0:return j,'invalid'
  curr=p(now,1)
  if not curr:return j,'unavailable pending'
  prev=get(c,a,now-1,1)
  breakout=bar.close>prev.high if a.sign>0 else bar.close<prev.low
  if (u=='T1' and curr[2]>0) or (u=='T3' and curr[2]>.15) or (u=='T4' and curr[0]>q[0] and breakout):return j,''
  q=curr
 return 3,'timeout'
def adverse_cross(old,new):return bool(old and new and old[2]>=0 and new[2]<0)
def exit_condition(u,p,prev,maxedge,weak,stale,first,high,arm,darm,best,mark,cross):
 f,d,e=p
 turn=adverse_cross(prev,p)
 return {'E1':first and f<.4,'E2':high>=.20 and f<.45,'E3':high>=.20 and e<0,'E4':high>=.30 and e<0,
  'E5':maxedge-e>=.2-1e-12 and weak,'E6':bool(prev and prev[2]<0 and e<0),'E7':turn and weak,
  'E8':turn and best>0 and mark<=.8*best,'E9':high>=arm and e<0,'E10':high>=darm and e<0,
  'E11':bool(prev and e<prev[2] and stale),'E12':cross and weak}[u]
@lru_cache(None)
def exit_at(c,n,key,r,i,d,N):
 a=x.lookup[c,key];z=x.simulate(c,key,n,0,r,i,d)
 m=a.start;cfg=k.b.parents[n]
 first=False;peak=-np.inf;streak=cfg.get('n',5)
 prev=prob(c,key,m,5,N);edge=prev[2] if prev else -1
 fired={};cross=False;old=prob(c,key,m+i,1,N)
 for j in range(i+1,z['j']):
  q=prob(c,key,m+j,1,N)
  cross=cross or adverse_cross(old,q);old=q
  peak=max(peak,a.high[j-1])
  mark=k.mark(a,z,a.close[j-1]);first=first or mark>0
  if (m+j)%5:continue
  p=prob(c,key,m+j,5,N)
  if p:
   bar=get(c,a,m+j,5);last=get(c,a,m+j-5,5)
   weak=bar.close<last.low if a.sign==1 else bar.close>last.high
   edge=max(edge,p[2])
   stale=j-i>streak and max(a.high[j-streak:j])<peak and a.close[j-1]<a.close[j-1-streak]
   args=p,prev,edge,weak,stale,first,round(peak/z['buy']-1,10),cfg.get('arm',20)/100,cfg.get('pct',40)/100,k.mark(a,z,peak),mark,cross
   for l in range(1,13):
    code='E'+str(l)
    if code not in fired and exit_condition(code,*args):fired[code]=j
  prev=p;cross=False
 return fired
def protect(c,n,a,z,u,r,i,d,e,N):
 if not u.startswith('E'):return z
 j=exit_at(c,n,a.key,r,i,d,N).get(u)
 if j is None or j+e>=z['j']:return z
 w=z.copy();w['decision']=a.times[j]
 h.close(w,a,j+e,'probability',False)
 w.update(stop=0,trigger=None,breach=None,debit=z['debit'],gross=(w['sell']-w['buy'])*a.q,fees=w['entryfee']+w['exitfee'],slippage=(w['buy']-a.open[i]+w['raw']-w['sell'])*a.q,overshoot=max(0,-w['net']-w['limit']))
 for f in ['d_activation','lock_activation','supertrend']:
  if w.get(f) and w[f]>w['exit']:w[f]=None
 if not w['lock_activation']:w['ambiguous']=0
 return w
def replay(c,n,u,r=.0025,l=0,d=0,e=0,N=30,D=None):
 cash=100000;rows={};log=Counter()
 for day in D if D is not None else x.days[c]:
  arr=[a for a in x.sig.get((c,day),[]) if (u=='T5' or not a.early) and not (a.idx=='SENSEX' and a.expiry[:10]==day)]
  until=-1
  for m,group in itertools.groupby(arr,key=lambda a:a.start):
   if m<until:continue
   group=list(group)
   if u.startswith('S') and len(group)==2 and all(not x.fill_ok(a,0,cash,r) for a in group):
    log['simultaneous']+=1
    p=[prob(c,a.key,m,5,N,u=='S4') for a in group]
    if all(p):
     fn=lambda z: z[2] if u=='S3' else -z[1] if u=='S5' else z[0]
     if u!='S1' and fn(p[1])>fn(p[0]):group.reverse();log['swaps']+=1
    else:log['fallback']+=1
   for a in group:
    j,why=entry(c,a,u,N)
    if why:log[why]+=1
    if why and why!='fallback':
     if j:until=m+j;break
     continue
    i=j+l;until=m+i+1
    bad=x.fill_ok(a,i,cash,r)
    if bad:log[bad]+=1;break
    z=x.simulate(c,a.key,n,0,r,i,d)
    z=protect(c,n,a,z,u,r,i,d,e,N)
    rows[day]=z;cash+=z['net'];assert cash>=0
    break
   if day in rows:break
 return rows,log

def stats(c,a,m):
 ans={}
 for F in (1,5,15):
  z=get(c,a,m,F)
  if z is None:continue
  p=prob(c,a.key,m,F,0)
  s=z.up_s if a.sign==1 else z.down_s
  l,u=wilson(s,z.up_n)
  ans.update({f'fav{F}':p[0],f'opp{F}':p[1],f'n{F}':z.up_n,f'edge{F}':p[2],f'lo{F}':l,f'hi{F}':u,f'up{F}':z.up,f'down{F}':z.down,f'atr{F}':prob(c,a.key,m,F,0,True)[0],f'atrOpp{F}':prob(c,a.key,m,F,0,True)[1]})
 return ans
def forensic():
 times=[];data=[];setups=[]
 for c in x.days:
  for day in x.days[c]:
   for a in x.sig.get((c,day),[]):
    if a.early:continue
    z=get(c,a,a.start,5);p=prob(c,a.key,a.start)
    if p:
     un,y=(z.up_uncond,z.actual_up) if a.sign==1 else (z.down_uncond,z.actual_down)
     setups.append(dict(sample=c,key=a.key,day=day,index=a.idx,forecast=p[0],actual=y,unconditional=un,brier=(p[0]-y)**2,raw_brier=(un-y)**2))
  for n in x.parents:
   rows,_=replay(c,n,'P0')
   q=x.replay(c,n,0)[0]
   assert rows==q
   for day,z in rows.items():
    a=x.lookup[c,z['key']];m=a.start;i=z['i'];j=z['j']
    base=dict(sample=c,parent=n,day=day,key=a.key,win=z['net']>0,net=z['net'])
    peak=i+np.argmax(a.high[i:j]);events={'entry':i,'peak':peak,'exit':j}
    events.update({str(w)+'m':i+w for w in [1,3,5,10,15,30]})
    for name in ['lock_activation','d_activation']:
     if z[name]:events[name]=int((z[name]-a.t)/M)
    for label,t in events.items():
     if i<=t<=j:times.append(base|dict(event=label,time=a.times[t],mark=z['net'] if t==j else k.mark(a,z,a.open[t]))|stats(c,a,m+t))
    seq=[prob(c,a.key,m+t) for t in range(i,j,5)]
    turns=[i+5*l for l in range(1,len(seq)) if adverse_cross(seq[l-1],seq[l])]
    pk=prob(c,a.key,m+peak)
    data.append(base|stats(c,a,m+i)|dict(fail5=max(a.high[i:i+5])<1.05*z['buy'] and z['net']<0,return5=a.open[i+5]/z['buy']-1,turned=bool(turns),ST=z['reason']=='SuperTrend',early_turn=z['reason']=='SuperTrend' and bool(turns),peak_min=peak,prepeak_decline=bool(pk and seq[0] and pk[0]<seq[0][0]),peak_giveback=k.mark(a,z,a.high[peak])-z['net'],mean_fav=np.mean([w[0] for w in seq if w]),adverse_share=np.mean([w[2]<0 for w in seq if w])))
 df=pd.DataFrame(data)
 save('trade_forensics',df);save('existing_trade_probability_analysis',times);save('signal_scoring',setups)
 save('winning_vs_losing_probability',df.groupby(['sample','parent','win']).agg(trades=('key','size'),avg_fav=('fav5','mean'),avg_adverse=('opp5','mean'),avg_edge=('edge5','mean'),failed=('fail5','sum'),turns=('turned','sum'),ST=('ST','sum'),before_ST=('early_turn','sum'),declined=('prepeak_decline','sum'),mean_held=('mean_fav','mean'),giveback=('peak_giveback','sum')).reset_index())
def pk(c,z):
 a=x.lookup[c,z['key']];i=z['i'];j=z['j'];rec=x.excursion(c,z)
 t=int((rec['peak_time']-a.t)/M)+a.start
 r=dict(highest=max(a.high[i:j]),lowest=min(a.low[i:j]),captured=z['net']*100/rec['opportunity'] if rec['opportunity'] else None)
 for l,b0 in [('before',-5),('at',0),('after',5)]:
  p=prob(c,a.key,t+b0)
  r[l]=p[0] if p else None
 return rec|r
def run():
 main=[];stress=[];ledger=[];daily=[];opp=[];timing=[];boot=[];omits=[];cap=[];sensitivity=[]
 for c,D in x.days.items():
  for n in x.parents:
   print(c,n,flush=True)
   refs={};ident={}
   for u in rules:
    tag=dict(sample=c,parent=n,rule=u)
    for case in cases:
     r,i,d,e=case
     rows,log=replay(c,n,u,*case)
     m=x.met(c,rows,D)
     if u=='P0':refs[case]=m
     ref0=refs[case]
     if u=='P0' and case==cases[0]:base=rows
     if case==cases[0]:
      info=tag|m|dict(delta=m['net']-ref0['net'],simultaneous=log['simultaneous'],swaps=log['swaps'],fallback=log['fallback'],rejections=log['reject'],timeouts=log['timeout'],prob_exits=sum(z['reason']=='probability' for z in rows.values()))
      identkey=tuple((day,w['symbol'],w['entry'],w['exit'],w['net']) for day,w in rows.items())
      info['equivalent']=ident.setdefault(identkey,u)
     stress.append(tag|dict(rate=r,entry_delay=i,exit_delay=d,prob_delay=e,net=m['net'],dd=m['mtm_dd'],worst=m['worst'],trades=m['trades'],win_pct=m['win_pct'],delta=m['net']-ref0['net'],retained=100*m['net']/info['net'] if info['net'] else None,overshoot=m['overshoot'],log=json.dumps(log)))
     if case==(.005,1,1,1):
      info.update(stress=m['net'],stress_delta=m['net']-ref0['net'],stress_retention=m['net']/info['net'] if info['net'] else -np.inf)
     if case!=cases[0]:continue
     y=k.values(rows,D);q=k.values(base,D);delta=y-q
     info.update(ex_best_delta=delta.sum()-delta.max(),positive_pct=100*sum(y>0)/len(D),days5=sum(y>=5000),days10=sum(y>=10000),negative_pct=100*sum(y<0)/len(D))
     for N in [30,50,100]:
      z0,ll=(rows,log) if N==30 else replay(c,n,u,N=N)
      sensitivity.append(tag|dict(minimum=N,net=sum(a['net'] for a in z0.values()),trades=len(z0),fallback=ll['fallback'],coverage=sum(prob(c,z['key'],z['start'],5,N)!=None for z in z0.values())/max(1,len(z0))))
     metrics=[];changes=[];loss=0
     for ix,day in enumerate(D):
      a=base.get(day);z=rows.get(day);p=x.pair(a,z)
      changes.append(p)
      timing.append(tag|dict(day=day)|p)
      daily.append(tag|dict(day=day,net=y[ix],active=z is not None,delta=delta[ix],balance=100000+y[:ix+1].sum()))
      omits.append(tag|dict(omit=day,net=y.sum()-y[ix],delta=delta.sum()-delta[ix]))
      if not z:continue
      asset=x.lookup[c,z['key']]
      row=tag|z|pk(c,z)|stats(c,asset,z['start'])
      ob=get(c,asset,z['start'],5)
      row['actual_hit']=ob.actual_up if asset.sign==1 else ob.actual_down
      metrics.append(row);ledger.append(row)
     for field in ('earlier','delayed','replaced','added','skipped','exit only','unchanged'):
      subset=[w for w in changes if w['status']==field]
      info[field.replace(' ','_')]=len(subset);info[field.replace(' ','_')+'_delta']=sum(w['delta'] for w in subset)
     for field in ('missed_winner','avoided_loss','new_loss','strike_change'):info[field]=sum(w[field] for w in changes)
     info['new_wins']=sum((w['new_net'] or 0)>0 and (w['base_net'] or 0)<=0 for w in changes)
     arr=pd.DataFrame(metrics)
     if u=='P0':original=arr
     info['capture']=100*arr.net.sum()/arr.opportunity.sum() if len(arr) and arr.opportunity.sum() else np.nan
     info['giveback']=arr.giveback.sum() if len(arr) else 0
     if len(arr):
      wins=arr[arr.win_flag] if False else arr[arr.net>0]
      ok=arr[arr.n5>=30]
      info.update(winner_capture=100*wins.net.sum()/wins.opportunity.sum() if len(wins) else np.nan,prob_coverage=100*len(ok)/len(arr),entry_brier=((ok.fav5-ok.actual_hit)**2).mean())
     pairs,common=x.capture(c,base,rows);info.update(common)
     for w in pairs:cap.append(tag|w)
     for t in [2000,3000,5000,7500,10000,15000,20000,25000,30000]:
      reach=arr[arr.peak>=t] if len(arr) else arr
      zt=dict(reached=len(reach),closed=int(sum(y>=t)),surrendered=int((reach.net<t).sum()) if len(reach) else 0,negative=int((reach.net<0).sum()) if len(reach) else 0)
      opp.append(tag|dict(threshold=t,avg_giveback=reach.giveback.mean() if len(reach) else None,closed_change=int(sum(y>=t)-sum(q>=t)),giveback_saved=original.giveback.sum()-info['giveback'])|zt|{f+'_'+s:100*l/max(1,den) for f,l in zt.items() for s,den in [('active',len(rows)),('all',len(D))]})
     boot.extend(tag|t for t in k.boot(y,q,np.random.default_rng(610)))
    if u=='P0':parent=info
    checks={'net':info['delta']>.005,'DD':info['mtm_dd']<=parent['mtm_dd']+.005 if n=='P6-R' else info['mtm_dd']<parent['mtm_dd']-.005,'worst':info['worst']>=parent['worst']-.005,'months':min(info['nov'],info['dec'])>0,'stress':info['stress_delta']>.005,'single date':info['ex_best_delta']>.005,'size':info['trades']>=12,'concentration':info['ex3']>0}
    if n=='T10':checks.update(win=info['win_pct']>=76,days5=info['days5']>parent['days5'])
    if n=='C11':checks.update(capture=info['common_capture'] is not None and info['common_capture']>info['common_base_capture'] and info['capture']>parent['capture'],retention=info['stress_retention']>=parent['stress_retention'])
    if n=='P6-R':checks.update(win=info['win_pct']>=parent['win_pct'],retention=info['stress_retention']>parent['stress_retention'])
    info.update(passed=all(checks.values()),failures=', '.join(l for l,w in checks.items() if not w))
    main.append(info)
 for f,arr in [('complete_leaderboard',main),('execution_stress_matrix',stress),('daily_pnl_comparison',daily),('peak_profit_capture',ledger),('matched_capture',cap),('daily_profit_opportunities',opp),('timing_attribution',timing),('paired_bootstrap_results',boot),('leave_one_out',omits),('minimum_history_sensitivity',sensitivity)]:save(f,arr)
 L=pd.DataFrame(main);keys=['sample','parent','rule']
 for pre,f in zip('PTES',['entry_probability_results','dynamic_entry_timing','probability_exit_results','index_selection_results']):save(f,L[L.rule.str.startswith(pre)|(L.rule=='P0')])
 for f,s in [('capital_requirements','avg_cap max_cap required'),('monthly_performance','nov dec net'),('profit_giveback_analysis','net capture winner_capture giveback common_n common_capture common_base_capture')]:save(f,L[keys+s.split()])

def diagnostics():
 ca=read('probability_calibration')
 ca=ca[(ca['sample']=='C')&(ca.horizon==1)&(ca.minimum==30)]
 base=ca[ca.event.isin(['up','down'])]
 def summary(df,key):
  z=df.groupby(key)[['eligible','forecasts','sq','uncond_sq','leaked_sq','absolute_error','correct','hits','predicted']].sum().reset_index()
  for l,w in zip(['brier','uncond','leaked','ECE','accuracy','observed','predicted_mean'],['sq','uncond_sq','leaked_sq','absolute_error','correct','hits','predicted']):z[l]=z[w]/z.forecasts
  z['coverage']=z.forecasts/z.eligible
  return z
 save('window_comparison',summary(base,['frame','window']))
 c=ca[(ca.window==250)&ca.event.str.match(r'^(atr|pct)_(up|down)[0-9]')].copy()
 c['distance']=c.event.str.replace('up|down','',regex=True)
 save('level_calibration',summary(c,['frame','distance']))
 b=read('probability_bucket_performance')
 b=b[(b['sample']=='C')&(b.horizon==1)&(b.minimum==30)&b.event.isin(['up','down'])&(b.window==250)]
 bt=b.groupby(['frame','bucket'])[['count','hits','predicted']].sum().reset_index()
 bt['mean']=bt.predicted/bt['count'];bt['actual']=bt.hits/bt['count']
 save('primary_buckets',bt)
 scores=read('signal_scoring')
 seq=[]
 for (c,idx),group in scores.groupby(['sample','index']):
  group=group.sort_values('key');n=hits=0
  for t,sub in group.groupby('key'):
   for z in sub.itertuples():
    if n>=30:seq.append(dict(sample=c,index=idx,key=t,signal_prior=(hits+1)/(n+2),pred=z.forecast,actual=z.actual,base=z.unconditional))
   n+=len(sub);hits+=sub.actual.sum()
 seq=pd.DataFrame(seq)
 for s in ['signal_prior','pred','base']:seq[s+'_brier']=(seq[s]-seq.actual)**2
 save('signal_walk_forward',seq)
 d=read('historical_probability_predictions')
 a=d[(d['sample']=='C')&(d.frame==5)&d.assessed&(d.up_n>=30)&d.actual_up.notna()]
 print('direction',a.direction_correct.mean(),'count',a.direction_correct.count())
 print('seq',seq[seq['sample']=='C'].mean(numeric_only=True))
 print(read('window_comparison')[['frame','window','brier','uncond','leaked','ECE']].round(5).to_string(index=False))
 print(bt[bt.frame==5].to_string(index=False))
 # agreement among completed trades and conditional paths before reversals
 forensics=read('trade_forensics')
 print(forensics.query("sample=='C' and parent=='T10'")[['fav5','return5','net','fail5']].corr().round(3))
 save('direction_accuracy',d[d.assessed].groupby(['sample','index','frame']).direction_correct.agg(['count','mean']).reset_index())
def chosen(L):
 C=L[L['sample']=='C']
 return pd.concat([pd.concat([z[z.rule=='P0'],z[(z.trades>=12)&(z.equivalent!='P0')].nlargest(1,'net')]) for n,z in C.groupby('parent')],ignore_index=True)

def tests():
 import test_kingmaker_phase6_10_probability_research as t
 t.q=sys.modules[__name__]
 buf=io.StringIO()
 res=unittest.TextTestRunner(stream=buf,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(t))
 (out/'automated_test_results.txt').write_text(buf.getvalue())
 print(buf.getvalue()[-700:])
 assert res.wasSuccessful()
 return res.testsRun

def charts():
 from html import escape
 colors=['#116863','#c55433','#5a60aa','#98732e','#1576a4','#983c64']
 def label(x,y,s,size=14,col='#17354a',align='start'):
  return f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{align}">{escape(str(s))}</text>'
 def line(x,y,X,Y):return f'<path stroke="#cddce4" d="M{x} {y} L{X} {Y}"/>'
 pages=[]
 def emit(name,title,unit,s):
  svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 520" font-family="Segoe UI,Arial"><rect width="1120" height="520" fill="white"/>'+label(40,35,'KINGMAKER     /     6.10      •      Corrected development sample',15,colors[0])+label(40,75,title,28)+label(40,105,unit,16)+s+'</svg>'
  (out/(name+'.svg')).write_text(svg,encoding='utf8');pages.append(svg)
 def graph(name,title,unit,df,curve=False):
  s='';df=df.fillna(0);lo=min(0,df.min().min());hi=max(1,df.max().max());width=950/len(df)
  if name=='equity':lo=80000
  Y=lambda v:450-270*(v-lo)/(hi-lo)
  for t in np.linspace(lo,hi,5):
   s+=line(120,Y(t),1080,Y(t))+label(111,Y(t)+4,f'{t:,.1f}',13,align='end')
  for i,n in enumerate(df.columns):
   color=colors[i];pts=[]
   s+=label(115+i*165,145,n,14,color)
   for j,(key,w) in enumerate(df[n].items()):
    y=Y(w);X=125+(j+.5)*width
    if i==0:s+=label(X,478,key,12,align='middle')
    tip='<title>'+escape(f'{key} {n} {w:,.2f}')+'</title>'
    if curve:
     pts.append(f'{X},{y}');s+=f'<circle cx="{X}" cy="{y}" r="3" fill="{color}">{tip}</circle>'
    else:
     W=.8*width/len(df.columns)
     s+=f'<rect x="{X-.4*width+i*W}" y="{min(y,Y(0))}" width="{W-1}" height="{abs(y-Y(0))}" fill="{color}">{tip}</rect>'
   if curve:s+='<polyline stroke-width="2" fill="none" stroke="'+color+'" points="'+' '.join(pts)+'"/>'
  emit(name,title,unit,s)
 bt=read('primary_buckets').query('frame==5').set_index('bucket').reindex(range(6))
 bt.index=['below 40','40–50','50–60','60–70','70–80','80+']
 graph('calibration','Five-minute probability calibration','Mean forecast and observed touch rate in %. The 40–50% bucket was empty.',bt.dropna()[['mean','actual']]*100,True)
 graph('distribution','Five-minute forecast distribution','Count of individual high and low predictions by probability bucket.',bt[['count']])
 a=read('level_calibration').query("frame==5").set_index('distance').iloc[:9]
 graph('frequency','Target frequency by distance','Mean forecast and realized rate in %. ATR units and fixed percentages are different event definitions.',a[['predicted_mean','observed']]*100)
 w=read('winning_vs_losing_probability').query("sample=='C'").pivot(index='parent',columns='win',values='avg_fav')
 graph('winners','Probability at entry by eventual result','Mean next-bar favourable probability in %.',w.rename(columns={True:'Winning',False:'Losing'})*100)
 def filter_data(n):
  z=read(n).query("sample=='C'").copy()
  z['book']=z.parent+' '+z.rule
  return z
 best=chosen(read('complete_leaderboard'));best.index=best.parent+' '+best.rule
 save('final_comparison',best)
 tr=filter_data('peak_profit_capture')
 p=tr[(tr.rule=='P0')&(tr.giveback>0)].groupby('parent')[['before','at','after']].mean().T
 graph('peak','Favourable probability around the premium peak','Mean % five minutes before, at and five minutes after each hindsight peak with giveback.',p*100,True)
 daily=filter_data('daily_pnl_comparison').pivot(index='day',columns='book',values='balance')[best.index]
 daily.index=daily.index.str[5:]
 graph('equity','Account equity at the close','INR. P0 is the parent. Changed books are selected by primary net only.',daily,True)
 graph('drawdown','Maximum intraday drawdown','Peak-to-trough change in INR at minute opens.',best[['mtm_dd']])
 graph('capture','Profit captured','Percentage of positive net peak opportunity. Matched pairs use a common parent window.',best[['capture','common_base_capture','common_capture']])
 hist=tr[tr.book.isin(best.index)].copy()
 hist['range']=pd.cut(hist.giveback,[-np.inf,2000,5000,10000,15000,np.inf],labels=['<2k','2–5k','5–10k','10–15k','15k+'],right=False)
 graph('giveback','Giveback distribution','Count by INR surrendered from net peak. Hindsight benchmarks only.',pd.crosstab(hist['range'],hist.book))
 graph('timing','Entry timing on identical contracts','Trade counts for T10 V2. Different contracts are separated.',filter_data('dynamic_entry_timing').query("parent=='T10'").set_index('rule')[['earlier','delayed','replaced','added','skipped']])
 s=''
 mat=filter_data('execution_stress_matrix')
 for j,name in enumerate(best.index):
  sub=mat[(mat.book==name)&(mat.entry_delay==mat.exit_delay)&(mat.prob_delay==mat.exit_delay)].pivot(index='rate',columns='entry_delay',values='net')
  X=65+350*(j%3);Y=148+185*(j//3);s+=label(X+90,Y,name)
  for h1,(rate,vals) in enumerate(sub.iterrows()):
   y=Y+9+h1*27;s+=label(X,y+16,f'{100*rate:g}%',12)
   for l,val in enumerate(vals):
    color=colors[1] if val<0 else '#94c3c0' if val<65000 else '#337e79' if val<90000 else '#094e4e'
    x0=X+57+82*l
    s+=f'<rect x="{x0}" y="{y}" width="80" height="26" fill="{color}"/>'+label(x0+39,y+17,f'{val:,.0f}',13,'#0c3040' if 0<=val<65000 else 'white','middle')
 emit('heatmap','Slippage and latency','Net INR by slippage per side. Columns from left to right add 0, 1 and 2 minutes on both legs.',s)
 op=filter_data('daily_profit_opportunities')
 op=op[op.book.isin(best.index)&op.threshold.isin([5000,10000])].pivot(index='book',columns='threshold',values=['reached','closed'])
 op.columns=[f'{a} {b}' for a,b in op.columns]
 graph('opportunities','Profitable days reached and retained','Sessions with net profit of at least INR 5,000 and 10,000.',op)
 z=filter_data('complete_leaderboard');s=''
 for t in range(6):
  s+=line(125,440-t*53,1065,440-t*53)+label(110,444-t*53,f'{t*30-20}k',13,align='end')+label(125+188*t,475,f'{t*10}k',13,align='middle')
 for i,n in enumerate(x.parents):
  s+=label(160+i*260,143,n,15,colors[i])
  for a in z[z.parent==n].itertuples():
   X=125+a.mtm_dd*940/50000;Y=440-(a.net+20000)*265/150000
   s+=f'<circle cx="{X}" cy="{Y}" r="{7 if a.rule=="P0" else 4}" fill="{colors[i]}" opacity=".75"><title>{a.book} DD {a.mtm_dd:,.2f} Net {a.net:,.2f}</title></circle>'
 emit('risk','Risk versus return','Horizontal axis is MTM drawdown. Vertical axis is net INR. Hover for exact values. Some results overlap.',s)
 (out/'charts.html').write_text('<meta charset="utf-8"><title>KINGMAKER 6.10</title><style>body{background:#edf3f5;max-width:1180px;margin:auto}svg{margin:14px 0;width:100%}</style>'+''.join(pages),encoding='utf8')

def checks():
 a=read('trade_forensics')
 log=[]
 for c in x.days:
  for n in x.parents:
   for day,z in replay(c,n,'P0')[0].items():
    asset=x.lookup[c,z['key']];m=asset.start
    t=int(np.argmax(asset.high[:z['j']]))
    first=prob(c,asset.key,m);pre=prob(c,asset.key,m+t-5);after=prob(c,asset.key,m+t+5);pk0=prob(c,asset.key,m+t)
    seq=[prob(c,asset.key,m+j) for j in range(0,z['j'],5)]
    seq=[a for a in seq if a]
    log.append(dict(sample=c,parent=n,key=z['key'],net=z['net'],strong=z['net']>=5000,avg=np.mean([p[0] for p in seq]),pre=pre[0] if pre else None,peak=pk0[0] if pk0 else None,after=after[0] if after else None,turned=any(p[2]<0 for p in seq),before_drop=bool(pre and pk0 and pk0[0]<pre[0]),early_fail=max(asset.high[:5])<z['buy']*1.05 and z['net']<0,initial=first[0] if first else None))
 y=pd.DataFrame(log)
 save('reversal_diagnostics',y)
 print(y[y['sample']=='C'].groupby(['parent','strong']).agg({'net':'size','avg':'mean','turned':'sum','before_drop':'sum'}))
 print(y.query("sample=='C' and parent=='T10'").groupby('early_fail').initial.mean())
 s=read('execution_stress_matrix')
 s=s[(s['sample']=='C')&(s.entry_delay==s.exit_delay)&(s.exit_delay==s.prob_delay)]
 ss=s.groupby(['parent','rule']).net.agg(['mean','min','max']).reset_index()
 print(ss.nlargest(2,'min'))
 save('robustness',ss)
 f=read('timing_attribution')
 z=f[(f['sample']=='C')&(f.parent=='T10')&f.status.isin(['delayed','earlier'])].copy()
 print(z[z.rule.str.startswith('T')].groupby('rule')[['paid_change','delta']].agg({'paid_change':'mean','delta':'sum'}))
 print(read('daily_profit_opportunities').query("sample=='C' and parent=='C11' and rule in ['P0','S3'] and threshold in [5000,10000]")[['rule','threshold','reached','closed','surrendered']])

def leak_audit():
 bars=read('historical_probability_predictions')
 rows=[]
 for (sample,idx),df in bars[bars.frame==5].groupby(['sample','index']):
  for event in ('up','down'):
   counts=Counter();wins=Counter();last={};pending=None
   for z in df.itertuples():
    if pending:
     color,outcome=pending
     counts[color]+=1;wins[color]+=outcome
     if outcome:last[color]=wins[color]/counts[color]
    color=z.colour
    y=getattr(z,'actual_'+event)
    pending=(color,y) if np.isfinite(y) else None
    if not pending or not z.assessed or counts[color]<30:continue
    raw=wins[color]/counts[color]
    leaked=(wins[color]+y)/(counts[color]+1)
    stale=leaked if y else last.get(color,0.)
    rows.append(dict(sample=sample,index=idx,time=z.timestamp,event=event,outcome=y,correct=raw,contaminated=leaked,stale_and_contaminated=stale))
 t=pd.DataFrame(rows)
 for label in ['correct','contaminated','stale_and_contaminated']:t[label+'_error']=(t[label]-t.outcome)**2
 save('leakage_audit',t)
 print(t[t['sample']=='C'].mean(numeric_only=True))

def docs(count):
 def write(name,s):(out/(name+'.md')).write_text(s,encoding='utf8')
 write('original_indicator_flaws',"""# Indicator audit

This independent research draws on the mathematical concept of Zeiierman's Breakout Probability (Expo), attributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No Pine source or TradingView run was supplied here. This is an audit of the described mechanics. It cannot verify the indicator's exact displayed accuracy.

A forecast made with its own outcome already in its numerator or denominator is not a historical prediction. Reusing a probability only updated on hits also leaves artificially high values after failures. An unfrozen next close moves the target. A touch is distinct from closing through an extreme and distinct again from positive net options P&L. Both extremes can be touched. Counting a doji as red changes denominators. The research engine explicitly addresses all six issues.

In a controlled expanding, unsmoothed five-minute reconstruction with 30 or more prior comparable observations, current-outcome inclusion reduced apparent Brier error from 0.204553 to 0.204013. When the hit-only update was also imposed, error was 0.204533. The latter effects nearly canceled on aggregate. The leakage audit gives each underlying forecast. On the rolling 250 smoothed model an illustrative extra copy of the label improved apparent error from 0.20843 to 0.20506. These magnitudes are measured for these reconstructions only. Lower Brier error is better.
""")
 write('probability_engine_audit',"""# Research conventions and data dictionary

Forecast row t is stamped at the completed candle boundary in IST. The previous candle for the forecast is t, whose own colour conditions the model. Previous_colour is t−1, retained for inspection. Histories are independent per instrument, timeframe and sample, carried across observed dates. ATR14 uses Wilder smoothing including completed gap information. Missing groups and future labels extending beyond a session do not mature. No cross-session high or low is a forecast label. A same-day horizon H label originating at t becomes known only at t+H. The next forecast then uses the latest W fully matured origin slots, excluding invalid labels from the count. W=0 means expanding. All probability decisions use only the H=1 model. Longer horizons remain diagnostic.

historical_probability_predictions.csv records features, primary predictions and ex-post diagnostic labels. forecast_counts.csv is the compact full prediction panel. Join on id and choose window and horizon. Every event column stores successes. Use atr_n for atr_ fields and n otherwise. Join those counts to probability_observation_counts.csv on n and success for failures, raw and Laplace forecasts and nominal Wilson 95% intervals. When n=0 raw is undefined. Cold-start probabilities are diagnostic. Signals fall back to the parent below 30. 50 and 100 are sensitivity runs. Adjacent observations overlap and cluster by date. Wilson intervals assume independent Bernoulli observations and can be overly narrow. A bucket with no observations has no empirical estimate. Bucket codes 0–5 correspond to <40, 40–50, 50–60, 60–70, 70–80 and >=80%. ECE is weighted absolute observed-minus-predicted error, pooling subgroup absolute errors after binning.

Up and down include equality at high and low. Close-through is strict at the horizon endpoint. A doji has its own conditioning class with no directional same/reverse event. atr_up0.25 means the origin high plus 0.25 ATR, pct_down0.1 the low less 0.10% of origin close. Levels freeze at origin. ATR first-touch and clean-continuation events use ±0.25 ATR beyond the respective extremes. A tie is ambiguous with no first-side credit. Clean means one boundary reached and the other never hit. Favourable for CE uses up and for PE uses down. Marginal probabilities need not add to one. Directional accuracy evaluates non-tied forecasts on single-sided outcomes separately from binary touch accuracy. Probabilities in all tables are fractions except columns explicitly in percentages.

Setup forecasts use the most recent completed bar in the same session, with no borrowed opening 15m context. The complete specification, including edge, waiting, confirmation, activation and tie conventions, is frozen in research_configuration.json. P10 compares to the prior three estimates' mean. E1 arms on a positive net minute close. E5 uses maximum edge since entry, E11 uses lower edge and the parent's stagnation predicate. E9 and E10 use adverse states. E12 checks a one-minute crossing during a weak completed five-minute bar. T5 additionally requires positive one-minute edge on the first frozen-context breakout. The fill lag is separate from the three-bar waiting limit.

Forensics use the forecast available at the minute open of the hindsight high. Five minutes after peak may follow exit. Stops and exits never use these labels. MFE and MAE are premium units. Net peaks include adverse exit slippage and modeled charges, measured over post-fill minutes before the exit open. Capture divides summed realized net by summed positive net peaks. Giveback is the sum of each own-window signed peak less realized net. Winning capture excludes losing and flat outcomes. For identical instrument, fill and time, common capture always uses the original holding window. Compare both columns of common capture. Selection changes may improve portfolio capture with zero improvement on identical holdings. Days reaching thresholds are measured with observed highs, while closing counts use final net independently. Threshold giveback is averaged over reached days. No profit targets entered the replay.
""")
 write('data_quality_report',"""# Inputs and constraints

Phase 6.9 archived candidate paths and selection were loaded from the existing local replay cache. The six P0 ledgers were reconciled by trade ID, instrument, prices, time, quantity, costs, net and MTM drawdown. The full coverage file records warm-ups and exclusions. NIFTY and SENSEX histories are isolated. All forecasts use completed underlying candles reconstructed from the index archives, including observed historical warm-ups in C. The older A schedule is repeated with its original dates separately. Technical parent signals come from frozen Phase 6.9. Forecast histories cross replay blocks chronologically. Missing market dates do not count as observations.

A has 23 assessment dates from 26 recorded dates. It skips November 5, December 9 and December 21 and has stale pivots on November 16 and December 14. Corrected C includes November 5 and a limited historical November 13 option snapshot. Its November 16 pivot uses November 13. December 14 is excluded without December 11 history. December 9 is partial and December 18 history is unavailable for December 21. The 24 corrected dates overlap A on 22 dates. Earlier limited maturities and the 17 parent fills constrain inference.

All accounts start at INR 100,000. Only one two-lot entry each day. Same-day SENSEX contracts are excluded. Premium chosen nearest 1% of index spot at nearest available expiry from the prior minute. Quantity 130 NIFTY or 40 SENSEX, tick 0.05. Frozen RSI14 55/45, SuperTrend 10/3, Bollinger 20/2 and traditional R1/S1 closes apply. Entry 09:20 through before 14:45. Setup contract retained through confirmation. Daily triggers at net INR −7,000 on SENSEX expiry dates including NIFTY and −10,000 otherwise. Phase 6.9 retains Rule D, locks, SuperTrend and strict 15:20 square-off. Simulated fills use next observable opens, adverse rounding, prior volume and charges. No synchronized executable quote history or depth. Low-based net loss triggers can overshoot. A lock activated on a bar applies subsequently. Concurrent triggers with equal fill time retain the parent. No same-bar high/low order inferred. MTM uses minute opens. Required capital is the historical funding deficit after accumulated P&L, not an account recommendation.
""")
 write('paper_forward_recommendation',"""# Forward decision

Retain the original C11, T10 V2 and P6-R rules. Log probabilities for diagnosis. C11 S3 is the most informative selection hypothesis, conditional on very few simultaneous entries. It improved whole-book net and drawdown but offered no same-entry capture gain and retained a smaller proportion of its own normal net in the prescribed stress. No changes to paper accounts or live code. Before any live review require six fresh unseen months and at least 100 completed paper trades per candidate with synchronized executable quotes, depth, costs, slippage and latency. These reused observations cannot support deployment.
""")
 t=k.table;L=read('complete_leaderboard');C=L[L['sample']=='C'];sel=chosen(L)
 baseline=read('baseline_reconciliation')
 save('coverage',x.read('coverage'))
 ref=read('paired_bootstrap_results')
 w=read('window_comparison');w['Brier']=w.brier.round(5).astype(str);w['ECE5']=w.ECE.round(5).astype(str)
 R=f"""# KINGMAKER 6.10 | Breakout forecasts and option outcomes

**Keep the three parents unchanged.** C11 S3 is the best historical selection experiment. Its gain came from changing four trades. No experiment passed all prespecified checks. Historical data remain development data.

[13 charts](charts.html) · [Forecast conventions](probability_engine_audit.md) · [Data audit](data_quality_report.md) · [All portfolios](complete_leaderboard.csv) · [Execution](execution_stress_matrix.csv)

## Corrected account comparison

P0 is each updated parent. The comparison experiment is the highest primary net changed portfolio with at least 12 trades, irrespective of failed screens. Figures in INR. Average session includes inactive days. The stress column uses 0.50% per side and one extra minute on both legs.

{t(sel,'parent rule trades wins losses win_pct net avg_session avg_active mtm_dd worst capture giveback days5 days10 stress required')}

{t(baseline,'sample parent trades wins net mtm_dd reference passed')}

## Does the probability add information?

On five-minute index highs and lows the 250-bar colour forecast reduced Brier error from 0.24977 unconditional to 0.20843. For the 201 raw corrected KINGMAKER setups, the directional touch rate was 72.64%, average forecast 66.78%, Brier 0.18386 versus 0.24561 unconditional. On the 141 setups with 30 previous same-index KINGMAKER outcomes, the walk-forward signal-history benchmark scored 0.18805 versus 0.18167 for the colour model. That modest incremental gain concerns a candle touch. Single-sided direction was correct on 76.16% of 2,747 resolved, non-tied five-minute cases. Both-side and neither-side events are excluded from that statistic. There were only 17 parent trade dates.

The nominal 70–80% group averaged 72.03% but hit 68.08% across 921 side forecasts. The 80%+ group had just 20 observations. Among tested windows, expanding scored the lowest pooled Brier error for each timeframe. At 250, five-minute ECE was lowest (1.47 percentage points) and 15-minute Brier was lowest (0.20323). These are different events. Across the broader grid the 500-bar one-minute ECE was 1.10 points. Sparse 50-bar coverage makes simple rankings misleading.

{t(w,'frame window forecasts coverage Brier ECE5')}

The 0.50 ATR and 0.05% events were similarly common (16.49% and 17.08%). Their calibration errors were 0.57 and 0.70 points. No universal ATR advantage was established. The 1–4% steps produced no five-minute hits in this comparison. A rare target can score well simply by forecasting near zero. No P&L parameter was chosen from these levels. The [leakage audit](original_indicator_flaws.md) quantifies the hypothetical effect of contamination. Exact Pine accuracy is unverified.

## Trade quality and reversals

{t(read('winning_vs_losing_probability').query("sample=='C'"),'parent win trades avg_fav avg_adverse avg_edge mean_held failed turns ST before_ST')}

Winners began with weaker average favourable probabilities for every parent. T10 V2 immediate failures averaged 69.78% versus 62.86% for the other trades. A failure means negative final net and less than 5% upside over the first five minutes. The association between probability and five-minute premium return was negative (r = −0.42) on just 17 entries. A high probability would not screen out these failures.

Mean held probability was higher on strong winners. T10 V2 trades making at least 5,000 averaged 57.58% during the trade versus 49.61% on the others. All seven strong T10 winners nevertheless encountered adverse probability. Both T10 SuperTrend exits had an earlier adverse crossing, as did 12 of its 13 winners. Only one T10 trade showed a drop in favourable probability from five minutes before peak to peak. Holding duration and hindsight peak selection affect these comparisons. No dependable early warning was established.

## Timing and profit protection

T5 advanced three comparable T10 contracts, saved an average 4.72 premium points and lost 2,378.37 on those comparable changes. It added four trading days. Six of nine early trades never confirmed at the next five-minute boundary. T1 through T4 increased mean paid premium on T10 comparable changes. No timing change improved T10 net.

P6-R E4, adverse probability after 30% appreciation, raised actual capture from 54.10% to 56.45% and common-window capture to 55.82%. Giveback fell from 63,588.06 to 59,651.66. The normal improvement of 2,377.34 became a 17,496.95 deficit under combined stress. Removing its best date left −2,838.64. Its 5,000 days rose from four to five but 10,000 days fell from four to three. No probability exit raised C11 or T10 net. The lowest MTM drawdown of 10,435.43 was shared by E8 on all parents and E11 on C11 and T10, with much lower net profit.

## Simultaneous choices

Six simultaneous eligible signals occurred per parent. S3 scores favourable minus adverse probability and changed four C11 trades from NIFTY to SENSEX. November 5 contributed +4,137.06, November 16 −25.72, November 17 +2,256.09 and December 2 +6,090.74. Net improved by 12,458.17, drawdown fell by 2,230.37, and the stress lead was 6,596.46. Removing the largest incremental day kept 6,367.43. In legacy A, only December 2 switched. S3 led absolute combined-stress net and the minimum across 15 paired execution settings (91,538.58). It retained 77.34% versus the parent's 80.11%. Capture on the unchanged holdings was 58.77% for both. Selection changed the portfolio's opportunities, with no improvement to the exit on identical positions.

C11 S2 and S4 also improved net, drawdown and absolute stress P&L. They missed the strict requirement to improve capture on identical holdings. Under a whole-portfolio-only interpretation those are interesting selection hypotheses. T10 S3 increased 5,000 days by one but lost a winner and worsened drawdown. P6-R S4 remained ahead after stress and best-date removal but increased drawdown.

{t(C[C.ex_best_delta>0],'parent rule delta ex_best_delta stress_delta mtm_dd failures')}

## Stability and reporting

Each parent has 33 configurations including P0. Both samples ran 18 scenarios each per configuration. All 198 portfolios used paired circular daily resampling with lengths 1, 3 and 5 and 10,000 draws each. No shuffled training. C11 S3's resampled underperformance frequencies were 2.93%, 0% and 0%. Only four dates differed, so these conditional frequencies cannot imply certainty. The large trial count, limited maturities, shared trades, overlapping horizons and retrospective selection make the leading results exploratory.

{t(ref[(ref['sample']=='C')&(ref.parent=='C11')&(ref.rule=='S3')],'block median p05 p95_dd delta05 delta50 delta95 under_pct tie_pct')}

The leaderboard includes exact monthly net, ex-one/two/three, both drawdowns, comparable timing and contract changes, fee totals, slippage, funding, concentration, probability coverage and failures. S1 repeats P0. Calendar A and corrected C are separate. Entry timing attribution matches instrument, side and symbol. LOO removes a paired daily outcome after chronological forecasting. It does not retrain with future data. The strict screen interprets robustness as both absolute stressed outperformance and retained fraction for C11/P6-R. Positive net after the three largest winners is the concentration check. No fixed ceiling was used.

"""
 for n in x.parents:
  R+='### '+('T10 V2' if n=='T10' else n)+'\n\n'+t(C[C.parent==n],'rule trades wins net delta mtm_dd worst days5 days10 capture stress ex_best_delta failures')+'\n\n'
 R+=f"""## Reproduction and limitations

Run .venv/Scripts/python.exe -B kingmaker_phase6_10_probability_research.py in the repository with the local Phase 6.9 cache and brief available. The test file also runs independently. {count} tests passed with no failures. The output directory is {out.resolve()}. No external connections, live or paper changes. Require at least six unseen months and 100 completed paper trades per candidate with real executable quotes before live review.
"""
 write('KINGMAKER_PHASE6_10_FINAL_REPORT',R)
def package():
 import xml.etree.ElementTree as ET
 for p in out.glob('*.svg'):ET.parse(p)
 assert len(list(out.glob('*.svg')))==13
 cfg=out/'research_configuration.json'
 before=json.loads(cfg.read_text(encoding='utf8'))
 assert x.hashfile(cfg)==(out/'frozen.sha256').read_text()
 assert before['inputs']==inputs()
 save('preservation',[dict(file=f,sha256=h,unchanged=True) for f,h in before['inputs'].items()])
 for n in before['brief'].splitlines():
  if n.strip().endswith(('.csv','.md','.txt','.json')) and ' ' not in n.strip():assert (out/n.strip()).is_file(),n
 for lite in (True,False):
  p=out.with_name(out.name+('_summary' if lite else '')+'.zip')
  with zipfile.ZipFile(p,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
   for f in [*out.iterdir(),Path(__file__),Path('test_kingmaker_phase6_10_probability_research.py')]:
    if f.is_file() and (not lite or f.stat().st_size<6000000):z.write(f,f.name)
  with zipfile.ZipFile(p) as z:assert z.testzip() is None
  print(p,p.stat().st_size)
def main():
 register();load();reconcile();engine();init();forensic();run()
 diagnostics();checks();leak_audit();charts();docs(tests());package()
if __name__=='__main__':main()
