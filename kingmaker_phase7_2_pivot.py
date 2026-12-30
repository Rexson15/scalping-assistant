"""KINGMAKER Phase 7.2. Invoke with a fresh output path and stage."""
import sys,ast,types,pickle,json,shutil,zipfile,math,itertools,hashlib
from pathlib import Path
from functools import lru_cache
src=Path('kingmaker_phase7_1_forensics.py')
# Load library definitions without invoking the previous study's command-line stages.
lib=ast.parse(src.read_text(encoding='utf-8-sig'))
lib.body=[s for s in lib.body if not isinstance(s,ast.If)]
b=types.ModuleType('archived');b.__file__=str(src)
exec(compile(lib,str(src),'exec'),vars(b))
u,x,a,k,v,r,M,np,pd=b.u,b.x,b.a,b.k,b.v,b.r,b.M,b.np,b.pd
out,save,read,write=b.out,b.save,b.read,b.write
old=Path('data/forensics71_20261229_175539')
stage=sys.argv[2];names=['T10','P6-R']
def hashes():return {**b.hashes(),str(src):hashlib.sha256(src.read_bytes()).hexdigest()}
if not (out/'before.json').exists():write('before.json',json.dumps(hashes(),indent=2))
def previous(name):return pd.read_csv(old/(name+'.csv'))
def load():
 global days,F,signals
 file=out/'input.tmp'
 if not file.exists():
  orig=v.p.kingmaker_entry_side
  v.p.kingmaker_entry_side=lambda bar,**kw:orig(bar,resistance_1=-np.inf,support_1=np.inf,config=kw['config'])
  try:b.init()
  finally:v.p.kingmaker_entry_side=orig
  print('BB signals',len(x.lookup))
  @lru_cache(500)
  def fetch(p):
   alt=old/'supplement'/p.relative_to(b.base)
   if alt.exists():return b.original_series(alt)
   return b.supplemental(p)
  u.series=fetch
  b.features()
  for d in b.days:
   for s in b.pool[d]:b.prepare(s)
  save('selection',u.audit)
  with file.open('wb') as f:pickle.dump((b.days,b.groups,b.VI,b.Vdaily,b.F,x.spot,r.frames,k.expiry),f)
 else:
  with file.open('rb') as f:b.days,b.groups,b.VI,b.Vdaily,b.F,x.spot,r.frames,k.expiry=pickle.load(f)
 days=b.days;F=b.F;signals=[s for d in days for j,g in b.groups[d] for s in g]
 x.lookup={('C',s.key):s for s in signals}
 print('signals',len(signals),'gaps',sum(bool(s.gaps) for s in signals))
if stage not in ('report','stats'):load()


def pivots():
 for idx in u.INDICES:
  data=pd.DataFrame([z[:5] for p in sorted((b.base/idx).glob('spot*gz')) for z in sorted(u.cache(p,None)) if '09:15'<=z[0][11:16]<'15:30'],columns=['t','o','h','l','c'])
  daily=data.groupby(data.t.str[:10]).agg(H=('h','max'),L=('l','min'),C=('c','last')).shift()
  for s in signals:
   if s.idx!=idx:continue
   H,L,C=daily.loc[s.day];P=(H+L+C)/3;R1=2*P-L;S1=2*P-H
   assert abs((R1 if s.sign>0 else S1)-s.pivot)<1e-5
   O,h,l,c,_=x.spot['C',s.day,idx];m=s.start;q=F[s.key];den=max(.001,q['high']-q['low'])
   s.p0=s.sign*(s.spot-s.pivot)>0
   s.levels=dict(prev_high=H,prev_low=L,prev_close=C,central=P,R1=R1,S1=S1,R2=P+H-L,S2=P-H+L,R3=H+2*(P-L),S3=L-2*(H-P),upper_wick=(q['high']-max(q['close'],q['open']))/den,lower_wick=(min(q['close'],q['open'])-q['low'])/den,touches=sum((l[:m-5]<=s.pivot)&(h[:m-5]>=s.pivot)),or_dist=s.sign*(s.spot-(max(h[:15]) if s.sign>0 else min(l[:15]))) if m>=15 else np.nan)
   s.vix=b.vol(s.t)['vix']
   s.cond=[s.p0,True,s.sign*(s.spot-P)>0,False,s.sign*(s.spot-(H if s.sign>0 else L))>0,s.levels['or_dist']>0]
   s.inside=s.sign*(c[m:365]-s.pivot);s.wick=s.sign*((l if s.sign>0 else h)[m:365]-s.pivot)
   s.adverse=s.sign*(c[m:365]-O[m:365])<0
   s.weak=np.repeat(r.frames[idx,s.day,5].rsi.values[m//5-1:],5)[1:366-m]*s.sign<50*s.sign
def first(mask):
 z=np.flatnonzero(mask);return int(z[0])+1 if len(z) else 999
def consecutive(mask,n):
 if len(mask)<n:return 999
 return first(np.convolve(mask.astype(int),np.ones(n,dtype=int),'valid')==n)+n-1
@lru_cache(None)
def failure(key,i):
 s=x.lookup['C',key];z=s.inside[i:];inside=z<=0
 f=first(inside);reclaim=first(z[f:]>0)
 return dict(wick_in=first(s.wick[i:]<=0),close_in=f,double_in=consecutive(inside,2),five_in=first(inside&((np.arange(len(z))+i+1)%5==0)),reclaim=reclaim,inside_minutes=int(sum(inside)),max_adverse=max(0,-min(z)))
@lru_cache(None)
def trigger(key,i,rule,buy,p):
 s=x.lookup['C',key];z=s.inside[i:];inside=z<0
 if rule<=3:return consecutive(inside,rule)
 if rule==4:return first(inside&((np.arange(len(z))+i+1)%5==0))
 if rule<=8:return first(z<=-.05*(rule-4)*F[key]['atr'])
 if rule==9:return first(inside&s.weak[i:])
 if rule==10:return first(inside&s.adverse[i:])
 if rule==11:return first(inside&(s.close[i:-1]<buy))
 return first(inside&(np.maximum.accumulate(s.high[i:-1])<buy*(1+x.b.parents[p]['arm']/100)-1e-9))
@lru_cache(None)
def fill(key,i,p,bp,delay,budget,rule,window):
 s=x.lookup['C',key];z=b.execute(key,i,p,False,999,bp,0,2,budget)
 t=z['j'];why=z['reason']
 if rule:
  hit=trigger(key,i,rule,z['buy'],p)
  if hit<=window and i+hit<t:t=i+hit;why='pivot'
 j=min(t+delay,len(s.times)-1)
 if j==z['j'] and why==z['reason']:return z
 q=s.q;rate=bp/10000;buy=z['buy'];cost=z['debit']
 def net(raw):
  sale=a.h.price(raw,rate,False,s.tick)
  return round(sale*q-cost-a.g.fee(s.idx,sale,q,False),2)
 sell=a.h.price(s.open[j],rate,False,s.tick);profit=net(s.open[j])
 path=np.r_[s.open[i:j]*q-cost,profit];peak=max(0,profit,net(max(s.high[i:j])))
 return dict(z,j=j,exit=s.times[j],reason=why,sell=sell,net=profit,fees=cost-buy*q+a.g.fee(s.idx,sell,q,False),slip=(buy-s.open[i]+s.open[j]-sell)*q,MFE=peak,MAE=net(min(s.low[i:j])),giveback=peak-profit,path_hi=max(0,max(path)),path_lo=min(0,min(path)),local_dd=k.draw(path),overshoot=max(0,-budget-profit),warn=min(s.volume[i],s.volume[j])<q)
def config(p=0,delay=0,verify=False,vix=0,mode='all',exit=0,window=999,re=0):
 return (p,delay,verify,vix,mode,exit,window,re)
def entry(s,c,prior):
 p,d,verify,vix,mode,rule,window,re=c
 if not s.cond[p] or s.vix<vix:return None
 if prior:
  prev=x.lookup['C',prior['key']]
  if re in (1,2,3):
   j=int((s.t-prev.t)/M);start=prior['i'];end=prior['j']
   f=first(prev.inside[start:end]<=0)
   if f<999 and (re==1 or consecutive(prev.inside[start+f:j]>0,re-1)>=999):return None
  if re in (4,5) and s.t<prior['exit']+(re-3)*5*M:return None
  if re==6 and s.sign==prev.sign or re==7 and s.sign!=prev.sign:return None
  if re in (8,10) and s.vix<12:return None
  if re in (9,10):d=1;verify=True
 if mode=='first' and prior or mode=='second' and not prior or mode=='weak' and s.vix>=12:d=0;verify=False
 if verify and (s.inside[d-1]<=0 if mode!='legacy' else not a.valid(s.sign,a.observation(s,0,0)[0],s.pivot)):return None
 return d
def replay(n,c,bp=25,e=0,l=0):
 rows=[];bad=0;cash=100000;miss=0
 for d in days:
  pnl=0;last=-1;prior=None
  for j,group in b.groups[d]:
   if j<=last:continue
   eligible=[(s,entry(s,c,prior)) for s in group if s.cond[c[0]]]
   ok=[(s,i) for s,i in eligible[:1] if i!=None]
   if not ok:continue
   s,i=ok[0];i+=e;last=j+i
   why=u.original(s,i,cash,bp/10000)
   if why:bad+=int(why=='cash');miss+=1;continue
   assert not s.gaps,(s.key,s.gaps)
   z=fill(s.key,i,n,bp,l,round(k.limit(d)+pnl,2),c[5],c[6])
   assert z['debit']<=cash and z['entry']<z['exit']
   pnl+=z['net'];cash+=z['net']
   rows.append(dict(z,number=2 if prior else 1,day_net=pnl,vix=s.vix,execution_vix=b.vol(s.times[i])['vix'],failed15=failure(s.key,i)['close_in']<=15,beyond_original=s.p0))
   if prior or c[7]==-1 or z['reason']=='daily' or pnl<=-k.limit(d):break
   prior=z;last=j+z['j']
 return rows,bad,miss
def reconcile():
 ref=previous('improvement_leaderboard').set_index(['strategy','rule']);daily=previous('complete_daily_pnl_comparison')
 checks=[];fail=[]
 for n in names:
  for label,c in [('base',config()),('VIX12',config(vix=12)),('verify',config(delay=1,verify=True,mode='legacy')),('single',config(re=-1))]:
   rows,bad,_=replay(n,c);z,t,_=b.metrics(rows,rows,bad)
   line=ref.loc[n,label];assert len(rows)==line.trades and abs(z['net']-line.net)<.01 and abs(z['dd']-line.dd)<.01 and np.allclose(t,daily[n+' '+label]),(n,label,z['net'],z['dd'])
   checks.append(dict(strategy=n,rule=label,matched=True,**z))
   if label=='base':
    assert sum(q['failed15'] for q in rows)==(42 if n=='T10' else 43)
    for q in rows:
     if q['net']<0 and failure(q['key'],q['i'])['close_in']<=5:fail.append(dict(strategy=n,**q))
 save('baseline_reconciliation',checks);f=pd.DataFrame(fail);save('immediate_losses',f)
 print(f.groupby('strategy').net.agg(['size','sum']),len(f.drop_duplicates(['key','entry','exit','net'])),flush=True)
if stage not in ('report','stats','prep'):
 pivots();reconcile()


delays=[1,2,3,5];levels=[11,11.5,11.75,12,12.25,12.5,12.75,13,13.5,14]
cfg={'single':config(re=-1),'legacy':config(delay=1,verify=True,mode='legacy'),'weak':config(delay=1,verify=True,mode='weak')}
for i in range(6):cfg['P'+str(i)]=config(p=i if i!=3 else 2)
cfg['D0']=cfg['V0']=cfg['P0'];cfg['V1']=config(vix=12)
for j,d in enumerate(delays):
 cfg['D'+str(1+2*j)]=config(delay=d)
 cfg['P'+str(6+j)]=cfg['D'+str(2+2*j)]=config(delay=d,verify=True)
 cfg['V'+str(3+j)]=config(delay=d,verify=True,vix=12)
 cfg['V'+str(7+j)]=config(delay=d,vix=12)
cfg['V2']=cfg['P6']
for i in range(11,15):cfg['V'+str(i)]=config(delay=1,verify=True,vix=12 if i>=13 else 0,mode='first' if i%2 else 'second')
for i in range(11):cfg['R'+str(i)]=config(re=i)
for threshold in levels:
 for verify in [False,True]:cfg[f'S{threshold}_{int(verify)}']=config(delay=int(verify),verify=verify,vix=threshold)
for i in range(13):
 for w in ([5,15,999] if i in [1,2] else [15]):
  for threshold in [0,12]:cfg[f'E{i}_{w}_{threshold}']=config(exit=i,window=w,vix=threshold)
core=list(cfg)
if stage!='core':
 cfg['legacy12']=config(delay=1,verify=True,vix=12,mode='legacy')
 for i in [4,8]:
  for w in [3,5,10,20,30,999]:
   for threshold in [0,12]:cfg[f'E{i}_{w}_{threshold}']=config(exit=i,window=w,vix=threshold)
def study():
 global books,dailies,metrics,profiles
 books={};dailies={};metrics={};profiles={};ledger=[];winners=[]
 for n in names:
  base0=replay(n,cfg['V0'])[0]
  def run(label):
   c=cfg[label]
   if (n,c) in books:return
   ref=books.get((n,cfg['V1']),base0) if label.startswith('E') and c[3] else base0
   rows,bad,miss=replay(n,c);books[n,c]=rows
   z,t,cnt=b.metrics(rows,ref,bad);orig={h['key']:h for h in ref};cur={h['key']:h for h in rows}
   common=orig.keys()&cur.keys();second=[h['net'] for h in rows if h['number']==2]
   p=np.array([h['net'] for h in rows]);u0=np.r_[0,p.cumsum()]
   _,t0,_=b.metrics(ref,ref,0)
   stress=replay(n,c,50,1,1);st=stress[0]
   earlier=[h for h in rows if h['reason']=='pivot']
   def resumed(q):
    s=x.lookup['C',q['key']]
    return any(a.h.price(px,.0025,False,s.tick)*s.q-q['debit']-a.g.fee(s.idx,a.h.price(px,.0025,False,s.tick),s.q,False)>max(q['net'],0) for px in s.open[q['j']+1:])
   change=lambda h:cur[h]['net']-orig[h]['net']
   extra=sorted(ref,key=lambda h:-h['net'])[:20]
   z.update(start=100000,end=100000+z['net'],signals=sum(entry(s,c,None)!=None for s in signals),active=int(sum(cnt>0)),idle=int(sum(cnt==0)),wins=sum(p>0),losses=sum(p<0),win=100*np.mean(p>0),mean_active=t.sum()/max(1,sum(cnt>0)),mean_session=t.mean(),median=np.median(t),closed_dd=max(np.maximum.accumulate(u0)-u0),streak=b.streak(p),avg_debit=np.mean([h['debit'] for h in rows]),max_debit=max(h['debit'] for h in rows),capture=100*p.sum()/sum(h['MFE'] for h in rows),days5=sum(t>=5000),days10=sum(t>=10000),days15=sum(t>=15000),stress=sum(h['net'] for h in st),stress_dd=b.draw(st),stress_cash=stress[1],extra_days=sum((t0==0)&(t!=0)),new_wins=sum(h['net']>0 for key,h in cur.items() if key not in orig),new_losses=sum(h['net']<0 for key,h in cur.items() if key not in orig),new_failed=sum(h['failed15'] and h['beyond_original'] for key,h in cur.items() if key not in orig),failed15=sum(h['failed15'] and h['beyond_original'] for h in rows),immediate=sum(h['net'] for h in rows if h['net']<0 and h['beyond_original'] and failure(h['key'],h['i'])['close_in']<=5),pivot_exits=len(earlier),recovered=sum(resumed(h) for h in earlier),early_exits=sum(cur[h]['exit']<orig[h]['exit'] for h in common),protected=sum(max(0,change(h)) for h in common if orig[h]['net']<0),profit_saved=sum(max(0,change(h)) for h in common if orig[h]['net']>0),winners_cut=sum(max(0,-change(h)) for h in common if orig[h]['net']>0),extra_losses=sum(max(0,min(0,orig[h]['net'])-min(0,cur[h]['net'])) for h in common),flipped=sum(cur[h]['net']<=0<orig[h]['net'] for h in common),top20_kept=sum(cur.get(h['key'],{}).get('net',0)>0 for h in extra),dd_change=z['dd']-b.draw(ref),second_delta=len(second)-sum(h['number']==2 for h in ref),second_win=np.mean(np.array(second)>0) if second else None,second_mean=np.mean(second) if second else None,second_net=sum(second),ex_second5=sum(p)-sum(sorted([v for v in second if v>0])[-5:]),red_green=sum((t0<0)&(t>0)),green_red=sum((t0>0)&(t<0)),exAS=sum(z[h] for h in set(d[:7] for d in days)-{'2026-08','2026-09'}),exJuly8=t.sum()-t[days.index('2026-07-08')])
   metrics[n,c]=z;dailies[n,c]=t
   for q in rows:ledger.append(dict(strategy=n,rule=label,**q))
   for q in extra:
    h=cur.get(q['key'],{});net=h.get('net',0)
    winners.append(dict(strategy=n,rule=label,key=q['key'],day=q['day'],original=q['net'],new=net,kept=net>0,removed=not h,earlier=h.get('exit',q['exit'])<q['exit'],delayed=h.get('entry',q['entry'])>q['entry'],delta=net-q['net'],pct=net/q['net']*100))
  for label in cfg:run(label)
  print('core',n,flush=True)
 if stage=='core':save('early_exit_core',[dict(strategy=n,rule=l,**metrics[n,cfg[l]]) for n in names for l in core if l.startswith('E')])
 save('complete_trade_ledger',ledger);save('exceptional_winner_preservation',winners)
 canonical={c:list(cfg)[list(cfg.values()).index(c)] for c in cfg.values()}
 L=pd.DataFrame([dict(strategy=n,rule=l,canonical=canonical[c],**metrics[n,c]) for n in names for l,c in cfg.items()])
 save('all_results',L)
 for prefix,file in zip('PDVERS',['pivot_removal_experiments','matched_delay_analysis','vix_pivot_combination_results','early_pivot_exit_results','reentry_after_failure','vix_threshold_sensitivity']):save(file,L[L.rule.str.startswith(prefix)])
 save('complete_daily_pnl',pd.DataFrame({n+' '+l:dailies[n,c] for n in names for l,c in cfg.items()},index=days).rename_axis('day').reset_index())
 save('monthly_pnl_comparison',L[['strategy','rule']+sorted(set(d[:7] for d in days))])
if stage in ('core','expand'):study()


def detail(z):
 s=x.lookup['C',z['key']];i=z['i'];h=failure(s.key,i);f=h['close_in'];g=h['reclaim'];j=f+i;end=len(s.open)
 def net(t):
  px=a.h.price(s.open[t],.0025,False,s.tick)
  return round(px*s.q-z['debit']-a.g.fee(s.idx,px,s.q,False),2)
 row={**F[s.key],**s.levels,**z,**h}
 row.update(day=s.day,month=s.day[:7],prior_failure=f<=z['j']-i,failure_time=s.times[j] if j<end else None,at_failure=s.open[j] if j<end else None,at_reclaim=s.open[j+g] if j+g<end else None,early_net=net(min(j,z['j'])),post_reclaim_max=max([net(t) for t in range(j+g,end)],default=None),expiry_session=s.day==s.expiry,adx_up=F[s.key]['adx_change']>0,gap_up=F[s.key]['gap']>0,vix_dir=b.vol(s.t)['vix_direction'],minutes=z['j']-i)
 return row
def analysis():
 full=[];attrib=[];overlap=[];intervals=[];recoveries=[];aug=[];attempt=[];stress_detail=[]
 for n in names:
  orig=replay(n,cfg['V0'])[0]
  for lab in ['V0','V1','V2','V3','V7','E1_5_0','E1_5_12']:
   for z in replay(n,cfg[lab])[0]:full.append(dict(strategy=n,rule=lab,**detail(z)))
  for z in replay(n,cfg['V0'],50,1,1)[0]:stress_detail.append(dict(strategy=n,rule='stress',**detail(z)))
  look={label:{q['key']:q for q in replay(n,cfg[label])[0]} for label in ['V0','V1','V2','V3']}
  for key in set().union(*look.values()):
   vals={l:ar.get(key,{}).get('net',0) for l,ar in look.items()}
   overlap.append(dict(strategy=n,key=key,**vals,removed_vix=key not in look['V1'],removed_pivot=key not in look['V2'],added=key not in look['V0'],both_absent=key not in look['V1'] and key not in look['V2']))
  for j,d in enumerate(delays):
   for delay,verify in [('D'+str(1+2*j),'D'+str(2+2*j)),('V'+str(7+j),'V'+str(3+j))]:
    A,B=[replay(n,cfg[l])[0] for l in [delay,verify]]
    for day in days:
     one,two=[{q['key']:q for q in rows if q['day']==day} for rows in [A,B]]
     common=set(one)&set(two)
     attrib.append(dict(strategy=n,day=day,control=delay,rule=verify,minutes=d,eligibility='|'.join(key for key in one if x.lookup['C',key].inside[d-1]<=0),removed='|'.join(set(one)-set(two)),new='|'.join(set(two)-set(one)),control_pnl=sum(q['net'] for q in one.values()),net=sum(q['net'] for q in two.values()),delta=sum(q['net'] for q in two.values())-sum(q['net'] for q in one.values()),entry_cost=sum((one[h]['buy']-two[h]['buy'])*one[h]['quantity'] for h in common),changed_exit=sum(one[h]['exit']!=two[h]['exit'] for h in common),reentry_delta=sum(q['number']==2 for q in two.values())-sum(q['number']==2 for q in one.values())))
  for z in orig:
   if z['number']==1:prior=z;continue
   h=failure(prior['key'],prior['i']);attempt.append(dict(strategy=n,day=z['day'],first=prior['net'],failure=h['close_in']<=prior['j']-prior['i'],second=z['net'],total=z['day_net']))
 save('pivot_revalidation_attribution',attrib);save('filter_overlap',overlap);save('second_after_failure',attempt)
 g=pd.DataFrame(full);save('pivot_failure_recovery',g)
 volcols='key day index side start spot pivot'.split()
 save('all_signals',[{**F[s.key],**s.levels,**{col:getattr(s,col) for col in ['key','day','idx','side','start','spot','pivot']},'vix':s.vix,'original':s.p0,'contract':s.sym,'premium_open':s.open[0],**failure(s.key,0)} for s in signals])
 for (n,l),t in g.groupby(['strategy','rule']):
  for j in [1,2,3,5,10,15,20,30,45,60]:
   for typ,mask in [('wick',t.wick_in<=j),('close',t.close_in<=j),('two',t.double_in<=j),('five',t.five_in<=j),('resumed',(t.close_in<=j)&(t.reclaim<999)),('unreclaimed',(t.close_in<=j)&(t.reclaim>=999))]:
    q=t[mask];p=q.net;w=p[p>0];loss=p[p<0]
    intervals.append(dict(strategy=n,rule=l,horizon=j,event=typ,trades=len(q),frequency=mask.mean(),wins=len(w),losses=len(loss),win=(p>0).mean(),gross_loss=loss.sum(),net=p.sum(),avg_win=w.mean(),avg_loss=loss.mean(),pf=-w.sum()/loss.sum() if len(loss) else None,MFE=q.MFE.mean(),MAE=q.MAE.mean(),loss_share=loss.sum()/t.net[t.net<0].sum(),profit_share=w.sum()/t.net[t.net>0].sum(),winners_affected=len(w)/(t.net>0).sum()))
  for h in [5,15,365]:
   q=t[t.close_in<=h];recoveries.append(dict(strategy=n,rule=l,window=h,count=len(q),recovered=(q.reclaim<999).sum(),**{'within'+str(j):(q.reclaim<=j).mean() for j in [1,3,5,10,15,30]},**{'profit'+str(j):(q.post_reclaim_max>=j).sum() for j in [2000,3000,5000,10000,15000,20000]}))
 save('pivot_failure_analysis',intervals);save('reclaim_summary',recoveries)
 t=pd.concat([g[g.rule.isin(['V0','V1','V2','V3'])],pd.DataFrame(stress_detail)])
 t['band']=pd.cut(t.vix,[-np.inf,11,12,13,14,15,16,np.inf]);t['weak_chop']=(t.vix<12)&(t.trend=='choppy')
 def grouped(t,cols):
  return t.groupby(['strategy','rule']+cols,observed=True).agg(count=('day','size'),days=('day','nunique'),net=('net','sum'),first=('number',lambda a:sum(a==1)),second=('number',lambda a:sum(a==2)),win=('net',lambda a:(a>0).mean()),mean=('net','mean'),winner=('net',lambda a:a[a>0].mean()),loser=('net',lambda a:a[a<0].mean()),median=('net','median'),pf=('net',lambda a:-a[a>0].sum()/a[a<0].sum() if any(a<0) else None),failed=('failed15','mean'),recover=('reclaim',lambda a:(a[a.index[t.loc[a.index,'failed15']]]<999).mean()),vix=('vix','mean'),adx=('adx','mean'),holding=('minutes','mean'),exhaustion=('exhaustion','mean'),large=('net',lambda a:sum(a>=10000))).reset_index()
 t=t.reset_index(drop=True)
 save('market_regime_interactions',pd.concat([grouped(t,[col]).assign(factor=col) for col in ['band','vix_dir','trend','adx_up','gap_up','expiry_session','compression','vol_expansion','weak_chop']]))
 z=[]
 for shift in [0,-.05,.05]:
  t['distance_band']=pd.cut(t.breakout,[0,.05,.1,.2,.3,.5+shift,.75+shift,1,np.inf])
  for dims in [[],['month'],['index']]:z.append(grouped(t,['distance_band']+dims).assign(shift=shift))
 save('breakout_distance_analysis',pd.concat(z))
if stage=='analysis':analysis()


short=['single','V0','V1','V2','V3','V7','V14','legacy','legacy12','E8_15_12','E8_30_12','E4_15_12']
def stress():
 rows=[]
 for n in names:
  for lab in short:
   ref=replay(n,cfg[lab])[0]
   for bp in [10,25,50,75,100]:
    for lag in range(4):
     for mode in (['both'] if lag==0 else ['entry','exit','both']):
      z,bad,miss=replay(n,cfg[lab],bp,lag if mode!='exit' else 0,lag if mode!='entry' else 0)
      net=sum(q['net'] for q in z)
      rows.append(dict(strategy=n,rule=lab,bp=bp,delay=lag,mode=mode,trades=len(z),net=net,dd=b.draw(z),missed=miss,cash=bad,reentry=sum(h['number']==2 for h in z),removed=len({h['key'] for h in ref}-{h['key'] for h in z}),overshoot=sum(q['overshoot'] for q in z),retention=net/sum(q['net'] for q in ref)))
   print(n,lab,flush=True)
 save('execution_stress_results',rows)
if stage=='stress':stress()


def series(t,ds):
 z=np.zeros((6,len(ds)))
 for q in t.itertuples():
  j=ds.index(q.day);net,H,L,D,N,W=z[:,j]
  z[:,j]=[net+q.net,max(H,net+q.path_hi),min(L,net+q.path_lo),max(D,q.local_dd,H-net-q.path_lo),N+1,W+(q.net>0)]
 return z
def sim(z,ix):
 p,H,L,D,N,W=z[:,ix]
 end=p.cumsum(1);pre=end-p
 high=np.maximum.accumulate(np.c_[np.zeros(len(p)),pre+H],1)[:,:-1]
 loss=np.maximum(D,high-pre-L).max(1)
 return np.array([p.sum(1),p.sum(1)/N.sum(1),loss,100*W.sum(1)/N.sum(1),p.sum(1)/np.maximum(loss,1)])
def stats():
 L=read('all_results');D=read('complete_daily_pnl').set_index('day');ds=list(D.index)
 T=read('complete_trade_ledger');G=read('pivot_failure_recovery')
 def book(n,l):
  canonical=L[(L.strategy==n)&(L.rule==l)].canonical.iloc[0]
  return T[(T.strategy==n)&(T.rule==canonical)]
 conf=[];walk=[];omits=[];episodes=[];causes=[];diff=[];rob=[];curves=[]
 rng=np.random.default_rng(720)
 pairs=[(l,'V0') for l in short if l!='V0']+[(l,'V1') for l in ['V3','V14','legacy12','E8_15_12','E8_30_12']]+[('V3','V7'),('legacy12','V7'),('V2','D1'),('legacy','D1')]
 for n in names:
  for month in sorted(set(d[:7] for d in ds))[2:]:
   earlier=D.index.str[:7]<month;current=D.index.str[:7]==month
   for style,prior in [('expanding',earlier),('rolling',earlier&(D.index.str[:7]>=str(pd.Period(month)-2)))]:
    candidates=[n+' '+l for l in short if l!='single'];pick=D.loc[prior,candidates].sum().idxmax()
    walk.append(dict(strategy=n,style=style,month=month,pick=pick,net=D.loc[current,pick].sum(),base=D.loc[current,n+' V0'].sum(),vix=D.loc[current,n+' V1'].sum()))
  for l in short+['D1']:
   t=book(n,l);arr=series(t,ds);net,H,Lw,dd,N,W=arr
   before=net.cumsum()-net;top=np.maximum.accumulate(np.r_[0,before+H])[:-1]
   uw=np.maximum(dd,top-before-Lw)
   assert abs(max(uw)-L[(L.strategy==n)&(L.rule==l)].dd.iloc[0])<.01
   for i,d in enumerate(ds):curves.append(dict(strategy=n,rule=l,day=d,equity=100000+before[i]+net[i],underwater=-uw[i]))
   for mo in sorted(set(d[:7] for d in ds)):
    mask=D.index.str[:7]!=mo
    omits.append(dict(strategy=n,rule=l,month=mo,net=sum(net[mask]),delta=sum(net[mask]-D.loc[mask,n+' V0'])))
   a0=book(n,'V0').set_index('key');a1=t.set_index('key')
   for key in a0.index.union(a1.index):
    h=a0.loc[key] if key in a0.index else None;z=a1.loc[key] if key in a1.index else None
    delta=(z.net if z is not None else 0)-(h.net if h is not None else 0)
    both=h is not None and z is not None
    diff.append(dict(strategy=n,rule=l,key=key,delta=delta,entry_change=(h.buy-z.buy)*h.quantity if both else 0,exit_change=(z.sell-h.sell)*h.quantity if both else 0,cost_change=h.fees-z.fees if both else 0,other_signal=delta if not both else 0,changed_exit=both and h.exit!=z.exit,changed_contract=both and h.symbol!=z.symbol))
  for d in ds:
   if not '2026-08-20'<=d<='2026-09-24':continue
   q=G[(G.strategy==n)&(G.rule=='V0')&(G.day==d)]
   for _,t in q.iterrows():
    cause='winner' if t.net>=0 else 'immediate' if t.close_in<=5 and t.prior_failure else 'delayed' if t.prior_failure else 'giveback' if t.MFE>=2000 else 'ATR' if t.reason=='ATR' else 'other'
    causes.append(dict(strategy=n,day=d,category=cause,net=t.net,low=t.vix<12,repeat=t.number==2,flips=t.reversals,atr=t.reason=='ATR',key=t.key))
   episodes.append(dict(strategy=n,day=d,**{l:D.loc[d,n+' '+l] for l in short},**{field:' | '.join(map(str,q[field])) for field in ['symbol','side','vix','pivot','distance','entry','failure_time','exit','net']}))
  for block in [1,3,5]:
   ix=(rng.integers(len(ds)-block+1,size=(10000,math.ceil(len(ds)/block),1))+np.arange(block)).reshape(10000,-1)[:,:len(ds)]
   sets={l:sim(series(book(n,l),ds),ix) for l in short+['D1']}
   for l,c in pairs:
    z=sets[l];ref=sets[c];p=z[0]-ref[0];q=dict(strategy=n,rule=l,control=c,block=block,under=np.mean(p<-.001),median=np.median(p),adjusted_tail=min(1,2*len(pairs)*(1+sum(p<=.001))/10001))
    for key,val in zip(['delta','expectancy','dd_reduction','win','recovery'],[p,z[1],ref[2]-z[2],z[3],z[4]]):q[key+'_lo'],q[key+'_hi']=np.percentile(val,[2.5,97.5])
    conf.append(q)
  print(n,'bootstrap done',flush=True)
 save('robustness_analysis',conf);save('walk_forward',walk);save('leave_one_month_out',omits);save('drawdown_reconstruction',episodes);save('episode_causes',causes);save('timing_bridge',diff);save('curves',curves)
 save('final_strategy_leaderboard',L[L.rule.isin(short)])
if stage=='stats':stats()


def publish():
 import xml.etree.ElementTree as ET
 L=read('all_results');g=read('pivot_failure_recovery');t=read('complete_trade_ledger');D=read('complete_daily_pnl').set_index('day')
 S=read('execution_stress_results');curves=read('curves');conf=read('robustness_analysis')
 W=[];detail=[];extra=[];summary=[]
 mp=L.set_index(['strategy','rule'])
 for n in names:
  def book(l):return t[(t.strategy==n)&(t.rule==mp.at[(n,l),'canonical'])]
  orig=book('V0').nlargest(20,'net')
  for label in cfg:
   z=book(label).set_index('key')
   for h in orig.itertuples():
    new=z.loc[h.key] if h.key in z.index else None;net=new.net if new is not None else 0
    W.append(dict(strategy=n,rule=label,day=h.day,key=h.key,original=h.net,kept=net>0,new=net,delta=net-h.net,pct=net/h.net*100,removed=new is None,earlier=new is not None and new.exit<h.exit,delayed=new is not None and new.entry>h.entry))
  for l in ['V0','V1','V2','V3','legacy12','V14','E8_30_12']:
   h=book(l)
   for month in sorted(set(d[:7] for d in D.index)):
    summary.append(dict(strategy=n,rule=l,month=month,delta=mp.at[(n,l),month]-mp.at[(n,'V0'),month],vs_V1=mp.at[(n,l),month]-mp.at[(n,'V1'),month]))
  for lab,control in [('legacy','D1'),('legacy12','V7'),('V3','V7'),('V14','V1')]:
   diff=D[n+' '+lab]-D[n+' '+control]
   for d,p in diff.items():extra.append(dict(strategy=n,rule=lab,control=control,day=d,impact=p,excluding=diff.sum()-p))
 save('exceptional_winner_preservation',W);save('paired_months',summary);save('influence',extra)
 hist=g[g.rule=='V0'].copy();hist=hist[hist.day.between('2026-08-20','2026-09-24')]
 save('drawdown_trades',hist.merge(read('episode_causes')[['strategy','key','category']],on=['strategy','key']))
 for field in ['close_in','double_in','wick_in','five_in','reclaim']:
  g.loc[g[field]>=999,field]=np.nan
 save('pivot_failure_recovery',g)
 save('stress_matrix',S.pivot(index=['strategy','rule','bp'],columns=['mode','delay'],values=['net','dd']).reset_index())
 lab=read('final_strategy_leaderboard')
 tags={'V0':'original','V1':'VIX 12','V2':'1m close','V3':'VIX + close','legacy12':'VIX + open','V14':'check second'}
 r.out=out;charts=[]
 def plot(name,title,df,bars=True):
  r.chart(name,title,list(map(str,df.index)),{tags.get(c,c):df[c].values for c in df},bars);charts.append(name)
 def heat(name,title,df):
  w=810/len(df.columns);svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 {100+46*len(df)}" font-family="Arial" fill="#18354a"><rect width="100%" height="100%" fill="white"/><text x="16" y="28" font-size="20">{title}</text>']
  for j,c in enumerate(df.columns):svg.append(f'<text x="{140+(j+.5)*w}" y="66" text-anchor="middle">{c}</text>')
  for i,(key,row) in enumerate(df.iterrows()):
   Y=78+i*46;svg.append(f'<text x="14" y="{Y+26}">{tags.get(key,key)}</text>')
   for j,q in enumerate(row):
    col='#c73a20' if q<0 else '#009878'
    svg.append(f'<rect x="{140+j*w}" y="{Y}" width="{w-2}" height="43" fill="{col}" opacity="{.12+.58*abs(q)/abs(df.values).max()}"/><text x="{140+(j+.5)*w}" y="{Y+26}" text-anchor="middle">{q:,.0f}</text>')
  write(name+'.svg',''.join(svg)+'</svg>');charts.append(name)
 piv=read('pivot_failure_analysis');piv=piv[(piv.rule=='V0')&(piv.event=='close')]
 plot('failure','Pivot returns by elapsed minute (%)',100*piv.pivot(index='horizon',columns='strategy',values='frequency'),False)
 plot('timing','New failures in each interval ending at the named minute',piv.pivot(index='horizon',columns='strategy',values='trades').diff().fillna(piv.pivot(index='horizon',columns='strategy',values='trades')))
 q=read('reclaim_summary');q=q[(q.rule=='V0')&(q.window==15)]
 plot('reclaim','Reclaim within minutes of first failure (%)',100*q.set_index('strategy')[[c for c in q if c.startswith('within')]].T,False)
 tmp=g[g.rule=='V0'].copy()
 for name,title,col,edges,value,stat in [('volatility','VIX and 15-minute pivot failure (%)','vix',[-np.inf,11,12,13,14,15,16,np.inf],'failed15','mean'),('distance','Breakout clearance in ATR units and net INR','breakout',[0,.05,.1,.2,.3,.5,.75,1,np.inf],'net','sum')]:
  tmp['bucket']=pd.cut(tmp[col],edges,right=col!='vix')
  z=tmp.pivot_table(index='bucket',columns='strategy',values=value,aggfunc=stat,observed=True)
  plot(name,title,z*100 if stat=='mean' else z)
 for n in names:
  for col,title in [('equity','Closing equity'),('underwater','Intraday drawdown')]:
   z=curves[curves.strategy==n].pivot(index='day',columns='rule',values=col)[['V0','V1','V3','V14','legacy12']]
   z.index=z.index.str[5:];plot(n+col,n+' | '+title+' INR',z,False)
  heat(n+'months',n+' | Monthly net INR, June and December partial',lab[lab.strategy==n].set_index('rule').loc[list(tags),[c for c in L.columns if c.startswith('2026-')]])
  for label in ['V1','V3','legacy12']:
   heat(n+label,n+' '+tags[label]+' | net INR by basis points per leg and minutes on both legs',S[(S.strategy==n)&(S.rule==label)&(S['mode']=='both')].pivot(index='bp',columns='delay',values='net'))
  plot(n+'preserve',n+' | Removed signals, winners lost and losses avoided (INR)',lab[lab.strategy==n].set_index('rule').loc[list(tags),['sacrifice','saved']])
 page="""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>KINGMAKER 7.2</title><style>body{background:#eef3f6;color:#143648;font:16px system-ui;margin:4%}main{max-width:1150px;margin:auto}svg{margin:10px 0;width:100%}table{background:white;border-collapse:collapse;width:100%}td,th{padding:8px;text-align:right}th{position:sticky;top:0;background:#10364b;color:white}section{overflow:auto;max-height:410px}input{padding:10px}button{margin:6px;padding:8px}</style><main><h1>KINGMAKER / Pivot reliability</h1><p>123 sessions · Two lots · One re-entry · INR after fees</p><p>V1 uses VIX ≥12. V3 adds a completed minute check. Legacy12 checks the opening observation and waits one minute. Stress uses 50 bp per side plus one minute of additional delay.</p><input placeholder="Find a rule or strategy" oninput="for(let r of document.querySelectorAll('tbody tr'))r.hidden=!r.innerText.toLowerCase().includes(this.value.toLowerCase())"><section>"""
 page+=L[['strategy','rule','trades','net','dd','pf','stress','ex5','exND']].round(2).to_html(index=False)+'</section><p>ex5 removes the top five winners. exND excludes November and December.</p>'
 for n in names:page+=f'<button onclick="for(let e of document.querySelectorAll(\'article.{n}\'))e.hidden=!e.hidden">Toggle {n}</button>'
 for c in charts:
  ET.parse(out/(c+'.svg'));cl=next((n for n in names if c.startswith(n)),'both')
  page+='<article class="'+cl+'">'+(out/(c+'.svg')).read_text(encoding='utf8')+'</article>'
 write('dashboard.html',page+'</main>')
 write('after.json',json.dumps(hashes(),indent=2))
 checks={'original hashes':all(hashes().get(p)==h for p,h in json.loads((out/'before.json').read_text()).items() if p!=Path(__file__).name),'baseline':read('baseline_reconciliation').matched.all(),'123 sessions':len(D)==123,'unique':not t.duplicated(['strategy','rule','day','number']).any(),'lots':(t.quantity==np.where(t['index']=='NIFTY',130,40)).all(),'fees':np.allclose(t.net,(t.sell-t.buy)*t.quantity-t.fees,atol=.011),'budget':all((z.debit<=100000+z.net.cumsum()-z.net+.001).all() for _,z in t.groupby(['strategy','rule'])),'stop':not ((t.number==2)&(t.reason.shift()=='daily')).any(),'reentry':(t.signal[t.number==2]>t.exit.shift()[t.number==2]).all(),'timing':(t.signal<=t.entry).all() and (t.entry<t.exit).all(),'cutoff':(t.exit.str[11:]<='15:20:00').all(),'VIX':(t.loc[t.rule=='V1','vix']>=12).all(),'pivot overlap':len(read('immediate_losses').drop_duplicates(['key','entry','exit','net']))==16,'profit':all(abs(D[z.strategy+' '+z.rule].sum()-z.net)<.01 for z in L.itertuples()),'stress parity':all(abs(mp.at[(z.strategy,z.rule),'stress']-z.net)<.01 for z in S[(S.bp==50)&(S.delay==1)&(S['mode']=='both')].itertuples()),'coverage':len(S)==1200,'threshold':all(np.allclose(D[n+' V3'],D[n+' S12_1']) for n in names),'gap':read('selection').gaps.sum()==0,'bootstrap':set(conf.block)=={1,3,5},'no lookahead at VIX':np.allclose(t.vix,pd.Series(pd.read_csv(b.vx/'minutes.csv').close.values,index=pd.to_datetime(pd.read_csv(b.vx/'minutes.csv').timestamp).dt.tz_localize(None)).loc[pd.to_datetime(t.signal)-M])}
 write('automated_test_results.txt','\n'.join(f'{q} {v}' for q,v in checks.items())+f'\n{sum(checks.values())} passed, {len(checks)-sum(checks.values())} failed')
 print(checks);assert all(checks.values())
if stage=='report':publish()



def package():
 L=read('all_results');D=read('complete_daily_pnl');G=read('pivot_failure_recovery')
 def table(df,cols):return r.table(df,cols)
 # Paired differences in completed sessions.
 rng=np.random.default_rng(721)
 paired=[]
 for l in short:
  p=(D['T10 '+l]-D['P6-R '+l]).values
  for size in [1,3,5]:
   ix=(rng.integers(124-size,size=(10000,math.ceil(123/size),1))+np.arange(size)).reshape(10000,-1)[:,:123]
   diff=p[ix].sum(1)
   paired.append(dict(rule=l,block=size,lead=sum(p),low=np.percentile(diff,2.5),high=np.percentile(diff,97.5),under=(diff<0).mean()))
 save('paired_strategies',paired)
 shortlist=['T10 V1','T10 legacy12','P6-R E8_30_12']
 write('forward_freeze.json',json.dumps({t:cfg[t.split()[1]] for t in shortlist},indent=2))
 write('research_assumptions.md',"""# Methods and limitations

123 sessions in India time, June 26–December 25 2026 window, actual June 29–December 24 eligible range. The short November 8 session and November 9 following it remain excluded. The earlier June observations warm up the indicators. Original Phase 7.1 module definitions are loaded without their command-line stages. Only the in-process trigger for generating candidate bars is relaxed. Each portfolio then applies its own entry test. Phase 7.1 caches and the new supplement supply targeted strikes, not a complete chain. The premium target is 1% of index level at signal, checked against options at the last completed minute. Historical same-day SENSEX contracts excluded, NIFTY priority, same signal strike retained during waits. After choosing the priority signal, a failed filter skips that group. P2 and P3 have identical central pivot semantics. P5 uses the first 15 minutes, strictly beyond the known range. No volume or price fabrication. No tick quotes or fill guarantees.

Balances start at INR 100,000 independently. Two lots. At most one later qualifying signal after exit, no simultaneous trades. Daily stop 7,000 on SENSEX expiry dates and 10,000 otherwise, adjusted for realized day P&L. Daily exit ends trading. Entry cutoff 14:45. Original plus intentional delay plus extra latency, always before cutoff. Parent protection, then full-duration fixed ATR 1.5×, then pivot on ties. Existing 10,3 trend exit, T10 20/10 lock and Rule D 50/3, P6-R 15/10 lock and D 40/5. Next minute open with adverse rounding, slippage, modeled charges and gaps. Extra exit delay follows earliest trigger, capped at 15:20. MTM uses minute option opens less entry cost, then realized net. Closed DD uses individual fills. Worst day uses combined trades. MFE uses highs only for retrospective excursion. Mean debit includes entry fee.

V0 is the one-re-entry baseline, V1 adds VIX ≥12. V2/V3 check the last completed one-minute underlying close strictly beyond the pivot then use the following open. V3 also requires VIX ≥12 at signal. V4–6 wait 2/3/5 minutes, V7–10 are matched delay-only controls with VIX. V11–14 restrict checks to first or second, without then with VIX. Legacy checks the signal-minute opening observation and waits a minute, matching Phase 7.1. Legacy12 adds VIX. Weak confirms only below 12. Always use the previous completed VIX minute. D1/3/5/7 and D2/4/6/8 pair plain and checked delays. S thresholds end in 0 for VIX only, 1 with completed confirmation. Frozen parameter arrays give pivot mode, delay, verify, VIX, scope, exit rule, protection minutes, re-entry rule.

Failure diagnostics count touches as inside consistent with 7.1. Executable E rules require strict adverse closes. E1–3 require consecutive 1m bars, E4 the first completed 5m close, E5–8 adverse depth 0.05–0.20 signal ATR, E9 RSI through 50, E10 adverse candle body, E11 close below purchase premium, E12 no high reaching lock activation. Suffixes give duration (999 full) and VIX threshold. Core results saved first. E4 and E8 alone expanded because they reduced drawdown with comparatively smaller profit cost. R1 blocks re-entry after an inside close while held, R2–3 require one or two subsequent closes reclaiming the original pivot by the new signal. R4/5 wait 5/10 minutes. R6/7 opposite/same side. R8/9/10 second entry VIX, confirmation or both.

Diagnostics extend to square-off even after actual exits. Prices at failure and reclaim use next opens. Reclaim means first close strictly beyond pivot. A return without reclaim is a proxy for continued failure, not necessarily monotone reversal. Post-reclaim maximum uses hypothetical liquidation at minute opens, ignoring intervening exits. In all_signals 999 or greater means censored. Close-in timing starts at fill for trades. No-trade candidates do not have realized P&L. Signal counts are first-entry eligibility before portfolio constraints. Trade ledger stores canonical configurations once, see all_results.canonical. Removed and added compare signal keys. Entry, exit and fees bridge common trades, including changed timing. DD changes for filtered E rules use V1 as parent. Top20_kept in all_results refers to that parent, exceptional_winner_preservation always uses V0. Market labels from Phase 7.1. Compression/expansion are bandwidth quintiles. Rising VIX classification uses five-minute change over 0.05, unavailable histories stay unknown.

Primary stress 0.50% and one extra minute both legs. A full stress grid is provided for 12 configurations per strategy. Mixed sampling units are avoided by resampling whole paired sessions with 10,000 moving-block draws per length. DD recomputes within-day and interday peaks. Expectancy, win rate and recovery intervals describe candidate levels. Delta and DD reduction compare paired paths. Resampling uses fixed daily paths without reapplying cash constraints to reordered sessions. Adjusted tail is a conservative Bonferroni-scaled descriptive bootstrap fraction. Removal and leave-out analyses omit fixed contributions. Walk-forward selects previous net leader over expanding or two-month windows on precomputed portfolio paths and scores the next month. This is a selection diagnostic. No independent sample. No local January–May 2026 candle files identified. June pre-window spot warm-up is not a complete unused matched options archive. No untouched data tested. No strategy files changed. Only the newly authored module differs between before and after inventories.""")
 report="""# KINGMAKER 7.2 | Pivot breakouts and India VIX

## Verified historical findings

**Retain T10 with VIX ≥12 as the reference.** The new completed-close condition gives up profitable trades. A materially different opening observation from Phase 7.1 is worth paper testing separately. All numbers are modeled net INR with two lots.

"""+table(read('final_strategy_leaderboard'),'strategy rule trades active win net dd pf stress ex5 exND')+"""

### Is the pivot responsible?

Removing R1/S1 expanded 837 candidate bars to 1,704. T10 traded 231 times for 128,668 versus 129 for 182,814. P6-R traded 238 times for 118,825 versus 148 for 138,035. The filter helped on this sample. It also prevented some profitable earlier trades. P2 and P3 were identical. Previous-day and opening-range substitutes both worsened net. A return inside the pivot can accompany a loss without causing it.

16 losing trades with a return inside in five minutes cost 58,301.26 in each book. All 16 share signal, entry, exit and net. Count the exposure once. The 13 winners with an equally fast return left all 29 trades net positive by 23,011 for T10 and 14,428 for P6-R. On those 16 losers alone the earliest modeled exit reduced losses to 24,856, saving 33,445. In the actual five-minute E1 replay 13 winners flipped in each book. T10 fell to 129,391, P6-R to 93,583. This rejects the unconditional emergency exit.

Within 15 minutes 42 T10 trades failed, 25 were losers costing 95,467 or 38.4% of all gross losses. P6-R had 43 failures, 26 losers costing 100,397 or 38.6%. 40 and 41 reclaimed by square-off, respectively. Roughly two thirds reclaimed within five minutes. In each book 25 of the failures later showed at least 5,000 hypothetical profit after reclaim. Spot recovery does not guarantee an option profit.

### Which minute matters?

"""+table(L[L.rule.str.fullmatch('D[0-8]|legacy|legacy12|V[1237]')],'strategy rule trades net dd stress')+"""

T10 plain one-minute wait added 3,509. Phase 7.1 opening observation added 25,224 more versus that wait, including 19,813 on November 19. Across matching D1 entries the execution price effect was −22,986, exit effect −1,901 and fee effect −7, offset by 28,402 from changed opportunities. No same-signal strike reselection. The completed-close rule instead lost 21,558 versus D1. P6-R lost 16,297 versus its plain wait. Do not attribute the old result to waiting for a confirmed close.

V3 lost 24,245 versus V1 and 21,037 versus V7 in T10. Only six dates changed versus V7. November 25 alone cost 23,324. Removing that day leaves an advantage of about 2,287. P6-R V3 lost 43,472 versus V1. VIX and revalidation removed different trades. T10 VIX-only exclusions contained 65,667 losses and 44,134 gains, close-only exclusions 23,999 losses and 44,752 gains, shared exclusions 3,127 losses and 7,438 gains. These are original outcomes, before replacement trades.

VIX alone reduced 15-minute failures from 42/129 to 28/95 for T10 and 43/148 to 29/108 for P6-R. Rising ADX had slightly fewer failures. Low VIX plus choppiness lost 14,617 across only seven T10 trades. The 0.50–0.75 ATR bucket lost 16,779 and 14,930 across 12 trades each. None met the exhaustion rule. T10 loss shrank to 2,236 when shifted to 0.45–0.70. The original bucket lost 29,651 under stress but earned 11,760 in October. No supported exclusion.

### Drawdown, second entries and preservation

August 20–September 24 whole-day T10 net was −42,889, including −27,781 below VIX 12. The original 69,654 MTM decline includes open-profit reversal within those dates. This period's T10 realized negative contributions were 9,090 immediate returns, 39,586 later returns while held, 13,628 other giveback and 14,420 other ATR exits, offset by 33,835 winners. Low VIX and second entries overlap these groups. V1 lost 12,581 and V3 lost 13,269 over the same dates. VIX accounted for most of the improvement.

Twenty T10 second entries after a pivot failure earned 30,659. P6-R earned 11,795 from 24. Banning these trades hurt both books. A single reclaim requirement raised T10 to 184,257 versus 182,814. Confirmation only below VIX 12 earned 190,138. VIX with close revalidation only for second trades earned 206,526, DD 28,415. Keep it exploratory. V1 retained 18 of T10's largest 20 as winners versus 15 for V3. July 8, October 15, November 25 and December 22 combined-filter profits were 39,390, 16,999, −4,896 and 24,688 versus 39,563, 14,514, 17,990 and 25,406 for V1.

### Rejected changes and limits

Reject blanket pivot removal, mandatory completed revalidation and immediate exit. Among VIX-filtered emergency rules E8 at three or five minutes gave P6-R the lowest DD of 21,338. Its 30-minute version retained 169,995 with DD 21,866. Test that risk trade-off separately. T10 has no demonstrated need for a pivot protection window. No test achieved 200,000 with DD below 25,000. T10 E8 over three minutes came close at 193,500 with 26,133 DD. VIX 11.75, 12 and 12.25 alone produced T10 net 204,392, 202,561 and 187,055. Twelve is no proven optimum.

## Statistical uncertainty

T10 V3 underperformed V1 in 66.89% of three-session draws, with a 95% incremental interval from −99,798 to +58,945. The opening-observation combination beat V1 by 19,933, but its interval ranged from −34,158 to +91,316. Its advantage over V7 depended on three dates, especially November 19. The worst tested T10 stress net was 127,677 for the opening combination versus 120,264 for V1. T10 led P6-R under the primary stress condition on V1, but the ordering remains uncertain. Some P6-R delayed variants suffered capital rejection. Monthly selection did worse than fixed V1 in both rolling and expanding comparisons. See paired_strategies.csv and robustness_analysis.csv.

## Untested hypotheses and independent paper recommendations

Freeze three separate simulations. T10 V1 is the reference, T10 legacy12 tests whether a live opening observation is timely enough, and P6-R E8_30_12 tests whether lower drawdown compensates for reduced profit. Keep remaining rules unchanged. Repeated testing, a few critical dates, unverified order-book depth, opening observation latency and incomplete historical chain coverage remain material. No live deployment. See research_assumptions.md and dashboard.html."""
 write('KINGMAKER_PHASE7_2_FINAL_REPORT.md',report)
 shutil.copyfile(__file__,out/Path(__file__).name)
 with zipfile.ZipFile(str(out)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file() and p.suffix!='.tmp':z.write(p,p.relative_to(out))
 with zipfile.ZipFile(str(out)+'.zip') as z:assert z.testzip() is None;print(len(z.namelist()))
if stage=='report':package()

