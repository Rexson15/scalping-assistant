"""Offline P3 verification. Run with -B from the project root."""
import kingmaker_phase6_12_hybrid_research as m
from kingmaker_phase6_12_hybrid_research import r,ag,x,y,k,h,g,v,np,pd,Path,sys,json,sha,datetime,M,itertools,lru_cache,root,day,save,read,write,table,chart,math
import csv
request=Path(r"C:\Users\rexso\.codex\attachments\9d4e7876-04fc-4391-a271-9e6c14495848\Pasted text.txt")
old=root/'hybrid_612_20261229_011941_861276'
nov='2026-11-19'
# selector, ST9, ATR minutes, built-in wait, revalidate, parent
spec={f'C{i}':(1,True,minutes,wait,check,'C11') for i,(minutes,wait,check) in enumerate([(0,0,0),(15,0,0),(20,0,0),(0,1,0),(15,1,0),(15,1,1),(20,1,0),(20,1,1),(0,1,1)])}
for label,s,st,t,p in [('C11',0,False,0,'C11'),('S3',1,False,0,'C11'),('T10',0,False,999,'T10'),('P6-R',0,False,999,'P6-R'),('NoS3',0,True,15,'C11')]:
 spec[label]=(s,st,t,0,0,p)
 spec[label+' delay']=(s,st,t,1,0,p)
 spec[label+' check']=(s,st,t,1,1,p)
primary=list(spec)[:9]+['T10','P6-R']
bench={'C0':'V0','C2':'V11','C5':'P3','T10':'T10 ATR','P6-R':'P6-R ATR'}
def freeze():
 r.out=root/('validation_613_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));r.out.mkdir()
 files=set(Path(p) for p in json.loads((old/'research_configuration.json').read_text(encoding='utf8'))['hashes'])|set(old.glob('*.csv'))|set(Path('.').glob('*6_12*.py'))
 txt=request.read_text(encoding='utf-8-sig')
 write('p3_configuration.json',json.dumps(dict(spec=spec,request=txt,hashes={str(p):sha(p) for p in files},rules='T0 open wait 1. T2/3/4 close after 1/2/3 full minutes then wait one more minute. S3 tie keeps NIFTY. Same trigger time priority parent ST9 ATR. Exclusions preserve common calendar.'),indent=2,ensure_ascii=False))
 write('configuration.sha256',sha(r.out/'p3_configuration.json'))
 write('paper_forward_configuration.json',json.dumps(dict(accounts=['C5','C2','C4','C0'],cash=100000,criteria=txt.split('20. PREDEFINED')[1].split('21. BACKTEST')[0],max_relative_dd_increase=.05,quote_age_limit_ms=2000,loss_fractions=[.07,.10],hash=sha(r.out/'p3_configuration.json')),indent=2))
 print(r.out)
if __name__=='__main__' and '--freeze' in sys.argv:freeze();sys.exit()
def init(path):
 global out,days,log
 out=r.out=Path(path);log=[]
 assert sha(out/'p3_configuration.json')==(out/'configuration.sha256').read_text()
 m.init(out);days=r.days
def valid(d,p,pivot,buffer=0):return bool(np.isfinite(p) and d*(p-pivot)>buffer)
def observation(a,when,delay):
 O,_,_,C,_=x.spot['C',a.day,a.idx];i=a.start+delay
 if not when:return O[i],1+delay
 vals=C[i:i+when]
 return (min(vals) if a.sign>0 else max(vals)),when+delay+1
def edge(a):
 z=y.prob('C',a.key,a.start,5,30,False)
 return z[2] if z else None
def priority(arr,s,cash,br):
 if s and len(arr)==2 and all(not x.fill_ok(a,0,cash,br) for a in arr):
  p,q=map(edge,arr)
  if p is not None and q is not None and q>p:return arr[::-1]
 return arr
@lru_cache(None)
def fixed(key,i):
 a=x.lookup['C',key];O,H,L,C,_=x.spot['C',a.day,a.idx];j=a.start+i
 f=r.frames[a.idx,a.day,5];atr=f.at[str(a.t),'atr']
 b=f[(f.index>=str(a.times[i]+5*M))&(f.index<=str(a.times[-1]))&(f.fast7==-a.sign)]
 sj=int((pd.Timestamp(b.index[0])-a.t)/M) if len(b) else None
 hit=np.flatnonzero(a.sign*(C[j-1]-C[j:365])>=1.5*atr)
 return sj,i+1+int(hit[0]) if len(hit) else None,atr,C[j-1]
def active(j,i,n):return j is not None and 0<j-i<=n
@lru_cache(None)
def parent_trade(key,i,name,br,sr,l):
 a=x.lookup['C',key]
 z=h.order(a,x.b.parents[name],i,l,br,sr,False,'',False)
 cap=k.limit(a.day);k.stop(a,z,cap,l)
 return z
@lru_cache(None)
def execute(key,i,p,st,window,br,sr,l,al,sl):
 a=x.lookup['C',key]
 z=parent_trade(key,i,p,br,sr,l).copy()
 sj,aj,atr,U=fixed(key,i)
 t,reason=m.decide(int((z['decision']-a.t)/M),sj if st else None,aj if active(aj,i,window) else None)
 j=min(len(a.times)-1,t+(al if reason=='ATR' else sl))
 if reason!='parent' and j<z['j']:h.close(z,a,j,reason,False)
 j=z['j'];cost=z['cost']+z['entryfee']
 path=np.r_[a.open[i:j]*a.q-cost,z['net']]
 hi=a.high[i:j].max();lo=a.low[i:j].min()
 peak=max(0,k.mark(a,z,hi),z['net'])
 return dict(day=a.day,key=key,symbol=a.sym,entry=a.times[i],exit=z['exit'],buy=z['buy'],sell=z['sell'],net=z['net'],fees=z['entryfee']+z['exitfee'],reason=z['reason'],quantity=a.q,debit=cost,high=hi,low=lo,peak=peak,MFE=peak,MAE=k.mark(a,z,lo),giveback=peak-z['net'],capture=100*z['net']/peak if peak else None,underlying=U,atr=atr,level=U-1.5*a.sign*atr,activation=a.times[i] if window else None,expiry_at=a.times[min(i+window,len(a.times)-1)] if window else None,limit=k.limit(a.day),overshoot=max(0,-k.limit(a.day)-z['net']),prior_volume=a.volprev[i],entry_volume=a.volume[i],exit_volume=a.volume[j],path_hi=max(0,max(path)),path_lo=min(0,min(path)),local_dd=k.draw(path))
def replay(n,br=25,sr=25,e=0,l=0,al=0,sl=0,obs=0,when=0,buffer=0,cash=100000,record=False,stop=False):
 s,st,w,base,check,p=spec[n];rows={};rejs=[];bad=0
 for date in days:
  until=-1
  for j,group in m.groups[date]:
   if date in rows or j<until:continue
   order=priority(group,s,cash,br/10000);passed=[]
   for a in order:
    px,wait=observation(a,when,obs)
    i=e+(wait if check else base)
    atr=r.frames[a.idx,date,5].at[str(a.t),'atr']
    ok=not check or valid(a.sign,px,a.pivot,atr*buffer)
    if record:log.append(dict(key=a.key,ok=ok,rank=order.index(a),cash=cash))
    if ok:passed.append(a)
    else:rejs.append((a.key,i))
   if not passed:
    if stop:break
    until=j+wait;continue
   a=passed[0];until=j+i+1
   why=x.fill_ok(a,i,cash,br/10000)
   if why:bad+=int(why=='cash');continue
   z=execute(a.key,i,p,st,w,br/10000,sr/10000,l,al,sl)
   assert z['debit']<=cash
   rows[date]=z;cash+=z['net']
 return rows,rejs,bad
def reconcile():
 global books
 books={n:replay(n,record=n=='C5')[0] for n in spec}
 ref=pd.read_csv(old/'peak_profit_capture.csv');leader=pd.read_csv(old/'complete_leaderboard.csv').set_index('strategy')
 checks=[]
 for n,label in bench.items():
  b=books[n];prev=ref[(ref.strategy==label)&ref.entry.notna()].set_index('day')
  assert len(prev)==len(b)
  for d,z in b.items():
   for f in ['symbol','entry','exit','buy','sell','quantity','net','reason']:
    assert str(z[f])==str(prev.at[d,f]) or (f=='quantity' and z[f]==prev.at[d,f]),(n,d,f,z[f],prev.at[d,f])
   checks.append(dict(strategy=n,matched=True,**z))
  met=m.metric(b,days,b)
  for f in ['net','dd','worst','recovery']:assert abs(met[f]-leader.at[label,f])<1e-6,(n,f)
  assert abs(sum(t['net'] for t in replay(n,50,50,1,1,1,1)[0].values())-leader.at[label,'stress'])<.001
 save('baseline_reconciliation',checks)
 print('Reconciled',len(checks),flush=True)

def truncated_edge(b,d):
 # Only pairs whose outcome bar is already complete.
 f=b.iloc[-251:]
 same=(f.day.values[:-1]==f.day.values[1:])&(np.diff(f.m.values)==5)
 color=np.sign(f.close.values-f.open.values)
 ok=same&(color[:-1]==color[-1])
 up=(np.diff(f.high.values)>=0)&ok;dn=(np.diff(f.low.values)<=0)&ok
 return d*(int(up.sum())-int(dn.sum()))/(ok.sum()+2) if ok.sum()>=30 else None
def audit():
 r.sources_init()
 choice={z['key']:z for z in log};rows=[];rejected=[]
 for d in days:
  arr=[a for a in x.sig.get(('C',d),[]) if not a.early]
  if not arr:continue
  path=r.sources[d] if d!=day else root/'candles/market_day_1minute_20261228.csv'
  times={str(a.t-M) for a in arr}
  chains={}
  with path.open(encoding='utf-8-sig') as fh:
   for q in csv.DictReader(fh):
    if q['timestamp'] in times and q['option_type'] in ('CE','PE') and not int(q.get('partial') or 0):
     chains.setdefault((q['index'],q['option_type'],q['timestamp']),[]).append(q)
  for a in arr:
   t=a.t;start=a.start;idx=a.idx
   O,H,L,C,_=x.spot['C',d,idx]
   px=O[start];U=C[start-1];atr=r.frames[idx,d,5].at[str(t),'atr']
   eligible=a.key in choice;ok=valid(a.sign,px,a.pivot)
   b=r.frames5[idx];prefix=b[b.timestamp<=str(t)]
   anchor=max([z for z in ['1900','2026-12-14','2026-12-21'] if z<=d])
   w=prefix[prefix.day>=anchor]
   z=v.k.calculate_indicators(w.to_dict('records'))[-1]
   side=v.p.kingmaker_entry_side(z,resistance_1=a.pivot if a.sign==1 else 1e9,support_1=a.pivot if a.sign==-1 else 0,config=v.parent)
   _,R,S=v.k.traditional_pivots(r.raw[idx,prefix[prefix.day<d].day.iloc[-1]])
   selected=v.p.select_option_contract(index=idx,side=a.side,signal_time=t,spot_close=U,options_by_time=chains,selection_mode='kingmaker')
   expected=edge(a);truncated=truncated_edge(prefix,a.sign)
   eok=(expected is None and truncated is None) or (expected is not None and truncated is not None and abs(expected-truncated)<1e-8)
   atr_ok=abs(r.atr(*[w[n].values for n in ('high','low','close')])[-1]-atr)<1e-7
   pcheck=abs((R if a.sign==1 else S)-a.pivot)<1e-6
   ct=selected and selected[0]['symbol']==getattr(a,'sym',None)
   actual=books['C5'].get(d,{})
   filled=actual.get('key')==a.key
   used=eligible and choice[a.key]['rank']==0
   reason='filled' if filled else 'pivot reject' if eligible and not ok else 'selection/eligibility' if eligible else 'excluded expiry' if idx=='SENSEX' and getattr(a,'expiry','')[:10]==d else 'blocked'
   row=dict(day=d,key=a.key,index=idx,side=a.side,T0=t-5*M,T1=t,T2=t,T3=t,T4='after opening print' if eligible else None,T5='after observation, before next open' if filled else None,T6=actual.get('entry') if filled else None,eligible=eligible,preferred=used,reason=reason,price=px,signal_close=U,pivot=a.pivot,raw_distance=px-a.pivot,distance=a.sign*(px-a.pivot),breakout=a.sign*(U-a.pivot),normalized=a.sign*(U-a.pivot)/atr,atr=atr,close1=C[start],close2=C[start+1],close3=C[start+2],passed=ok,contract=getattr(a,'sym',None),prior_close=selected[0]['close'] if selected else None,edge=expected,prefix_edge=truncated,edge_match=eok,pivot_match=pcheck,contract_match=ct,atr_match=atr_ok,signal_match=side==a.side,observation_match=not eligible or choice[a.key]['ok']==ok)
   rows.append(row)
   if eligible and not ok:
    ctrl=books['C4'][d];orig=books['C0'][d]
    rejected.append(dict(**row,intended=orig['buy'],delayed=ctrl['buy'],original=orig['net'],counterfactual=ctrl['net'],MFE=ctrl['MFE'],MAE=ctrl['MAE'],exit=ctrl['exit'],sell=ctrl['sell'],loss_avoided=max(0,-ctrl['net']),profit_missed=max(0,ctrl['net']),replacement=actual.get('symbol'),replacement_entry=actual.get('entry'),replacement_net=actual.get('net',0),increment=actual.get('net',0)-ctrl['net'],classification=('loser avoided' if ctrl['net']<0 else 'winner rejected')+(' without replacement' if not actual else ' with profitable replacement' if actual['net']>0 else ' with losing replacement')))
 save('timing_integrity_audit',rows);save('all_signal_revalidation',rows);save('all_rejected_entries',rejected)
 print(pd.DataFrame(rows).filter(regex='match').sum(),len(rows),flush=True)
def summary(b,ds):
 z=m.metric(b,ds,books['C4']);p=np.array([m.val(b,d) for d in ds])
 return dict(**z,vs_V11=z['net']-sum(m.val(books['C2'],d) for d in ds),vs_C4=z['delta'],avg_session=p.mean(),median=np.median(p),median_active=np.median([b[d]['net'] for d in ds if d in b]) if z['trades'] else 0,avg_win=p[p>0].mean() if any(p>0) else 0,avg_loss=p[p<0].mean() if any(p<0) else 0,best=max(p),top3=sum(sorted(p)[-3:])/z['net'] if z['net'] else None,changed=sum(m.val(b,d)!=m.val(books['C4'],d) for d in ds))
def sensitivity():
 for timing,config in [(False,[0,.01,.025,.05,.10,-.01,-.025,-.05]),(True,[0,1,2,3])]:
  rows=[]
  for j,q in enumerate(config):
   b,rejs,_=replay('C5',when=q if timing else 0,buffer=0 if timing else q)
   missed=saved=0
   for key,i in rejs:
    a=x.lookup['C',key]
    if not x.fill_ok(a,i,100000,.0025):
     p=execute(key,i,'C11',True,15,.0025,.0025,0,0,0)['net']
     missed+=int(p>0);saved+=max(-p,0)
   rows.append(dict(test=('T'+str(q+1 if q else 0) if timing else 'R'+str(j)),param=q,**summary(b,days),rejected=len(rejs),rejected_keys='|'.join(key for key,i in rejs),missed_winners=missed,avoided=saved,decision_changes=len(set(key for key,i in rejs)^set(k for k,i in replay('C5')[1])),net_change=sum(m.val(b,d)-m.val(books['C5'],d) for d in days),dd_change=m.metric(b,days,b)['dd']-m.metric(books['C5'],days,b)['dd']))
  if timing:rows.extend([dict(test=t,status='pending quotes') for t in ['T1','T5']])
  save('revalidation_timing_sensitivity' if timing else 'pivot_boundary_sensitivity',rows)
def stress():
 rows=[];drivers=[]
 for br,sr in [(p,p) for p in [10,25,35,50,75,100,150]]+[(25,50),(50,75),(50,100)]:
  for lag in range(4):
   for kind in (['standard'] if not lag else ['entry','exit','observe','both','atr','st9']):
    for n in primary:
     b,rejs,_=replay(n,br,sr,lag*int(kind in ['entry','both']),lag*int(kind in ['exit','both']),lag*int(kind in ['exit','both','atr']),lag*int(kind in ['exit','both','st9']),lag*int(kind=='observe'))
     met=m.metric(b,days,books[n])
     rows.append(dict(strategy=n,entry_bp=br,exit_bp=sr,lag=lag,kind=kind,rejected=len(rejs),retention=100*met['net']/sum(z['net'] for z in books[n].values()),**met))
     if br==sr==50 and kind=='both' and lag==1:
      for d in days:
       a=books[n].get(d,{});z=b.get(d,{})
       drivers.append(dict(strategy=n,day=d,base=m.val(books[n],d),delta=m.val(b,d)-m.val(books[n],d),symbol=a.get('symbol'),new_symbol=z.get('symbol'),entry=a.get('entry'),new_entry=z.get('entry'),buy=a.get('buy'),new_buy=z.get('buy'),reason=a.get('reason'),new_reason=z.get('reason'),exit=a.get('exit'),new_exit=z.get('exit')))
 save('execution_stress_matrix',rows);save('stress_drivers',drivers)
def bootstrap():
 rows=[];hist=[]
 for n in ['C0','C2','C4','T10']:
  for size in [1,3,5]:
   rng=np.random.default_rng(613+size)
   ix=(rng.integers(26-size,size=(10000,math.ceil(25/size),1))+np.arange(size)).reshape(10000,-1)[:,:25]
   p,H,L,D=np.array([[books['C5'].get(d,{}).get(f,0) for d in days] for f in ['net','path_hi','path_lo','local_dd']])[:,ix]
   q=np.array([m.val(books[n],d) for d in days])[ix]
   before=p.cumsum(1)-p
   prev=np.maximum.accumulate(np.c_[np.zeros(len(ix)),before+H],axis=1)[:,:-1]
   dd=np.maximum(D,prev-before-L).max(1);delta=(p-q).sum(1)
   rows.append(dict(control=n,block=size,n=10000,median=np.median(delta),lo=np.percentile(delta,2.5),hi=np.percentile(delta,97.5),under=(delta<-.001).mean(),tie=(abs(delta)<.001).mean(),p05=np.percentile(p.sum(1),5),median_dd=np.median(dd),dd95=np.percentile(dd,95),dd99=np.percentile(dd,99)))
   if n=='C4' and size==1:
    vls,cnt=np.unique(np.round(delta,2),return_counts=True)
    hist.extend(dict(delta=v,count=c) for v,c in zip(vls,cnt))
 save('paired_bootstrap_results',rows);save('distribution',hist)
def analysis():
 global stressnet
 s=read('execution_stress_matrix');stressnet=s.query("entry_bp==50 and exit_bp==50 and lag==1 and kind=='both'").set_index('strategy').net
 save('daily_pnl_comparison',[dict(day=d,**{n:m.val(b,d) for n,b in books.items()}) for d in days])
 results=[];influence=[];caps=[];freq=[];large=[];tr=[]
 ranks=sorted(days,key=lambda d:m.val(books['C4'],d)-m.val(books['C5'],d))
 for n,b in books.items():
  seq=sorted(days,key=lambda d:-m.val(b,d))
  both=[nov,day]
  subsets={'all':[],'no_nov19':[nov],'no_dec28':[day],'neither':both,'best_delta':ranks[:1],'two_deltas':ranks[:2],'top3':seq[:3],'top1':seq[:1],'Nov':[d for d in days if d[5:7]=='12'],'Dec':[d for d in days if d[5:7]=='11'],'no_largest_save':[max(days,key=lambda d:max(0,-m.val(books['C4'],d))-max(0,-m.val(books['C5'],d)))]}
  for label,omit in {**subsets,**{'omit '+d:[d] for d in days}}.items():
   influence.append(dict(strategy=n,scope=label,**summary(b,[d for d in days if d not in omit])))
  results.append(dict(strategy=n,**summary(b,days),Nov=sum(val['net'] for d,val in b.items() if d[5:7]=='11'),Dec=sum(val['net'] for d,val in b.items() if d[5:7]=='12'),neither=sum(z['net'] for d,z in b.items() if d not in both),stress=stressnet.get(n)))
  for d,z in b.items():
   a=books['C0'].get(d)
   tr.append(dict(strategy=n,**z))
   if a and a['net']>=10000:large.append(dict(strategy=n,**z,delta=z['net']-a['net'],entry_delay=(z['entry']-a['entry'])/M,exit_change=(z['exit']-a['exit'])/M))
  if n not in primary:continue
  for cap in [35000,40000,50000,75000,100000,125000,150000]:
   t,_,bad=replay(n,cash=cap);w=summary(t,days)
   streak=max([len(list(z)) for loss,z in itertools.groupby([z['net']<0 for z in t.values()]) if loss]+[0])
   caps.append(dict(strategy=n,capital=cap,rejected=bad,**w,dd_pct=100*w['dd']/cap,worst_pct=100*w['worst']/cap,consecutive=streak,ending=cap+w['net']))
  for limit in [2000,3000,5000,7500,10000,15000,20000,25000,-2000,-5000,-7000,-10000]:
   count=sum(z['net']>=limit if limit>0 else z['net']<limit for z in b.values())
   freq.append(dict(strategy=n,threshold=limit,count=count,active_pct=100*count/len(b),all_pct=4*count))
 save('large_winner_preservation',large);save('trades',tr);save('influential_session_analysis',influence);save('capital_requirements',caps);save('daily_target_frequency',freq)
 a=pd.DataFrame(results).set_index('strategy',drop=False)
 save('entry_delay_isolation',results);save('comparison',a.loc[['C0','C2','C6','C4','C5','C7','T10','P6-R']])
 pairs=[('C11 delay','C11 check'),('S3 delay','S3 check'),('C3','C8'),('C6','C7'),('T10 delay','T10 check'),('P6-R delay','P6-R check'),('NoS3 delay','NoS3 check'),('C4','C5')]
 save('cross_strategy_revalidation',[dict(control=i,checked=j,base=a.at[i,'net'],net=a.at[j,'net'],effect=a.at[j,'net']-a.at[i,'net']) for i,j in pairs])
 save('atr_component_attribution',[dict(control=i,test=j,effect=a.at[j,'net']-a.at[i,'net']) for i,j in [('C0','C3'),('C0','C1'),('C0','C2'),('C3','C4'),('C3','C6'),('C8','C5'),('C8','C7'),('C4','C5'),('C1','C4')]])
 ctrl=replay('C5',stop=True)[0]
 repl=[]
 for date,name in [(nov,'nov19'),(day,'dec28')]:
  rows=[dict(strategy=n,**dict({'day':date,'net':0},**b.get(date,{}))) for n,b in {**books,'no replacement':ctrl}.items()]
  save(name+'_forensic_analysis',rows);repl.extend(rows)
 save('replacement_trade_analysis',repl)
 bootstrap()
def verify_prefix():
 a=read('all_signal_revalidation')
 checks=[]
 for d,group in a[a.eligible].groupby('day'):
  for t,arr in group.groupby('T1'):
   rank=arr.sort_values('prefix_edge',ascending=False,kind='stable')
   selected=rank[rank.passed]
   assert arr[arr.preferred].key.iloc[0]==rank.key.iloc[0]
   if selected.empty:continue
   row=selected.iloc[0];z=books['C5'][d]
   assert row.key==z['key']
   event=x.lookup['C',row.key]
   prefix=r.frames5[event.idx];block=max(s for s in ['1900','2026-12-14','2026-12-21'] if s<=d)
   b=prefix[(prefix.day>=block)&(prefix.timestamp<=str(z['exit']))].copy()
   fast=r.st(b.high.values,b.low.values,b.close.values,7,2)[1]
   slow=r.st(b.high.values,b.low.values,b.close.values)[1]
   by=dict(zip(b.timestamp,zip(fast,slow)))
   highs=[];closes=[];trigger=None
   for j in range(1,event.times.index(z['exit'])):
    highs.append(event.high[j]);closes.append(event.close[j]);end=event.times[j+1]
    if k.mark(event,dict(buy=z['buy'],rate=.0025,entryfee=g.fee(event.idx,z['buy'],event.q,True)),event.low[j])<=-z['limit']:trigger='daily'
    if j<=15 and event.sign*(x.spot['C',d,event.idx][3][event.start+j]-z['underlying'])<=-1.5*z['atr']:trigger='ATR'
    if str(end) in by:
     quick,orig=by[str(end)]
     if orig==-event.sign:trigger='SuperTrend'
     if len(highs)>3 and max(highs)>=z['buy']*1.5 and max(highs[-3:])<max(highs) and closes[-1]<closes[-4]:trigger='D'
     if quick==-event.sign and end>=z['entry']+5*M and not trigger:trigger='ST9'
    if end.strftime('%H:%M')=='15:20':trigger=trigger or 'squareoff'
    if trigger:break
   checks.append(dict(day=d,prefix_key=row.key,exit=end,trigger=trigger,match=end==z['exit'] and trigger==z['reason']))
 save('prefix_exit_checks',checks)
 print('exit checks',sum(w['match'] for w in checks),len(checks))
def plots():
 a=read('daily_pnl_comparison');dates=a.day.str[5:].tolist()
 c=read('comparison').set_index('strategy');labels=['C0','C2','C4','C5','C7']
 for ctrl in ['C2','C4']:chart('equity_'+ctrl,'Cumulative net INR · C5 = P3',dates,{s:a[s].cumsum() for s in [ctrl,'C5']})
 chart('drawdown','Maximum intraday drawdown INR',labels,{'DD':c.loc[labels,'dd']},True)
 chart('increment','P3 incremental INR',dates,{'vs matched':a.C5-a.C4,'vs V11':a.C5-a.C2},True)
 h0=read('all_signal_revalidation');q=h0[h0.eligible&h0.preferred]
 chart('signals','Preferred opening decisions',['Accepted','Rejected'],{'count':[sum(q.passed),sum(~q.passed)]},True)
 chart('distance','Signed opening clearance in index points · preferred signals',q.day.str[5:].tolist(),{'points':q.distance},True)
 for d in [nov,day]:
  df=pd.read_csv(root/('candles/market_day_1minute_'+d.replace('-','')+'.csv'),low_memory=False)
  f=df[(df.symbol=='NIFTY')&(df.timestamp.str[11:16].between('09:24','12:05' if d==nov else '09:42'))]
  level=q[q.day==d]['pivot'].iloc[0]
  data={'NIFTY open':f.open,'morning S1':[level]*len(f)}
  if d==nov:data['noon R1']=[q[q.day==d]['pivot'].iloc[-1]]*len(f)
  chart(d,d+' · underlying and decision levels',f.timestamp.str[11:16].tolist(),data,markers=[(6,'Rejected')]+([(156,'CE')] if d==nov else []))
 b=read('influential_session_analysis')
 chart('influence','Profit INR · common exclusions',['All','No Nov19','No Dec28','Neither'],{n:b[b.strategy==n].net.values[:4] for n in ['C2','C4','C5']},True)
 chart('concentration','Top three winners as % of net',labels,{'share':100*c.loc[labels,'top3']},True)
 hst=read('distribution');h0,lim=np.histogram(hst.delta,bins=10,weights=hst['count'])
 chart('bootstrap','Incremental net INR · one-session blocks · lower bin edge',[str(round(t)) for t in lim[:-1]],{'frequency':h0},True)
 caps=read('capital_requirements')
 chart('capital','Opening capital INR versus MTM drawdown %',caps[caps.strategy=='C5'].capital.astype(str).tolist(),{n:caps[caps.strategy==n].dd_pct for n in ['C2','C4','C5']})
 stressdf=read('execution_stress_matrix')
 for kind in ['both','observe']:
  svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 430" font-family="Arial" fill="#16324a"><rect width="850" height="430" fill="white"/>']
  def txt(x,y,s):svg.append(f'<text x="{x}" y="{y}" text-anchor="middle">{s}</text>')
  txt(420,26,'P3 net INR · '+kind+' delay in minutes · slippage per side')
  for i,bp in enumerate([10,25,35,50,75,100,150]):
   Y=70+i*50;txt(70,Y+28,str(bp)+' bp')
   for j in range(4):
    X=135+170*j
    if i==0:txt(X+78,55,str(j))
    row=stressdf[(stressdf.entry_bp==bp)&(stressdf.exit_bp==bp)&(stressdf.strategy=='C5')&(stressdf.lag==j)&(stressdf.kind==(kind if j else 'standard'))].iloc[0]
    svg.append(f'<rect x="{X}" y="{Y}" width="156" height="44" fill="hsl({max(0,min(150,(row.net-80000)/470))},60%,80%)"/>')
    txt(X+78,Y+29,f'{row.net:,.0f}')
  write(kind+'.svg',''.join(svg)+'</svg>')
def run():
 init(sys.argv[1]);reconcile()
 if '--reuse' not in sys.argv:sensitivity();stress();audit()
 verify_prefix();analysis();plots()
if __name__=='__main__' and '--report' not in sys.argv:run()

def report():
 plots()
 write('p3_exact_strategy_definition.md',"""# Frozen P3 (C5)
₹100,000 independently per portfolio. One position and one fill per date, two historical lots, no re-entry. SENSEX same-day expiry excluded. Eligible five-minute closes through 14:40 IST with executed entry before 14:45. CE requires Wilder RSI(14)>55, bullish SuperTrend(10,3) with close above line, upper Bollinger breakout (20 closes, 2 population standard deviations) and R1 breakout. PE mirrors below 45, bearish and below S1 and lower band. Prior high H, low L and close C give P=(H+L+C)/3, R1=2P−L, S1=2P−H. Use previous minute close in the nearest eligible archived expiry, closest premium to 1% of spot, then strike distance and symbol. Prior minute volume must cover quantity.
 
For two eligible simultaneous signals S3 compares the last 250 five-minute observations conditional on bar color, using only same-day next-bar outcomes completed by signal time. Favourable high/low extension count minus adverse count divided by count plus two, mirrored for puts. Minimum 30, default original order NIFTY first for tie or missing evidence. Opening option prices enter the two-candidate cash check. Strict pivot test uses the signal-completion minute's underlying open. If no surviving signal, remain flat and admit the next valid opportunity. No second entry once filled. Wait one minute for the option open plus any modeled latency. Execution uses ₹0.05 ticks rounded adversely and original charges. The primary rate is 25 bp per side.

Freeze five-minute Wilder ATR14 at the signal, and U at the last completed minute close before the actual fill. ATR effective from fill through minute 15 inclusive. CE adverse close at U−1.5 ATR or lower, PE at U+1.5 ATR or higher. Additional ST9 (7,2) uses adverse state on the first fully held five-minute bar and subsequent such bars. Original 10,3 reversal remains. Both use underlying HL2. Rule D checks on five-minute boundaries after option high reaches 150% of buy, last three highs below running peak and current close below close three minutes ago. Daily liquidation loss monitored on option lows at ₹7,000 on SENSEX expiry calendar days, ₹10,000 otherwise. Exit at next modeled option open after confirmation with delay, capped at 15:20. Earlier trigger has precedence, tied original exits retain priority. No fixed profit ceiling.""")
 write('lookahead_audit.md',"""# Timing verdict · candle reproducible, execution unverified
Archived IST labels are minute starts. T0 is five-minute open, T1 completion, T2 signal decision. T3 is the next index opening print in the completion minute. T4 and T5 are ordered events within that minute, without observed wall-clock timestamps. T6 is the option open one minute later. Rows blocked by the daily cap or expiry are diagnostics with hypothetical observations. Do not infer that T3 followed actual signal processing. Order, receipt, depth and spreads within the minute are unavailable. P3 has a bar between observation and fill. Same-open baselines require a stronger timing assumption. S3's cash check uses simultaneous option opens. Ranking by the truncated edge reproduced all actual simultaneous choices. Check the feed and elapsed processing time before relying on either convention.
 
202 confirmed opportunities across corrected sessions including blocked signals. Recomputed indicators from prefixes of the archived bar blocks, verified prior pivots, reconstructed option selection from prior minute quotes and compared observation decisions. Recomputed S3 from truncated history matched 201 archived edges or missing values. Dec 28's sole signal had no stored probability record in the older archive. It did not require S3. The reconstructed value is diagnostic. Independent decision checks used only the prefix through each actual trade's exit, walking forward bar by bar. See prefix_exit_checks.csv. Reuse of frozen candidate enumeration and market archives means this is not a second independent market feed or a full independent raw-data ingestion pipeline.
 
No outcome leakage detected in observed selection or replacement. Full bar volume is a diagnostic, never proof of liquidity at the opening print. The expiry and square-off conventions follow Phase 6.12. Strict fill-at-open and the ability to obtain the 15:20 price remain assumptions. T1/T5 and 100ms–60s tick experiments are pending. T2–T4 use one, two and three complete post-signal minutes with an extra full minute before execution. T3 requires both closes, T4 uses the final close. The resulting timing differences include extra latency. No synthetic paths generated.""")
 write('statistical_uncertainty.md',"""# Inference
14/17 win rate 82.35%, approximate 95% Wilson interval 58.97–93.81%. Two avoided losses out of two rejections give a 95% exact binomial interval 15.81–100% under independent trials. Serial dependence and selection make even those intervals illustrative. Each matched pair shares the same observations. Non-circular moving blocks, 10,000 replicates per length, jointly resample daily net, within-day extremes and local drawdowns. Longer blocks underweight edge dates including Dec 28. All three paired incremental intervals versus C4 touch zero. No negative observed differences means resampling cannot generate new losing rejections. It cannot establish a zero future failure probability. Promotions after multiple studies or selecting a threshold after seeing these days would bias inference.""")
 write('independent_validation_status.md',"""# Unconfirmed
Configuration and hash frozen before evaluation. Searched project candle files, replay directories, dated minute files and tick/quote/holdout names. The available October/November historical series appear in prior warm-up and study inputs. Duplicated candles and existing holdout summary files do not establish an untouched options archive. No independently documented untouched synchronized chain and underlying sessions were identified. No reserved sample consumed. November and December remain development data.""")
 write('paper_forward_instructions.md',r"""# Paper-only recorder
Nothing has been started. After separate authorization, use the project virtual environment and an adapter supplying the ordered JSONL events below. For an offline recording in PowerShell run

    Get-Content -Encoding utf8 events.jsonl | .\.venv\Scripts\python.exe -B kingmaker_phase7_paper_shadow.py new_log.jsonl

A later authorized adapter may stream the same schema on standard input. One process per full evaluation stream. The file must be new. No network, subscriptions, broker functions or orders exist here. Start from the first signal, retain logs and replay the entire stream after interruption. There is no automatic restart. Input requires upstream completed-bar KINGMAKER calculations and ordered exchange quotes. The recorder alone cannot generate the feed.

All events require type, exchange, receipt and processed (ISO with IST offset). Deliver in processed order. Preserve exchange ordering per instrument. Record only completed bars. Use signal at five-minute completion with ranked list of eligible candidates in frozen S3 order. Each requires index, symbol, side, expiry ISO date, lot, tick, pivot, atr, sensex_expiry_day Boolean. Exclude stale, unaffordable and insufficient prior-volume signals upstream. Send spot with index and price after signal processing. Send quote with symbol, bid, ask, bid_qty, ask_qty, last_completed_spot and optional full depth. Send bar with symbol, high, close, spot_close, st7 and st10 directions ±1 for every completed minute (latest completed five-minute directions). Supply all held and rejected symbols through exit. Decision and execution must use distinct prints. Continue quotes through liquidation. Flag missing, late, incomplete or unresolved positions for review and exclude defective days from promotion.

Independent C5, C2, C4, C0 accounts and CF-prefixed isolated rejection trades. Top-level depth required, quotes older than two seconds rejected. Buy at ask plus 25bp, exit bid less 25bp. Fees as in research. First whole post-fill minute used for exit bars. Quote-based daily stop and actual processing order can differ from candles. Check daily reconciliation, missed quotes, Rule D and mandatory cutoff manually before using results. Never auto-promote.""")
 a=read('comparison')
 write('KINGMAKER_PHASE6_13_P3_VALIDATION_REPORT.md',"""# P3 audit · B — EXPLORATORY

Keep V11 as the primary comparison. P3 is suitable for isolated observation only. No promotion. Full-sample C5 earned ₹147,353.42. The ₹21,719.40 edge over C4 is fully concentrated in two decisions. Removing both leaves identical cash flows and ₹2,037.40 less than V11. See p3_exact_strategy_definition.md and lookahead_audit.md for implementation and timing risks.

## Benchmarks

C0 original, C2 V11, C6 delayed V11, C4 delayed 15-minute ATR, C5 P3, C7 revalidated V11, T10 and P6-R include ATR. Need is minimum historical opening funding for that path. Stress adds 50bp per side as the total adverse rate and one extra minute on both legs.

"""+table(a,'strategy trades wins losses win_pct Nov Dec net avg avg_session dd worst recovery neither stress need')+"""

## Matched comparison

C0 to C3 (delay alone) −₹7,235.96. C3 to C4 (15-minute ATR with delay) +₹15,673.82. C4 to C5 (pivot only) +₹21,719.40. Alternative ordering gives ₹9,348.50 ATR benefit without delay and −₹910.64 delay effect after ATR. ATR and revalidation overlap by ₹9,666.39. S3 and original priority added identical revalidation deltas with the same ATR. Other architectures share the same decisions. No independent replications.

Nov 19 NIFTY 25250 PE closed its signal at 25,115.90 below 25,116.2333. At 09:30 the open was 25,118.70. The delayed put would lose ₹4,729.81. Rejection left cash free for the noon signal at 25,369.35 above R1 25,365.2333 with 25,368.55 revalidation. The 25200 CE cost ₹34,365.56 for 130 at ₹264.05 at 12:01. Exit ₹365.90 at 15:20 produced ₹13,086.49. Minute volume 211,120 at entry and 26,910 at exit supports plausibility but cannot verify depth. Later entries were blocked. The replacement is a distinct direction and time, so strike alone cannot be credited. Total vs C4 +₹17,816.30. Without replacement the day was flat.

Dec 28 the unrounded S1 was 25,179.0167 versus signal 25,178.65, opening 25,179.20 and next close 25,179.10. A 0.1833 point margin is fragile. Nearest 0.05 rounding would not change this sign. A 0.01 ATR tolerance would accept it. Matched avoided loss ₹3,903.10. Both historical rejections avoided losses, no observed profitable rejection at the frozen threshold. Tightening by 0.10 ATR rejected three winners.

## Stress and prospective risk

Primary stress net ₹144,644.76 retained 98.16%. Identical symbols, positive changes ₹6,515.88 versus negative changes ₹9,224.54. Nov 16 changed from ST9 to ATR and lost ₹3,466.58 incrementally. Nov 19 improved only ₹390.45 under stress. The primary stress kept the observation schedule fixed. Delaying observation alone at 50bp to one, two or three minutes cut profit to ₹117,121, ₹113,437 and ₹95,787. Alternative T2–T4 closed-bar conventions earned ₹130,236, ₹119,526 and ₹114,243. Timing sensitivity remains material.

The top three winners supplied 42.4% of P3 net. 11 days ≥₹5,000 and 9 ≥₹10,000. At ₹100,000 starting capital MTM drawdown was 12.81%, worst day 3.77%. At ₹35,000 the same sequence drew down 36.60%. Historical funding is not a safety estimate. See statistical_uncertainty.md and independent_validation_status.md. No independent sample or reliable tick sequence. Frozen criteria in paper_forward_configuration.json require unseen evidence and adequate liquidity.

## Exclusion checks

"""+table(read('influential_session_analysis').query("strategy=='C5'").head(10),'scope net vs_V11 vs_C4 dd worst changed')+'\n\n'+'\n\n'.join('!['+p.stem+']('+p.name+')' for p in sorted(out.glob('*.svg'))))
if __name__=='__main__':
 out=r.out=Path(sys.argv[1])
 report()
