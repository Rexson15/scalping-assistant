"""Offline controlled archive study. See research_configuration.json."""
import kingmaker_phase6_13_p3_validation as a
from kingmaker_phase6_13_p3_validation import m,r,x,y,k,h,g,v,np,pd,Path,sys,json,sha,datetime,M,itertools,lru_cache,root,save,read,write,table,chart,math
import pickle,csv,copy
from types import SimpleNamespace
old=root/'validation_613_20261229_022058_621577'
new=root/'four_replay_20261229'
last='2026-12-29'
request=Path(r"C:\Users\rexso\.codex\attachments\ca74ee0f-0bfd-4f08-a0c8-e5c685101f99\Pasted text.txt")
# entry, exit parent, ATR minutes, ST9 condition
spec={'V11':('S','C11',20,1),'P3':('P','C11',15,1),'T10':('N','T10',999,0),'P6-R':('N','P6-R',999,0)}
for i in range(15):
 spec['R'+str(i)]=('S' if i in (4,5) else 'P',{1:'T10',2:'P6-R',4:'T10',5:'P6-R',12:'BE',13:'T10',14:'early'}.get(i,'C11'),999 if i in (1,2,4,5,7,12) else 15,{3:2,8:8,9:9,10:10,11:11,0:1,13:1,14:1}.get(i,0))
primary=list(spec)
for n,(e,p,w,s) in list(spec.items()):
 if e=='P':spec[n+'_delay']=('D',p,w,s)
spec.update(V11_noST9=('S','C11',20,0),S15=('S','C11',15,1),S0=('S','C11',0,1),N20=('N','C11',20,1),P_noD=('P','noD',15,1),P_noST=('P','noST',15,1))
controls={'V11':'C2','P3':'C5','T10':'T10','P6-R':'P6-R'}
def freeze():
 r.out=root/('final_614_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));r.out.mkdir()
 paths=set(Path(p) for p in json.loads((old/'p3_configuration.json').read_text(encoding='utf8'))['hashes'])|set(old.glob('*.csv'))|set(new.glob('*'))|set(Path('.').glob('kingmaker_phase6_13*.py'))|{Path('kingmaker_phase7_paper_shadow.py'),root/'candles/market_day_1minute_20261229.csv'}
 write('research_configuration.json',json.dumps(dict(request=request.read_text(encoding='utf8'),spec=spec,hashes={str(p):sha(p) for p in paths if p.is_file()},rules="""S=S3 N=Nifty P=P3 D=matched delay. ST9 checks fully held completed 5m bars. 2 consecutive states. R8 requires same boundary breached at that close, R9 inclusive 30, R10 RSI state, R11 adverse close through signal boundary. R12 cost-adjusted option floor. Baseline wins equal confirmation times, ST9 then ATR. No new combinations. ST9 evaluated vs identical no-ST9 holding other exits fixed, E within INR100, C loss to positive, D larger profitable result, residual cheaper losses reported separately. Near miss positive close clearance within 0.1 ATR. Recoveries based on net minute closes across separate bars. Shortlist by net and recovery among new rules, report all. Matched delay copies drop pivot check only."""),
 ensure_ascii=False,indent=2))
 write('registry.sha256',sha(r.out/'research_configuration.json'));print(r.out)
if __name__=='__main__' and '--freeze' in sys.argv:freeze();sys.exit()
def init(path):
 global days,out
 out=r.out=Path(path)
 assert sha(out/'research_configuration.json')==(out/'registry.sha256').read_text()
 m.init(path);a.days=r.days;a.log=[]
 with (new/'replay.tmp').open('rb') as f:_,pool,spot=pickle.load(f)
 x.spot.update(spot);x.sig.update(pool)
 arr=pool['C',last]
 for z in arr:x.lookup['C',z.key]=z
 days=a.days+[last];a.days=days
 m.groups[last]=[(t,list(gr)) for t,gr in itertools.groupby([z for z in arr if not z.early and not(z.idx=='SENSEX' and z.expiry[:10]==last)],lambda z:z.start)]
 with (root/'candles/market_day_1minute_20261229.csv').open() as f:
  for z in csv.DictReader(f):
   if z['option_type']=='INDEX':r.raw[z['index'],last].append(z)
 for idx in ['NIFTY','SENSEX']:
  assert len(r.raw[idx,last])==375
  for F in [1,3,5]:
   df=pd.DataFrame(y.bars(r.raw,set(),'C',idx,F))
   ff=r.indicators(df[df.day>='2026-12-21'].reset_index(drop=True).copy())
   ff['fastline']=r.st(ff.high.values,ff.low.values,ff.close.values,7,2)[0]
   r.frames[idx,last,F]=ff.set_index('timestamp')
   if F==5:
    df['atr']=v.p._atr(df.to_dict('records'),14)
    col=y.colour(df.open.values,df.close.values);ok=(df.day==df.day.shift(-1)).values
    ev=y.events(df,1);u,n,*_=y.history(ev['up'],col,1,250,ok);dn=y.history(ev['down'],col,1,250,ok)[0]
    for j,row in df[df.day==last].iterrows():y.records['C',idx,last,5,row.m]=SimpleNamespace(up_n=n[j],up_s=u[j],down_s=dn[j])
 y.prob.cache_clear()
def base():
 global books
 books={}
 prev=pd.read_csv(old/'trades.csv');today=pd.read_csv(new/'trades.csv');rows=[]
 for label,code in controls.items():
  b=a.replay(code)[0];books[label]=b
  q=prev[prev.strategy==code].set_index('day')
  assert len(b)==len(q)+1
  for d,z in b.items():
   ref=q.loc[d] if d!=last else today.iloc[list(controls).index(label)]
   for f in ['symbol','entry','exit','buy','sell','reason','net']:
    assert str(z[f])==str(ref[f]),(label,d,f,z[f],ref[f])
   rows.append(dict(strategy=label,matched=True,**z))
 save('baseline_reconciliation',rows)
 print('matched',len(rows),flush=True)
def mark(z,ev,j):
 px=h.price(ev.open[j],.0025,False,ev.tick)
 return round((px-z['buy'])*ev.q-z['fees']+g.fee(ev.idx,z['sell'],ev.q,False)-g.fee(ev.idx,px,ev.q,False),2)
def st_forensics():
 rows=[];stats=[]
 for n in ['V11','P3']:
  b=books[n];no={}
  for date,z in b.items():
   ev=x.lookup['C',z['key']];i=int((z['entry']-ev.t)/M);j=int((z['exit']-ev.t)/M)
   w=a.execute(ev.key,i,'C11',False,spec[n][2],.0025,.0025,0,0,0);no[date]=w
   if z['reason']!='ST9':continue
   f=r.frames[ev.idx,date,5].loc[str(z['exit'])]
   delta=z['net']-w['net']
   cl='E' if abs(delta)<100 else ('A' if z['net']<=0 else 'B') if delta>0 else 'C' if z['net']<=0<w['net'] else 'D' if z['net']>0 else 'smaller loss missed'
   ar=np.array([mark(z,ev,t) for t in range(j+1,len(ev.times))])
   hit=r.first(ar>max(0,z['net']))
   rows.append(dict(strategy=n,**z,original_ST=ev.times[ev.st] if ev.st else None,atr_active=j-i<=spec[n][2],RSI=f.rsi,pivot_valid=ev.sign*(f.close-ev.pivot)>0,swing_high=f.hi,swing_low=f.lo,continuation=w['net'],continued_exit=w['exit'],continued_reason=w['reason'],benefit=delta,classification=cl,recovery_minutes=hit+1 if hit!=None else None,post_high=max(ev.high[j:]),post_low=min(ev.low[j:]),best_after=max(ar,default=None),worst_after=min(ar,default=None),squareoff=mark(z,ev,len(ev.times)-1),ST_only=mark(z,ev,ev.st) if ev.st else None,**{f'plus{t}':mark(z,ev,j+t) if j+t<len(ev.times) else None for t in [1,3,5,10,15,30,60]}))
  orig=m.metric(b,days,b);alt=m.metric(no,days,b)
  s=pd.DataFrame([q for q in rows if q['strategy']==n])
  stats.append(dict(strategy=n,count=len(s),loss_prevented=s.loc[s.continuation<0,'benefit'].clip(lower=0).sum(),sacrificed=-s.loc[s.continuation>0,'benefit'].clip(upper=0).sum(),flips=(s.classification=='C').sum(),prevented_worse=((s.net<0)&(s.benefit>0)).sum(),delta=orig['net']-alt['net'],dd_change=orig['dd']-alt['dd'],average_recovery=s[s.classification.isin(['C','D'])].recovery_minutes.mean()))
 save('all_st9_exit_analysis',rows);save('false_reversal_analysis',stats);print(stats,flush=True)

def condition(mode,adverse,previous,age,breach,rsi,broken):
 return adverse and {0:False,1:True,2:previous,8:breach,9:age<=30,10:rsi,11:broken}[mode]
@lru_cache(None)
def inputs(key,i):
 ev=x.lookup['C',key];f=r.frames[ev.idx,ev.day,5];sig=f.loc[str(ev.t)]
 s=ev.sign;start=ev.start+i
 O,H,L,C,_=x.spot['C',ev.day,ev.idx]
 U=C[start-1];diff=s*(U-C[start:365])/sig.atr
 st={};prior=False
 for t in range(i+5,len(ev.times)):
  if (ev.start+t)%5:continue
  row=f.loc[str(ev.times[t])]
  adv=row.fast7==-s
  for mode in [1,2,8,9,10,11]:
   if condition(mode,adv,prior,t-i,diff[t-i-1]>=1.5,s*(row.rsi-50)<0,s*(row.close-(sig.low if s==1 else sig.high))<0):st.setdefault(mode,t)
  prior=adv
 return st,diff,s*(U-(L if s==1 else H)[start:365])/sig.atr,U,sig.atr
@lru_cache(None)
def parent(key,i,p,bp):
 ev=x.lookup['C',key];cfg=dict(x.b.parents.get(p,x.b.parents['C11']))
 if p=='BE':cfg.update(arm=20,lock='cost')
 if p=='early':cfg.update(arm=15,lock=10)
 if p=='noD':cfg.update(pct=1e6)
 if p=='noST':
  ev=copy.copy(ev);ev.st=None;ev.b=len(ev.times)-1
 z=h.order(ev,cfg,i,0,bp/10000,bp/10000,False,'',False)
 k.stop(ev,z,k.limit(ev.day),0)
 return z
def first_hit(diff,w,mult):
 hit=np.flatnonzero(diff[:w]>=mult)
 return 1+int(hit[0]) if len(hit) else None
@lru_cache(None)
def trade(key,i,p,w,s,bp,delay,kind,mult):
 ev=x.lookup['C',key];z=parent(key,i,p,bp).copy()
 st,diff,wick,U,atr=inputs(key,i)
 hit=first_hit(diff,w,mult)
 t,why=m.decide(z['j'],st.get(s),i+hit if hit else None)
 if why=='parent':why=z['reason']
 lag=delay if kind in ('both','exit',why) else 0
 j=min(t+lag,len(ev.times)-1)
 h.close(z,ev,j,why,False)
 fee=z['entryfee']+z['exitfee'];cost=z['cost']+z['entryfee']
 path=np.r_[ev.open[i:j]*ev.q-cost,z['net']]
 hi=max(ev.high[i:j]);lo=min(ev.low[i:j])
 peak=max(0,z['net'],k.mark(ev,z,hi))
 return dict(day=ev.day,key=key,index=ev.idx,side=ev.side,symbol=ev.sym,expiry=ev.expiry,qty=ev.q,i=i,j=j,entry=ev.times[i],exit=ev.times[j],decision=ev.times[t],buy=z['buy'],sell=z['sell'],debit=cost,net=z['net'],reason=why,peak=peak,mae=k.mark(ev,z,lo),high=hi,low=lo,fees=fee,gross=z['net']+fee,slippage=(z['buy']-ev.open[i]+ev.open[j]-z['sell'])*ev.q,giveback=peak-z['net'],overshoot=max(0,-z['net']-k.limit(ev.day)),lock=z['lock_activation'] if z['lock_activation'] and z['lock_activation']<=ev.times[t] else None,ruleD=z['d_activation'] if z['d_activation'] and z['d_activation']<=ev.times[t] else None,ambiguous=z['ambiguous'],atr=atr,level=U-ev.sign*mult*atr,atr_window=w,st9=ev.times[st[s]] if s in st else None,atr_hit=ev.times[i+hit] if hit else None,path_hi=max(0,max(path)),path_lo=min(0,min(path)),local_dd=k.draw(path),volume_flag=z['volume_flag'])
def replay(n,bp=25,delay=0,kind='standard',cash=100000,mult=1.5):
 entry,p,w,s=spec[n];b={};bad=0
 for d in days:
  until=-1
  for j,group in m.groups[d]:
   if j<until:continue
   order=a.priority(group,entry!='N',cash,bp/10000)
   obs=delay if kind=='observe' and entry in ('P','D') else 0
   if entry=='P':
    order=[ev for ev in order if a.valid(ev.sign,a.observation(ev,0,obs)[0],ev.pivot)]
    if not order:until=j+obs+1;continue
   ev=order[0]
   i=int(entry in ('P','D'))+obs+(delay if kind in ('both','entry') else 0)
   until=j+i+1
   why=x.fill_ok(ev,i,cash,bp/10000)
   if why:bad+=int(why=='cash');continue
   z=trade(ev.key,i,p,w,s,bp,delay,kind,mult)
   assert z['debit']<=cash and not ev.gaps
   b[d]=z;cash+=z['net'];break
 return b,bad
def parent_name(n):
 return n if n in controls else 'P3' if spec[n][0] in ('P','D') else 'V11'
def metrics(b,ds,ref):
 z=m.metric(b,ds,ref);rows=[b[d] for d in ds if d in b]
 p=np.array([m.val(b,d) for d in ds]);w=p[p>0];l=p[p<0]
 total=lambda f:sum(q[f] for q in rows)
 return dict(**z,sessions=len(ds),idle=len(ds)-len(rows),gross=total('gross'),fees=total('fees'),slippage=total('slippage'),avg_session=p.mean(),median=np.median(p),avg_win=w.mean() if len(w) else 0,avg_loss=l.mean() if len(l) else 0,pf=-w.sum()/l.sum() if len(l) else None,realized_dd=k.draw(p.cumsum()),giveback=total('giveback'),ex1=p.sum()-p.max(),ex3=p.sum()-sum(sorted(w)[-3:]),concentration=sum(sorted(w)[-3:])/p.sum() if p.sum() else None,streak=max([len(list(gr)) for loss,gr in itertools.groupby([q['net']<0 for q in rows]) if loss]+[0]),changed_entry=sum(b.get(d,{}).get('key')!=ref.get(d,{}).get('key') or b.get(d,{}).get('entry')!=ref.get(d,{}).get('entry') for d in ds),changed_exit=sum(b.get(d,{}).get('exit')!=ref.get(d,{}).get('exit') for d in ds))
def normal():
 for n in spec:
  b=replay(n)[0]
  if n in controls:
   assert b.keys()==books[n].keys()
   for d,z in b.items():
    for f in ['key','entry','buy','exit','sell','net','reason']:
     assert books[n][d][f]==z[f],(n,d,f,books[n][d][f],z[f])
  books[n]=b
 save('trades',[dict(strategy=n,**z) for n,b in books.items() for z in b.values()])
 save('complete_daily_pnl',[dict(day=d,**{n:m.val(b,d) for n,b in books.items()}) for d in days])
 print('portfolios',len(books),flush=True)
def stress():
 rows=[]
 for bp in [10,25,50,75,100,150]:
  for delay in range(4):
   for kind in (['standard'] if not delay else ['entry','exit','ATR','ST9','lock','observe','both']):
    for n in spec:
     b=replay(n,bp,delay,kind)[0];base=books[n];z=metrics(b,days,base)
     same=[d for d in base if d in b and b[d]['key']==base[d]['key']]
     rows.append(dict(strategy=n,bp=bp,delay=delay,kind=kind,**z,retention=100*z['net']/sum(q['net'] for q in base.values()),trade_change=len(b)-len(base),entry_cost_change=sum((b[d]['buy']-base[d]['buy'])*b[d]['qty'] for d in same),exit_cost_change=sum((base[d]['sell']-b[d]['sell'])*b[d]['qty'] for d in same),extra_overshoot=z['overshoot']-sum(q['overshoot'] for q in base.values())))
  print(bp,flush=True)
 save('execution_stress_matrix',rows)
def diagnostics():
 near=[];rec=[];details=[];expiry=[];bands=[];sensitivity=[]
 for n,b in books.items():
  ref=books[parent_name(n)]
  for d,z in b.items():
   ev=x.lookup['C',z['key']];i=z['i'];j=z['j'];dur=j-i
   st,diff,wick,U,atr=inputs(ev.key,i)
   px,low,high=r.marks(ev.key,i,.0025)
   p=np.r_[px[:dur],z['net']];clear=atr*(1.5-max(diff[:dur]));idx=int(np.argmax(diff[:dur]))
   recover=bool(any(p[idx+1:]>0))
   near.append(dict(strategy=n,day=d,key=z['key'],level=z['level'],clearance=clear,closest_close=U-ev.sign*atr*max(diff[:dur]),extreme=U-ev.sign*atr*max(wick[:dur]),wick_clearance=atr*(1.5-max(wick[:dur])),wick_hit=max(wick[:dur])>=1.5,close_hit=clear<=0,mae_atr=max(0,max(wick[:dur])),near_miss=0<clear<=.1*atr,recovered=recover,closest_bar=ev.times[i+idx],active=idx<z['atr_window']))
   orig=ref.get(d,{});base=orig.get('net',0);net=z['net']
   details.append(dict(strategy=n,day=d,parent=parent_name(n),base=base,net=net,delta=net-base,peak=z['peak'],capture=100*net/z['peak'] if z['peak'] else None,exit=z['exit'],reason=z['reason'],original_exit=orig.get('exit'),exit_shift=(z['exit']-orig['exit'])/M if orig else None,flipped=base>0>=net,sacrificed=max(0,base-net) if base>0 else 0,prevented=max(0,net-base) if base<0 else 0,extra_loss=max(0,min(0,base)-min(0,net)),converted=base<0<net,extra_adverse=max(0,orig.get('mae',0)-z['mae']),daily=z['reason']=='daily'))
   recovered=False
   for cut in [2000,3000,5000]:
    start=r.first(p>=cut)
    if start is None:continue
    neg=next((q for q in range(start+1,len(p)) if p[q]<=0),None)
    back=next((q for q in range(neg+1,len(p)) if p[q]>0),None) if neg is not None else None
    severe=next((q for q in range(start+1,len(p)) if p[q]<=-5000),None)
    stamp=lambda q:None if q is None else ev.times[min(j,i+q+1)]
    rec.append(dict(strategy=n,day=d,threshold=cut,first_profit=stamp(r.first(p>0)),reached=stamp(start),initial_peak=max(p[:neg]),zero=stamp(neg),trough=min(p[neg:back]) if neg!=None else None,worst_later=min(p[start:]),recovery=stamp(back),severe_recovery=severe!=None and any(p[severe+1:]>0),final=net,loss=net<0,reason=z['reason'],lock_effect_vs_parent=net-base if z['reason']=='lock' else None))
    recovered|=back is not None
   dte=(pd.Timestamp(z['expiry'])-pd.Timestamp(d)).days
   for tag in (['sensex_calendar'] if k.limit(d)==7000 else [])+['NIFTY same day' if dte==0 else str(dte)+' DTE' if dte<=2 else '3+ DTE']:
    expiry.append(dict(strategy=n,bucket=tag,net=net,mae=z['mae'],volatility=np.std(np.diff(np.log(ev.close[i:j+1])))*100,ST9=z['reason']=='ST9',ATR=z['reason']=='ATR',lock=z['lock']!=None,recovery=recovered))
  for mult in [1.4,1.45,1.5,1.55,1.6]:
   alt=replay(n,mult=mult)[0]
   sensitivity.append(dict(strategy=n,mult=mult,dec29=m.val(alt,last),**metrics(alt,days,b)))
 save('atr_near_miss_analysis',near);save('atr_boundary_sensitivity',sensitivity);save('profit_recovery_analysis',rec)
 df=pd.DataFrame(details);save('paired_trades',df);save('winner_preservation',df[df.base>0]);save('loss_prevention',df[df.base<0])
 for (n,t) in df.groupby('strategy'):
  for cut in [5000,10000,15000,20000]:
   s=t[t.base>=cut];bands.append(dict(strategy=n,threshold=cut,count=len(s),retained=sum(s.net>=cut),sacrificed=s.sacrificed.sum(),delta=s.delta.sum()))
 save('winner_bands',bands)
 save('expiry_day_analysis',pd.DataFrame(expiry).groupby(['strategy','bucket']).agg(count=('net','size'),net=('net','sum'),mae=('mae','mean'),volatility=('volatility','mean'),ST9=('ST9','mean'),ATR=('ATR','mean'),lock=('lock','mean'),recovery=('recovery','mean')).reset_index())
def timeline():
 z=books['V11'][last];ev=x.lookup['C',z['key']]
 df=r.frames['NIFTY',last,1].loc[last+' 12:01:00':last+' 15:21:00'].copy()
 for F in [3,5]:
  f=r.frames['NIFTY',last,F]
  for c in ['ST','dir','fast7','fastline','rsi','atr','lower','mid','upper','hi','lo']:df[c+str(F)]=f[c].reindex(df.index,method='pad')
 df['completed']=pd.to_datetime(df.index);df['bar']=df.completed-M
 q=pd.read_csv(root/'candles/market_day_1minute_20261229.csv',low_memory=False)
 opt=q[q.symbol==ev.sym].set_index('timestamp').reindex(df.bar.astype(str))
 for name in ['open','high','low','close','volume']:df['option_'+name]=opt[name].values
 _,R,S=v.k.traditional_pivots(r.raw['NIFTY',a.day])
 df['S1']=S;df['R1']=R;df['distance_S1']=df.close-S
 df['boundary']=np.where(df.completed>z['entry'],z['level'],np.nan);df['clearance']=df.boundary-df.close
 px,low,high=r.marks(ev.key,0,.0025)
 for j in range(len(px)):
  t=str(ev.times[j+1]);df.loc[t,'liquidation']=px[j];df.loc[t,'max_net']=max(high[:j+1]);df.loc[t,'min_net']=min(low[:j+1])
 events=[]
 for n in primary:
  row=books[n].get(last)
  if not row:continue
  for key in ['entry','lock','ruleD','st9','atr_hit','decision','exit']:
   t=row[key]
   if t:events.append(dict(strategy=n,event=key,time=t,reason=row['reason'],net=row['net'],after_exit=t>row['exit']))
 df['events']=[','.join(e['strategy']+' '+e['event'] for e in events if e['time']==t) for t in df.completed]
 save('dec29_minute_reconstruction',df);save('dec29_reversal_timeline',pd.DataFrame(events).sort_values('time'))

def analyse():
 caps=[];splits=[];influ=[];targets=[];pairs=[];lb=[]
 stressdf=read('execution_stress_matrix')
 for n,b in books.items():
  ref=books[parent_name(n)]
  for cash in [40000,50000,75000,100000,125000,150000]:
   sub,bad=replay(n,cash=cash);z=metrics(sub,days,b)
   caps.append(dict(strategy=n,cash=cash,rejected=bad,**z,ending=cash+z['net'],dd_pct_open=100*z['dd']/cash,worst_pct_open=100*z['worst']/cash))
  gains=sorted(days,key=lambda d:m.val(b,d)-m.val(ref,d),reverse=True)
  winners=sorted(days,key=lambda d:m.val(b,d),reverse=True)
  sets=[days[:-2],days[-2:-1],days[-1:],days,days[:-2],[d for d in days[:-2] if d!='2026-11-19']]+[[d for d in days if d not in omit] for omit in [gains[:1],gains[:2],winners[:3]]]+[[d for d in days if d[5:7]==mo] for mo in ['11','12']]
  for tag,ds in zip('ABCDEFGHIJK',sets):
   influ.append(dict(strategy=n,parent=parent_name(n),sample=tag,dates=' '.join(ds),**metrics(b,ds,ref)))
  for col,vals in [('index',['NIFTY','SENSEX']),('side',['CE','PE'])]:
   for val in vals:
    sub={d:q for d,q in b.items() if q[col]==val}
    splits.append(dict(strategy=n,segment=val,**metrics(sub,days,sub)))
  for cut in [2000,3000,5000,7500,10000,15000,20000,25000,-2000,-3000,-5000,-7000,-10000]:
   cnt=sum(z['net']>=cut if cut>0 else z['net']<cut for z in b.values())
   targets.append(dict(strategy=n,cut=cut,count=cnt,active_pct=100*cnt/len(b),all_pct=100*cnt/len(days)))
  st=stressdf[stressdf.strategy==n]
  def scenario(bp,t):return st.query("bp==@bp and delay==@t and kind=='both'").net.iloc[0]
  lb.append(dict(strategy=n,**metrics(b,days,ref),Nov=influ[-2]['net'],Dec=influ[-1]['net'],ex2=influ[-7]['net'],exNov19also=influ[-6]['net'],stress=scenario(50,1),secondary=scenario(75,2),preserved=sum(z['net']>0 and m.val(b,d)>0 for d,z in ref.items())/sum(z['net']>0 for z in ref.values())))
 for label,n,c in [('S3','V11','N20'),('S3','R4','T10'),('S3','R5','P6-R'),('delay','P3_delay','S15'),('ST9','P3','R6'),('ST9','V11','V11_noST9'),('ST10','P3','P_noST'),('D','P3','P_noD'),('ATR15','S15','S0'),('ATR20','V11','S0'),('full vs 15','R7','R6'),('lock20','R13','P3'),('lock15','R14','P3')]+[('pivot',n,n+'_delay') for n in primary if n+'_delay' in spec]:
  for d in days:
   q=books[n].get(d,{});u=books[c].get(d,{})
   pairs.append(dict(component=label,strategy=n,control=c,day=d,entry_change=(q.get('key'),q.get('entry'))!=(u.get('key'),u.get('entry')),exit_change=q.get('exit')!=u.get('exit'),delta=q.get('net',0)-u.get('net',0)))
 pairs=pd.DataFrame(pairs);save('component_details',pairs);save('component_attribution',pairs.groupby(['component','strategy','control'])[['entry_change','exit_change','delta']].sum().reset_index())
 save('hybrid_strategy_leaderboard',lb);save('daily_profit_targets',targets);save('capital_requirements',caps);save('influential_session_analysis',influ);save('monthly_performance',[z for z in influ if z['sample'] in 'JK']);save('segments',splits)
 bootstrap()
def bootstrap():
 rng=np.random.default_rng(614);rows=[]
 for size in [1,3,5]:
  ix=(rng.integers(27-size,size=(10000,math.ceil(26/size),1))+np.arange(size)).reshape(10000,-1)[:,:26]
  profits={n:np.array([m.val(b,d) for d in days])[ix].sum(1) for n,b in books.items()}
  for n in primary:
   p,H,L,D=np.array([[books[n].get(d,{}).get(f,0) for d in days] for f in ['net','path_hi','path_lo','local_dd']])[:,ix]
   end=p.cumsum(1);before=end-p
   prev=np.maximum.accumulate(np.c_[np.zeros(len(ix)),before+H],axis=1)[:,:-1]
   dd=np.maximum(D,prev-before-L).max(1)
   close=(np.maximum.accumulate(np.maximum(0,end),axis=1)-end).max(1)
   for c in list(controls)+[n+'_delay']:
    if c not in books or c==n:continue
    diff=profits[n]-profits[c]
    rows.append(dict(strategy=n,control=c,block=size,median=np.median(diff),low=np.percentile(diff,2.5),high=np.percentile(diff,97.5),under=np.mean(diff<0),p5=np.percentile(profits[n],5),mtm95=np.percentile(dd,95),mtm99=np.percentile(dd,99),close95=np.percentile(close,95),close99=np.percentile(close,99)))
 save('bootstrap_results',rows)
def run(path):
 init(path);base();st_forensics();normal()
 if '--reuse' not in sys.argv:stress()
 diagnostics();timeline();analyse()
if __name__=='__main__' and '--report' not in sys.argv:run(sys.argv[1]);sys.exit()

def report(path):
 global out
 out=r.out=Path(path)
 lb=read('hybrid_strategy_leaderboard').head(len(primary))
 daily=read('complete_daily_pnl');tr=read('trades')
 t=read('dec29_minute_reconstruction')
 for n in primary:
  z=tr[(tr.strategy==n)&(tr.day==last)].iloc[0]
  live=(t.bar>=z.entry)&(t.completed<=z.exit)
  for field in ['lock','ruleD']:
   t[n+'_'+field]=live&(t.completed>=str(z[field]))
  t[n+'_ATR_active']=live&((pd.to_datetime(t.completed)-pd.Timestamp(z.entry))<=z.atr_window*M)
  t[n+'_level']=np.where(live,z.level,np.nan)
  if n in ('V11','P3'):
   px=t.liquidation+z.net-tr[(tr.strategy=='V11')&(tr.day==last)].net.iloc[0]
   t[n+'_pnl']=px.where(live)
   def liquidation(raw):
    price=h.price(raw,.0025,False,.05)
    return round(price*z.qty-g.fee('NIFTY',price,z.qty,False)-z.debit,2)
   t[n+'_max']=t.option_high.map(liquidation).where(live).cummax()
   t[n+'_min']=t.option_low.map(liquidation).where(live).cummin()
  if n=='R7':t=t.copy()
 save('dec29_minute_reconstruction',t)
 pairs=read('paired_trades')
 pairs['preserved']=(pairs.base>0)&(pairs.net>0)
 pairs['added']=pairs.delta.clip(lower=0)
 pairs['loss_saved']=(-pairs.base).clip(lower=0)-(-pairs.net).clip(lower=0)
 pairs['loss_saved']=pairs.loss_saved.clip(lower=0)
 pairs['parent_better']=pairs.delta<0
 save('paired_trades',pairs)
 s=read('all_st9_exit_analysis')
 s['loss_avoided']=((-s.continuation).clip(lower=0)-(-s.net).clip(lower=0)).clip(lower=0)
 s['profit_forgone']=(s.continuation.clip(lower=0)-s.net.clip(lower=0)).clip(lower=0)
 save('all_st9_exit_analysis',s)
 stats=read('false_reversal_analysis')
 for field in ['loss_avoided','profit_forgone']:stats[field]=stats.strategy.map(s.groupby('strategy')[field].sum())
 save('false_reversal_analysis',stats)
 for col,mask in [('winner_preservation',pairs.base>0),('loss_prevention',pairs.base<0)]:save(col,pairs[mask])
 agg=pairs.groupby('strategy')[['loss_saved','extra_loss','sacrificed','flipped','converted','delta']].sum().loc[primary].reset_index()
 save('impact_totals',agg)
 rec=read('profit_recovery_analysis')
 freq=rec.groupby(['strategy','threshold']).agg(reached=('day','size'),zero=('zero','count'),recovered=('recovery','count'),closed_red=('loss','sum'),severe=('severe_recovery','sum')).reset_index()
 save('recovery_counts',freq)
 for j in range(0,len(spec),5):
  chart('equity_'+str(j//5+1),'Closing equity in INR including initial 100,000',daily.day.str[5:].tolist(),{n:[100000+v for v in daily[n].cumsum()] for n in list(spec)[j:j+5]})
 def plot(name,title,df,cols,labels=primary,bars=True):
  chart(name,title,labels,{n:df[n].tolist() for n in cols.split()},bars)
 plot('drawdown','Maximum drawdown in INR',lb,'dd realized_dd')
 plot('targets','Daily profit of at least INR 5,000 or 10,000',lb,'days5 days10')
 plot('sacrifice','Winner sacrifice and losses prevented in INR',agg,'sacrificed loss_saved')
 plot('last_two','December net in INR on two influential dates',daily.set_index('day')[primary].T,'2026-12-28 2026-12-29')
 for name,title,cols in [('premium','29 Dec | NIFTY 25450 PE premium','option_close'),('reversal','29 Dec | NIFTY and completed five-minute trend lines','close fastline5 ST5'),('near_miss','29 Dec | NIFTY vs 12:25 ATR boundary','high close boundary'),('giveback','29 Dec | Hypothetical liquidation from the 12:25 entry in INR','liquidation max_net min_net')]:
  chart(name,title,t.completed.str[11:16].tolist(),{n:t[n].tolist() for n in cols.split()},markers=[(119,'ST9'),(139,'return')])
 cap=read('capital_requirements').pivot(index='cash',columns='strategy',values='net')
 plot('capital','Opening capital vs net profit in INR',cap,'V11 P3 T10 P6-R R6',list(map(str,cap.index)),False)
 inf=read('influential_session_analysis').pivot(index='strategy',columns='sample',values='delta').loc[primary]
 plot('influence','Increment vs parent | D all, E omit Dec 28–29, F also omit Nov 19',inf,'D E F')
 ss=read('execution_stress_matrix')
 heat=ss[(ss.strategy=='P3')&ss.kind.isin(['standard','both'])].pivot(index='bp',columns='delay',values='net')
 svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 420" font-family="Arial"><rect width="720" height="420" fill="white"/><text x="20" y="30">P3 net INR | slippage per side vs added minutes on both fills</text>'
 for j in range(4):svg+=f'<text x="{155+140*j}" y="65">{j} min</text>'
 for i,(bp,row) in enumerate(heat.iterrows()):
  Y=80+52*i;svg+=f'<text x="20" y="{Y+30}">{bp/100}%</text>'
  for j,z in enumerate(row):
   X=110+j*140;shade=(z-heat.min().min())/(heat.max().max()-heat.min().min())
   svg+=f'<rect x="{X}" y="{Y}" width="137" height="49" fill="#139884" opacity="{.1+.65*shade}"/><text x="{X+35}" y="{Y+30}">{z:,.0f}</text>'
 write('heatmap.svg',svg+'</svg>')
 config=dict(accounts={n:dict(cash=100000,rules=spec[n]) for n in ['V11','P3','T10','P6-R','P3_delay']},lots=2,trades_per_day=1,reentry=False,orders=False,slippage=.0025,cutoff='15:20 IST',months=6,closed_trades=100,pivot_changes=30,recorder_sha256=sha(Path('kingmaker_phase7_final_shadow.py')))
 write('paper_forward_configuration.json',json.dumps(config,indent=2))
 write('paper_forward_instructions.md',"""# Offline recorder handoff

Use a separate read-only adapter later with Zerodha KiteTicker full depth. Send ordered JSONL to python -B kingmaker_phase7_final_shadow.py NEW_LOG.jsonl on stdin. Start one persistent process for the study. No restart recovery is implemented. Reconcile accounts from the ledger before resuming after an interruption. No subscriptions or order API in the recorder.

Include type, exchange, receipt, processed as timezone-aware ISO strings on every event. Use synchronized clocks. Send signal at the completed five-minute timestamp with ranked S3 candidates after eligibility checks. Include index, side, expiry (ISO date), pivot, symbol, lot, tick, atr, sensex_expiry_day and underlying price per candidate. Supply spot events with index and price immediately afterwards for revalidation. Both delayed accounts wait a minute. CF accounts track rejected candidates separately.

Send quote events with symbol, bid, ask, bid_qty, ask_qty and last_completed_spot. Send completed minute bar events with symbol, high, low, close, spot_close, st10 and st7 directions. Include only post-fill observations. The recorder uses completed bars for lock checks and a subsequent quote for fills. This timing can differ from historical gap fills. Record any missed first partial bar, stale quote, unresolved square-off, delayed observation, disconnect, bar gap or lack of depth as a defect. Verify exchange timestamps, liquidity, chronological latency, fees and account isolation against raw events before validation. Never synthesize depth. Do an offline adapter rehearsal before connection.

Require six unseen months and 100 closed trades per candidate, 30 distinct eligibility changes before promoting P3, positive net expectancy, PF above 1.5, acceptable capital-relative drawdown, verified timing and liquidity and zero unresolved execution defects. Freeze all rules during observation.""")
 selection="""# Forward decision

Keep V11 as reference and P3 as challenger. Keep T10, P6-R and P3_delay as unchanged controls. No new hybrid qualifies. R0 repeats P3. R6, R8 and R9 tied on the baseline path but R8 differed under stress. R8 cannot accelerate an initial ATR exit once a qualifying close already triggers ATR. R3 led new rules on recovery factor but lost two original winners. R13 and R14 saved only ₹687 of drawdown each and gave up ₹29,177 and ₹32,360 respectively. R6 lost two original winners and deepened drawdown. No live deployment.

"""+table(lb,'strategy net dd worst recovery preserved changed_entry changed_exit stress secondary ex2 exNov19also ex3')
 write('strategy_selection_report.md',selection)
 document(lb,daily,agg,freq,selection)


def document(lb,daily,agg,freq,selection):
 st=read('all_st9_exit_analysis')
 exp=read('expiry_day_analysis')
 boot=read('bootstrap_results')
 cols='V11 P3 T10 P6-R R1 R2 R3 R6 R13 R14'
 lines=["""# KINGMAKER 6.14 | What did the extra exit buy?

**Keep the four original strategies.** P3 earned ₹144,339.64 and had the best recovery factor at 11.27. It also led both combined stress cases. Its advantage rests heavily on the November 19 switch. This is a development sample of 26 assessable sessions. Both recent dates influenced rule design.

## Matched historical results

Each account starts with ₹100,000. Two lots, one position and at most one filled trade per session. No cap on profit. T10 means T10 V2 + ATR and P6-R includes ATR. All 75 archived benchmark trades matched on symbol, times, premiums, reason and net. Drawdowns were reconstructed. Rupees unless marked. Capture equals net divided by summed trade peaks after modeled costs. Average is per active day. See research_configuration.json for frozen definitions and source digests.
""",table(lb,'strategy trades wins losses win_pct Nov Dec net avg avg_session dd worst recovery capture days5 days10'),
"""## Costs and funding

Gross includes adverse tick-rounded execution before fees. Slippage is already reflected. Need is the maximum debit less accumulated prior profits, a hindsight minimum for that path. Capital requirements replay opening balances from ₹40,000 to ₹150,000 with affordability checks. Percentage losses use starting capital. These figures cannot establish safe live capital.
""",table(lb,'strategy gross fees slippage realized_dd avg_debit max_debit need pf streak giveback'),
"""## Five sessions that explain the results

* **November 5**. S3 chose SENSEX CE. V11 bought at 821.95 at 09:20, peaked at 1,418.20 and sold at 1,362.20 on Rule D. Changing only selection under T10 raised ₹2,557 to ₹3,031 (R4). Keeping S3 and switching from R4 exits to V11 added about ₹18,416. R1 and R2 locked at 10:08 for ₹3,027 each.
* **November 19**. P3 rejected the morning NIFTY put. Its first actual entry was a 12:01 call for +₹13,086. The matched delay bought the put and lost ₹4,730. This single eligibility change accounts for ₹17,816 of ₹21,719 attributed to revalidation.
* **December 22**. SENSEX PE from 832.55 reached 1,519.55. V11 and T10 exited at 1,472.45 at 12:45. P3 and R1 earned ₹24,994 and R2 earned ₹22,840. P6-R locked at 10:38 for ₹3,491. Its fill has a volume warning.
* **December 28**. The 25,178.65 signal barely cleared S1 at 25,179.02. The observation at 25,179.20 invalidated the put. P3 skipped, saving ₹3,903 vs its delayed control. The unrestricted S0 path from 239.90 reached 261.30 (+8.92%) and lost ₹10,864. V11's early ATR ended exposure at −₹4,014 with a held high of 248.80.
* **December 29**. NIFTY 25450 PE, 130 units. V11 bought at 240.75 at 12:25 and P3 at 237.35 at 12:26. Both sold at 215.05 at 14:00. R2 had already locked ₹2,955 at 13:06. R1 held until 14:56 for ₹3,428. Only R1 rode the afternoon reversal.

## What was knowable at 14:00 IST?

The completed five-minute close of 25,227.25 exceeded the prior fast band of 25,222.56 and S1 of 25,218.65. RSI rose from 48.00 to 51.69. Price broke the last confirmed swing high and the confirmed low rose from 25,172.65 to 25,182.10. The faster trend reversed. Original 10,3 remained bearish. The exit had contemporaneous support. A second adverse close at 14:05 gave R3 a ₹3,974 loss. At 14:15 the close was below S1 and V11's hypothetical net turned positive. ST9 turned bearish again at 14:20. R6 closed at 15:20 with ₹4,635. Continuing P3 would first expose it to a modeled −₹5,739 next-open liquidation, another ₹2,725 of downside.

V11 and P3 had exhausted their 20 and 15 minute windows. T10 and P6-R used full-duration ATR. The stop uses the last completed spot close before entry, offset against the trade by 1.5 times signal five-minute ATR(14). A wick to 25,244.05 exceeded the 12:25 level 25,241.39. The 14:01 candle completed at 14:02 at 25,240.85, leaving 0.54. At 1.45× T10 lost ₹6,181 instead of earning ₹3,317. R1's later anchor gave 25,242.99 at 1.50× and R1 stayed positive throughout the sensitivity range. P3 total fell to ₹127,874 at 1.40×. These diagnostics do not select a multiplier.

![Premium](premium.svg)
![Reversal](reversal.svg)
![Boundary](near_miss.svg)
![Hypothetical liquidation](giveback.svg)

## Every original ST9 decision

A reduced a loss, B protected profit and C closed a loss that became a winner under unchanged remaining exits. Benefit compares ST9 to continuation under those exits. Positive benefits include the gain preserved when continuation turned negative. Recovery minutes use subsequent executable minute opens. Mean time for C was 34 minutes for V11 and 15 for P3. Dates overlap between books.
""",table(st,'strategy day net continuation benefit classification recovery_minutes'),table(read('false_reversal_analysis'),'strategy count loss_avoided profit_forgone loss_prevented sacrificed flips delta dd_change'),
"""Loss avoided and profit forgone count only the negative and positive portions respectively. Loss prevented and sacrificed include the full swing across zero.""",
"""## Attribution

The observation at the signal-minute open precedes P3 execution by one minute. S15 isolates delay, P3_delay isolates revalidation. Full-duration ATR vs R6 cut ₹20,007, largely because November 30 changed from +₹15,872 to −₹5,218. Rule D combines activation and stagnation. No separate effect can be inferred for either half. Original SuperTrend removal leaves the entry filter intact.
""",table(read('component_attribution'),'component strategy control entry_change exit_change delta'),
"""## What changed on winners and losses?

Loss saved counts the reduction of negative P&L up to zero. Sacrifice measures the full shortfall on original winners. Columns overlap when a winner flips. See paired_trades for individual changes. Peak marks are retrospective. Count recoveries only on separate minute closes, with the final fill included. A temporary recovery can still end red. Severe means a later loss of at least ₹5,000 and another positive mark. December 28 never reached ₹3,000 on the protected baseline paths. December 29 did so at 13:04. V11 and P3 left before the deep dip. T10 and P6-R completed the severe recovery.
""",table(agg,'strategy loss_saved extra_loss sacrificed flipped converted delta'),table(freq[freq.strategy.isin(cols.split())],'strategy threshold reached zero recovered closed_red severe'),
"""## Expiry groups

Volatility is the within-trade standard deviation of minute log premium changes in percent averaged across trades. Rates are fractions. SENSEX calendar dates overlap contract buckets. P3 had only two NIFTY expiry trades and one false ST9 exit there. The data cannot support an expiry exception.
""",table(exp[exp.strategy.isin(controls)],'strategy bucket count net mae volatility ST9 ATR lock recovery'),
"""## Robustness and uncertainty

Primary stress adds one minute to both legs and charges 0.50% per side. Secondary adds two and charges 0.75%. Entry, exit, specific triggers, observation and both legs were also varied separately. Entry shifts can change downstream decisions, so more delay need not monotonically lower profit. Observation delay only affects the delayed family. The 15:20 cap can truncate latency. Ex2 removes December 28–29 and exNov19also removes November 19 as well. Ex3 removes each book's three biggest wins. A–K in influential_session_analysis follow the request. Subsets use fixed historical decisions.

Overlapping blocks, 10,000 draws each, seed 614. Under is the fraction with strictly lower P&L. Closing and intraday drawdowns differ. The three-session P3 minus V11 interval crosses zero. The top three P3 winners supplied 43.3% of net. Repeated testing, multiple comparisons and overlapping decisions limit inference. No independent validation yet.
""",table(boot[(boot.strategy=='P3')|(boot.strategy.isin(['R3','R6'])&(boot.control=='P3'))],'strategy control block median low high under p5 mtm95 mtm99 close95 close99'),selection,
"""## Execution audit

Normal adverse slippage 0.25% per leg. Completed indicators only, previous completed higher timeframe state carried between closes. Fills use historical option opens with tick rounding, costs and gap exposure. Equity uses minute open marks less entry cost and actual modeled net on exit. Intraminute extrema inform excursion only. Active locks use gap open or next open after a touch. Same-bar newly activated locks become effective on the next bar. P6-R had ambiguous activation bars on Nov 23, 25, 27 and Dec 24. Ambiguity counts can include later parent-path events. OHLC cannot verify sequencing or depth. Keep December 22 P6-R flagged. The ledger preserves the original model for comparison. Delayed fills are scenarios, never guarantees.

## All assessable days

Zero means idle in this sample. The full CSV includes all controls and experiments.
""",table(daily,'day '+cols)]
 lines.extend('!['+p.stem+']('+p.name+')' for p in sorted(out.glob('*.svg')) if p.stem not in ['premium','reversal','near_miss','giveback'])
 write('KINGMAKER_PHASE6_14_FINAL_REPORT.md','\n\n'.join(lines))
if __name__=='__main__':report(sys.argv[1])
